//! Priority-stream PCIe Gen5 H2D DMA manager with double-buffered staging
//! banks and CUDA event completion tracking.
//!
//! Each slab class owns one 4K-aligned VRAM arena (`total_slots * record_size`)
//! split into two alternating banks of up to `bank_slots` staging slots. A
//! submission copies pinned host RAM into a VRAM slot asynchronously on the
//! highest-priority CUDA stream and records a per-bank event. Callers only
//! publish residency after observing the event complete.

use crate::StoreError;
use nemochonk_cuda as cuda;
use std::collections::VecDeque;
use std::fmt;

pub const NUM_BANKS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaOp {
    pub dst_slot: u32,
    /// Address of the pinned host source bytes.
    pub src_addr: usize,
    pub len: usize,
    /// Opaque tag echoed back in the completed batch (e.g. expert eid).
    pub tag: u64,
}

#[derive(Debug)]
pub struct CompletedBatch {
    pub batch_id: u64,
    pub class: usize,
    pub bank: usize,
    pub ops: Vec<DmaOp>,
}

struct BankState {
    event: cuda::Event,
    in_flight: bool,
    batch_id: u64,
    ops: Vec<DmaOp>,
}

impl fmt::Debug for BankState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BankState")
            .field("in_flight", &self.in_flight)
            .field("batch_id", &self.batch_id)
            .field("ops", &self.ops.len())
            .finish()
    }
}

pub struct DmaManager {
    /// Priority stream (destroyed before the arenas in Drop).
    stream: cuda::Stream,
    arenas: [cuda::DeviceBuf; 2],
    record_sizes: [usize; 2],
    total_slots: [u32; 2],
    bank_slots: [usize; 2],
    banks: Vec<Vec<BankState>>,
    next_bank: [usize; 2],
    next_batch_id: u64,
    completed: VecDeque<CompletedBatch>,
    recycled: [Vec<Vec<DmaOp>>; 2],
}

impl fmt::Debug for DmaManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DmaManager")
            .field("total_slots", &self.total_slots)
            .field("bank_slots", &self.bank_slots)
            .field("next_bank", &self.next_bank)
            .field("next_batch_id", &self.next_batch_id)
            .finish()
    }
}

fn check_rc<T>(label: &str, rc: cuda::Result<T>) -> Result<T, StoreError> {
    rc.map_err(|e| StoreError::Cuda(format!("{label}: {e}")))
}

impl DmaManager {
    /// A current CUDA context is required. Total VRAM requested must leave
    /// >= 1 GiB free (enforced by `cuda::check_vram_floor` + `DeviceBuf`).
    pub fn new(
        total_slots: [u32; 2],
        record_sizes: [usize; 2],
        bank_slots: usize,
    ) -> Result<Self, StoreError> {
        let requested_bank_slots = bank_slots.max(1);
        if total_slots.iter().any(|&s| s < 2) {
            return Err(StoreError::Invalid(
                "DMA manager needs >= 2 VRAM slots per slab class (double-buffered staging)"
                    .into(),
            ));
        }
        let mut total_bytes: usize = 0;
        for c in 0..2 {
            if record_sizes[c] == 0 || !record_sizes[c].is_multiple_of(4096) {
                return Err(StoreError::Invalid(format!(
                    "slab class {c}: record size {} invalid",
                    record_sizes[c]
                )));
            }
            let bytes = total_slots[c] as usize * record_sizes[c];
            total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
                StoreError::Invalid("VRAM arena byte size overflow".into())
            })?;
        }
        check_rc("vram floor", cuda::check_vram_floor(total_bytes))?;

        let (_, greatest_priority) = check_rc("stream priority range", cuda::Stream::priority_range())?;
        let stream = check_rc(
            "priority stream",
            cuda::Stream::with_priority(greatest_priority),
        )?;

        let arena0 = check_rc(
            "arena class 0",
            cuda::DeviceBuf::alloc(total_slots[0] as usize * record_sizes[0]),
        )?;
        let arena1 = check_rc(
            "arena class 1",
            cuda::DeviceBuf::alloc(total_slots[1] as usize * record_sizes[1]),
        )?;

        let mut effective_bank_slots = [0usize; 2];
        let mut banks = Vec::with_capacity(2);
        for c in 0..2 {
            // Double-buffered staging: at most 2 x bank_slots slots per class.
            let max_half = (total_slots[c] as usize / 2).max(1);
            let eff = requested_bank_slots.min(max_half).max(1);
            effective_bank_slots[c] = eff;
            let mut cls_banks = Vec::with_capacity(NUM_BANKS);
            for _ in 0..NUM_BANKS {
                let event = check_rc("cuda event", cuda::Event::new_sync())?;
                cls_banks.push(BankState {
                    event,
                    in_flight: false,
                    batch_id: 0,
                    ops: Vec::new(),
                });
            }
            banks.push(cls_banks);
        }

        Ok(DmaManager {
            stream,
            arenas: [arena0, arena1],
            record_sizes,
            total_slots,
            bank_slots: effective_bank_slots,
            banks,
            next_bank: [0, 0],
            next_batch_id: 1,
            completed: VecDeque::new(),
            recycled: Default::default(),
        })
    }

    pub fn record_size(&self, class: usize) -> usize {
        self.record_sizes[class]
    }

    pub fn total_slots(&self, class: usize) -> u32 {
        self.total_slots[class]
    }

    /// Effective max copies per batch for `class` (<= configured bank_slots).
    pub fn bank_slots(&self, class: usize) -> usize {
        self.bank_slots[class]
    }

    pub fn arena_ptr(&self, class: usize) -> cuda::CUdeviceptr {
        self.arenas[class].ptr()
    }

    pub fn slot_ptr(&self, class: usize, slot: u32) -> Result<cuda::CUdeviceptr, StoreError> {
        if slot >= self.total_slots[class] {
            return Err(StoreError::Invalid(format!(
                "vram slot {slot} >= {} for class {class}",
                self.total_slots[class]
            )));
        }
        Ok(self.arenas[class].ptr()
            + slot as u64 * self.record_sizes[class] as u64)
    }

    fn reap_finished(&mut self) -> Result<(), StoreError> {
        let pending = self.in_flight_count();
        if pending == 0 {
            return Ok(());
        }
        // An idle stream proves completion of every recorded bank. When
        // busy, still reclaim earlier banks without waiting for the tail.
        let idle = pending > 1 && check_rc("cuda stream query", self.stream.query())?;
        for c in 0..2 {
            for b in 0..NUM_BANKS {
                if self.banks[c][b].in_flight {
                    let done = idle || check_rc("cuda event query", self.banks[c][b].event.query())?;
                    if done {
                        let bank = &mut self.banks[c][b];
                        bank.in_flight = false;
                        let batch_id = bank.batch_id;
                        let ops = std::mem::take(&mut bank.ops);
                        self.completed.push_back(CompletedBatch {
                            batch_id,
                            class: c,
                            bank: b,
                            ops,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Submit a batch of H2D copies into alternating bank `b` on the priority
    /// stream and record its completion event. Returns the batch id.
    pub fn submit_batch(&mut self, class: usize, mut ops: Vec<DmaOp>) -> Result<u64, StoreError> {
        self.submit_reusable(class, &mut ops)
    }

    pub(crate) fn submit_reusable(&mut self, class: usize, ops: &mut Vec<DmaOp>) -> Result<u64, StoreError> {
        if class >= 2 {
            return Err(StoreError::Invalid(format!("bad slab class {class}")));
        }
        if ops.is_empty() {
            return Err(StoreError::Invalid("empty DMA batch".into()));
        }
        if ops.len() > self.bank_slots[class] {
            return Err(StoreError::Invalid(format!(
                "DMA batch {} > bank_slots {}",
                ops.len(),
                self.bank_slots[class]
            )));
        }
        for op in ops.iter() {
            if op.len == 0
                || op.len > self.record_sizes[class]
                || op.src_addr == 0
                || op.dst_slot >= self.total_slots[class]
            {
                return Err(StoreError::Invalid(format!(
                    "invalid DMA op: dst_slot={} len={} src={:#x}",
                    op.dst_slot, op.len, op.src_addr
                )));
            }
        }
        self.reap_finished()?;
        let preferred = self.next_bank[class];
        let bank_idx = if !self.banks[class][preferred].in_flight {
            preferred
        } else {
            let other = preferred ^ 1;
            if !self.banks[class][other].in_flight {
                other
            } else {
                return Err(StoreError::DmaBusy);
            }
        };

        // Pre-compute destination pointers and issue async H2D copies.
        let base = self.arenas[class].ptr();
        let rs = self.record_sizes[class] as u64;
        for op in ops.iter() {
            let dst = base + op.dst_slot as u64 * rs;
            check_rc(
                "async H2D memcpy",
                cuda::memcpy_h2d_async(
                    dst,
                    op.src_addr as *const u8,
                    op.len,
                    Some(&self.stream),
                ),
            )?;
        }
        let id = self.next_batch_id;
        self.next_batch_id += 1;
        {
            let bank = &mut self.banks[class][bank_idx];
            check_rc("record batch event", bank.event.record(&self.stream))?;
            bank.in_flight = true;
            bank.batch_id = id;
            let spare = self.recycled[class].pop().unwrap_or_default();
            bank.ops = std::mem::replace(ops, spare);
        }
        self.next_bank[class] = bank_idx ^ 1;
        Ok(id)
    }

    /// Poll completion events non-blockingly and return any batches whose
    /// bytes have landed.
    pub fn poll_completed(&mut self) -> Result<Vec<CompletedBatch>, StoreError> {
        self.reap_finished()?;
        Ok(self.completed.drain(..).collect())
    }

    pub(crate) fn drain_completed(&mut self, mut consume: impl FnMut(&[DmaOp])) -> Result<(), StoreError> {
        self.reap_finished()?;
        for mut batch in self.completed.drain(..) {
            consume(&batch.ops);
            batch.ops.clear();
            self.recycled[batch.class].push(batch.ops);
        }
        Ok(())
    }

    pub fn completed_count(&self) -> usize {
        self.completed.len()
    }

    pub fn in_flight_count(&self) -> usize {
        self.banks
            .iter()
            .flat_map(|c| c.iter())
            .filter(|b| b.in_flight)
            .count()
    }

    /// Synchronously complete and return a specific batch id.
    pub fn wait_batch(&mut self, batch_id: u64) -> Result<CompletedBatch, StoreError> {
        self.reap_finished()?;
        if let Some(pos) = self.completed.iter().position(|b| b.batch_id == batch_id) {
            return Ok(self.completed.remove(pos).unwrap());
        }
        for c in 0..2 {
            for b in 0..NUM_BANKS {
                if self.banks[c][b].in_flight && self.banks[c][b].batch_id == batch_id {
                    check_rc("cuda event sync", self.banks[c][b].event.synchronize())?;
                    let bank = &mut self.banks[c][b];
                    bank.in_flight = false;
                    let ops = std::mem::take(&mut bank.ops);
                    return Ok(CompletedBatch {
                        batch_id,
                        class: c,
                        bank: b,
                        ops,
                    });
                }
            }
        }
        Err(StoreError::Invalid(format!(
            "unknown or already-consumed DMA batch {batch_id}"
        )))
    }

    /// Synchronize the stream and return all in-flight batches as completed.
    pub fn synchronize(&mut self) -> Result<Vec<CompletedBatch>, StoreError> {
        check_rc("stream synchronize", self.stream.synchronize())?;
        for c in 0..2 {
            for b in 0..NUM_BANKS {
                if self.banks[c][b].in_flight {
                    let bank = &mut self.banks[c][b];
                    bank.in_flight = false;
                    let batch_id = bank.batch_id;
                    let ops = std::mem::take(&mut bank.ops);
                    self.completed.push_back(CompletedBatch {
                        batch_id,
                        class: c,
                        bank: b,
                        ops,
                    });
                }
            }
        }
        Ok(self.completed.drain(..).collect())
    }

    /// Copy a VRAM slot back to host synchronously (diagnostics/tests).
    pub fn copy_out_slot(
        &mut self,
        class: usize,
        slot: u32,
        dst: &mut [u8],
    ) -> Result<(), StoreError> {
        if dst.len() > self.record_sizes[class] {
            return Err(StoreError::Invalid(
                "copy_out_slot dst larger than record".into(),
            ));
        }
        let src = self.slot_ptr(class, slot)?;
        check_rc(
            "async D2H memcpy",
            cuda::memcpy_dtoh_async(dst.as_mut_ptr(), src, dst.len(), Some(&self.stream)),
        )?;
        check_rc("stream synchronize", self.stream.synchronize())?;
        Ok(())
    }
}

impl Drop for DmaManager {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::with_cuda;
    use crate::ledger::{RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4};
    use nemochonk_cuda as cuda;

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i * 31 + (i >> 8) * 17) as u8))
            .collect()
    }

    #[test]
    fn double_buffered_h2d_lands_bytes_and_reports_events() {
        with_cuda(|| {
            // 2 slots per class x 2 classes = ~8.2 MB VRAM (tiny, <64 MB).
            let mut mgr = DmaManager::new(
                [2, 2],
                [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4],
                1,
            )
            .expect("dma manager");
            assert_eq!(mgr.bank_slots(0), 1);
            assert_eq!(mgr.bank_slots(1), 1);

            let mut src0 = cuda::PinnedBuf::alloc(RECORD_SIZE_ABSVQ).expect("pin src0");
            let data0 = pattern(RECORD_SIZE_ABSVQ, 7);
            src0.as_mut_slice().copy_from_slice(&data0);
            let mut src1 = cuda::PinnedBuf::alloc(RECORD_SIZE_MXFP4).expect("pin src1");
            let data1 = pattern(RECORD_SIZE_MXFP4, 11);
            src1.as_mut_slice().copy_from_slice(&data1);

            let id0 = mgr
                .submit_batch(
                    0,
                    vec![DmaOp {
                        dst_slot: 0,
                        src_addr: src0.as_ptr() as usize,
                        len: RECORD_SIZE_ABSVQ,
                        tag: 100,
                    }],
                )
                .expect("batch0");
            let id1 = mgr
                .submit_batch(
                    1,
                    vec![DmaOp {
                        dst_slot: 1,
                        src_addr: src1.as_ptr() as usize,
                        len: RECORD_SIZE_MXFP4,
                        tag: 200,
                    }],
                )
                .expect("batch1");
            assert_ne!(id0, id1);

            let mut done = Vec::new();
            for _ in 0..10_000 {
                done.extend(mgr.poll_completed().unwrap());
                if done.len() == 2 {
                    break;
                }
                std::thread::yield_now();
            }
            if done.len() < 2 {
                let b0 = mgr.wait_batch(id0).unwrap();
                let b1 = mgr.wait_batch(id1).unwrap();
                done.push(b0);
                done.push(b1);
            }
            let tags: Vec<u64> = done
                .iter()
                .flat_map(|b| b.ops.iter().map(|o| o.tag))
                .collect();
            assert!(tags.contains(&100) && tags.contains(&200));

            let mut out0 = vec![0u8; RECORD_SIZE_ABSVQ];
            mgr.copy_out_slot(0, 0, &mut out0).unwrap();
            assert_eq!(out0, data0);
            let mut out1 = vec![0u8; RECORD_SIZE_MXFP4];
            mgr.copy_out_slot(1, 1, &mut out1).unwrap();
            assert_eq!(out1, data1);
            assert_eq!(mgr.in_flight_count(), 0);
        });
    }

    #[test]
    fn wait_batch_returns_ops() {
        with_cuda(|| {
            let mut mgr =
                DmaManager::new([2, 2], [RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4], 1).unwrap();
            let src = cuda::PinnedBuf::alloc(4096).unwrap();
            let addr = src.as_ptr() as usize;
            let id = mgr
                .submit_batch(
                    0,
                    vec![DmaOp {
                        dst_slot: 1,
                        src_addr: addr,
                        len: 4096,
                        tag: 42,
                    }],
                )
                .unwrap();
            let batch = mgr.wait_batch(id).unwrap();
            assert_eq!(batch.ops.len(), 1);
            assert_eq!(batch.ops[0].tag, 42);
            assert_eq!(batch.ops[0].dst_slot, 1);
            assert!(mgr.wait_batch(id).is_err());
        });
    }
}
