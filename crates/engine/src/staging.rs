//! Reusable pinned-host and device staging for batched MoE metadata and
//! asynchronous uploads. Every async `cuMemcpyHtoDAsync_v2` source is a
//! persistent pinned buffer, guarded by an event recorded right after its
//! transfer so the host never overwrites an in-flight source.

use crate::ops::{EResult, Gpu, MoeBatch, DECODE_ROWS};
use crate::scratch::{
    wave_bytes, ScratchLayout, DIM, LATENT, PREFILL_STAGE_BUFFERS, PREFILL_WAVE_SLOTS,
    RESIDENT_CHUNKS, TOPK, WAVE_PANEL_ROWS,
};
use nemochonk_cuda::{CudaError, DeviceBuf, Event, PinnedBuf, Stream};
use smallvec::SmallVec;

// Three non-overlapping slots in the resident group's 72 MiB temporary
// arena: load i+1, run i, save i-1. Each row is three FP32 streams plus
// one BF16 shared-expert output. The wide union reuses the banks only
// between the final download and the next upload.
const BANKS: usize = 3;
const HOST_FLOOR: u64 = 5 << 30;
const ROW_BYTES: usize = DIM * (3 * 4 + 2);
const BF16_ROW_BYTES: usize = DIM * (3 * 2 + 2);
const _: () = assert!(BANKS * ROW_BYTES <= RESIDENT_CHUNKS * (LATENT * 16 + DIM * 2));
const _: () = assert!(BANKS * BF16_ROW_BYTES + ROW_BYTES <= RESIDENT_CHUNKS * (LATENT * 16 + DIM * 2));

struct Bank {
    loaded: Event,
    computed: Event,
    saved: Event,
}

impl Bank {
    fn new() -> EResult<Self> {
        Ok(Self {
            loaded: Event::new_sync()?,
            computed: Event::new_sync()?,
            saved: Event::new_sync()?,
        })
    }
}

/// Lives only for one long prompt. The copy streams are independent of
/// expert staging and serialized only against the bank they reuse.
pub(crate) struct HostGroup {
    upload: Stream,
    download: Stream,
    banks: [Bank; BANKS],
    storage: PinnedBuf,
    stride: usize,
    row_bytes: usize,
    pub(crate) compressed: bool,
    device: u64,
}

impl HostGroup {
    fn capacity(available: u64, m: usize, requested: usize, row_bytes: usize) -> usize {
        // This is a live allocation decision, not a reduction in expert RAM.
        let room = available.saturating_sub(HOST_FLOOR) as usize;
        requested.min(room / (m * row_bytes))
    }

    pub fn plan(
        scratch: &crate::scratch::Scratch, requested: usize, tokens: usize, compressed: bool,
    ) -> EResult<(usize, Option<Self>)> {
        let m = scratch.m_cap;
        let resident = scratch.group_cap_chunks.max(1).min(requested);
        // A final 1..=8 rows always take the chunk-major decode path.
        let want = requested.min(tokens.saturating_sub(8).div_ceil(m));
        if m <= 8 || resident < RESIDENT_CHUNKS || want <= resident {
            return Ok((resident, None));
        }
        let row_bytes = if compressed { BF16_ROW_BYTES } else { ROW_BYTES };
        let cap = Self::capacity(nemochonk_cuda::mem_available_bytes()?, m, want, row_bytes);
        if cap <= resident {
            return Ok((resident, None));
        }
        let stride = m * row_bytes;
        let storage = match PinnedBuf::alloc_with_flags(cap * stride, 0) {
            Ok(buf) => buf,
            // Pinning can still race another application's allocation.
            Err(CudaError::RamFloor { .. } | CudaError::Api { code: 2, .. }) => {
                return Ok((resident, None));
            }
            Err(e) => return Err(e.into()),
        };
        if nemochonk_cuda::mem_available_bytes()? < HOST_FLOOR {
            return Ok((resident, None));
        }
        Ok((cap, Some(Self {
            upload: Stream::non_blocking()?,
            download: Stream::non_blocking()?,
            banks: [Bank::new()?, Bank::new()?, Bank::new()?],
            storage,
            stride,
            row_bytes,
            compressed,
            device: scratch.p(scratch.layout.group_moe_x_rot),
        })))
    }

    pub fn acquire(&self, gpu: &Gpu, i: usize, rows: usize, load: bool) -> EResult<(u64, u64, u64)> {
        let slot = i % BANKS;
        let bank = &self.banks[slot];
        let dst = self.device + (slot * self.stride) as u64;
        if load {
            self.upload.wait_event(&bank.saved)?;
            let src = self.storage.as_ptr().wrapping_add(i * self.stride);
            nemochonk_cuda::memcpy_h2d_async(dst, src, rows * self.row_bytes, Some(&self.upload))?;
            bank.loaded.record(&self.upload)?;
            gpu.compute.wait_event(&bank.loaded)?;
        } else {
            gpu.compute.wait_event(&bank.saved)?;
        }
        let (streams, shared) = if self.compressed {
            (self.device + (BANKS * self.stride) as u64, dst + (rows * 3 * DIM * 2) as u64)
        } else {
            (dst, dst + (rows * 3 * DIM * 4) as u64)
        };
        Ok((streams, shared, dst))
    }

    /// The final readout has no download to fence a subsequent H2D.
    pub fn finish_readout(&self, gpu: &Gpu, i: usize) -> EResult<()> {
        self.banks[i % BANKS].saved.record(&gpu.compute)?;
        Ok(())
    }

    pub fn borrow_banks(&self, gpu: &Gpu) -> EResult<()> {
        // The single download stream serializes all three saves.
        for bank in &self.banks {
            gpu.compute.wait_event(&bank.saved)?;
        }
        Ok(())
    }

    pub fn return_banks(&self, gpu: &Gpu) -> EResult<()> {
        for bank in &self.banks {
            bank.saved.record(&gpu.compute)?;
        }
        Ok(())
    }

    pub fn save(&mut self, gpu: &Gpu, i: usize, rows: usize) -> EResult<usize> {
        let slot = i % BANKS;
        let bank = &self.banks[slot];
        bank.computed.record(&gpu.compute)?;
        self.download.wait_event(&bank.computed)?;
        let dst = self.storage.as_mut_ptr().wrapping_add(i * self.stride);
        let src = self.device + (slot * self.stride) as u64;
        let bytes = rows * self.row_bytes;
        nemochonk_cuda::memcpy_dtoh_async(dst, src, bytes, Some(&self.download))?;
        bank.saved.record(&self.download)?;
        Ok(bytes)
    }
}

impl Drop for HostGroup {
    fn drop(&mut self) {
        // Also drain partially submitted copies on an early error.
        let _ = self.upload.synchronize();
        let _ = self.download.synchronize();
    }
}

#[test]
fn host_group_respects_live_budget_and_snapshot_storage() {
    use crate::scratch::{fits_snapshots, INLINE_CHUNKS};
    assert_eq!(INLINE_CHUNKS, 32);
    for m in [32, 256, 512] {
        let resident = ScratchLayout::new(m, 131072, RESIDENT_CHUNKS);
        for size in [ROW_BYTES, BF16_ROW_BYTES] {
            let cost = (m * size) as u64;
            assert_eq!(HostGroup::capacity(4 << 30, m, 32, size), 0);
            assert_eq!(HostGroup::capacity((5 << 30) + cost * 16 - 1, m, 32, size), 15);
            assert_eq!(HostGroup::capacity((5 << 30) + cost * 16, m, 32, size), 16);
            assert_eq!(HostGroup::capacity(8 << 30, m, 24, size), 24);
            let extra = if size == ROW_BYTES { 0 } else { m * ROW_BYTES };
            assert!(resident.group_moe_x_rot + (BANKS * m * size + extra) as u64 <= resident.moe_cpu_out);
        }
        for g in [16, 24, INLINE_CHUNKS] {
            let lay = ScratchLayout::new(m, 131072, g);
            assert_eq!(lay.total, resident.total);
            assert_eq!(fits_snapshots(m, g), fits_snapshots(m, RESIDENT_CHUNKS));
            assert!(lay.group_streams + (g * m * LATENT * 12) as u64 <= lay.embed);
            assert!(lay.group_moe_x_rot + (BANKS * m * ROW_BYTES) as u64 <= lay.moe_cpu_out);
        }
    }
}

#[test]
fn wide_union_and_split_readout_fit_the_resident_layout() {
    use crate::scratch::{fits_snapshots, HIDDEN, PREFILL_GROUP_MAX, PREFILL_STAGE_BYTES, READOUT_CHUNKS};
    for m in 9..=512 {
        for ctx in [512, 32768, 131072] {
            let base = ScratchLayout::new(m, ctx, RESIDENT_CHUNKS);
            for g in [33, 48, 49, 57, PREFILL_GROUP_MAX] {
                let lay = ScratchLayout::new(m, ctx, g);
                assert_eq!(lay.total, base.total);
                assert_eq!(fits_snapshots(m, g), fits_snapshots(m, RESIDENT_CHUNKS));
                assert!(lay.group_streams + (g * m * LATENT * 12) as u64 <= lay.pf_stage);
                assert!(lay.group_streams + (READOUT_CHUNKS * m * DIM * 2) as u64 <= lay.embed);
                assert!(g.saturating_sub(READOUT_CHUNKS) * m * DIM * 2 <= PREFILL_STAGE_BYTES);
                let banks = (lay.moe_cpu_out - lay.group_moe_x_rot) as usize;
                assert!(m * TOPK * (2 * HIDDEN + 4 * LATENT) <= banks);
                assert!(g * m * LATENT * 2 <= banks);
            }
        }
    }
}

#[inline]
fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// A pinned host buffer with an event guarding reuse of the source bytes.
/// The event is recorded immediately after the H2D transfer (on the same
/// stream), so waiting it never waits for kernels queued after the copy.
struct GuardedPinned {
    buf: PinnedBuf,
    event: Event,
    armed: bool,
    cap: usize,
}

impl GuardedPinned {
    fn new(cap: usize) -> EResult<Self> {
        Ok(Self {
            buf: PinnedBuf::alloc(cap)?,
            event: Event::new_sync()?,
            armed: false,
            cap,
        })
    }

    fn begin(&mut self, bytes: usize) -> EResult<&mut [u8]> {
        if bytes > self.cap {
            return Err(format!("pinned upload exceeds staging capacity ({bytes} > {})", self.cap).into());
        }
        if self.armed {
            self.event.synchronize()?;
        }
        Ok(&mut self.buf.as_mut_slice()[..bytes])
    }

    fn send(&mut self, gpu: &Gpu, dst: u64, bytes: usize, stream: &Stream) -> EResult<()> {
        gpu.h2d(dst, &self.buf.as_slice()[..bytes], stream)?;
        self.event.record(stream)?;
        self.armed = true;
        Ok(())
    }

    fn upload(&mut self, gpu: &Gpu, dst: u64, src: &[u8], stream: &Stream) -> EResult<()> {
        self.begin(src.len())?.copy_from_slice(src);
        self.send(gpu, dst, src.len(), stream)
    }
}

/// One group-metadata staging slot: rec_ptrs / group_offs / group_lens,
/// each in pinned host memory mirrored to a reusable device buffer.
pub struct MetaSlot {
    cap: usize,
    rec_host: PinnedBuf,
    off_host: PinnedBuf,
    len_host: PinnedBuf,
    rec_dev: DeviceBuf,
    off_dev: DeviceBuf,
    len_dev: DeviceBuf,
    event: Event,
    armed: bool,
}

impl MetaSlot {
    pub fn new(cap: usize) -> EResult<Self> {
        Ok(Self {
            cap,
            rec_host: PinnedBuf::alloc(cap * 8)?,
            off_host: PinnedBuf::alloc(cap * 4)?,
            len_host: PinnedBuf::alloc(cap * 4)?,
            rec_dev: DeviceBuf::alloc(cap * 8)?,
            off_dev: DeviceBuf::alloc(cap * 4)?,
            len_dev: DeviceBuf::alloc(cap * 4)?,
            event: Event::new_sync()?,
            armed: false,
        })
    }

    pub fn upload(
        &mut self,
        gpu: &Gpu,
        recs: &[u64],
        offs: &[i32],
        lens: &[i32],
        stream: &Stream,
    ) -> EResult<()> {
        if recs.len() != offs.len()
            || recs.len() != lens.len()
            || recs.len() > self.cap
        {
            return Err("MoE metadata staging bad shape".into());
        }
        if self.armed {
            self.event.synchronize()?;
        }
        self.rec_host.write_bytes(0, bytes_of(recs))?;
        self.off_host.write_bytes(0, bytes_of(offs))?;
        self.len_host.write_bytes(0, bytes_of(lens))?;
        let rb = recs.len() * 8;
        let ib = offs.len() * 4;
        let lb = lens.len() * 4;
        gpu.h2d(
            self.rec_dev.ptr() as u64,
            &self.rec_host.as_slice()[..rb],
            stream,
        )?;
        if ib > 0 {
            gpu.h2d(
                self.off_dev.ptr() as u64,
                &self.off_host.as_slice()[..ib],
                stream,
            )?;
            gpu.h2d(
                self.len_dev.ptr() as u64,
                &self.len_host.as_slice()[..lb],
                stream,
            )?;
        }
        self.event.record(stream)?;
        self.armed = true;
        Ok(())
    }

    pub fn batch(&self, slot_ids: u64, num_groups: usize) -> MoeBatch {
        MoeBatch {
            rec_ptrs: self.rec_dev.ptr() as u64,
            group_offs: self.off_dev.ptr() as u64,
            group_lens: self.len_dev.ptr() as u64,
            slot_ids,
            num_groups,
        }
    }
}

/// Chunk-major prefill uploads a single routing table for the entire layer.
pub struct UploadSlot<T> {
    dst: u64,
    source: GuardedPinned,
    element: std::marker::PhantomData<T>,
}

impl<T> UploadSlot<T> {
    fn new(dst: u64, entries: usize) -> EResult<Self> {
        Ok(Self {
            dst,
            source: GuardedPinned::new(entries * std::mem::size_of::<T>())?,
            element: std::marker::PhantomData,
        })
    }

    pub fn upload(&mut self, gpu: &Gpu, src: &[T]) -> EResult<()> {
        self.source.upload(gpu, self.dst, bytes_of(src), &gpu.compute)
    }
}

/// Decode can enqueue the next block without waiting for the last copy.
pub struct UploadRing<T> {
    slots: [UploadSlot<T>; 2],
    next: usize,
}

impl<T> UploadRing<T> {
    fn new(dst: u64, entries: usize) -> EResult<Self> {
        Ok(Self {
            slots: [UploadSlot::new(dst, entries)?, UploadSlot::new(dst, entries)?],
            next: 0,
        })
    }

    pub fn upload(&mut self, gpu: &Gpu, src: &[T]) -> EResult<()> {
        self.slots[self.next].upload(gpu, src)?;
        self.next ^= 1;
        Ok(())
    }
}

#[test]
fn upload_ring_preserves_each_in_flight_pattern() -> EResult<()> {
    let _guard = crate::tests::ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    const WORDS: usize = 4096;
    const BYTES: usize = WORDS * 4;
    let dst = DeviceBuf::alloc(BYTES)?;
    let history = DeviceBuf::alloc(32 * BYTES)?;
    let mut ring = UploadRing::new(dst.ptr(), WORDS)?;
    for i in 0..32 {
        ring.upload(&gpu, &[i as u32; WORDS])?;
        gpu.d2d(history.ptr() + (i * BYTES) as u64, dst.ptr(), BYTES, &gpu.compute)?;
    }
    gpu.compute.synchronize()?;
    let mut data = vec![0; history.len()];
    history.copy_to_host(&mut data)?;
    for (i, chunk) in data.chunks_exact(BYTES).enumerate() {
        assert!(chunk == bytes_of(&[i as u32; WORDS]), "torn upload {i}");
    }
    Ok(())
}

pub struct UploadStaging {
    pub pf_tok_ids: UploadSlot<i32>,
    pub pf_slot_ids: UploadSlot<i32>,
    pub pf_weights: UploadSlot<f32>,
    pub pf_expert_ids: UploadSlot<i32>,
    pub moe_weights_dev: UploadRing<f32>,
    pub moe_cpu_out: UploadRing<f32>,
    pub moe_record_addrs: UploadRing<u64>,
    pub moe_h_addrs: UploadRing<u64>,
}

impl UploadStaging {
    fn new(base: u64, lay: &ScratchLayout, max_entries: usize) -> EResult<Self> {
        Ok(Self {
            pf_tok_ids: UploadSlot::new(base + lay.pf_tok_ids, max_entries)?,
            pf_slot_ids: UploadSlot::new(base + lay.pf_slot_ids, max_entries)?,
            pf_weights: UploadSlot::new(base + lay.pf_weights, max_entries)?,
            pf_expert_ids: UploadSlot::new(base + lay.pf_expert_ids, max_entries)?,
            moe_weights_dev: UploadRing::new(base + lay.moe_weights_dev, max_entries)?,
            moe_cpu_out: UploadRing::new(base + lay.moe_cpu_out, max_entries.max(DECODE_ROWS * LATENT))?,
            moe_record_addrs: UploadRing::new(base + lay.moe_record_addrs, max_entries)?,
            moe_h_addrs: UploadRing::new(base + lay.moe_h_addrs, max_entries)?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PrefillGroup {
    pub expert: u32,
    pub off: usize,
    pub len: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct GroupEntry {
    pub tok: i32,
    pub weight: f32,
}

#[derive(Default)]
pub(crate) struct GroupWave {
    pub groups: SmallVec<[PrefillGroup; PREFILL_WAVE_SLOTS]>,
    /// The first bucket may continue an expert from the preceding wave.
    pub first_skip: usize,
    pub nslots: usize,
}

impl AsRef<[PrefillGroup]> for GroupWave {
    fn as_ref(&self) -> &[PrefillGroup] {
        &self.groups
    }
}

pub(crate) struct WaveBatch {
    pub batch: MoeBatch,
    pub tok_ids: u64,
    pub weights: u64,
    pub expert_ids: u64,
    pub nslots: usize,
}

/// One transfer per wave: [record addresses | offsets | lengths | tokens |
/// weights | optional REAP expert IDs]. Each bank has its own host event and
/// device range. Cold banks ride the same DMA fences as their expert records.
pub(crate) struct WaveSlot {
    host: GuardedPinned,
    dst: u64,
    identity: u64,
}

impl WaveSlot {
    pub fn upload(
        &mut self,
        gpu: &Gpu,
        stream: &Stream,
        wave: &GroupWave,
        buckets: &[Vec<GroupEntry>],
        recs: &[u64],
        saliency: bool,
    ) -> EResult<WaveBatch> {
        // Repeat only the descriptor, never a PCIe record or a token.
        // Panel boundaries align to both W1 formats and to W2.
        let n: usize = wave.groups.iter().map(|g| g.len.div_ceil(WAVE_PANEL_ROWS)).sum();
        let slots = wave.nslots;
        let bytes = 16 * n + slots * if saliency { 12 } else { 8 };
        let (records, data) = self.host.begin(bytes)?.split_at_mut(n * 8);
        let (records, _) = records.as_chunks_mut::<8>();
        let (words, _) = data.as_chunks_mut::<4>();
        let (offs, words) = words.split_at_mut(n);
        let (lens, words) = words.split_at_mut(n);
        let (ids, words) = words.split_at_mut(slots);
        let (weights, experts) = words.split_at_mut(slots);
        let mut panel = 0;
        for (i, g) in wave.groups.iter().enumerate() {
            for row in (0..g.len).step_by(WAVE_PANEL_ROWS) {
                records[panel] = recs[i].to_ne_bytes();
                offs[panel] = ((g.off + row) as i32).to_ne_bytes();
                lens[panel] = ((g.len - row).min(WAVE_PANEL_ROWS) as i32).to_ne_bytes();
                panel += 1;
            }
            let start = if i == 0 { wave.first_skip } else { 0 };
            let rows = &buckets[g.expert as usize][start..start + g.len];
            let range = g.off..g.off + g.len;
            let dst_ids = &mut ids[range.clone()];
            let dst_w = &mut weights[range.clone()];
            for (j, entry) in rows.iter().enumerate() {
                dst_ids[j] = entry.tok.to_ne_bytes();
                dst_w[j] = entry.weight.to_ne_bytes();
            }
            if saliency {
                experts[range].fill(g.expert.to_ne_bytes());
            }
        }
        self.host.send(gpu, self.dst, bytes, stream)?;
        let tok_ids = self.dst + (16 * n) as u64;
        Ok(WaveBatch {
            batch: MoeBatch {
                rec_ptrs: self.dst,
                group_offs: self.dst + (8 * n) as u64,
                group_lens: self.dst + (12 * n) as u64,
                slot_ids: self.identity,
                num_groups: n,
            },
            tok_ids,
            weights: tok_ids + (4 * slots) as u64,
            expert_ids: tok_ids + (8 * slots) as u64,
            nslots: slots,
        })
    }
}

#[test]
fn split_wave_descriptors_preserve_routes_and_weights() -> EResult<()> {
    let _guard = crate::tests::ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let cap = wave_bytes(64);
    let dev = DeviceBuf::alloc(cap)?;
    let mut bank = WaveSlot { host: GuardedPinned::new(cap)?, dst: dev.ptr(), identity: 0 };
    let a: Vec<_> = (0..520).map(|tok| GroupEntry { tok, weight: tok as f32 / 32.0 }).collect();
    let b = vec![GroupEntry { tok: 45, weight: 0.5 }];
    let buckets = [a, b];
    let wave = GroupWave {
        groups: smallvec::smallvec![
            PrefillGroup { expert: 0, off: 0, len: 513 },
            PrefillGroup { expert: 1, off: 513, len: 1 },
        ],
        first_skip: 7,
        nslots: 514,
    };
    for saliency in [true, false] {
        let batch = bank.upload(&gpu, &gpu.dma, &wave, &buckets, &[23, 47], saliency)?;
        gpu.dma.synchronize()?;
        let mut data = vec![0; cap];
        dev.copy_to_host(&mut data)?;
        let mut actual = Vec::new();
        let word = |addr: u64, i: usize| {
            let off = (addr - dev.ptr()) as usize + 4 * i;
            u32::from_ne_bytes(data[off..off+4].try_into().unwrap())
        };
        for p in 0..batch.batch.num_groups {
            let record = word(batch.batch.rec_ptrs, p * 2);
            let start = word(batch.batch.group_offs, p) as usize;
            let len = word(batch.batch.group_lens, p) as usize;
            for i in start..start + len {
                if saliency {
                    assert_eq!(word(batch.expert_ids, i), u32::from(record == 47));
                }
                actual.push((record, word(batch.tok_ids, i) as i32, f32::from_bits(word(batch.weights, i))));
            }
        }
        let expected: Vec<_> = buckets[0][7..].iter().map(|e| (23, e.tok, e.weight))
            .chain(std::iter::once((47, 45, 0.5))).collect();
        assert_eq!(actual, expected);
    }
    Ok(())
}

pub(crate) struct GroupStaging {
    pub hot: [WaveSlot; PREFILL_STAGE_BUFFERS],
    pub cold: [WaveSlot; PREFILL_STAGE_BUFFERS],
}

impl GroupStaging {
    fn new(base: u64, lay: &ScratchLayout, m: usize) -> EResult<Self> {
        let bytes = wave_bytes(m);
        let bank = |i: usize| -> EResult<WaveSlot> {
            Ok(WaveSlot {
                host: GuardedPinned::new(bytes)?,
                dst: base + lay.group_uploads + (i * bytes) as u64,
                identity: base + lay.group_slot_ids,
            })
        };
        Ok(Self { hot: [bank(0)?, bank(1)?], cold: [bank(2)?, bank(3)?] })
    }
}

pub struct PrefillStaging {
    /// One slot for the hot set (up to all 512 experts).
    pub hot: MetaSlot,
    /// Two ping-pong slots for cold waves of at most 16 experts.
    pub cold: [MetaSlot; 2],
    pub uploads: UploadStaging,
    pub(crate) group: Option<GroupStaging>,
    /// Pinned host buffer + event for async D2H of decode `moe_z` / `moe_z_rot`
    /// onto the simultaneous 24-core CPU expert lane.
    pub z_download: PinnedBuf,
    pub z_ready: Event,
}

impl PrefillStaging {
    pub fn new(scratch_base: u64, lay: &ScratchLayout, max_entries: usize) -> EResult<Self> {
        Ok(Self {
            hot: MetaSlot::new(512)?,
            cold: [MetaSlot::new(crate::scratch::PREFILL_WAVE_SLOTS)?,
                   MetaSlot::new(crate::scratch::PREFILL_WAVE_SLOTS)?],
            uploads: UploadStaging::new(scratch_base, lay, max_entries)?,
            group: (lay.group_tokens > 0)
                .then(|| GroupStaging::new(scratch_base, lay, max_entries / TOPK))
                .transpose()?,
            z_download: PinnedBuf::alloc(DECODE_ROWS * LATENT * 4)?,
            z_ready: Event::new_sync()?,
        })
    }
}
