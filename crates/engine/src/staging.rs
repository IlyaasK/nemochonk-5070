//! Reusable pinned-host and device staging for batched MoE metadata and
//! asynchronous uploads. Every async `cuMemcpyHtoDAsync_v2` source is a
//! persistent pinned buffer, guarded by an event recorded right after its
//! transfer so the host never overwrites an in-flight source.

use crate::ops::{EResult, Gpu, MoeBatch};
use crate::scratch::ScratchLayout;
use nemochonk_cuda::{DeviceBuf, Event, PinnedBuf, Stream};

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

    fn upload(&mut self, gpu: &Gpu, dst: u64, src: &[u8], stream: &Stream) -> EResult<()> {
        if src.len() > self.cap {
            return Err(format!(
                "pinned upload exceeds staging capacity ({} > {})",
                src.len(),
                self.cap
            )
            .into());
        }
        if self.armed {
            self.event.synchronize()?;
        }
        self.buf.write_bytes(0, src)?;
        gpu.h2d(dst, &self.buf.as_slice()[..src.len()], stream)?;
        self.event.record(stream)?;
        self.armed = true;
        Ok(())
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

/// Pace grouped prefill against the previous wave. Double buffering these
/// arrays reduced long-prompt throughput, unlike the small decode uploads.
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
    pub moe_hot_record_addrs: UploadRing<u64>,
    pub moe_cold_record_addrs: UploadRing<u64>,
}

impl UploadStaging {
    fn new(base: u64, lay: &ScratchLayout, max_entries: usize) -> EResult<Self> {
        Ok(Self {
            pf_tok_ids: UploadSlot::new(base + lay.pf_tok_ids, max_entries)?,
            pf_slot_ids: UploadSlot::new(base + lay.pf_slot_ids, max_entries)?,
            pf_weights: UploadSlot::new(base + lay.pf_weights, max_entries)?,
            pf_expert_ids: UploadSlot::new(base + lay.pf_expert_ids, max_entries)?,
            moe_weights_dev: UploadRing::new(base + lay.moe_weights_dev, max_entries)?,
            moe_cpu_out: UploadRing::new(base + lay.moe_cpu_out, max_entries)?,
            moe_record_addrs: UploadRing::new(base + lay.moe_record_addrs, max_entries)?,
            moe_h_addrs: UploadRing::new(base + lay.moe_h_addrs, max_entries)?,
            moe_hot_record_addrs: UploadRing::new(base + lay.moe_hot_record_addrs, max_entries)?,
            moe_cold_record_addrs: UploadRing::new(base + lay.moe_cold_record_addrs, max_entries)?,
        })
    }
}

pub struct PrefillStaging {
    /// One slot for the hot set (up to all 512 experts).
    pub hot: MetaSlot,
    /// Two ping-pong slots for cold waves of at most 16 experts.
    pub cold: [MetaSlot; 2],
    pub uploads: UploadStaging,
}

impl PrefillStaging {
    pub fn new(scratch_base: u64, lay: &ScratchLayout, max_entries: usize) -> EResult<Self> {
        Ok(Self {
            hot: MetaSlot::new(512)?,
            cold: [MetaSlot::new(crate::scratch::PREFILL_WAVE_SLOTS)?,
                   MetaSlot::new(crate::scratch::PREFILL_WAVE_SLOTS)?],
            uploads: UploadStaging::new(scratch_base, lay, max_entries)?,
        })
    }
}
