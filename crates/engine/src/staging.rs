//! Reusable pinned-host and device staging for batched MoE metadata and
//! asynchronous uploads. Every async `cuMemcpyHtoDAsync_v2` source is a
//! persistent pinned buffer, guarded by an event recorded right after its
//! transfer so the host never overwrites an in-flight source.

use crate::ops::{EResult, Gpu, MoeBatch};
use crate::scratch::ScratchLayout;
use nemochonk_cuda::{DeviceBuf, Event, PinnedBuf, Stream};
use std::collections::HashMap;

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

/// Per-destination pinned staging for typed flat/decode uploads.
/// Each scratch destination owns its own pinned buffer + event, so back-to-back
/// uploads to different destinations never serialize on one another, and an
/// event guard protects each source buffer across blocks/tokens.
pub struct UploadStaging {
    slots: Vec<GuardedPinned>,
    map: HashMap<u64, usize>,
}

impl UploadStaging {
    pub fn new(base: u64, lay: &ScratchLayout, max_entries: usize) -> EResult<Self> {
        let mut slots = Vec::new();
        let mut map = HashMap::new();
        let mut add = |off: u64, elem_bytes: usize| -> EResult<()> {
            let idx = slots.len();
            slots.push(GuardedPinned::new(max_entries * elem_bytes)?);
            map.insert(base + off, idx);
            Ok(())
        };
        add(lay.pf_tok_ids, 4)?;
        add(lay.pf_slot_ids, 4)?;
        add(lay.pf_weights, 4)?;
        add(lay.pf_expert_ids, 4)?;
        add(lay.moe_weights_dev, 4)?;
        add(lay.moe_cpu_out, 4)?;
        add(lay.moe_record_addrs, 8)?;
        add(lay.moe_h_addrs, 8)?;
        add(lay.moe_hot_record_addrs, 8)?;
        add(lay.moe_cold_record_addrs, 8)?;
        Ok(Self { slots, map })
    }

    fn upload_bytes(&mut self, gpu: &Gpu, dst: u64, src: &[u8], stream: &Stream) -> EResult<()> {
        let idx = *self
            .map
            .get(&dst)
            .ok_or_else(|| format!("no pinned upload staging slot for destination {dst:#x}"))?;
        self.slots[idx].upload(gpu, dst, src, stream)
    }

    pub fn upload_i32s(
        &mut self,
        gpu: &Gpu,
        dst: u64,
        v: &[i32],
        stream: &Stream,
    ) -> EResult<()> {
        self.upload_bytes(gpu, dst, bytes_of(v), stream)
    }

    pub fn upload_u64s(
        &mut self,
        gpu: &Gpu,
        dst: u64,
        v: &[u64],
        stream: &Stream,
    ) -> EResult<()> {
        self.upload_bytes(gpu, dst, bytes_of(v), stream)
    }

    pub fn upload_f32s(
        &mut self,
        gpu: &Gpu,
        dst: u64,
        v: &[f32],
        stream: &Stream,
    ) -> EResult<()> {
        self.upload_bytes(gpu, dst, bytes_of(v), stream)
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
