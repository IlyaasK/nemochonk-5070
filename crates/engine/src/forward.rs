//! Exact 40-block main forward, GDP/DSA helpers, two-class MoE scheduling,
//! mapped-host router readback, continuous-QD NVMe waves, CPU hybrid lane, and MTP.

use crate::cache::{CacheStats, HotCache, RamPins, RECORD_SIZE_MXFP4};
use crate::graphs::EngineGraphs;
use crate::ops::{EResult, Gpu};
use crate::profiler::{GpuTimers, Phase, Profiler};
use crate::scratch::{Scratch, DIM, HIDDEN, LATENT, LOGIT_ROWS, TOPK, VOCAB};
use crate::staging::PrefillStaging;
use crate::state::{StateManager, MAX_VERIFY};
use crate::weights::{
    DenseFfn, DsaWeights, FfnWeights, GdpWeights, MixerWeights, ModelWeights, MoeWeights,
    MTP_W2_SCALE_OFF, MTP_W2_WEIGHT_OFF,
};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{Event, PinnedBuf};
use nemochonk_model::codebooks::bf16_to_f32;
use nemochonk_model::config::ExpertFormat;
use nemochonk_store::cpu_lane::ExpertLayout;
use nemochonk_store::{expert_forward, ExpertState, ExpertStore};
use std::cell::Cell;
use std::collections::HashSet;
use smallvec::SmallVec;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastRow,
    AllRows { greedy: bool },
}

#[derive(Clone, Copy)]
struct LookTarget {
    moe_idx: usize,
    read_logit: u64,
    pre_norm: u64,
    gate_w: u64,
    biases: u64,
}

struct CpuEntry {
    expert: u32,
    weight: f32,
}

#[derive(Clone, Copy)]
struct PrefillGroup {
    expert: u32,
    off: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GroupChunkSpec {
    pub start: usize,
    pub rows: usize,
    pub is_last_prompt: bool,
}

/// Layer-major grouped prefill capacity marker. All grouped-prefill buffers
/// (inter-block wide-residual streams, rotated MoE inputs, Q39.24 routed-slot
/// accumulator, shared-FFN outputs) now live on GPU in ScratchLayout, so the
/// grouped path needs ZERO persistent pinned host buffers (down from ~156 MiB
/// at G=8; the ~132 MiB z_slots/combine bounce and 24 MiB shared-FFN bounce
/// are both gone).
pub struct GroupPrefillHost {
    pub max_chunks: usize,
    pub m_cap: usize,
}

impl GroupPrefillHost {
    pub fn host_bytes(_max_chunks: usize, _m_cap: usize) -> usize {
        0
    }
    pub fn new(max_chunks: usize, m_cap: usize) -> EResult<Self> {
        if max_chunks == 0 || m_cap == 0 {
            return Err("GroupPrefillHost bad capacity".into());
        }
        Ok(GroupPrefillHost {
            max_chunks,
            m_cap,
        })
    }
}

#[derive(Clone, Copy)]
struct GroupEntry {
    tok: i32,
    weight: f32,
    rank: u8,
}

#[derive(Default)]
struct GroupWave {
    groups: Vec<PrefillGroup>,
    tok_ids: Vec<i32>,
    weights: Vec<f32>,
    expert_ids: Vec<i32>,
    ranks: Vec<i32>,
    host_base: usize,
    nslots: usize,
}

fn build_group_waves(
    experts: &[u32],
    buckets: &[Vec<GroupEntry>],
    max_wave_slots: usize,
    slot_cursor: &mut usize,
    rank_pos: &mut [usize],
) -> EResult<Vec<GroupWave>> {
    let mut waves: Vec<GroupWave> = Vec::new();
    let mut cur = GroupWave::default();
    for &e in experts {
        let list = &buckets[e as usize];
        let mut pos = 0usize;
        while pos < list.len() {
            if cur.groups.len() >= crate::scratch::PREFILL_WAVE_SLOTS
                || cur.nslots >= max_wave_slots
            {
                waves.push(std::mem::take(&mut cur));
            }
            if cur.nslots == 0 {
                cur.host_base = *slot_cursor;
            }
            let cap = max_wave_slots - cur.nslots;
            let take = (list.len() - pos).min(cap);
            let off = cur.nslots;
            for (j, entry) in list[pos..pos + take].iter().enumerate() {
                let tok = entry.tok;
                let rank = entry.rank as usize;
                let slot_idx = tok as usize * TOPK + rank;
                if slot_idx >= rank_pos.len() || rank_pos[slot_idx] != usize::MAX {
                    return Err("grouped prefill duplicate/invalid slot mapping".into());
                }
                if cur.host_base + off + j >= rank_pos.len() {
                    return Err("grouped prefill host slot overflow".into());
                }
                rank_pos[slot_idx] = cur.host_base + off + j;
                cur.tok_ids.push(tok);
                cur.weights.push(entry.weight);
                cur.expert_ids.push(e as i32);
                cur.ranks.push(entry.rank as i32);
            }
            cur.groups.push(PrefillGroup {
                expert: e,
                off,
                len: take,
            });
            cur.nslots += take;
            *slot_cursor += take;
            pos += take;
            if pos < list.len() {
                // Never repeat the same expert in one wave: split the bucket.
                waves.push(std::mem::take(&mut cur));
            }
        }
    }
    if cur.nslots > 0 {
        waves.push(cur);
    }
    Ok(waves)
}

const PREFILL_PIN_RESERVE: usize = 48;

/// Bounded per-layer RAM pin set for prefill. Keeps at least
/// `PREFILL_PIN_RESERVE` RAM slots unpinned for in-flight NVMe reads so a
/// small class (e.g. class-1 MXFP4 with ~312 slots) can never deadlock.
struct LayerPins {
    class: usize,
    budget: usize,
    slots: Vec<u32>,
    owned: HashSet<u32>,
}

impl LayerPins {
    fn new(class: usize, ram_slots: usize) -> Self {
        Self {
            class,
            budget: ram_slots.saturating_sub(PREFILL_PIN_RESERVE),
            slots: Vec::new(),
            owned: HashSet::new(),
        }
    }

    fn len(&self) -> usize {
        self.owned.len()
    }

    fn try_pin_slot(&mut self, store: &mut ExpertStore, slot: u32) -> EResult<bool> {
        if self.owned.contains(&slot) {
            return Ok(true);
        }
        // Already pinned by another wave/buffer: treat as protected without
        // taking ownership (we must not unpin someone else's pin).
        if store.ledger().is_ram_slot_pinned(self.class, slot) {
            return Ok(true);
        }
        if self.owned.len() >= self.budget {
            return Ok(false);
        }
        if !store.pin_ram_slot(self.class, slot)? {
            return Ok(false);
        }
        self.owned.insert(slot);
        self.slots.push(slot);
        Ok(true)
    }

    fn try_pin_expert(
        &mut self,
        store: &mut ExpertStore,
        layer: usize,
        expert: u32,
    ) -> EResult<bool> {
        match store.state(layer, expert as usize) {
            ExpertState::Ram(slot) => self.try_pin_slot(store, slot),
            _ => Ok(false),
        }
    }

    /// Remove ownership of a pinned slot without unpinning it (ownership is
    /// transferred to the stage buffer's RamPins batch).
    fn disown_take(&mut self, slot: u32) -> bool {
        if self.owned.remove(&slot) {
            if let Some(pos) = self.slots.iter().position(|&s| s == slot) {
                self.slots.swap_remove(pos);
            }
            true
        } else {
            false
        }
    }

    fn release_all(&mut self, store: &mut ExpertStore) -> EResult<()> {
        for slot in self.slots.drain(..) {
            self.owned.remove(&slot);
            store.unpin_ram_slot(self.class, slot)?;
        }
        self.owned.clear();
        Ok(())
    }
}

// Inline the full GPU decode block; larger hybrid CPU batches may spill.
type Routes<T> = SmallVec<[T; 8 * TOPK]>;
type Targets = SmallVec<[LookTarget; 1]>;

struct PendingMoe {
    cold: Routes<(u32, Option<u64>)>,
    layer: usize,
    look_targets: Targets,
    look_rows: usize,
    cpu_lane: bool,
    gpu_counts: Vec<usize>,
    cpu_per_token: Vec<Vec<CpuEntry>>,
    cpu_pins: Vec<(u8, u32)>,
    // GPU split path: pure VRAM-hot entries run before NVMe waits; RAM/NVMe
    // staged entries run after the DMA event. Compact per-token arrays.
    ram_copies: Routes<(u64, usize, u32)>,
    hot_counts: [usize; 8],
    cold_counts: [usize; 8],
    hot_off: [usize; 8],
    cold_off: [usize; 8],
    hot_rec: Routes<u64>,
    cold_rec: Routes<u64>,
    full_rec: Routes<u64>,
    full_h: Routes<u64>,
    full_w: Routes<f32>,
}

pub struct ForwardCtx<'a> {
    pub gpu: &'a Gpu,
    pub weights: &'a ModelWeights,
    pub scratch: &'a Scratch,
    pub states: &'a StateManager,
    pub store: &'a mut ExpertStore,
    pub hot: &'a mut HotCache,
    pub pins: &'a mut RamPins,
    pub router_event: &'a cuda::Event,
    pub lookahead_event: &'a cuda::Event,
    pub down_event: &'a cuda::Event,
    pub stage_dma_done: &'a [Event; 2],
    pub stage_compute_done: &'a [Event; 2],
    pub staging: &'a mut PrefillStaging,
    pub wave_pins: &'a mut [RamPins; 2],
    pub timers: &'a mut GpuTimers,
    pub prof: &'a mut Profiler,
    pub stats: &'a mut CacheStats,
    pub prefetch_ahead: bool,
    pub prefetch_depth: usize,
    pub prefetch_cap: usize,
    pub cpu_lane: bool,
    pub ram_only: bool,
    pub expert_masks: u64,
    pub router_host_ids: &'a PinnedBuf,
    pub router_host_weights: &'a PinnedBuf,
    pub group_router_host_ids: &'a PinnedBuf,
    pub group_router_host_weights: &'a PinnedBuf,
    pub look_host_ids: &'a [PinnedBuf; 2],
    pub look_host_weights: &'a [PinnedBuf; 2],
    pub graphs: &'a EngineGraphs,
    pub mtp_argmax_done: &'a mut bool,
    pub imma_prefill: bool,
    /// Multi-chunk prefill uses Q39.24 fixed-point combine in the chunk-major
    /// path too, making G=1 and grouped G>1 bit-identical.
    pub prefill_q39_combine: bool,
    // Match the four-row greedy verifier's projection and attention reductions
    // even when only the committed token survives the draft gate.
    pub(crate) short_verify: bool,
    pub(crate) imma_cache: Cell<Option<(u64, usize, usize)>>,
}

fn mapped_dev(buf: &PinnedBuf) -> EResult<u64> {
    buf.device_mapped_ptr()
        .map(|p| p.ptr as u64)
        .ok_or_else(|| "pinned router buffer is not device-mapped".into())
}

fn read_host_i32(buf: &PinnedBuf, n: usize) -> EResult<Routes<i32>> {
    let bytes = buf.as_slice().get(..n * 4).ok_or("router ID overflow")?;
    Ok(bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn read_host_i32_at(buf: &PinnedBuf, start_elems: usize, n: usize) -> EResult<Vec<i32>> {
    let start = start_elems * 4;
    let end = start + n * 4;
    let slice = buf.as_slice();
    if end > slice.len() {
        return Err("pinned router read exceeds buffer".into());
    }
    let bytes = &slice[start..end];
    let mut out = Vec::with_capacity(n);
    for c in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32);
    }
    Ok(out)
}

fn read_host_f32(buf: &PinnedBuf, n: usize) -> EResult<Routes<f32>> {
    let bytes = buf.as_slice().get(..n * 4).ok_or("router weight overflow")?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn read_host_f32_at(buf: &PinnedBuf, start_elems: usize, n: usize) -> EResult<Vec<f32>> {
    let start = start_elems * 4;
    let end = start + n * 4;
    let slice = buf.as_slice();
    if end > slice.len() {
        return Err("pinned router read exceeds buffer".into());
    }
    let bytes = &slice[start..end];
    let mut out = Vec::with_capacity(n);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

impl<'a> ForwardCtx<'a> {
    #[inline]
    fn p(&self, off: u64) -> u64 {
        self.scratch.p(off)
    }

    /// Dense INT8 projection. With `--imma-prefill`, prefill rows >= 32 and
    /// K % 128 == 0 run W8A8 IMMA with quantize-once reuse across projections
    /// that read the same BF16 activation buffer. Decode/small rows fall back
    /// to the exact GEMV/GEMM path; lm_head never calls this helper.
    fn int8_linear_opt(
        &self,
        w: u64,
        scale: u64,
        x: u64,
        out: u64,
        rows: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        if self.short_verify && k == DIM && n < 16384 && !out_f32 && (w | x) & 15 == 0 {
            return self.gpu.verify_linear(w, scale, x, out, rows, n);
        }
        if self.imma_prefill && rows >= 32 && k % 128 == 0 && (x & 15) == 0 {
            let lay = self.scratch.layout;
            let key = (x, rows, k);
            if self.imma_cache.get() != Some(key) {
                self.gpu.quantize_bf16_to_int8_g128(
                    x,
                    self.p(lay.imma_x_q),
                    self.p(lay.imma_x_scale),
                    rows,
                    k,
                )?;
                self.imma_cache.set(Some(key));
            }
            return self.gpu.int8_gemm_imma_g128(
                w,
                scale,
                self.p(lay.imma_x_q),
                self.p(lay.imma_x_scale),
                out,
                rows,
                n,
                k,
                out_f32,
            );
        }
        self.gpu.int8_linear(w, scale, x, out, rows, n, k, out_f32)
    }

    fn upload_u64s(&mut self, dst: u64, v: &[u64]) -> EResult<()> {
        let gpu = self.gpu;
        self.staging.uploads.upload_u64s(gpu, dst, v, &gpu.compute)
    }
    fn upload_i32s(&mut self, dst: u64, v: &[i32]) -> EResult<()> {
        let gpu = self.gpu;
        self.staging.uploads.upload_i32s(gpu, dst, v, &gpu.compute)
    }
    fn upload_f32s(&mut self, dst: u64, v: &[f32]) -> EResult<()> {
        let gpu = self.gpu;
        self.staging.uploads.upload_f32s(gpu, dst, v, &gpu.compute)
    }

    fn future_targets(&self, current_block: usize) -> Targets {
        if !self.prefetch_ahead || self.prefetch_cap == 0 || self.prefetch_depth == 0 {
            return Targets::new();
        }
        let depth = self.prefetch_depth.min(1);
        let mut out = Targets::new();
        for b in self.weights.blocks.iter().skip(current_block + 1) {
            if out.len() >= depth {
                break;
            }
            if let FfnWeights::Moe(m) = &b.ffn {
                out.push(LookTarget {
                    moe_idx: b.moe_index.unwrap_or(0),
                    read_logit: m.shortcut_read_logit,
                    pre_norm: m.shortcut_pre_norm,
                    gate_w: m.gate.w,
                    biases: m.router_biases,
                });
            }
        }
        out
    }

    fn prepare_moe(
        &mut self,
        rows: usize,
        moe_idx: usize,
        ids_h: &[i32],
        weights_h: &[f32],
    ) -> EResult<PendingMoe> {
        let ids_u32: Routes<u32> = ids_h.iter().map(|&e| e as u32).collect();
        for &e in ids_h {
            if e < 0 || e as usize >= 512 {
                return Err(format!("router produced invalid expert id {e}").into());
            }
        }
        if self.cpu_lane {
            return self.prepare_moe_hybrid(rows, moe_idx, ids_h, &ids_u32, weights_h);
        }
        let lay = self.scratch.layout;
        // Any hot resident routed by this block must stay resident until this
        // block's queued launches complete, even if a same-block admission
        // triggers LFU victim selection.
        self.hot.begin_decode_block();
        for &e_i in ids_h {
            let e = e_i as usize;
            if self.hot.get(moe_idx, e).is_some() {
                self.hot.mark_active(moe_idx, e);
            }
        }
        // Query previous block's DMA event; finalize waits only after current
        // NVMe reads have already been submitted.
        self.pins.release(self.store, false)?;
        self.store.record_access(moe_idx, &ids_u32);
        let class = self.store.ledger().class_of_layer(moe_idx);
        let rec_len = self.store.header().layers[moe_idx].record_size as usize;
        let h_rot_base = self.p(lay.moe_h_rot);
        let h_cold_base = self.p(lay.moe_h_cold);
        let pf_stage_base = self.p(lay.pf_stage);
        // pf_stage is 73 MiB = 32 MXFP4 slots or 40 AbsVQ slots (records are
        // packed at the layer's exact record_size). Any leftover slack in
        // moe_h_rot beyond the <=8-row F32 output footprint is also idle during
        // the small-batch path and extends transient capacity at zero VRAM cost.
        let pf_stage_slots = crate::scratch::PREFILL_STAGE_BYTES / rec_len;
        let h_rot_small_footprint = 8 * TOPK * HIDDEN * 4;
        let h_rot_total = self.scratch.m_cap * TOPK * HIDDEN * 2;
        let h_rot_extra_base = h_rot_base + h_rot_small_footprint as u64;
        let h_rot_extra_slots =
            h_rot_total.saturating_sub(h_rot_small_footprint) / rec_len;
        let transient_capacity = pf_stage_slots + h_rot_extra_slots;
        let allow_total_hot = !self.ram_only;
        let mut transient_next = 0usize;
        let mut full_rec = Routes::from_elem(0u64, rows * TOPK);
        let mut full_h = Routes::from_elem(0u64, rows * TOPK);
        let mut full_w = Routes::from_elem(0f32, rows * TOPK);
        let mut cold = Routes::new();
        let mut ram_copies = Routes::new();
        // Nonzero device addresses identify every staged miss, including
        // admissions. A RAM slot has exactly one owner, so this also dedups DMA.
        let mut staged_experts = [0u64; 512];
        let mut lfu_noted = [false; 512];
        let mut hot_counts = [0usize; 8];
        let mut cold_counts = [0usize; 8];
        let mut hot_rec = Routes::new();
        let mut cold_rec = Routes::new();

        for idx in 0..rows * TOPK {
            let m = idx / TOPK;
            let e_i = ids_h[idx];
            let e = e_i as usize;
            let weight = weights_h[idx];
            self.stats.requests += 1;
            // Count one LFU access per unique (layer, expert) per decode block.
            if !lfu_noted[e] {
                lfu_noted[e] = true;
                self.hot.bump_lfu(moe_idx, e);
            }
            // An expert first seen in this block as RAM/NVMe is staged by DMA
            // (or transient pf_stage); later tokens referencing it must stay in
            // the cold group even if admission inserted it into HotCache.
            let dest = staged_experts[e];
            if dest != 0 {
                let st = self.store.state(moe_idx, e);
                if self.ram_only && !matches!(st, ExpertState::Ram(_)) {
                    return Err(format!(
                        "ram-only mode: staged expert layer {moe_idx} expert {e} is not RAM-resident (state {st:?})"
                    )
                    .into());
                }
                match st {
                    ExpertState::Ram(_) => self.stats.ram_hits += 1,
                    _ => self.stats.nvme_misses += 1,
                }
                let pos = cold_counts[m];
                cold_counts[m] += 1;
                let hp = h_cold_base + ((m * TOPK + pos) * HIDDEN * 4) as u64;
                full_rec[idx] = dest;
                full_h[idx] = hp;
                full_w[idx] = weight;
                cold_rec.push(dest);
                continue;
            }
            if let Some(slot) = self.hot.get(moe_idx, e) {
                self.hot.reserve(moe_idx, e)?;
                self.stats.vram_hits += 1;
                let pos = hot_counts[m];
                hot_counts[m] += 1;
                let dest = self.hot.slot_ptr(moe_idx, slot);
                let hp = h_rot_base + ((m * TOPK + pos) * HIDDEN * 4) as u64;
                full_rec[idx] = dest;
                full_h[idx] = hp;
                full_w[idx] = weight;
                hot_rec.push(dest);
                continue;
            }
            let st = self.store.state(moe_idx, e);
            if self.ram_only && !matches!(st, ExpertState::Ram(_)) {
                return Err(format!(
                    "ram-only mode: routed expert layer {moe_idx} expert {e} is missing from HotCache/RAM (state {st:?}); refusing NVMe fetch"
                )
                .into());
            }
            // Runtime miss: admit into HotCache only under LFU>=2 + 3x
            // hysteresis (unless ram_only). Otherwise stage transiently in the
            // idle pf_stage arena (32 slots) with zero eviction of hot VRAM.
            let admitted_slot = self.hot.try_admit(moe_idx, e, allow_total_hot);
            let dest = if let Some(slot) = admitted_slot {
                self.hot.slot_ptr(moe_idx, slot)
            } else if transient_next < transient_capacity {
                let ptr = if transient_next < pf_stage_slots {
                    pf_stage_base + (transient_next * rec_len) as u64
                } else {
                    h_rot_extra_base
                        + ((transient_next - pf_stage_slots) * rec_len) as u64
                };
                transient_next += 1;
                ptr
            } else {
                // Extreme overflow beyond transient capacity in one small-batch
                // step: fall back to legacy hot-bypass so execution still completes.
                let slot = self.hot.reserve(moe_idx, e)?;
                self.hot.slot_ptr(moe_idx, slot)
            };
            staged_experts[e] = dest;
            match st {
                ExpertState::Ram(ram_slot) => {
                    if !self.store.pin_ram_slot(class, ram_slot)? {
                        return Err("failed to pin resident RAM slot".into());
                    }
                    if self.prof.stage() == crate::profiler::Stage::Decode {
                        self.store.note_decode(moe_idx, e);
                    }
                    ram_copies.push((dest, class, ram_slot));
                    self.stats.dma_bytes += rec_len as u64;
                    self.stats.ram_hits += 1;
                    let pos = cold_counts[m];
                    cold_counts[m] += 1;
                    let hp = h_cold_base + ((m * TOPK + pos) * HIDDEN * 4) as u64;
                    full_rec[idx] = dest;
                    full_h[idx] = hp;
                    full_w[idx] = weight;
                    cold_rec.push(dest);
                }
                ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                    cold.push((e_i as u32, Some(dest)));
                    self.stats.nvme_misses += 1;
                    let pos = cold_counts[m];
                    cold_counts[m] += 1;
                    let hp = h_cold_base + ((m * TOPK + pos) * HIDDEN * 4) as u64;
                    full_rec[idx] = dest;
                    full_h[idx] = hp;
                    full_w[idx] = weight;
                    cold_rec.push(dest);
                }
                ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                    return Err(format!(
                        "unexpected store state for layer {moe_idx} expert {e}"
                    )
                    .into());
                }
            }
        }
        let mut hot_off = [0usize; 8];
        let mut cold_off = [0usize; 8];
        let mut acc = 0usize;
        for m in 0..rows {
            hot_off[m] = acc;
            acc += hot_counts[m];
        }
        let mut acc = 0usize;
        for m in 0..rows {
            cold_off[m] = acc;
            acc += cold_counts[m];
        }
        Ok(PendingMoe {
            cold,
            layer: moe_idx,
            look_targets: Targets::new(),
            look_rows: rows,
            cpu_lane: false,
            gpu_counts: Vec::new(),
            cpu_per_token: Vec::new(),
            cpu_pins: Vec::new(),
            ram_copies,
            hot_counts,
            cold_counts,
            hot_off,
            cold_off,
            hot_rec,
            cold_rec,
            full_rec,
            full_h,
            full_w,
        })
    }

    fn prepare_moe_hybrid(
        &mut self,
        rows: usize,
        moe_idx: usize,
        ids_h: &[i32],
        ids_u32: &[u32],
        weights_h: &[f32],
    ) -> EResult<PendingMoe> {
        self.pins.release(self.store, true)?;
        self.store.record_access(moe_idx, ids_u32);
        let class = self.store.ledger().class_of_layer(moe_idx);
        let mut record_addrs = vec![0u64; rows * TOPK];
        let mut h_addrs = vec![0u64; rows * TOPK];
        let mut gpu_weights = vec![0f32; rows * TOPK];
        let h_rot_base = self.p(self.scratch.layout.moe_h_rot);
        let mut cold = Routes::new();
        let mut cold_seen: HashSet<u32> = HashSet::new();
        let mut gpu_counts = vec![0usize; rows];
        let mut cpu_per_token: Vec<Vec<CpuEntry>> = (0..rows).map(|_| Vec::new()).collect();
        let mut cpu_pins: Vec<(u8, u32)> = Vec::new();
        let mut pinned_seen: HashSet<(u8, u32)> = HashSet::new();
        for idx in 0..rows * TOPK {
            let m = idx / TOPK;
            let e_i = ids_h[idx];
            let e = e_i as usize;
            let weight = weights_h[idx];
            self.stats.requests += 1;
            if let Some(slot) = self.hot.get(moe_idx, e) {
                self.hot.reserve(moe_idx, e)?;
                self.stats.vram_hits += 1;
                let d = gpu_counts[m];
                gpu_counts[m] += 1;
                let dst_idx = m * TOPK + d;
                record_addrs[dst_idx] = self.hot.slot_ptr(moe_idx, slot);
                h_addrs[dst_idx] = h_rot_base + (dst_idx * HIDDEN * 4) as u64;
                gpu_weights[dst_idx] = weight;
                continue;
            }
            self.stats.cpu_lane_experts += 1;
            let st = self.store.state(moe_idx, e);
            if self.ram_only && !matches!(st, ExpertState::Ram(_)) {
                return Err(format!(
                    "ram-only mode: routed expert layer {moe_idx} expert {e} is missing from HotCache/RAM (state {st:?}); refusing NVMe fetch"
                )
                .into());
            }
            match st {
                ExpertState::Ram(ram_slot) => {
                    if self.store.pin_ram_slot(class, ram_slot)? {
                        if pinned_seen.insert((class as u8, ram_slot)) {
                            cpu_pins.push((class as u8, ram_slot));
                        }
                    }
                    self.stats.ram_hits += 1;
                    cpu_per_token[m].push(CpuEntry { expert: e_i as u32, weight });
                }
                ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                    self.stats.nvme_misses += 1;
                    cpu_per_token[m].push(CpuEntry { expert: e_i as u32, weight });
                    if cold_seen.insert(e_i as u32) {
                        cold.push((e_i as u32, None));
                    }
                }
                ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                    return Err(format!(
                        "unexpected store state for layer {moe_idx} expert {e}"
                    )
                    .into());
                }
            }
        }
        self.upload_u64s(self.p(self.scratch.layout.moe_record_addrs), &record_addrs)?;
        self.upload_u64s(self.p(self.scratch.layout.moe_h_addrs), &h_addrs)?;
        self.upload_f32s(self.p(self.scratch.layout.moe_weights_dev), &gpu_weights)?;
        Ok(PendingMoe {
            cold,
            layer: moe_idx,
            look_targets: Targets::new(),
            look_rows: rows,
            cpu_lane: true,
            gpu_counts,
            cpu_per_token,
            cpu_pins,
            ram_copies: Routes::new(),
            hot_counts: [0; 8],
            cold_counts: [0; 8],
            hot_off: [0; 8],
            cold_off: [0; 8],
            hot_rec: Routes::new(),
            cold_rec: Routes::new(),
            full_rec: Routes::new(),
            full_h: Routes::new(),
            full_w: Routes::new(),
        })
    }

    /// Release previous pins, start RAM->VRAM DMA for this block, and upload
    /// the compact hot/cold index arrays. Called AFTER current NVMe reads have
    /// been submitted so io_uring runs in hardware during the host work.
    fn finalize_gpu_moe(&mut self, pending: &mut PendingMoe) -> EResult<()> {
        let lay = self.scratch.layout;
        self.pins.release(self.store, true)?;
        let rec_len = self.store.header().layers[pending.layer].record_size as usize;
        for &(dest, class, ram_slot) in &pending.ram_copies {
            if !self.store.pin_ram_slot(class, ram_slot)? {
                return Err("failed to pin RAM slot for DMA copy".into());
            }
            self.pins.add(class, ram_slot);
            let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
            let src = unsafe { std::slice::from_raw_parts(src_addr as *const u8, rec_len) };
            self.gpu.h2d(dest, src, &self.gpu.dma)?;
        }
        self.upload_u64s(self.p(lay.moe_hot_record_addrs), &pending.hot_rec)?;
        self.upload_u64s(self.p(lay.moe_cold_record_addrs), &pending.cold_rec)?;
        self.upload_u64s(self.p(lay.moe_record_addrs), &pending.full_rec)?;
        self.upload_u64s(self.p(lay.moe_h_addrs), &pending.full_h)?;
        self.upload_f32s(self.p(lay.moe_weights_dev), &pending.full_w)?;
        pending.hot_rec.clear();
        pending.cold_rec.clear();
        pending.full_rec.clear();
        pending.full_h.clear();
        pending.full_w.clear();
        Ok(())
    }

    fn pump_store(&mut self, pending: &mut PendingMoe, remaining: &[(u32, Option<u64>)]) -> EResult<()> {
        if self.ram_only {
            // Hard zero-NVMe guard: never submit a read in --ram-only mode.
            return Ok(());
        }
        let qd = self.store.io_queue_depth();
        if self.store.pending_nvme() < qd {
            let to_resubmit: Routes<u32> = remaining
                .iter()
                .filter(|(e, _)| {
                    matches!(
                        self.store.state(pending.layer, *e as usize),
                        ExpertState::NvmeOnly
                    )
                })
                .map(|(e, _)| *e)
                .collect();
            if !to_resubmit.is_empty() {
                let _ = self.store.submit_prefetch(pending.layer, &to_resubmit)?;
            }
        }
        Ok(())
    }

    fn finish_moe(&mut self, pending: &mut PendingMoe, _rows: usize) -> EResult<()> {
        if self.ram_only && !pending.cold.is_empty() {
            return Err(format!(
                "ram-only mode: refusing NVMe cold fetch for layer {} ({} missing experts)",
                pending.layer,
                pending.cold.len()
            )
            .into());
        }
        let rec_len = self.store.header().layers[pending.layer].record_size as usize;
        let class = self.store.ledger().class_of_layer(pending.layer);
        let mut remaining = std::mem::take(&mut pending.cold);
        let mut guard = 0usize;
        while !remaining.is_empty() {
            guard += 1;
            if guard > 200_000 {
                return Err("NVMe cold wait exceeded iteration limit".into());
            }
            let mut next = Routes::with_capacity(remaining.len());
            for (e, dest) in remaining {
                match self.store.state(pending.layer, e as usize) {
                    ExpertState::Ram(ram_slot) => match dest {
                        Some(slot_ptr) => {
                            if !self.store.pin_ram_slot(class, ram_slot)? {
                                return Err("failed to pin RAM slot for DMA copy".into());
                            }
                            // Count even repeated misses evicted between decode
                            // steps, once the incoming record owns a real slot.
                            if self.prof.stage() == crate::profiler::Stage::Decode {
                                self.store.note_decode(pending.layer, e as usize);
                            }
                            self.pins.add(class, ram_slot);
                            let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
                            let src = unsafe {
                                std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                            };
                            self.gpu.h2d(slot_ptr, src, &self.gpu.dma)?;
                            self.stats.dma_bytes += rec_len as u64;
                        }
                        None => {
                            if !self.store.pin_ram_slot(class, ram_slot)? {
                                return Err("failed to pin RAM slot for CPU lane".into());
                            }
                            if !pending.cpu_pins.contains(&(class as u8, ram_slot)) {
                                pending.cpu_pins.push((class as u8, ram_slot));
                            }
                        }
                    },
                    other => {
                        if self.ram_only {
                            return Err(format!(
                                "ram-only mode: cold expert layer {} expert {e} is not RAM-resident (state {other:?})",
                                pending.layer
                            )
                            .into());
                        }
                        next.push((e, dest));
                    }
                }
            }
            remaining = next;
            if remaining.is_empty() {
                break;
            }
            self.pump_store(pending, &remaining)?;
            if self.store.pending_nvme() == 0 {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                let _ = self.store.poll_completions()?;
                std::thread::sleep(std::time::Duration::from_micros(8));
                continue;
            }
            let t = Instant::now();
            let rep = self.store.wait_completions()?;
            if rep.nvme_completed > 0 {
                self.stats.nvme_bytes += rep.nvme_completed as u64 * rec_len as u64;
            }
            if self.prof.enabled {
                self.prof.add(Phase::NvmeWait, t.elapsed());
            }
        }
        if !pending.cpu_lane && !self.pins.is_empty() {
            self.pins.arm(&self.gpu.dma)?;
            if self.prof.enabled {
                let s = self.timers.begin(&self.gpu.compute);
                self.gpu.compute.wait_event(self.pins.event())?;
                if let Some(s) = s {
                    self.timers.end(Phase::PcieDmaWait, s, &self.gpu.compute);
                }
            } else {
                self.gpu.compute.wait_event(self.pins.event())?;
            }
        }
        Ok(())
    }

    fn submit_lookahead(&mut self, pending: &mut PendingMoe) -> EResult<()> {
        if self.ram_only {
            pending.look_targets.clear();
            return Ok(());
        }
        if !self.prefetch_ahead || self.prefetch_cap == 0 || pending.look_targets.is_empty() {
            pending.look_targets.clear();
            return Ok(());
        }
        let t_wait = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        self.lookahead_event.synchronize()?;
        if let Some(t) = t_wait {
            self.prof.add(Phase::RouterHostWait, t.elapsed());
        }
        let t_prep = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        let rows = pending.look_rows;
        // k=1 ONLY: only layer b+1's gate, capped to the top `prefetch_cap`
        // NVMe-only experts (never flood the ring with low-confidence misses).
        if let Some(target) = pending.look_targets.first() {
            let ids = read_host_i32(&self.look_host_ids[0], rows * TOPK)?;
            let ws = read_host_f32(&self.look_host_weights[0], rows * TOPK)?;
            let mut seen = [false; 512];
            let mut candidates = Routes::new();
            for i in 0..rows * TOPK {
                let e = ids[i];
                if e < 0 || e as usize >= 512 {
                    return Err("lookahead router produced invalid expert id".into());
                }
                let eu = e as usize;
                if !std::mem::replace(&mut seen[eu], true)
                    && matches!(self.store.state(target.moe_idx, eu), ExpertState::NvmeOnly)
                {
                    candidates.push((ws[i], e as u32));
                }
            }
            candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            candidates.truncate(self.prefetch_cap);
            if !candidates.is_empty() && self.store.pending_nvme() < self.store.io_queue_depth() {
                let cold: Routes<u32> = candidates.into_iter().map(|(_, e)| e).collect();
                let _ = self.store.submit_prefetch(target.moe_idx, &cold)?;
            }
        }
        pending.look_targets.clear();
        if let Some(t) = t_prep {
            self.prof.add(Phase::HostPrep, t.elapsed());
        }
        Ok(())
    }

    fn prepare_and_submit_moe(
        &mut self,
        moe_idx: usize,
        ids_h: &[i32],
        weights_h: &[f32],
        targets: &[LookTarget],
        rows: usize,
    ) -> EResult<PendingMoe> {
        let t_prep = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        let mut pending = self.prepare_moe(rows, moe_idx, ids_h, weights_h)?;
        if self.ram_only && !pending.cold.is_empty() {
            return Err(format!(
                "ram-only mode: layer {moe_idx} has {} experts missing from HotCache/RAM",
                pending.cold.len()
            )
            .into());
        }
        // IMMEDIATELY submit the current layer's unique cold experts as one
        // QD-batched io_uring wave BEFORE any attention/shared work is queued
        // and before RAM DMA/array uploads happen.
        if !pending.cold.is_empty() {
            let ids: Routes<u32> = pending.cold.iter().map(|(e, _)| *e).collect();
            let _ = self.store.submit_prefetch(moe_idx, &ids)?;
        }
        if !pending.cpu_lane {
            self.finalize_gpu_moe(&mut pending)?;
        }
        pending.look_targets.extend_from_slice(targets);
        pending.look_rows = rows;
        if let Some(t) = t_prep {
            self.prof.add(Phase::HostPrep, t.elapsed());
        }
        Ok(pending)
    }

    fn launch_hot_moe(
        &self,
        moe_idx: usize,
        pending: &PendingMoe,
        rows: usize,
    ) -> EResult<()> {
        if pending.cpu_lane || pending.hot_counts.iter().all(|&x| x == 0) {
            return Ok(());
        }
        let lay = self.scratch.layout;
        let w1_fmt = ExpertFormat::from_u32(self.store.header().layers[moe_idx].format_w1)?;
        let rec_base = self.p(lay.moe_hot_record_addrs);
        let hrot_base = self.p(lay.moe_h_rot);
        for m in 0..rows {
            let e = pending.hot_counts[m];
            if e == 0 {
                continue;
            }
            let off = pending.hot_off[m];
            let rec_ptr = rec_base + (off * 8) as u64;
            let out_ptr = hrot_base + ((m * TOPK) * HIDDEN * 4) as u64;
            match w1_fmt {
                ExpertFormat::AbsVq4d256 => self.gpu.w1_absvq4d_multi(
                    self.p(lay.moe_z_rot) + (m * LATENT * 4) as u64,
                    rec_ptr,
                    out_ptr,
                    1,
                    e,
                )?,
                ExpertFormat::Mxfp4 => self.gpu.w1_mxfp4_multi(
                    self.p(lay.moe_z) + (m * LATENT * 2) as u64,
                    rec_ptr,
                    out_ptr,
                    1,
                    e,
                )?,
                other => return Err(format!("unsupported main W1 format {other:?}").into()),
            }
        }
        Ok(())
    }

    fn forward_dsa(
        &self,
        dsa: &DsaWeights,
        cache_idx: usize,
        pos0: usize,
        rows: usize,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        if pos0 + rows > self.states.ctx {
            return Err("context capacity exceeded in DSA append".into());
        }
        self.int8_linear_opt(
            dsa.wq.w, dsa.wq.scale, self.p(lay.x_attn), self.p(lay.dsa_q), rows, 4096, DIM, false,
        )?;
        self.int8_linear_opt(
            dsa.wk.w, dsa.wk.scale, self.p(lay.x_attn), self.p(lay.dsa_k), rows, 256, DIM, false,
        )?;
        self.int8_linear_opt(
            dsa.wv.w, dsa.wv.scale, self.p(lay.x_attn), self.p(lay.dsa_v), rows, 256, DIM, false,
        )?;
        self.gpu.layer_norm_bf16(
            self.p(lay.x_attn), dsa.q_norm_w, dsa.q_norm_b, self.p(lay.x_aux), rows, DIM, 1e-6,
        )?;
        self.int8_linear_opt(
            dsa.wq_b.w, dsa.wq_b.scale, self.p(lay.x_aux), self.p(lay.dsa_qidx), rows, 512, DIM, false,
        )?;
        self.gpu.bf16_linear(
            dsa.wk_idx.w, self.p(lay.x_attn), self.p(lay.dsa_idx_wk), rows, 128, DIM, false,
        )?;
        self.gpu.bf16_linear(
            dsa.wproj.w, self.p(lay.x_attn), self.p(lay.dsa_idx_wp), rows, 4, DIM, false,
        )?;
        self.gpu.concat_132_bf16(
            self.p(lay.dsa_idx_wk), self.p(lay.dsa_idx_wp), self.p(lay.dsa_kw), rows,
        )?;
        let cp = self.states.kv_ptr(cache_idx);
        self.gpu.dsa_kv_append(
            self.p(lay.dsa_k), self.p(lay.dsa_v), cp.k_q, cp.k_s, cp.v_q, cp.v_s, pos0, rows,
        )?;
        self.gpu.dsa_indexer_k_append(
            self.p(lay.dsa_kw), dsa.k_norm_w, dsa.k_norm_b, cp.idx, pos0, rows,
        )?;
        if rows <= 1 && !self.short_verify {
            for i in 0..rows {
                let pos = pos0 + i;
                let n_keys = pos + 1;
                let q_idx_ptr = self.p(lay.dsa_qidx) + (i * 512 * 2) as u64;
                let w_h_ptr = self.p(lay.dsa_idx_wp) + (i * 4 * 2) as u64;
                self.gpu.dsa_indexer_scores(
                    q_idx_ptr, w_h_ptr, cp.idx, n_keys, pos, self.p(lay.dsa_scores),
                )?;
                let (idx_ptr, n_attend) = if n_keys > 2048 {
                    self.gpu.dsa_indexer_topk(
                        self.p(lay.dsa_scores), n_keys, 2048, self.p(lay.dsa_topk),
                    )?;
                    (self.p(lay.dsa_topk), 2048usize)
                } else {
                    (0u64, n_keys)
                };
                let q_ptr = self.p(lay.dsa_q) + (i * 4096 * 2) as u64;
                let out_ptr = self.p(lay.dsa_attn) + (i * 4096 * 2) as u64;
                self.gpu.dsa_mqa_attn(
                    q_ptr, cp.k_q, cp.k_s, cp.v_q, cp.v_s, idx_ptr, n_attend, out_ptr,
                    self.p(lay.dsa_partials),
                )?;
            }
        } else {
            use crate::scratch::DSA_BATCH;
            let total_keys = pos0 + rows;
            let batch = self.scratch.indexer_batch(rows, total_keys);
            let (scores_base, topk_base) = if batch > DSA_BATCH {
                (self.p(lay.pf_stage), self.p(lay.moe_h_rot))
            } else {
                (self.p(lay.dsa_scores_b), self.p(lay.dsa_topk_b))
            };
            let mut q_off = 0usize;
            while q_off < rows {
                let qn = (rows - q_off).min(batch);
                let base = pos0 + q_off;
                let stride = base + qn;
                let q_idx_ptr = self.p(lay.dsa_qidx) + (q_off * 512 * 2) as u64;
                let w_h_ptr = self.p(lay.dsa_idx_wp) + (q_off * 4 * 2) as u64;
                self.gpu.dsa_indexer_scores_batched(
                    q_idx_ptr, w_h_ptr, cp.idx, total_keys, base, qn, stride, scores_base,
                )?;
                let needs_topk = base + qn > 2048;
                if needs_topk {
                    self.gpu.dsa_indexer_topk2048_batched(
                        scores_base, stride, base, qn, 2048, topk_base,
                    )?;
                }
                // Partials hold 192 query/split pairs, not a full score tile.
                for i in (0..qn).step_by(DSA_BATCH) {
                    let n = (qn - i).min(DSA_BATCH);
                    let offset = ((q_off + i) * 4096 * 2) as u64;
                    let idx = if base + i + n > 2048 {
                        topk_base + (i * 2048 * 4) as u64
                    } else { 0 };
                    self.gpu.dsa_mqa_attn_nvfp4_batched(
                        self.p(lay.dsa_q) + offset, cp.k_q, cp.k_s, cp.v_q, cp.v_s, idx,
                        base + i, n, if n <= 4 { 48 } else { 12 },
                        self.p(lay.dsa_attn) + offset, self.p(lay.dsa_partials_b),
                    )?;
                }
                q_off += qn;
            }
            if batch > DSA_BATCH {
                // The DMA stream can start staging this same block's MoE
                // before its dense trunk finishes. Fence both halves.
                for done in self.stage_compute_done {
                    done.record(&self.gpu.compute)?;
                }
            }
        }
        self.int8_linear_opt(
            dsa.wo.w, dsa.wo.scale, self.p(lay.dsa_attn), self.p(lay.trunk_out), rows, DIM, 4096, false,
        )?;
        Ok(())
    }

    fn forward_gdp(
        &self,
        gdp: &GdpWeights,
        gdp_idx: usize,
        rows: usize,
        save_snapshots: bool,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        self.int8_linear_opt(
            gdp.wq.w, gdp.wq.scale, self.p(lay.x_attn), self.p(lay.gdp_q), rows, 3072, DIM, false,
        )?;
        self.int8_linear_opt(
            gdp.wk.w, gdp.wk.scale, self.p(lay.x_attn), self.p(lay.gdp_k), rows, 9216, DIM, false,
        )?;
        self.int8_linear_opt(
            gdp.wv.w, gdp.wv.scale, self.p(lay.x_attn), self.p(lay.gdp_v), rows, 4608, DIM, false,
        )?;
        self.int8_linear_opt(
            gdp.wo_gate.w, gdp.wo_gate.scale, self.p(lay.x_attn), self.p(lay.gdp_gate), rows, 1536, DIM, false,
        )?;
        self.gpu.bf16_linear(
            gdp.w_decay.w, self.p(lay.x_attn), self.p(lay.gdp_decay), rows, 24, DIM, true,
        )?;
        self.gpu.bf16_linear(
            gdp.w_beta.w, self.p(lay.x_attn), self.p(lay.gdp_beta), rows, 72, DIM, true,
        )?;
        let gs = self.states.gdp_ptr(gdp_idx);
        let sp = if save_snapshots {
            if rows > MAX_VERIFY {
                return Err("GDP snapshot rows exceed MAX_VERIFY".into());
            }
            self.states.snap_ptr(gdp_idx).ok_or("GDP snapshots not allocated")?
        } else {
            crate::state::GdpSnapPtrs {
                s: 0,
                q_conv: 0,
                k_conv: 0,
                v_conv: 0,
            }
        };
        let snap = save_snapshots;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_q), gdp.q_conv, self.p(lay.gdp_q_conv), gs.q_conv,
            if snap { sp.q_conv } else { 0 }, rows, 3072,
        )?;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_k), gdp.k_conv, self.p(lay.gdp_k_conv), gs.k_conv,
            if snap { sp.k_conv } else { 0 }, rows, 9216,
        )?;
        self.gpu.gdp_conv1d_silu(
            self.p(lay.gdp_v), gdp.v_conv, self.p(lay.gdp_v_conv), gs.v_conv,
            if snap { sp.v_conv } else { 0 }, rows, 4608,
        )?;
        self.gpu.gdp_delta_h3_gate_norm(
            self.p(lay.gdp_q_conv), self.p(lay.gdp_k_conv), self.p(lay.gdp_v_conv),
            self.p(lay.gdp_gate), self.p(lay.gdp_decay), self.p(lay.gdp_beta),
            gdp.a_log, gdp.dt_bias, gdp.o_norm, gs.s, if snap { sp.s } else { 0 },
            self.p(lay.gdp_z), rows,
        )?;
        self.int8_linear_opt(
            gdp.wo.w, gdp.wo.scale, self.p(lay.gdp_z), self.p(lay.trunk_out), rows, DIM, 1536, false,
        )?;
        Ok(())
    }

    fn compute_logits(&self, rows: usize, mode: LogitsMode) -> EResult<()> {
        let lay = self.scratch.layout;
        let out = self.weights.output;
        match mode {
            LogitsMode::None => Ok(()),
            LogitsMode::LastRow => {
                let h_ptr = self.p(lay.h_final) + ((rows - 1) * DIM * 2) as u64;
                self.gpu.int8_linear(
                    out.w, out.scale, h_ptr, self.p(lay.logits), 1, VOCAB, DIM, true,
                )
            }
            LogitsMode::AllRows { .. } => {
                if rows > LOGIT_ROWS {
                    return Err("LogitsMode::AllRows exceeds LOGIT_ROWS".into());
                }
                self.gpu.int8_linear(
                    out.w, out.scale, self.p(lay.h_final), self.p(lay.logits), rows, VOCAB, DIM, true,
                )
            }
        }
    }

    fn dense_ffn(&self, df: &DenseFfn, rows: usize) -> EResult<()> {
        let lay = self.scratch.layout;
        self.int8_linear_opt(
            df.w1.w, df.w1.scale, self.p(lay.x_ffn), self.p(lay.dense_h), rows, 12288, DIM, false,
        )?;
        self.gpu.clamped_relu2_inplace(self.p(lay.dense_h), rows * 12288)?;
        self.int8_linear_opt(
            df.w2.w, df.w2.scale, self.p(lay.dense_h), self.p(lay.trunk_out), rows, DIM, 12288, false,
        )?;
        Ok(())
    }

    fn moe_experts_compute_gpu(
        &mut self,
        block: &crate::weights::BlockWeights,
        moe: &MoeWeights,
        pending: &PendingMoe,
        rows: usize,
    ) -> EResult<()> {
        let moe_idx = block.moe_index.unwrap_or(0);
        let lay = self.scratch.layout;
        let (w1_fmt, w2_weight_off, w2_scale_off) = {
            let meta = &self.store.header().layers[moe_idx];
            let w1_fmt = ExpertFormat::from_u32(meta.format_w1)?;
            let w2_weight_off = meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
            let w2_scale_off = w2_weight_off + meta.w2_weight_bytes as usize;
            (w1_fmt, w2_weight_off, w2_scale_off)
        };
        let hrot_base = self.p(lay.moe_h_cold);
        let rec_base = self.p(lay.moe_cold_record_addrs);
        for m in 0..rows {
            let e = pending.cold_counts[m];
            if e == 0 {
                continue;
            }
            let off = pending.cold_off[m];
            let rec_ptr = rec_base + (off * 8) as u64;
            let out_ptr = hrot_base + ((m * TOPK) * HIDDEN * 4) as u64;
            match w1_fmt {
                ExpertFormat::AbsVq4d256 => self.gpu.w1_absvq4d_multi(
                    self.p(lay.moe_z_rot) + (m * LATENT * 4) as u64,
                    rec_ptr,
                    out_ptr,
                    1,
                    e,
                )?,
                ExpertFormat::Mxfp4 => self.gpu.w1_mxfp4_multi(
                    self.p(lay.moe_z) + (m * LATENT * 2) as u64,
                    rec_ptr,
                    out_ptr,
                    1,
                    e,
                )?,
                other => return Err(format!("unsupported main W1 format {other:?}").into()),
            }
        }
        // W2 stays one E=10 launch per token in the original top-10 order so
        // the accumulator order (and greedy output) is bit-identical.
        let full_rec = self.p(lay.moe_record_addrs);
        let full_h = self.p(lay.moe_h_addrs);
        let full_w = self.p(lay.moe_weights_dev);
        let z_out = self.p(lay.moe_z_out);
        for m in 0..rows {
            self.gpu.w2_absvq8d16_multi(
                full_h + (m * TOPK * 8) as u64,
                full_rec + (m * TOPK * 8) as u64,
                full_w + (m * TOPK * 4) as u64,
                TOPK,
                w2_weight_off,
                w2_scale_off,
                z_out + (m * LATENT * 4) as u64,
                false,
            )?;
        }
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.int8_linear_opt(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        let conn = block.ffn_conn.unwrap().conn;
        self.gpu.wide_write_f32(
            self.p(lay.streams), conn.write, conn.retention,
            self.p(lay.moe_routed_out), self.p(lay.moe_shared_out), self.p(lay.streams),
            rows, DIM, 0.1,
        )?;
        Ok(())
    }

    fn moe_experts_compute_hybrid(
        &mut self,
        block: &crate::weights::BlockWeights,
        moe: &MoeWeights,
        pending: &mut PendingMoe,
        rows: usize,
    ) -> EResult<()> {
        let moe_idx = block.moe_index.unwrap_or(0);
        let lay = self.scratch.layout;
        let (w1_fmt, w2_weight_off, w2_scale_off) = {
            let meta = &self.store.header().layers[moe_idx];
            let w1_fmt = ExpertFormat::from_u32(meta.format_w1)?;
            let w2_weight_off = meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
            let w2_scale_off = w2_weight_off + meta.w2_weight_bytes as usize;
            (w1_fmt, w2_weight_off, w2_scale_off)
        };
        // Zero z_out then accumulate GPU hot experts with add_existing=true.
        self.gpu.zero_f32(self.p(lay.moe_z_out), rows * LATENT)?;
        let rec = self.p(lay.moe_record_addrs);
        let h_addrs = self.p(lay.moe_h_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        let hrot = self.p(lay.moe_h_rot);
        for m in 0..rows {
            let e_gpu = pending.gpu_counts[m];
            if e_gpu == 0 {
                continue;
            }
            let rec_m = rec + (m * TOPK * 8) as u64;
            let h_m = hrot + (m * TOPK * HIDDEN * 4) as u64;
            match w1_fmt {
                ExpertFormat::AbsVq4d256 => {
                    self.gpu.w1_absvq4d_multi(
                        self.p(lay.moe_z_rot) + (m * LATENT * 4) as u64,
                        rec_m, h_m, 1, e_gpu,
                    )?;
                }
                ExpertFormat::Mxfp4 => {
                    self.gpu.w1_mxfp4_multi(
                        self.p(lay.moe_z) + (m * LATENT * 2) as u64,
                        rec_m, h_m, 1, e_gpu,
                    )?;
                }
                other => return Err(format!("unsupported main W1 format {other:?}").into()),
            }
            self.gpu.w2_absvq8d16_multi(
                h_addrs + (m * TOPK * 8) as u64,
                rec_m,
                wdev + (m * TOPK * 4) as u64,
                e_gpu,
                w2_weight_off,
                w2_scale_off,
                self.p(lay.moe_z_out) + (m * LATENT * 4) as u64,
                true,
            )?;
        }

        let has_cpu = pending.cpu_per_token.iter().any(|v| !v.is_empty());
        if has_cpu {
            // D2H z on the DMA stream after down_proj/fwht (does not wait attention).
            self.gpu.dma.wait_event(self.down_event)?;
            let mut z_bytes = vec![0u8; rows * LATENT * 2];
            self.gpu.d2h(&mut z_bytes, self.p(lay.moe_z), &self.gpu.dma)?;
            self.gpu.dma.synchronize()?;
            let mut z_f32 = vec![0f32; rows * LATENT];
            for i in 0..rows * LATENT {
                let bits = u16::from_le_bytes([z_bytes[2 * i], z_bytes[2 * i + 1]]);
                z_f32[i] = bf16_to_f32(bits);
            }
            let layout = ExpertLayout::from_layer_meta(&self.store.header().layers[moe_idx])?;
            let class = self.store.ledger().class_of_layer(moe_idx);
            let rec_len = self.store.header().layers[moe_idx].record_size as usize;
            let mut y = vec![0f32; LATENT];
            let mut h_scratch = vec![0f32; HIDDEN];
            let mut cpu_out = vec![0f32; rows * LATENT];
            for m in 0..rows {
                if pending.cpu_per_token[m].is_empty() {
                    continue;
                }
                let z_row = &z_f32[m * LATENT..(m + 1) * LATENT];
                for entry in &pending.cpu_per_token[m] {
                    let ram_slot = match self.store.state(moe_idx, entry.expert as usize) {
                        ExpertState::Ram(s) => s,
                        other => {
                            return Err(format!(
                                "CPU lane expert {} not RAM-resident: {:?}",
                                entry.expert, other
                            )
                            .into());
                        }
                    };
                    let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
                    let rec_slice = unsafe {
                        std::slice::from_raw_parts(src_addr as *const u8, rec_len)
                    };
                    expert_forward(rec_slice, &layout, z_row, &mut y, &mut h_scratch)?;
                    for j in 0..LATENT {
                        cpu_out[m * LATENT + j] += entry.weight * y[j];
                    }
                }
            }
            // Upload CPU partial and add it to z_out on the compute stream.
            self.upload_f32s(self.p(lay.moe_cpu_out), &cpu_out)?;
            self.gpu.add_f32(
                self.p(lay.moe_z_out), self.p(lay.moe_cpu_out), self.p(lay.moe_z_out),
                rows * LATENT,
            )?;
            for (class_b, slot) in pending.cpu_pins.drain(..) {
                self.store.unpin_ram_slot(class_b as usize, slot)?;
            }
        }

        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.int8_linear_opt(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        let conn = block.ffn_conn.unwrap().conn;
        self.gpu.wide_write_f32(
            self.p(lay.streams), conn.write, conn.retention,
            self.p(lay.moe_routed_out), self.p(lay.moe_shared_out), self.p(lay.streams),
            rows, DIM, 0.1,
        )?;
        Ok(())
    }

    fn submit_prefill_wave(
        &mut self,
        moe_idx: usize,
        wave: &[PrefillGroup],
        seen: &mut HashSet<u32>,
    ) -> EResult<()> {
        if self.ram_only {
            return Err(format!(
                "ram-only mode: refusing NVMe prefill wave submission for layer {moe_idx} ({} experts)",
                wave.len()
            )
            .into());
        }
        let mut to_submit = Vec::new();
        for g in wave {
            match self.store.state(moe_idx, g.expert as usize) {
                ExpertState::NvmeOnly => {
                    if seen.remove(&g.expert) {
                        self.stats.nvme_resubmits += 1;
                    }
                    to_submit.push(g.expert);
                }
                ExpertState::InFlightNvme(_) | ExpertState::Ram(_) => {
                    seen.insert(g.expert);
                }
                ExpertState::InFlightDma(_) | ExpertState::Vram(_) => {
                    return Err(format!(
                        "unexpected VRAM state in prefill submit for layer {moe_idx} expert {}",
                        g.expert
                    )
                    .into());
                }
            }
        }
        if !to_submit.is_empty() {
            let _ = self.store.submit_prefetch(moe_idx, &to_submit)?;
            for e in to_submit {
                if matches!(
                    self.store.state(moe_idx, e as usize),
                    ExpertState::InFlightNvme(_) | ExpertState::Ram(_)
                ) {
                    seen.insert(e);
                }
            }
        }
        Ok(())
    }

    /// Pin every RAM-resident expert in `pending` waves (up to the layer pin
    /// budget) so newly submitted NVMe reads cannot evict already-completed
    /// experts before their wave reaches DMA. Returns the number of RAM groups
    /// that could not be pinned (0 in all supported budgets).
    fn pin_pending_wave_rams(
        &mut self,
        moe_idx: usize,
        pending: &[Vec<PrefillGroup>],
        layer_pins: &mut LayerPins,
    ) -> EResult<usize> {
        let mut unpinned = 0usize;
        for wave in pending {
            for g in wave {
                let st = self.store.state(moe_idx, g.expert as usize);
                if let ExpertState::Ram(slot) = st {
                    if !layer_pins.try_pin_slot(&mut self.store, slot)? {
                        unpinned += 1;
                    }
                }
            }
        }
        Ok(unpinned)
    }

    fn release_stage_buffer_pins(&mut self, buf: usize) -> EResult<()> {
        if !self.wave_pins[buf].is_empty() {
            self.stage_dma_done[buf].synchronize()?;
            self.wave_pins[buf].release(self.store, true)?;
            // If pins were added before `arm` (e.g. on an early error path),
            // release() is a no-op while `armed` is false; drain them manually.
            if !self.wave_pins[buf].is_empty() {
                for class in 0..2 {
                    for slot in self.wave_pins[buf].slots[class].drain(..) {
                        self.store.unpin_ram_slot(class, slot)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn wait_prefill_wave_ram(
        &mut self,
        moe_idx: usize,
        wave: &[PrefillGroup],
        rec_len: usize,
        layer_pins: &mut LayerPins,
        pending: &[Vec<PrefillGroup>],
        seen: &mut HashSet<u32>,
    ) -> EResult<()> {
        let mut guard = 0usize;
        loop {
            let mut pending_submit = Vec::new();
            let mut all_ram = true;
            for g in wave {
                match self.store.state(moe_idx, g.expert as usize) {
                    ExpertState::Ram(_) => {
                        seen.insert(g.expert);
                    }
                    ExpertState::NvmeOnly => {
                        if self.ram_only {
                            return Err(format!(
                                "ram-only mode: prefill expert layer {moe_idx} expert {} is missing from HotCache/RAM; refusing NVMe fetch",
                                g.expert
                            )
                            .into());
                        }
                        all_ram = false;
                        pending_submit.push(g.expert);
                    }
                    ExpertState::InFlightNvme(_) | ExpertState::InFlightDma(_) => {
                        all_ram = false;
                        seen.insert(g.expert);
                    }
                    ExpertState::Vram(_) => {
                        return Err(format!(
                            "unexpected VRAM state in prefill wave for layer {moe_idx} expert {}",
                            g.expert
                        )
                        .into());
                    }
                }
            }
            // Pin completed experts in this and all later waves immediately so
            // any subsequent NVMe allocation cannot evict them.
            let _unpinned = self.pin_pending_wave_rams(moe_idx, pending, layer_pins)?;
            if all_ram {
                return Ok(());
            }
            guard += 1;
            if guard > 400_000 {
                return Err("prefill NVMe wait exceeded iteration limit".into());
            }
            if !pending_submit.is_empty() {
                for &e in &pending_submit {
                    if seen.remove(&e) {
                        self.stats.nvme_resubmits += 1;
                    }
                }
                let _ = self.store.submit_prefetch(moe_idx, &pending_submit)?;
                for &e in &pending_submit {
                    if matches!(
                        self.store.state(moe_idx, e as usize),
                        ExpertState::InFlightNvme(_) | ExpertState::Ram(_)
                    ) {
                        seen.insert(e);
                    }
                }
            }
            if self.store.pending_nvme() == 0 {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                let _ = self.store.poll_completions()?;
                std::thread::sleep(std::time::Duration::from_micros(8));
                continue;
            }
            let t = Instant::now();
            let rep = self.store.wait_completions()?;
            if rep.nvme_completed > 0 {
                self.stats.nvme_bytes += rep.nvme_completed as u64 * rec_len as u64;
            }
            if self.prof.enabled {
                self.prof.add(Phase::NvmeWait, t.elapsed());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_cold_wave(
        &mut self,
        moe_idx: usize,
        wave: &[PrefillGroup],
        buf: usize,
        w1_fmt: ExpertFormat,
        class: usize,
        rec_len: usize,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        tok_ids_dev: u64,
        slot_ids_dev: u64,
        weights_dev: u64,
        h_slots: u64,
        z_slots: u64,
        layer_pins: &mut LayerPins,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        // Release pins of wave wi-2 that used this ping-pong staging buffer.
        self.release_stage_buffer_pins(buf)?;
        // Only wave wi-2 used this staging buffer; never wait on wi-1.
        self.gpu.dma.wait_event(&self.stage_compute_done[buf])?;
        let stage_base = self.p(lay.pf_stage)
            + (buf * crate::scratch::PREFILL_WAVE_SLOTS * RECORD_SIZE_MXFP4) as u64;
        let mut rec_ptrs = Vec::with_capacity(wave.len());
        let mut offs = Vec::with_capacity(wave.len());
        let mut lens = Vec::with_capacity(wave.len());
        for (slot, g) in wave.iter().enumerate() {
            let ram_slot = match self.store.state(moe_idx, g.expert as usize) {
                ExpertState::Ram(s) => s,
                other => {
                    return Err(format!(
                        "prefill expert {} not RAM-resident: {other:?}",
                        g.expert
                    )
                    .into());
                }
            };
            let owned = layer_pins.disown_take(ram_slot);
            if owned {
                self.wave_pins[buf].add(class, ram_slot);
            } else {
                let already = self.store.ledger().is_ram_slot_pinned(class, ram_slot);
                if !already {
                    if !self.store.pin_ram_slot(class, ram_slot)? {
                        return Err("failed to pin RAM slot for prefill DMA".into());
                    }
                    self.wave_pins[buf].add(class, ram_slot);
                }
            }
            let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
            let src = unsafe {
                std::slice::from_raw_parts(src_addr as *const u8, rec_len)
            };
            let dst = self.hot.prefill_destination(self.store, moe_idx, g.expert as usize)
                .unwrap_or(stage_base + (slot * RECORD_SIZE_MXFP4) as u64);
            self.gpu.h2d(dst, src, &self.gpu.dma)?;
            self.stats.dma_bytes += rec_len as u64;
            rec_ptrs.push(dst);
            offs.push(g.off as i32);
            lens.push(g.len as i32);
        }
        self.stage_dma_done[buf].record(&self.gpu.dma)?;
        self.wave_pins[buf].arm(&self.gpu.dma)?;
        let dma_start = if self.prof.enabled {
            self.timers.begin(&self.gpu.compute)
        } else {
            None
        };
        self.gpu.compute.wait_event(&self.stage_dma_done[buf])?;
        if let Some(s) = dma_start {
            self.timers.end(Phase::PcieDmaWait, s, &self.gpu.compute);
        }
        let gpu = self.gpu;
        self.staging
            .cold[buf]
            .upload(gpu, &rec_ptrs, &offs, &lens, &gpu.compute)?;
        let batch = self.staging.cold[buf].batch(slot_ids_dev, wave.len());
        let v_start = if self.prof.enabled {
            self.timers.begin(&gpu.compute)
        } else {
            None
        };
        match w1_fmt {
            ExpertFormat::AbsVq4d256 => gpu.w1_batched_absvq4d_bf16(
                self.p(lay.moe_z_rot),
                tok_ids_dev,
                &batch,
                w1_weights,
                h_slots,
            )?,
            ExpertFormat::Mxfp4 => gpu.w1_batched_mxfp4_bf16(
                self.p(lay.moe_z),
                tok_ids_dev,
                &batch,
                w1_weights,
                h_slots,
            )?,
            other => return Err(format!("unsupported prefill W1 format {other:?}").into()),
        }
        gpu.w2_batched_absvq8d16_slots_bf16(
            h_slots,
            weights_dev,
            &batch,
            w2_weights,
            w2_scales,
            z_slots,
        )?;
        if let Some(s) = v_start {
            self.timers.end(Phase::VramMoe, s, &gpu.compute);
        }
        self.stage_compute_done[buf].record(&gpu.compute)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_cold_waves_inner(
        &mut self,
        moe_idx: usize,
        w1_fmt: ExpertFormat,
        class: usize,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        rec_len: usize,
        ram_waves: &[Vec<PrefillGroup>],
        nvme_waves: &[Vec<PrefillGroup>],
        tok_ids_dev: u64,
        slot_ids_dev: u64,
        weights_dev: u64,
        h_slots: u64,
        z_slots: u64,
        layer_pins: &mut LayerPins,
        seen: &mut HashSet<u32>,
    ) -> EResult<()> {
        let ram_slots = self.store.ledger().ram_slots(class);
        for (wi, wave) in ram_waves.iter().enumerate() {
            if wave.is_empty() {
                continue;
            }
            self.run_prefill_cold_wave(
                moe_idx, wave, wi & 1, w1_fmt, class, rec_len,
                w1_weights, w2_weights, w2_scales,
                tok_ids_dev, slot_ids_dev, weights_dev, h_slots, z_slots,
                layer_pins,
            )?;
        }
        // All RAM-resident cold groups have been DSM'ed (or are in the last
        // ping-pong buffers). Release their pins before any NVMe allocation so
        // those slots become eviction candidates, and so >=48 slots are free
        // for NVMe waves even on class-1 (312 slots < 512 experts).
        for buf in 0..2 {
            self.release_stage_buffer_pins(buf)?;
        }
        layer_pins.release_all(self.store)?;
        if nvme_waves.is_empty() {
            return Ok(());
        }
        if self.ram_only {
            return Err(format!(
                "ram-only mode: refusing {} NVMe prefill wave(s) for layer {moe_idx}",
                nvme_waves.len()
            )
            .into());
        }
        // Pre-submit first two NVMe waves only when there are enough unpinned
        // RAM slots (>= PREFILL_PIN_RESERVE) for in-flight reads.
        for wave in nvme_waves.iter().take(2) {
            let unpinned = self.pin_pending_wave_rams(moe_idx, nvme_waves, layer_pins)?;
            if unpinned == 0
                && ram_slots.saturating_sub(layer_pins.len()) >= PREFILL_PIN_RESERVE
            {
                self.submit_prefill_wave(moe_idx, wave, seen)?;
            }
        }
        // Triple-overlapped cold waves with 2x16 ping-pong staging:
        // NVMe(wi+2) || DMA(wi) || Compute(wi-2).
        for (wi, wave) in nvme_waves.iter().enumerate() {
            if wave.is_empty() {
                continue;
            }
            let pending = &nvme_waves[wi..];
            let unpinned = self.pin_pending_wave_rams(moe_idx, pending, layer_pins)?;
            if wi + 2 < nvme_waves.len()
                && unpinned == 0
                && ram_slots.saturating_sub(layer_pins.len()) >= PREFILL_PIN_RESERVE
            {
                self.submit_prefill_wave(moe_idx, &nvme_waves[wi + 2], seen)?;
            }
            self.wait_prefill_wave_ram(
                moe_idx, wave, rec_len, layer_pins, pending, seen,
            )?;
            self.run_prefill_cold_wave(
                moe_idx, wave, wi & 1, w1_fmt, class, rec_len,
                w1_weights, w2_weights, w2_scales,
                tok_ids_dev, slot_ids_dev, weights_dev, h_slots, z_slots,
                layer_pins,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_cold_waves(
        &mut self,
        moe_idx: usize,
        w1_fmt: ExpertFormat,
        class: usize,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        rec_len: usize,
        ram_waves: &[Vec<PrefillGroup>],
        nvme_waves: &[Vec<PrefillGroup>],
        tok_ids_dev: u64,
        slot_ids_dev: u64,
        weights_dev: u64,
        h_slots: u64,
        z_slots: u64,
    ) -> EResult<()> {
        let ram_slots = self.store.ledger().ram_slots(class);
        let mut layer_pins = LayerPins::new(class, ram_slots);
        let mut seen: HashSet<u32> = HashSet::new();
        // Pin RAM-resident cold groups immediately (up to budget) so no new
        // allocation can evict them while queued for DMA.
        for wave in ram_waves {
            for g in wave {
                let _ = layer_pins.try_pin_expert(self.store, moe_idx, g.expert)?;
            }
        }
        let res = self.prefill_cold_waves_inner(
            moe_idx, w1_fmt, class, w1_weights, w2_weights, w2_scales, rec_len,
            ram_waves, nvme_waves,
            tok_ids_dev, slot_ids_dev, weights_dev, h_slots, z_slots,
            &mut layer_pins, &mut seen,
        );
        // Guaranteed cleanup on every normal/error path: zero leaked pins.
        let mut cleanup_err: Option<Box<dyn std::error::Error>> = None;
        for buf in 0..2 {
            if let Err(e) = self.release_stage_buffer_pins(buf) {
                if cleanup_err.is_none() {
                    cleanup_err = Some(e);
                }
            }
        }
        if let Err(e) = layer_pins.release_all(self.store) {
            if cleanup_err.is_none() {
                cleanup_err = Some(e);
            }
        }
        if let Some(e) = cleanup_err {
            if res.is_ok() {
                return Err(e);
            }
        }
        res
    }

    fn prefill_moe_grouped(
        &mut self,
        block: &crate::weights::BlockWeights,
        moe: &MoeWeights,
        moe_idx: usize,
        ids_h: &[i32],
        weights_h: &[f32],
        rows: usize,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        let meta = self.store.header().layers[moe_idx].clone();
        let w1_fmt = ExpertFormat::from_u32(meta.format_w1)?;
        match w1_fmt {
            ExpertFormat::AbsVq4d256 | ExpertFormat::Mxfp4 => {}
            other => return Err(format!("unsupported prefill W1 format {other:?}").into()),
        }
        let rec_len = meta.record_size as usize;
        let class = self.store.ledger().class_of_layer(moe_idx);
        let w1_weights = meta.w1_weight_bytes as u64;
        let w1_scales = meta.w1_scale_bytes as u64;
        let w2_weights = w1_weights + w1_scales;
        let w2_scales = w2_weights + meta.w2_weight_bytes as u64;
        if rec_len > crate::cache::RECORD_SIZE_MXFP4 {
            return Err("expert record exceeds prefill staging slot capacity".into());
        }

        let mut buckets: Vec<Vec<(i32, i32, f32)>> = (0..512).map(|_| Vec::new()).collect();
        for m in 0..rows {
            for t in 0..TOPK {
                let idx = m * TOPK + t;
                let e = ids_h[idx];
                if e < 0 || e as usize >= 512 {
                    return Err(format!("router produced invalid expert id {e}").into());
                }
                buckets[e as usize].push((m as i32, idx as i32, weights_h[idx]));
            }
        }
        let mut unique_ids = Vec::new();
        self.hot.plan_prefill(self.store.ledger(), moe_idx, &buckets);
        for (e, b) in buckets.iter().enumerate() {
            if !b.is_empty() {
                unique_ids.push(e as u32);
            }
        }
        self.stats.requests += (rows * TOPK) as u64;

        let mut flat_ids = Vec::with_capacity(rows * TOPK);
        let mut flat_slots = Vec::with_capacity(rows * TOPK);
        let mut flat_weights = Vec::with_capacity(rows * TOPK);
        let mut hot_groups: Vec<(PrefillGroup, u64)> = Vec::new();
        let mut ram_cold: Vec<PrefillGroup> = Vec::new();
        let mut nvme_cold: Vec<PrefillGroup> = Vec::new();
        for &e in &unique_ids {
            let list = &buckets[e as usize];
            let off = flat_ids.len();
            let len = list.len();
            for &(m, slot, w) in list {
                flat_ids.push(m);
                flat_slots.push(slot);
                flat_weights.push(w);
            }
            let group = PrefillGroup { expert: e, off, len };
            if let Some(slot) = self.hot.get(moe_idx, e as usize) {
                self.stats.vram_hits += len as u64;
                hot_groups.push((group, self.hot.slot_ptr(moe_idx, slot)));
            } else {
                match self.store.state(moe_idx, e as usize) {
                    ExpertState::Ram(_) => {
                        self.stats.ram_hits += len as u64;
                        ram_cold.push(group);
                    }
                    ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                        if self.ram_only {
                            return Err(format!(
                                "ram-only mode: routed expert layer {moe_idx} expert {e} is missing from HotCache/RAM; refusing NVMe fetch"
                            )
                            .into());
                        }
                        self.stats.nvme_misses += len as u64;
                        nvme_cold.push(group);
                    }
                    ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                        return Err(format!(
                            "unexpected store state for layer {moe_idx} expert {e}"
                        )
                        .into());
                    }
                }
            }
        }
        // Winning flat +1 per unique expert per chunk (Variant A). Token-count
        // weighted EMA without decay let early/large groups lock in RAM slots
        // and doubled NVMe traffic on 32K prefill.
        self.store.record_access(moe_idx, &unique_ids);
        let ram_waves: Vec<Vec<PrefillGroup>> = ram_cold
            .chunks(crate::scratch::PREFILL_WAVE_SLOTS)
            .map(|s| s.to_vec())
            .collect();
        let nvme_waves: Vec<Vec<PrefillGroup>> = nvme_cold
            .chunks(crate::scratch::PREFILL_WAVE_SLOTS)
            .map(|s| s.to_vec())
            .collect();
        if self.ram_only && !nvme_waves.is_empty() {
            return Err(format!(
                "ram-only mode: layer {moe_idx} has {} experts missing from HotCache/RAM (refusing NVMe waves)",
                nvme_cold.len()
            )
            .into());
        }
        // RAM-resident cold groups are processed first and NVMe groups only
        // after; this prevents NVMe slot allocation from evicting RAM experts
        // queued in later waves of the same layer (self-eviction).
        // Nothing is pre-submitted here; the cold phase starts NVMe reads only
        // after all RAM waves are consumed and their pins released.

        // Stage flat routing arrays through persistent pinned buffers, then
        // H2D on the compute stream for all batched W1/W2 launches.
        self.upload_i32s(self.p(lay.pf_tok_ids), &flat_ids)?;
        self.upload_i32s(self.p(lay.pf_slot_ids), &flat_slots)?;
        self.upload_f32s(self.p(lay.pf_weights), &flat_weights)?;
        self.upload_i32s(self.p(lay.pf_expert_ids), ids_h)?;
        let tok_ids_dev = self.p(lay.pf_tok_ids);
        let slot_ids_dev = self.p(lay.pf_slot_ids);
        let weights_dev = self.p(lay.pf_weights);
        let h_slots = self.p(lay.moe_h_rot);
        let z_slots = self.p(lay.moe_z_slots);

        // One 48-SM batched W1 + W2 launch covers the entire hot set.
        if !hot_groups.is_empty() {
            let recs: Vec<u64> = hot_groups.iter().map(|(_, p)| *p).collect();
            let offs: Vec<i32> = hot_groups.iter().map(|(g, _)| g.off as i32).collect();
            let lens: Vec<i32> = hot_groups.iter().map(|(g, _)| g.len as i32).collect();
            let gpu = self.gpu;
            self.staging
                .hot
                .upload(gpu, &recs, &offs, &lens, &gpu.compute)?;
            let batch = self.staging.hot.batch(slot_ids_dev, hot_groups.len());
            let v_start = if self.prof.enabled {
                self.timers.begin(&gpu.compute)
            } else {
                None
            };
            match w1_fmt {
                ExpertFormat::AbsVq4d256 => gpu.w1_batched_absvq4d_bf16(
                    self.p(lay.moe_z_rot),
                    tok_ids_dev,
                    &batch,
                    w1_weights,
                    h_slots,
                )?,
                ExpertFormat::Mxfp4 => gpu.w1_batched_mxfp4_bf16(
                    self.p(lay.moe_z),
                    tok_ids_dev,
                    &batch,
                    w1_weights,
                    h_slots,
                )?,
                other => return Err(format!("unsupported prefill W1 format {other:?}").into()),
            }
            gpu.w2_batched_absvq8d16_slots_bf16(
                h_slots,
                weights_dev,
                &batch,
                w2_weights,
                w2_scales,
                z_slots,
            )?;
            if let Some(s) = v_start {
                self.timers.end(Phase::VramMoe, s, &gpu.compute);
            }
        }

        if !ram_waves.is_empty() || !nvme_waves.is_empty() {
            self.prefill_cold_waves(
                moe_idx,
                w1_fmt,
                class,
                w1_weights,
                w2_weights,
                w2_scales,
                rec_len,
                &ram_waves,
                &nvme_waves,
                tok_ids_dev,
                slot_ids_dev,
                weights_dev,
                h_slots,
                z_slots,
            )?;
        }

        if self.prof.enabled {
            // Prefill profiling also accumulates REAP saliency (g_e * f_e per
            // routed slot is already in moe_z_slots before combine).
            self.gpu.reap_saliency_accum(
                self.p(lay.moe_z_slots),
                self.p(lay.pf_expert_ids),
                rows * TOPK,
                moe_idx as i32,
                self.p(lay.reap_saliency),
                LATENT,
            )?;
        }
        if self.prefill_q39_combine {
            self.gpu.combine_slots_q39(
                self.p(lay.moe_z_slots), self.p(lay.moe_z_out), rows, LATENT, TOPK,
            )?;
        } else {
            self.gpu.combine_slots(
                self.p(lay.moe_z_slots), self.p(lay.moe_z_out), rows, LATENT, TOPK,
            )?;
        }
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.int8_linear_opt(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        let conn = block.ffn_conn.unwrap().conn;
        self.gpu.wide_write_f32(
            self.p(lay.streams), conn.write, conn.retention,
            self.p(lay.moe_routed_out), self.p(lay.moe_shared_out), self.p(lay.streams),
            rows, DIM, 0.1,
        )?;
        Ok(())
    }


    /// Run the wide readout for one grouped chunk's final post-block VRAM
    /// streams into `h_final`, and optionally compute logits (used for the
    /// final prompt chunk and MTP prefill seeding).
    pub fn finalize_group_chunk(
        &mut self,
        tok_off: usize,
        rows: usize,
        logits_mode: LogitsMode,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        let streams_c = self.p(lay.group_streams) + (tok_off * 3 * DIM * 4) as u64;
        let ro = self.weights.readout;
        self.gpu.wide_read_f32(
            streams_c,
            ro.conn.read,
            ro.norm_w,
            self.p(lay.h_final),
            rows,
            DIM,
            1e-5,
        )?;
        self.compute_logits(rows, logits_mode)?;
        Ok(())
    }

    fn launch_group_w1(
        &self,
        w1_fmt: ExpertFormat,
        batch: &crate::ops::MoeBatch,
        w1_weights: u64,
        tok_ids_dev: u64,
        h_slots: u64,
    ) -> EResult<()> {
        let z = self.p(self.scratch.layout.group_moe_x_rot);
        match w1_fmt {
            ExpertFormat::AbsVq4d256 => self.gpu.w1_batched_absvq4d_bf16(
                z,
                tok_ids_dev,
                batch,
                w1_weights,
                h_slots,
            ),
            ExpertFormat::Mxfp4 => {
                self.gpu
                    .w1_batched_mxfp4_bf16(z, tok_ids_dev, batch, w1_weights, h_slots)
            }
            other => Err(format!("unsupported prefill W1 format {other:?}").into()),
        }
    }

    fn upload_group_wave_arrays(&mut self, wave: &GroupWave) -> EResult<()> {
        if wave.nslots == 0 {
            return Ok(());
        }
        let lay = self.scratch.layout;
        if wave.tok_ids.len() != wave.nslots
            || wave.weights.len() != wave.nslots
            || wave.expert_ids.len() != wave.nslots
        {
            return Err("group wave arrays malformed".into());
        }
        self.upload_i32s(self.p(lay.pf_tok_ids), &wave.tok_ids)?;
        self.upload_f32s(self.p(lay.pf_weights), &wave.weights)?;
        if self.prof.enabled {
            self.upload_i32s(self.p(lay.pf_expert_ids), &wave.expert_ids)?;
        }
        Ok(())
    }

    fn run_group_hot_wave(
        &mut self,
        moe_idx: usize,
        w1_fmt: ExpertFormat,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        wave: &GroupWave,
    ) -> EResult<()> {
        if wave.nslots == 0 {
            return Ok(());
        }
        let lay = self.scratch.layout;
        self.upload_group_wave_arrays(wave)?;
        let mut recs = Vec::with_capacity(wave.groups.len());
        let mut offs = Vec::with_capacity(wave.groups.len());
        let mut lens = Vec::with_capacity(wave.groups.len());
        for g in &wave.groups {
            let slot = self
                .hot
                .get(moe_idx, g.expert as usize)
                .ok_or("grouped hot expert missing HotCache slot")?;
            recs.push(self.hot.slot_ptr(moe_idx, slot));
            offs.push(g.off as i32);
            lens.push(g.len as i32);
        }
        let gpu = self.gpu;
        self.staging
            .hot
            .upload(gpu, &recs, &offs, &lens, &gpu.compute)?;
        let batch = self
            .staging
            .hot
            .batch(self.p(lay.pf_slot_ids), wave.groups.len());
        let v_start = if self.prof.enabled {
            self.timers.begin(&gpu.compute)
        } else {
            None
        };
        self.launch_group_w1(
            w1_fmt,
            &batch,
            w1_weights,
            self.p(lay.pf_tok_ids),
            self.p(lay.moe_h_rot),
        )?;
        gpu.w2_batched_absvq8d16_slots_bf16(
            self.p(lay.moe_h_rot),
            self.p(lay.pf_weights),
            &batch,
            w2_weights,
            w2_scales,
            self.p(lay.moe_z_slots),
        )?;
        if self.prof.enabled {
            gpu.reap_saliency_accum(
                self.p(lay.moe_z_slots),
                self.p(lay.pf_expert_ids),
                wave.nslots,
                moe_idx as i32,
                self.p(lay.reap_saliency),
                LATENT,
            )?;
        }
        gpu.scatter_add_slots_i64(
            self.p(lay.moe_z_slots),
            self.p(lay.pf_tok_ids),
            wave.nslots,
            self.p(lay.group_moe_z_acc_i64),
            LATENT,
        )?;
        if let Some(s) = v_start {
            self.timers.end(Phase::VramMoe, s, &gpu.compute);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_group_cold_wave(
        &mut self,
        moe_idx: usize,
        wave: &GroupWave,
        buf: usize,
        w1_fmt: ExpertFormat,
        class: usize,
        rec_len: usize,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        layer_pins: &mut LayerPins,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        self.release_stage_buffer_pins(buf)?;
        self.gpu.dma.wait_event(&self.stage_compute_done[buf])?;
        let stage_base = self.p(lay.pf_stage)
            + (buf * crate::scratch::PREFILL_WAVE_SLOTS * RECORD_SIZE_MXFP4) as u64;
        self.upload_group_wave_arrays(wave)?;
        let mut rec_ptrs = Vec::with_capacity(wave.groups.len());
        let mut offs = Vec::with_capacity(wave.groups.len());
        let mut lens = Vec::with_capacity(wave.groups.len());
        for (slot, g) in wave.groups.iter().enumerate() {
            let ram_slot = match self.store.state(moe_idx, g.expert as usize) {
                ExpertState::Ram(s) => s,
                other => {
                    return Err(format!(
                        "grouped prefill expert {} not RAM-resident: {other:?}",
                        g.expert
                    )
                    .into());
                }
            };
            let owned = layer_pins.disown_take(ram_slot);
            if owned {
                self.wave_pins[buf].add(class, ram_slot);
            } else {
                let already = self.store.ledger().is_ram_slot_pinned(class, ram_slot);
                if !already {
                    if !self.store.pin_ram_slot(class, ram_slot)? {
                        return Err("failed to pin RAM slot for grouped prefill DMA".into());
                    }
                    self.wave_pins[buf].add(class, ram_slot);
                }
            }
            let src_addr = self.store.ram_slot_addr(class, ram_slot)? as u64;
            let src = unsafe { std::slice::from_raw_parts(src_addr as *const u8, rec_len) };
            let dst = self.hot.prefill_destination(self.store, moe_idx, g.expert as usize)
                .unwrap_or(stage_base + (slot * RECORD_SIZE_MXFP4) as u64);
            self.gpu.h2d(dst, src, &self.gpu.dma)?;
            self.stats.dma_bytes += rec_len as u64;
            rec_ptrs.push(dst);
            offs.push(g.off as i32);
            lens.push(g.len as i32);
        }
        self.stage_dma_done[buf].record(&self.gpu.dma)?;
        self.wave_pins[buf].arm(&self.gpu.dma)?;
        let dma_start = if self.prof.enabled {
            self.timers.begin(&self.gpu.compute)
        } else {
            None
        };
        self.gpu.compute.wait_event(&self.stage_dma_done[buf])?;
        if let Some(s) = dma_start {
            self.timers.end(Phase::PcieDmaWait, s, &self.gpu.compute);
        }
        let gpu = self.gpu;
        self.staging.cold[buf].upload(gpu, &rec_ptrs, &offs, &lens, &gpu.compute)?;
        let batch = self
            .staging
            .cold[buf]
            .batch(self.p(lay.pf_slot_ids), wave.groups.len());
        let v_start = if self.prof.enabled {
            self.timers.begin(&gpu.compute)
        } else {
            None
        };
        self.launch_group_w1(
            w1_fmt,
            &batch,
            w1_weights,
            self.p(lay.pf_tok_ids),
            self.p(lay.moe_h_rot),
        )?;
        gpu.w2_batched_absvq8d16_slots_bf16(
            self.p(lay.moe_h_rot),
            self.p(lay.pf_weights),
            &batch,
            w2_weights,
            w2_scales,
            self.p(lay.moe_z_slots),
        )?;
        if self.prof.enabled {
            gpu.reap_saliency_accum(
                self.p(lay.moe_z_slots),
                self.p(lay.pf_expert_ids),
                wave.nslots,
                moe_idx as i32,
                self.p(lay.reap_saliency),
                LATENT,
            )?;
        }
        gpu.scatter_add_slots_i64(
            self.p(lay.moe_z_slots),
            self.p(lay.pf_tok_ids),
            wave.nslots,
            self.p(lay.group_moe_z_acc_i64),
            LATENT,
        )?;
        if let Some(s) = v_start {
            self.timers.end(Phase::VramMoe, s, &gpu.compute);
        }
        self.stage_compute_done[buf].record(&gpu.compute)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn group_cold_waves_inner(
        &mut self,
        moe_idx: usize,
        w1_fmt: ExpertFormat,
        class: usize,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        rec_len: usize,
        ram_waves: &[GroupWave],
        nvme_waves: &[GroupWave],
        layer_pins: &mut LayerPins,
        seen: &mut HashSet<u32>,
    ) -> EResult<()> {
        let ram_slots = self.store.ledger().ram_slots(class);
        for (wi, wave) in ram_waves.iter().enumerate() {
            if wave.nslots == 0 {
                continue;
            }
            self.run_group_cold_wave(
                moe_idx, wave, wi & 1, w1_fmt, class, rec_len, w1_weights, w2_weights,
                w2_scales, layer_pins,
            )?;
        }
        for buf in 0..2 {
            self.release_stage_buffer_pins(buf)?;
        }
        layer_pins.release_all(self.store)?;
        if nvme_waves.is_empty() {
            return Ok(());
        }
        if self.ram_only {
            return Err(format!(
                "ram-only mode: refusing {} NVMe grouped prefill wave(s) for layer {moe_idx}",
                nvme_waves.len()
            )
            .into());
        }
        let nvme_groups: Vec<Vec<PrefillGroup>> =
            nvme_waves.iter().map(|w| w.groups.clone()).collect();
        for wave in nvme_waves.iter().take(2) {
            let unpinned = self.pin_pending_wave_rams(moe_idx, &nvme_groups, layer_pins)?;
            if unpinned == 0
                && ram_slots.saturating_sub(layer_pins.len()) >= PREFILL_PIN_RESERVE
            {
                self.submit_prefill_wave(moe_idx, &wave.groups, seen)?;
            }
        }
        for (wi, wave) in nvme_waves.iter().enumerate() {
            if wave.nslots == 0 {
                continue;
            }
            let pending = &nvme_groups[wi..];
            let unpinned = self.pin_pending_wave_rams(moe_idx, pending, layer_pins)?;
            if wi + 2 < nvme_waves.len()
                && unpinned == 0
                && ram_slots.saturating_sub(layer_pins.len()) >= PREFILL_PIN_RESERVE
            {
                self.submit_prefill_wave(moe_idx, &nvme_waves[wi + 2].groups, seen)?;
            }
            self.wait_prefill_wave_ram(
                moe_idx, &wave.groups, rec_len, layer_pins, pending, seen,
            )?;
            self.run_group_cold_wave(
                moe_idx, wave, wi & 1, w1_fmt, class, rec_len, w1_weights, w2_weights,
                w2_scales, layer_pins,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn group_cold_waves(
        &mut self,
        moe_idx: usize,
        w1_fmt: ExpertFormat,
        class: usize,
        w1_weights: u64,
        w2_weights: u64,
        w2_scales: u64,
        rec_len: usize,
        ram_waves: &[GroupWave],
        nvme_waves: &[GroupWave],
    ) -> EResult<()> {
        let ram_slots = self.store.ledger().ram_slots(class);
        let mut layer_pins = LayerPins::new(class, ram_slots);
        let mut seen: HashSet<u32> = HashSet::new();
        for wave in ram_waves {
            for g in &wave.groups {
                let _ = layer_pins.try_pin_expert(self.store, moe_idx, g.expert)?;
            }
        }
        let res = self.group_cold_waves_inner(
            moe_idx, w1_fmt, class, w1_weights, w2_weights, w2_scales, rec_len,
            ram_waves, nvme_waves, &mut layer_pins, &mut seen,
        );
        let mut cleanup_err: Option<Box<dyn std::error::Error>> = None;
        for buf in 0..2 {
            if let Err(e) = self.release_stage_buffer_pins(buf) {
                if cleanup_err.is_none() {
                    cleanup_err = Some(e);
                }
            }
        }
        if let Err(e) = layer_pins.release_all(self.store) {
            if cleanup_err.is_none() {
                cleanup_err = Some(e);
            }
        }
        if let Some(e) = cleanup_err {
            if res.is_ok() {
                return Err(e);
            }
        }
        res
    }

    /// Phase 2 of layer-major grouped prefill: a single unioned MoE pass over
    /// all tokens of the group, grouped by expert and split into waves that
    /// respect both `PREFILL_WAVE_SLOTS` experts and the existing
    /// `moe_h_rot`/`moe_z_slots` slot capacity.
    #[allow(clippy::too_many_arguments)]
    fn prefill_moe_grouped_union(
        &mut self,
        moe_idx: usize,
        chunk_ids: &[Vec<i32>],
        chunk_weights: &[Vec<f32>],
        chunk_rows: &[usize],
        chunk_tok_off: &[usize],
        total_rows: usize,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        let meta = self.store.header().layers[moe_idx].clone();
        let w1_fmt = ExpertFormat::from_u32(meta.format_w1)?;
        match w1_fmt {
            ExpertFormat::AbsVq4d256 | ExpertFormat::Mxfp4 => {}
            other => return Err(format!("unsupported prefill W1 format {other:?}").into()),
        }
        let rec_len = meta.record_size as usize;
        let class = self.store.ledger().class_of_layer(moe_idx);
        let w1_weights = meta.w1_weight_bytes as u64;
        let w1_scales = meta.w1_scale_bytes as u64;
        let w2_weights = w1_weights + w1_scales;
        let w2_scales = w2_weights + meta.w2_weight_bytes as u64;
        if rec_len > crate::cache::RECORD_SIZE_MXFP4 {
            return Err("expert record exceeds prefill staging slot capacity".into());
        }
        let max_wave_slots = self.scratch.m_cap * TOPK;
        if max_wave_slots == 0 {
            return Err("grouped prefill has zero wave slot capacity".into());
        }
        let mut buckets: Vec<Vec<GroupEntry>> = (0..512).map(|_| Vec::new()).collect();
        for c in 0..chunk_ids.len() {
            let rows = chunk_rows[c];
            let ids = &chunk_ids[c];
            let ws = &chunk_weights[c];
            if ids.len() != rows * TOPK || ws.len() != rows * TOPK {
                return Err("grouped prefill routing arrays malformed".into());
            }
            let tok0 = chunk_tok_off[c];
            for m in 0..rows {
                for t in 0..TOPK {
                    let idx = m * TOPK + t;
                    let e = ids[idx];
                    if e < 0 || e as usize >= 512 {
                        return Err(format!("router produced invalid expert id {e}").into());
                    }
                    buckets[e as usize].push(GroupEntry {
                        tok: (tok0 + m) as i32,
                        weight: ws[idx],
                        rank: t as u8,
                    });
                }
            }
        }
        let mut unique_ids = Vec::new();
        self.hot.plan_prefill(self.store.ledger(), moe_idx, &buckets);
        for (e, b) in buckets.iter().enumerate() {
            if !b.is_empty() {
                unique_ids.push(e as u32);
            }
        }
        self.stats.requests += (total_rows * TOPK) as u64;
        let mut hot_experts: Vec<u32> = Vec::new();
        let mut ram_experts: Vec<u32> = Vec::new();
        let mut nvme_experts: Vec<u32> = Vec::new();
        for &e in &unique_ids {
            let len = buckets[e as usize].len();
            if self.hot.get(moe_idx, e as usize).is_some() {
                self.stats.vram_hits += len as u64;
                hot_experts.push(e);
            } else {
                match self.store.state(moe_idx, e as usize) {
                    ExpertState::Ram(_) => {
                        self.stats.ram_hits += len as u64;
                        ram_experts.push(e);
                    }
                    ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                        if self.ram_only {
                            return Err(format!(
                                "ram-only mode: routed expert layer {moe_idx} expert {e} is missing from HotCache/RAM; refusing NVMe fetch"
                            )
                            .into());
                        }
                        self.stats.nvme_misses += len as u64;
                        nvme_experts.push(e);
                    }
                    ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                        return Err(format!(
                            "unexpected store state for layer {moe_idx} expert {e}"
                        )
                        .into());
                    }
                }
            }
        }
        self.store.record_access(moe_idx, &unique_ids);
        let identity: Vec<i32> = (0..max_wave_slots as i32).collect();
        self.upload_i32s(self.p(lay.pf_slot_ids), &identity)?;
        let mut rank_pos = vec![usize::MAX; total_rows * TOPK];
        let mut slot_cursor = 0usize;
        let hot_waves =
            build_group_waves(&hot_experts, &buckets, max_wave_slots, &mut slot_cursor, &mut rank_pos)?;
        let ram_waves =
            build_group_waves(&ram_experts, &buckets, max_wave_slots, &mut slot_cursor, &mut rank_pos)?;
        let nvme_waves =
            build_group_waves(&nvme_experts, &buckets, max_wave_slots, &mut slot_cursor, &mut rank_pos)?;
        if slot_cursor != rank_pos.len() || rank_pos.iter().any(|&x| x == usize::MAX) {
            return Err("grouped prefill incomplete slot mapping".into());
        }
        if self.ram_only && !nvme_waves.is_empty() {
            return Err(format!(
                "ram-only mode: layer {moe_idx} has {} experts missing from HotCache/RAM (refusing NVMe waves)",
                nvme_experts.len()
            )
            .into());
        }
        // Zero the per-token Q39.24 int64 accumulator once per MoE block on
        // GPU, then scatter-add every wave's slot outputs with 64-bit atomics
        // (order-invariant, zero D2H/CPU combine/H2D, no host sync).
        self.gpu.zero_i64(
            self.p(lay.group_moe_z_acc_i64),
            total_rows * LATENT,
        )?;
        for wave in &hot_waves {
            self.run_group_hot_wave(
                moe_idx, w1_fmt, w1_weights, w2_weights, w2_scales, wave,
            )?;
        }
        if !ram_waves.is_empty() || !nvme_waves.is_empty() {
            self.group_cold_waves(
                moe_idx, w1_fmt, class, w1_weights, w2_weights, w2_scales, rec_len,
                &ram_waves, &nvme_waves,
            )?;
        }
        // Convert the exact Q39.24 accumulator back to F32 once for Phase 3.
        self.gpu.i64_to_f32_scale(
            self.p(lay.group_moe_z_acc_i64),
            self.p(lay.group_moe_z_acc),
            total_rows * LATENT,
        )?;
        Ok(())
    }

    /// Layer-major multi-chunk prefill across all 40 blocks. Each block runs
    /// all chunks in strict causal order so GDP/DSA state is updated exactly
    /// like chunk-major; MoE blocks split attention/shared/router (Phase 1),
    /// one unioned expert pass over the whole group (Phase 2), and per-chunk
    /// FFN finish + wide residual write (Phase 3). Final readout, logits, and
    /// MTP prefill are performed by the Engine after all blocks finish.
    pub fn forward_main_group(
        &mut self,
        chunks: &[GroupChunkSpec],
        prompt_ids: &[u32],
    ) -> EResult<()> {
        let g_len = chunks.len();
        if g_len < 2 || g_len > self.scratch.group_cap_chunks {
            return Err("forward_main_group chunk count out of range".into());
        }
        let mut rows_v = Vec::with_capacity(g_len);
        let mut tok_off = Vec::with_capacity(g_len);
        let mut total_rows = 0usize;
        for spec in chunks {
            if spec.rows == 0
                || spec.rows > self.scratch.m_cap
                || spec.start + spec.rows > prompt_ids.len()
            {
                return Err("forward_main_group bad chunk spec".into());
            }
            rows_v.push(spec.rows);
            tok_off.push(total_rows);
            total_rows += spec.rows;
        }
        if total_rows > self.scratch.layout.group_tokens {
            return Err("forward_main_group exceeds allocated group scratch".into());
        }
        let lay = self.scratch.layout;
        if self.prof.enabled {
            self.timers.reset();
        }
        // Step 0: embed every chunk directly into its VRAM group stream slice.
        for (c, spec) in chunks.iter().enumerate() {
            let tok0 = tok_off[c];
            let streams_c =
                self.p(lay.group_streams) + (tok0 * 3 * DIM * 4) as u64;
            self.weights.gather_embed(
                self.gpu,
                &prompt_ids[spec.start..spec.start + spec.rows],
                self.p(lay.embed),
                &self.gpu.compute,
            )?;
            self.gpu.embed_to_streams_f32(
                self.p(lay.embed),
                streams_c,
                spec.rows,
                DIM,
            )?;
        }
        let group_ids_dev = mapped_dev(self.group_router_host_ids)?;
        let group_w_dev = mapped_dev(self.group_router_host_weights)?;
        let router_slice = self.scratch.m_cap * TOPK;
        let nblocks = self.weights.blocks.len();
        for bi in 0..nblocks {
            let block = self.weights.blocks[bi].clone();
            self.imma_cache.set(None);
            let has_moe = matches!(block.ffn, FfnWeights::Moe(_));
            if has_moe {
                let moe = match &block.ffn {
                    FfnWeights::Moe(m) => m.clone(),
                    _ => unreachable!(),
                };
                let moe_idx = block.moe_index.unwrap_or(0);
                let w1_fmt =
                    ExpertFormat::from_u32(self.store.header().layers[moe_idx].format_w1)?;
                let mut chunk_ids: Vec<Vec<i32>> = Vec::with_capacity(g_len);
                let mut chunk_weights: Vec<Vec<f32>> = Vec::with_capacity(g_len);
                // Phase 1a: light router pre-pass for ALL chunks back-to-back.
                // Each chunk writes its router ids/weights into its OWN slice
                // of the group pinned buffer; ONE router_event sync covers the
                // whole MoE block. Keeping this pass light (wide read + gate +
                // router only) lets the host read all routes early and start
                // Phase-2 NVMe prep while the GPU runs Phase-1b dense trunk
                // work (attention/mixer/shared FFN) for the chunks.
                for c in 0..g_len {
                    let rows = rows_v[c];
                    let tok0 = tok_off[c];
                    let streams_c =
                        self.p(lay.group_streams) + (tok0 * 3 * DIM * 4) as u64;
                    let ids_dev_c =
                        group_ids_dev + (c * router_slice * 4) as u64;
                    let w_dev_c =
                        group_w_dev + (c * router_slice * 4) as u64;
                    // Keep each chunk's dual-norm outputs in already-allocated
                    // group scratch (exact same byte size: DIM*2 == LATENT*8)
                    // so Phase 1b never needs to recompute the dual read.
                    let x_attn_saved =
                        self.p(lay.group_shared_out) + (tok0 * DIM * 2) as u64;
                    let x_sc_saved =
                        self.p(lay.group_moe_z_acc_i64) + (tok0 * DIM * 2) as u64;
                    let r_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    self.gpu.wide_dual_read_f32(
                        streams_c,
                        block.attention.conn.read,
                        block.attention.norm_w,
                        moe.shortcut_read_logit,
                        moe.shortcut_pre_norm,
                        x_attn_saved,
                        x_sc_saved,
                        rows,
                        DIM,
                        1e-5,
                    )?;
                    self.gpu.bf16_linear(
                        moe.gate.w,
                        x_sc_saved,
                        self.p(lay.router_logits),
                        rows,
                        512,
                        DIM,
                        true,
                    )?;
                    self.gpu.router_select_from_logits(
                        self.p(lay.router_logits),
                        moe.router_biases,
                        self.expert_masks,
                        ids_dev_c,
                        w_dev_c,
                        self.scratch.counters(),
                        rows,
                        moe_idx as i32,
                        3.16,
                    )?;
                    if let Some(s) = r_start {
                        self.timers.end(Phase::RouterNorm, s, &self.gpu.compute);
                    }
                    if c + 1 == g_len {
                        self.router_event.record(&self.gpu.compute)?;
                    }
                }
                if self.prof.enabled {
                    let t = Instant::now();
                    self.router_event.synchronize()?;
                    self.prof.add(Phase::RouterHostWait, t.elapsed());
                } else {
                    self.router_event.synchronize()?;
                }
                for c in 0..g_len {
                    let start_elems = c * router_slice;
                    let n = rows_v[c] * TOPK;
                    let ids_h =
                        read_host_i32_at(self.group_router_host_ids, start_elems, n)?;
                    let ws_h =
                        read_host_f32_at(self.group_router_host_weights, start_elems, n)?;
                    chunk_ids.push(ids_h);
                    chunk_weights.push(ws_h);
                }
                // Phase 1b: per-chunk causal down/fwht + attention/mixer +
                // shared FFN, queued back-to-back on the compute stream.
                for c in 0..g_len {
                    let rows = rows_v[c];
                    let pos = chunks[c].start;
                    let tok0 = tok_off[c];
                    let streams_c =
                        self.p(lay.group_streams) + (tok0 * 3 * DIM * 4) as u64;
                    let x_attn_saved =
                        self.p(lay.group_shared_out) + (tok0 * DIM * 2) as u64;
                    let x_sc_saved =
                        self.p(lay.group_moe_z_acc_i64) + (tok0 * DIM * 2) as u64;
                    self.imma_cache.set(None);
                    let d_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    // Restore the chunk's attention-norm input into the single
                    // x_attn scratch used by the mixer; x_sc_saved is read
                    // directly by down_proj/fwht.
                    self.gpu.d2d(
                        self.p(lay.x_attn),
                        x_attn_saved,
                        rows * DIM * 2,
                        &self.gpu.compute,
                    )?;
                    self.int8_linear_opt(
                        moe.down.w,
                        moe.down.scale,
                        x_sc_saved,
                        self.p(lay.moe_z),
                        rows,
                        LATENT,
                        DIM,
                        false,
                    )?;
                    if w1_fmt != ExpertFormat::Mxfp4 {
                        let xrot_dst =
                            self.p(lay.group_moe_x_rot) + (tok0 * LATENT * 4) as u64;
                        self.gpu.fwht_256_vec(
                            self.p(lay.moe_z),
                            xrot_dst,
                            rows,
                            LATENT,
                        )?;
                    } else {
                        let xrot_dst =
                            self.p(lay.group_moe_x_rot) + (tok0 * LATENT * 2) as u64;
                        self.gpu.d2d(
                            xrot_dst,
                            self.p(lay.moe_z),
                            rows * LATENT * 2,
                            &self.gpu.compute,
                        )?;
                    }
                    match &block.mixer {
                        MixerWeights::Gdp(g) => {
                            self.forward_gdp(g, block.gdp_index.unwrap_or(0), rows, false)?;
                        }
                        MixerWeights::Dsa(d) => {
                            self.forward_dsa(d, block.dsa_index.unwrap_or(0), pos, rows)?;
                        }
                    }
                    let conn_a = block.attention.conn;
                    self.gpu.wide_write_f32(
                        streams_c,
                        conn_a.write,
                        conn_a.retention,
                        self.p(lay.trunk_out),
                        0,
                        streams_c,
                        rows,
                        DIM,
                        0.1,
                    )?;
                    let ffn = block.ffn_conn.unwrap();
                    self.gpu.wide_read_f32(
                        streams_c,
                        ffn.conn.read,
                        ffn.norm_w,
                        self.p(lay.x_ffn),
                        rows,
                        DIM,
                        1e-5,
                    )?;
                    self.int8_linear_opt(
                        moe.shared_w1.w,
                        moe.shared_w1.scale,
                        self.p(lay.x_ffn),
                        self.p(lay.moe_shared_h),
                        rows,
                        HIDDEN,
                        DIM,
                        false,
                    )?;
                    self.gpu
                        .clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
                    let shared_dst =
                        self.p(lay.group_shared_out) + (tok0 * DIM * 2) as u64;
                    self.int8_linear_opt(
                        moe.shared_w2.w,
                        moe.shared_w2.scale,
                        self.p(lay.moe_shared_h),
                        shared_dst,
                        rows,
                        DIM,
                        HIDDEN,
                        false,
                    )?;
                    if let Some(s) = d_start {
                        self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
                    }
                }
                // Phase 2: single unioned MoE pass over the entire group.
                self.prefill_moe_grouped_union(
                    moe_idx,
                    &chunk_ids,
                    &chunk_weights,
                    &rows_v,
                    &tok_off,
                    total_rows,
                )?;
                // Phase 3: per-chunk FFN finish + wide residual write.
                for c in 0..g_len {
                    let rows = rows_v[c];
                    let tok0 = tok_off[c];
                    let streams_c =
                        self.p(lay.group_streams) + (tok0 * 3 * DIM * 4) as u64;
                    self.imma_cache.set(None);
                    let d_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    let z_src =
                        self.p(lay.group_moe_z_acc) + (tok0 * LATENT * 4) as u64;
                    self.gpu.rms_norm_f32_to_bf16(
                        z_src,
                        moe.routed_norm,
                        self.p(lay.moe_z_norm),
                        rows,
                        LATENT,
                        1e-5,
                    )?;
                    self.int8_linear_opt(
                        moe.up.w,
                        moe.up.scale,
                        self.p(lay.moe_z_norm),
                        self.p(lay.moe_routed_out),
                        rows,
                        DIM,
                        LATENT,
                        false,
                    )?;
                    let conn = block.ffn_conn.unwrap().conn;
                    let shared_src =
                        self.p(lay.group_shared_out) + (tok0 * DIM * 2) as u64;
                    self.gpu.wide_write_f32(
                        streams_c,
                        conn.write,
                        conn.retention,
                        self.p(lay.moe_routed_out),
                        shared_src,
                        streams_c,
                        rows,
                        DIM,
                        0.1,
                    )?;
                    if let Some(s) = d_start {
                        self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
                    }
                }
            } else {
                // Non-MoE block: strict causal order per chunk.
                for c in 0..g_len {
                    let rows = rows_v[c];
                    let pos = chunks[c].start;
                    let tok0 = tok_off[c];
                    let streams_c =
                        self.p(lay.group_streams) + (tok0 * 3 * DIM * 4) as u64;
                    self.imma_cache.set(None);
                    let d_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    self.gpu.wide_read_f32(
                        streams_c,
                        block.attention.conn.read,
                        block.attention.norm_w,
                        self.p(lay.x_attn),
                        rows,
                        DIM,
                        1e-5,
                    )?;
                    match &block.mixer {
                        MixerWeights::Gdp(g) => {
                            self.forward_gdp(g, block.gdp_index.unwrap_or(0), rows, false)?;
                        }
                        MixerWeights::Dsa(d) => {
                            self.forward_dsa(d, block.dsa_index.unwrap_or(0), pos, rows)?;
                        }
                    }
                    let conn_a = block.attention.conn;
                    self.gpu.wide_write_f32(
                        streams_c,
                        conn_a.write,
                        conn_a.retention,
                        self.p(lay.trunk_out),
                        0,
                        streams_c,
                        rows,
                        DIM,
                        0.1,
                    )?;
                    if let FfnWeights::Dense(df) = &block.ffn {
                        let ffn = block.ffn_conn.unwrap();
                        self.gpu.wide_read_f32(
                            streams_c,
                            ffn.conn.read,
                            ffn.norm_w,
                            self.p(lay.x_ffn),
                            rows,
                            DIM,
                            1e-5,
                        )?;
                        self.dense_ffn(df, rows)?;
                        self.gpu.wide_write_f32(
                            streams_c,
                            ffn.conn.write,
                            ffn.conn.retention,
                            self.p(lay.trunk_out),
                            0,
                            streams_c,
                            rows,
                            DIM,
                            0.1,
                        )?;
                    }
                    if let Some(s) = d_start {
                        self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
                    }
                }
            }
            if self.prof.enabled {
                self.prof.sample_headroom();
            }
        }
        Ok(())
    }

    pub fn forward_main(
        &mut self,
        rows: usize,
        pos0: usize,
        save_gdp_snapshots: bool,
        logits_mode: LogitsMode,
    ) -> EResult<()> {
        if rows == 0 || rows > self.scratch.m_cap {
            return Err("forward_main rows out of range".into());
        }
        if self.prof.enabled {
            self.timers.reset();
        }
        let lay = self.scratch.layout;
        self.gpu.embed_to_streams_f32(self.p(lay.embed), self.p(lay.streams), rows, DIM)?;
        let router_ids_dev = mapped_dev(self.router_host_ids)?;
        let router_w_dev = mapped_dev(self.router_host_weights)?;
        let look_ids_dev = [
            mapped_dev(&self.look_host_ids[0])?,
            mapped_dev(&self.look_host_ids[1])?,
        ];
        let look_w_dev = [
            mapped_dev(&self.look_host_weights[0])?,
            mapped_dev(&self.look_host_weights[1])?,
        ];
        let nblocks = self.weights.blocks.len();
        for bi in 0..nblocks {
            let block = self.weights.blocks[bi].clone();
            // Invalidate cached quantized activation at block boundaries so
            // reuse only happens across consecutive projections reading the
            // same written buffer (GDP/DSA input tiles).
            self.imma_cache.set(None);
            let block_graph = if self.graphs.enabled && !self.cpu_lane {
                if rows == 1 && !save_gdp_snapshots && !self.short_verify {
                    self.graphs.blocks.get(bi).map(|b| &b.rows1)
                } else if rows == 4 && save_gdp_snapshots {
                    self.graphs.blocks.get(bi).and_then(|b| b.rows4.as_ref())
                } else {
                    None
                }
            } else {
                None
            };
            let has_moe = matches!(block.ffn, FfnWeights::Moe(_));
            let mut pending_opt: Option<PendingMoe> = None;
            let mut prefill_done = false;
            let mut moe_idx_opt: Option<usize> = None;
            let mut targets_saved = Targets::new();
            // ---- router / wide-read phase ----
            let r_start = if self.prof.enabled {
                self.timers.begin(&self.gpu.compute)
            } else {
                None
            };
            let router_graph = block_graph.and_then(|bg| bg.router_front.as_ref());
            if let Some(rf) = router_graph {
                rf.launch(&self.gpu.compute)?;
                self.router_event.record(&self.gpu.compute)?;
                if let Some(rp) = block_graph.and_then(|bg| bg.router_post.as_ref()) {
                    rp.launch(&self.gpu.compute)?;
                }
            } else {
                if has_moe {
                    let moe = match &block.ffn {
                        FfnWeights::Moe(m) => m.clone(),
                        _ => unreachable!(),
                    };
                    let moe_idx = block.moe_index.unwrap_or(0);
                    // Read the three wide-residual streams once for both norms.
                    self.gpu.wide_dual_read_f32(
                        self.p(lay.streams), block.attention.conn.read, block.attention.norm_w,
                        moe.shortcut_read_logit, moe.shortcut_pre_norm,
                        self.p(lay.x_attn), self.p(lay.x_sc), rows, DIM, 1e-5,
                    )?;
                    self.gpu.bf16_linear(
                        moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits),
                        rows, 512, DIM, true,
                    )?;
                    self.gpu.router_select_from_logits(
                        self.p(lay.router_logits), moe.router_biases, self.expert_masks,
                        router_ids_dev, router_w_dev, self.scratch.counters(),
                        rows, moe_idx as i32, 3.16,
                    )?;
                    self.router_event.record(&self.gpu.compute)?;
                    self.int8_linear_opt(
                        moe.down.w, moe.down.scale, self.p(lay.x_sc), self.p(lay.moe_z),
                        rows, LATENT, DIM, false,
                    )?;
                    let w1_fmt = ExpertFormat::from_u32(self.store.header().layers[moe_idx].format_w1)?;
                    if w1_fmt != ExpertFormat::Mxfp4 {
                        self.gpu.fwht_256_vec(
                            self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT,
                        )?;
                    }
                    if self.cpu_lane {
                        self.down_event.record(&self.gpu.compute)?;
                    }
                } else {
                    self.gpu.wide_read_f32(
                        self.p(lay.streams), block.attention.conn.read, block.attention.norm_w,
                        self.p(lay.x_attn), rows, DIM, 1e-5,
                    )?;
                }
            }
            if has_moe {
                let moe_idx = block.moe_index.unwrap_or(0);
                moe_idx_opt = Some(moe_idx);
                let targets = self.future_targets(block.block_index);
                targets_saved = targets.clone();
                let mut any_look = false;
                for (d, t) in targets.iter().enumerate().take(1) {
                    self.gpu.wide_read_f32(
                        self.p(lay.streams), t.read_logit, t.pre_norm,
                        self.p(lay.look_x), rows, DIM, 1e-5,
                    )?;
                    self.gpu.bf16_linear(
                        t.gate_w, self.p(lay.look_x), self.p(lay.router_logits),
                        rows, 512, DIM, true,
                    )?;
                    self.gpu.router_select_from_logits(
                        self.p(lay.router_logits), t.biases, self.expert_masks,
                        look_ids_dev[d], look_w_dev[d], 0,
                        rows, t.moe_idx as i32, 3.16,
                    )?;
                    any_look = true;
                }
                if any_look {
                    self.lookahead_event.record(&self.gpu.compute)?;
                }
            }
            if let Some(s) = r_start {
                self.timers.end(Phase::RouterNorm, s, &self.gpu.compute);
            }

            // ---- dense trunk / mixer + shared or dense FFN ----
            let d_start = if self.prof.enabled {
                self.timers.begin(&self.gpu.compute)
            } else {
                None
            };
            if let Some(bg) = block_graph {
                match &block.mixer {
                    MixerWeights::Gdp(_) => {
                        if let Some(core) = bg.core.as_ref() {
                            core.launch(&self.gpu.compute)?;
                        } else {
                            return Err("graph core missing for GDP block".into());
                        }
                    }
                    MixerWeights::Dsa(d) => {
                        self.forward_dsa(d, block.dsa_index.unwrap_or(0), pos0, rows)?;
                        if let Some(core) = bg.core.as_ref() {
                            core.launch(&self.gpu.compute)?;
                        } else {
                            return Err("graph core missing for DSA block".into());
                        }
                    }
                }
            } else {
                match &block.mixer {
                    MixerWeights::Gdp(g) => {
                        self.forward_gdp(g, block.gdp_index.unwrap_or(0), rows, save_gdp_snapshots)?;
                    }
                    MixerWeights::Dsa(d) => {
                        self.forward_dsa(d, block.dsa_index.unwrap_or(0), pos0, rows)?;
                    }
                }
                let conn_a = block.attention.conn;
                self.gpu.wide_write_f32(
                    self.p(lay.streams), conn_a.write, conn_a.retention,
                    self.p(lay.trunk_out), 0, self.p(lay.streams), rows, DIM, 0.1,
                )?;
                match &block.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense(df) => {
                        let ffn = block.ffn_conn.unwrap();
                        self.gpu.wide_read_f32(
                            self.p(lay.streams), ffn.conn.read, ffn.norm_w,
                            self.p(lay.x_ffn), rows, DIM, 1e-5,
                        )?;
                        self.dense_ffn(df, rows)?;
                        self.gpu.wide_write_f32(
                            self.p(lay.streams), ffn.conn.write, ffn.conn.retention,
                            self.p(lay.trunk_out), 0, self.p(lay.streams), rows, DIM, 0.1,
                        )?;
                    }
                    FfnWeights::Moe(moe) => {
                        let ffn = block.ffn_conn.unwrap();
                        self.gpu.wide_read_f32(
                            self.p(lay.streams), ffn.conn.read, ffn.norm_w,
                            self.p(lay.x_ffn), rows, DIM, 1e-5,
                        )?;
                        self.int8_linear_opt(
                            moe.shared_w1.w, moe.shared_w1.scale, self.p(lay.x_ffn),
                            self.p(lay.moe_shared_h), rows, HIDDEN, DIM, false,
                        )?;
                        self.gpu.clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
                        self.int8_linear_opt(
                            moe.shared_w2.w, moe.shared_w2.scale, self.p(lay.moe_shared_h),
                            self.p(lay.moe_shared_out), rows, DIM, HIDDEN, false,
                        )?;
                    }
                }
            }
            if let Some(s) = d_start {
                self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
            }

            // Host router read + expert classification/NVMe submission happen
            // AFTER the block's attention + shared expert have been queued, so
            // the GPU executes them while the host wakes on router_event.
            if let Some(moe_idx) = moe_idx_opt {
                if self.prof.enabled {
                    let t = Instant::now();
                    self.router_event.synchronize()?;
                    self.prof.add(Phase::RouterHostWait, t.elapsed());
                } else {
                    self.router_event.synchronize()?;
                }
                let ids_h = read_host_i32(&self.router_host_ids, rows * TOPK)?;
                let weights_h = read_host_f32(&self.router_host_weights, rows * TOPK)?;
                if rows > 8 && !self.cpu_lane {
                    if let FfnWeights::Moe(moe) = &block.ffn {
                        self.prefill_moe_grouped(&block, moe, moe_idx, &ids_h, &weights_h, rows)?;
                        prefill_done = true;
                    }
                }
                if !prefill_done {
                    pending_opt = Some(self.prepare_and_submit_moe(
                        moe_idx, &ids_h, &weights_h, &targets_saved, rows,
                    )?);
                }
            }

            // ---- MoE store waits + expert compute + wide FFN write ----
            if !prefill_done {
            if let (Some(mut pending), FfnWeights::Moe(moe)) = (pending_opt, &block.ffn) {
                let moe_c = moe.clone();
                if pending.cpu_lane {
                    self.finish_moe(&mut pending, rows)?;
                    let v_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    self.moe_experts_compute_hybrid(&block, &moe_c, &mut pending, rows)?;
                    if let Some(s) = v_start {
                        self.timers.end(Phase::VramMoe, s, &self.gpu.compute);
                    }
                } else {
                    // Launch ALL pure-VRAM hot experts on compute_stream BEFORE
                    // host waits for NVMe/DMA so they overlap the io_uring wait.
                    if pending.hot_counts.iter().any(|&c| c > 0) {
                        let v_hot = if self.prof.enabled {
                            self.timers.begin(&self.gpu.compute)
                        } else {
                            None
                        };
                        self.launch_hot_moe(block.moe_index.unwrap_or(0), &pending, rows)?;
                        if let Some(s) = v_hot {
                            self.timers.end(Phase::VramMoe, s, &self.gpu.compute);
                        }
                    }
                    // Lookahead (k=1, capped) uses leftover QD while hot MoE runs.
                    self.submit_lookahead(&mut pending)?;
                    self.finish_moe(&mut pending, rows)?;
                    let v_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    self.moe_experts_compute_gpu(&block, &moe_c, &pending, rows)?;
                    if let Some(s) = v_start {
                        self.timers.end(Phase::VramMoe, s, &self.gpu.compute);
                    }
                }
            }
            }
            if self.prof.enabled {
                self.prof.sample_headroom();
            }
        }

        let o_start = if self.prof.enabled {
            self.timers.begin(&self.gpu.compute)
        } else {
            None
        };
        let ro = self.weights.readout;
        self.gpu.wide_read_f32(
            self.p(lay.streams), ro.conn.read, ro.norm_w,
            self.p(lay.h_final), rows, DIM, 1e-5,
        )?;
        self.compute_logits(rows, logits_mode)?;
        if let Some(s) = o_start {
            self.timers.end(Phase::DenseTrunk, s, &self.gpu.compute);
        }
        Ok(())
    }

    /// MTP single-layer forward over `rows` tokens paired with `h_in`.
    pub(crate) fn forward_mtp(
        &mut self,
        rows: usize,
        mtp_pos0: usize,
        tokens: &[u32],
        h_in: u64,
        compute_logits: bool,
        logits_only: bool,
        shortlist: Option<&crate::DraftShortlist>,
    ) -> EResult<()> {
        if rows == 0 || rows > self.scratch.m_cap || tokens.len() != rows {
            return Err("forward_mtp bad rows/tokens".into());
        }
        let lay = self.scratch.layout;
        let mtp = self.weights.mtp.clone();
        self.weights
            .gather_embed(self.gpu, tokens, self.p(lay.embed), &self.gpu.compute)?;
        let use_graph = self.graphs.enabled
            && rows == 1
            && h_in == self.p(lay.mtp_h_in)
            && !self.cpu_lane
            && shortlist.is_none()
            && self.graphs.mtp.is_some();
        if use_graph {
            let g = self.graphs.mtp.as_ref().unwrap();
            g.front.launch(&self.gpu.compute)?;
            self.router_event.record(&self.gpu.compute)?;
            g.mid.launch(&self.gpu.compute)?;
            self.router_event.synchronize()?;
            let ids_h = read_host_i32(self.router_host_ids, TOPK)?;
            let weights_h = read_host_f32(self.router_host_weights, TOPK)?;
            let mut rec_addrs = [0u64; TOPK];
            let mut h_addrs = [0u64; TOPK];
            let hrot = self.p(lay.moe_h_rot);
            for idx in 0..TOPK {
                let e = ids_h[idx];
                if e < 0 || e as usize >= 512 {
                    return Err(format!("MTP router invalid expert {e}").into());
                }
                rec_addrs[idx] = self.weights.mtp_record_ptr(e as usize)?;
                h_addrs[idx] = hrot + (idx * HIDDEN * 4) as u64;
            }
            self.upload_u64s(self.p(lay.moe_record_addrs), &rec_addrs)?;
            self.upload_u64s(self.p(lay.moe_h_addrs), &h_addrs)?;
            self.upload_f32s(self.p(lay.moe_weights_dev), &weights_h)?;
            self.forward_dsa(&mtp.dsa, crate::state::DSA_MTP_LAYER, mtp_pos0, 1)?;
            g.tail_a.launch(&self.gpu.compute)?;
            if compute_logits {
                if logits_only {
                    g.tail_b_logits_only.launch(&self.gpu.compute)?;
                } else {
                    g.tail_b_logits.launch(&self.gpu.compute)?;
                    *self.mtp_argmax_done = true;
                }
            } else {
                g.tail_b_nologits.launch(&self.gpu.compute)?;
            }
            return Ok(());
        }
        self.gpu.mtp_embed_concat_norm(
            self.p(lay.embed), h_in, mtp.mtp_norm_e, mtp.mtp_norm_h,
            self.p(lay.mtp_concat), rows, DIM, 1e-5,
        )?;
        self.int8_linear_opt(
            mtp.mtp_linear.w, mtp.mtp_linear.scale, self.p(lay.mtp_concat),
            self.p(lay.mtp_h0), rows, DIM, 2 * DIM, false,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h0), mtp.attention_norm, self.p(lay.x_attn), rows, DIM, 1e-5,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h0), mtp.shortcut_pre_norm, self.p(lay.x_sc), rows, DIM, 1e-5,
        )?;
        let moe = &mtp.moe;
        let router_ids_dev = mapped_dev(self.router_host_ids)?;
        let router_w_dev = mapped_dev(self.router_host_weights)?;
        self.gpu.bf16_linear(
            moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits), rows, 512, DIM, true,
        )?;
        self.gpu.router_select_from_logits(
            self.p(lay.router_logits), moe.router_biases, self.expert_masks,
            router_ids_dev, router_w_dev, 0, rows, -1, 3.16,
        )?;
        self.router_event.record(&self.gpu.compute)?;
        self.int8_linear_opt(
            moe.down.w, moe.down.scale, self.p(lay.x_sc), self.p(lay.moe_z),
            rows, LATENT, DIM, false,
        )?;
        self.gpu.fwht_256_vec(self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT)?;
        self.router_event.synchronize()?;
        let ids_h = read_host_i32(self.router_host_ids, rows * TOPK)?;
        let weights_h = read_host_f32(self.router_host_weights, rows * TOPK)?;
        let mut rec_addrs = Routes::from_elem(0u64, rows * TOPK);
        let mut h_addrs = Routes::from_elem(0u64, rows * TOPK);
        let hrot = self.p(lay.moe_h_rot);
        for idx in 0..rows * TOPK {
            let e = ids_h[idx];
            if e < 0 || e as usize >= 512 {
                return Err(format!("MTP router invalid expert {e}").into());
            }
            rec_addrs[idx] = self.weights.mtp_record_ptr(e as usize)?;
            h_addrs[idx] = hrot + (idx * HIDDEN * 4) as u64;
        }
        self.upload_u64s(self.p(lay.moe_record_addrs), &rec_addrs)?;
        self.upload_u64s(self.p(lay.moe_h_addrs), &h_addrs)?;
        self.upload_f32s(self.p(lay.moe_weights_dev), &weights_h)?;
        self.forward_dsa(&mtp.dsa, crate::state::DSA_MTP_LAYER, mtp_pos0, rows)?;
        self.gpu.vec_add_bf16(
            self.p(lay.mtp_h0), self.p(lay.trunk_out), self.p(lay.mtp_h1), rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h1), mtp.ffn_norm, self.p(lay.x_ffn), rows, DIM, 1e-5,
        )?;
        self.int8_linear_opt(
            moe.shared_w1.w, moe.shared_w1.scale, self.p(lay.x_ffn),
            self.p(lay.moe_shared_h), rows, HIDDEN, DIM, false,
        )?;
        self.gpu.clamped_relu2_inplace(self.p(lay.moe_shared_h), rows * HIDDEN)?;
        self.int8_linear_opt(
            moe.shared_w2.w, moe.shared_w2.scale, self.p(lay.moe_shared_h),
            self.p(lay.moe_shared_out), rows, DIM, HIDDEN, false,
        )?;
        let rec = self.p(lay.moe_record_addrs);
        let wdev = self.p(lay.moe_weights_dev);
        // moe_h_rot is BF16-sized (40 MiB); MTP's F32 non-batched MoE path
        // processes at most 16 rows (2.6 MiB) per chunk so it stays in-bounds
        // while preserving per-row results and cache order exactly.
        let z_slots = self.p(lay.moe_z_out);
        for base in (0..rows).step_by(16) {
            let cr = (rows - base).min(16);
            let mut chunk_h = SmallVec::<[u64; 16 * TOPK]>::new();
            for idx in 0..cr * TOPK {
                chunk_h.push(hrot + (idx * HIDDEN * 4) as u64);
            }
            self.upload_u64s(self.p(lay.moe_h_addrs), &chunk_h)?;
            let haddrs = self.p(lay.moe_h_addrs);
            self.gpu.w1_absvq8d256_multi(
                self.p(lay.moe_z_rot) + (base * LATENT * 4) as u64,
                rec + (base * TOPK * 8) as u64,
                hrot,
                cr,
                TOPK,
            )?;
            for m in 0..cr {
                self.gpu.w2_absvq8d16_multi(
                    haddrs + (m * TOPK * 8) as u64,
                    rec + ((base + m) * TOPK * 8) as u64,
                    wdev + ((base + m) * TOPK * 4) as u64,
                    TOPK,
                    MTP_W2_WEIGHT_OFF,
                    MTP_W2_SCALE_OFF,
                    z_slots + ((base + m) * LATENT * 4) as u64,
                    false,
                )?;
            }
        }
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.int8_linear_opt(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
        )?;
        self.gpu.vec_add3_bf16(
            self.p(lay.mtp_h1), self.p(lay.moe_routed_out), self.p(lay.moe_shared_out),
            self.p(lay.mtp_h2), rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h2), mtp.mtp_norm, self.p(lay.mtp_h_out), rows, DIM, 1e-5,
        )?;
        if compute_logits {
            let h_last = self.p(lay.mtp_h_out) + ((rows - 1) * DIM * 2) as u64;
            if let Some(short) = shortlist {
                return self.gpu.indexed_head(
                    self.weights.output.w, self.weights.output.scale, h_last,
                    self.p(lay.logits), short.ids.len(), short.device_ids.ptr(),
                );
            }
            self.gpu.int8_linear(
                self.weights.output.w, self.weights.output.scale, h_last,
                self.p(lay.logits), 1, VOCAB, DIM, true,
            )?;
        }
        Ok(())
    }
}
