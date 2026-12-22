//! Exact 40-block main forward, GDP/DSA helpers, two-class MoE scheduling,
//! mapped-host router readback, continuous-QD NVMe waves, CPU hybrid lane, and MTP.

use crate::cache::{CacheStats, HotCache, RamPins, RECORD_SIZE_MXFP4};
use crate::graphs::EngineGraphs;
use crate::ops::{DecodeRoutes, EngineOps, EResult, Gpu, DECODE_ROWS};
use crate::profiler::{GpuTimers, Phase, Profiler};
use crate::scratch::{
    Scratch, DIM, HIDDEN, LATENT, LOGIT_ROWS, PREFILL_FIFO_WAVES, PREFILL_READ_WAVES,
    PREFILL_WAVE_SLOTS, PROJECTION_CHUNKS, TOPK, VOCAB,
};
use crate::staging::{GroupEntry, GroupWave, PrefillGroup, PrefillStaging, WaveBatch};
use crate::state::{StateManager, MAX_VERIFY};
use crate::weights::{
    BlockWeights, DenseFfn, DsaWeights, FfnWeights, GdpWeights, Int8Linear, MixerWeights,
    ModelWeights, MoeWeights,
};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{Event, PinnedBuf};
use nemochonk_model::codebooks::bf16_to_f32;
use nemochonk_model::config::ExpertFormat;
use nemochonk_store::cpu_lane::{CpuExpertJob, CpuExpertTask, ExpertLayout, MAX_CPU_EXPERT_TOKENS};
use nemochonk_store::{
    execute_cpu_experts_multi, start_cpu_experts_async, ExpertState, ExpertStore,
};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::sync::LazyLock;
use smallvec::SmallVec;
use std::time::Instant;

/// Adaptive preemption backoff: if host CPU contention (e.g. background build)
/// stalls `CpuExpertJob::finish()` beyond 1.2 ms twice in a row, skip hybrid
/// CPU for 64 layers so decode never collapses under background CPU load.
static CPU_HYBRID_BACKOFF: AtomicU32 = AtomicU32::new(0);
static CPU_HYBRID_SLOW_STREAK: AtomicU32 = AtomicU32::new(0);

/// Fraction (0..=100) of unique transient RAM-hit experts executed on the
/// CPU simultaneously with PCIe Gen5 H2D -> GPU during decode.
/// Set `NEMOCHONK_CPU_SPLIT=0` to force GPU-only decode for A/B testing.
fn hybrid_cpu_pct() -> usize {
    static PCT: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("NEMOCHONK_CPU_SPLIT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.min(100))
            .unwrap_or(45)
    });
    *PCT
}

/// Minimum RAM experts kept on GPU per layer to saturate the free PCIe H2D
/// shadow behind attention + shared_ffn + hot_w1 (~180 us ≈ 5 experts).
/// Only excess RAM experts beyond this shadow are split onto the CPU lane so
/// CPU never introduces a GPU bubble on light layers.
fn hybrid_cpu_shadow() -> usize {
    static SHADOW: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("NEMOCHONK_CPU_SHADOW")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(5)
    });
    *SHADOW
}

/// Minimum VRAM+RAM residency percentage (`0..=100`) before enabling the
/// simultaneous hybrid CPU lane. Below ~62% residency (NVMe-bound configs),
/// sparse RAM-only layers cause repeated worker wakeups and contend with NVMe.
fn hybrid_cpu_min_cov() -> usize {
    static COV: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("NEMOCHONK_CPU_MIN_COV")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.min(100))
            .unwrap_or(62)
    });
    *COV
}

fn dynamic_k_min() -> usize {
    static V: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("NEMOCHONK_DYNAMIC_KMIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, TOPK))
            .unwrap_or(4)
    });
    *V
}

fn dynamic_min_rank() -> usize {
    static V: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("NEMOCHONK_DYNAMIC_MIN_RANK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.min(TOPK))
            .unwrap_or(1)
    });
    *V
}

fn dynamic_max_drop_mass() -> f32 {
    static V: LazyLock<f32> = LazyLock::new(|| {
        std::env::var("NEMOCHONK_DYNAMIC_MAX_DROP_MASS")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
            .unwrap_or(0.65)
    });
    *V
}

/// Opt-in calibrated cache-aware dynamic Top-K routing for decode (`--dynamic-topk`).
///
/// 1. For each token, considers `NvmeOnly` experts at rank `>= min_rank` in ascending
///    weight order, dropping a slot when `kept > k_min`, its normalized probability share
///    `w / orig_sum < threshold`, and cumulative dropped mass stays `<= max_drop_mass`.
/// 2. Free-piggyback pass: if another token in the same decode batch still requires an
///    `NvmeOnly` expert, restore it for all tokens in the batch (zero extra NVMe I/O!).
/// 3. Exact mass-preserving renormalization: rescales kept weights of each pruned token
///    so `sum(eff_weights[m]) == sum(weights_h[m])`.
pub(crate) fn apply_dynamic_topk_routing<F>(
    rows: usize,
    ids_h: &[i32],
    weights_h: &[f32],
    threshold: f32,
    k_min: usize,
    min_rank: usize,
    max_drop_mass: f32,
    is_resident: F,
) -> (Routes<bool>, Routes<f32>, u64, f64, u64)
where
    F: Fn(usize) -> bool,
{
    let n = rows * TOPK;
    let mut keep: Routes<bool> = smallvec::smallvec![true; n];
    let mut eff_weights: Routes<f32> = weights_h.iter().copied().collect();
    if threshold <= 0.0 || k_min >= TOPK || min_rank >= TOPK || max_drop_mass <= 0.0 {
        return (keep, eff_weights, 0, 0.0, 0);
    }

    // Pass 1: candidate drop of low-weight NVMe-miss tail slots per token.
    let mut resident_flags = [false; DECODE_ROWS * TOPK];
    for (idx, &e_i) in ids_h.iter().enumerate() {
        resident_flags[idx] = is_resident(e_i as usize);
    }
    for m in 0..rows {
        let base = m * TOPK;
        let orig_sum: f32 = weights_h[base..base + TOPK].iter().sum();
        if orig_sum <= 0.0 {
            continue;
        }
        let mut cands = SmallVec::<[(usize, f32); TOPK]>::new();
        for r in min_rank..TOPK {
            let idx = base + r;
            if !resident_flags[idx] {
                cands.push((idx, weights_h[idx]));
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let mut kept = TOPK;
        let mut dropped_mass = 0.0f32;
        for (idx, w) in cands {
            if kept <= k_min {
                break;
            }
            let share = w / orig_sum;
            if share < threshold && dropped_mass + share <= max_drop_mass {
                keep[idx] = false;
                kept -= 1;
                dropped_mass += share;
            }
        }
    }

    // Pass 2: free piggyback — un-drop any NVMe expert already fetched by another token.
    let mut fetched_nvme = [0u64; 8];
    for idx in 0..n {
        if keep[idx] && !resident_flags[idx] {
            let e = ids_h[idx] as usize;
            fetched_nvme[e >> 6] |= 1u64 << (e & 63);
        }
    }
    for idx in 0..n {
        if !keep[idx] {
            let e = ids_h[idx] as usize;
            if (fetched_nvme[e >> 6] >> (e & 63)) & 1 != 0 {
                keep[idx] = true;
            }
        }
    }

    // Pass 3: exact mass-preserving renormalization per token.
    let mut dropped_count = 0u64;
    let mut dropped_mass_sum = 0.0f64;
    let mut pruned_tokens = 0u64;
    for m in 0..rows {
        let base = m * TOPK;
        let orig_sum: f32 = weights_h[base..base + TOPK].iter().sum();
        let mut kept_sum = 0.0f32;
        let mut tok_dropped = 0u64;
        for r in 0..TOPK {
            let idx = base + r;
            if keep[idx] {
                kept_sum += weights_h[idx];
            } else {
                tok_dropped += 1;
                eff_weights[idx] = 0.0;
            }
        }
        if tok_dropped > 0 && kept_sum > 0.0 {
            let scale = orig_sum / kept_sum;
            for r in 0..TOPK {
                let idx = base + r;
                if keep[idx] {
                    eff_weights[idx] = weights_h[idx] * scale;
                }
            }
            dropped_count += tok_dropped;
            dropped_mass_sum += ((orig_sum - kept_sum) / orig_sum).max(0.0) as f64;
            pruned_tokens += 1;
        }
    }
    (keep, eff_weights, dropped_count, dropped_mass_sum, pruned_tokens)
}

mod streamed;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastRow,
    AllRows { greedy: bool },
}

/// Packed tree topology for M <= 8 lossless tree-structured verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeSpec {
    pub parent_packed: u32,
    pub mask_packed: u64,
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
struct HybridCpuTask {
    ram_slot: u32,
    tokens: [(u8, f32); MAX_CPU_EXPERT_TOKENS],
    count: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GroupChunkSpec {
    pub start: usize,
    pub rows: usize,
    pub is_last_prompt: bool,
}

#[derive(Clone, Copy)]
struct UnionBuffers {
    rot: u64,
    acc: u64,
    z: u64,
    h: u64,
    slots: u64,
    packed: bool,
    s8: bool,
}

struct GroupPlan<'a> {
    buffers: UnionBuffers,
    layer: usize,
    class: usize,
    rec_len: usize,
    w1_fmt: ExpertFormat,
    w1_scale: u64,
    w2_weight: u64,
    w2_scale: u64,
    buckets: &'a [Vec<GroupEntry>],
    hot: Vec<GroupWave>,
    ram: Vec<GroupWave>,
    nvme: Vec<GroupWave>,
}

/// Each input slot occurs once in its expert's bucket. Only the first group
/// in a wave can continue a bucket; no host-side inverse permutation is needed
/// for the order-independent Q39.24 sum.
fn build_group_waves(
    experts: &[u32],
    buckets: &[Vec<GroupEntry>],
    capacity: usize,
) -> Vec<GroupWave> {
    let mut waves = Vec::with_capacity(experts.len().div_ceil(PREFILL_WAVE_SLOTS));
    let mut wave = GroupWave::default();
    for &expert in experts {
        let n = buckets[expert as usize].len();
        // Don't split a record across two DMAs just to fill the last
        // few rows. Only a bucket larger than a whole bank needs splitting.
        if wave.nslots != 0 && wave.nslots + n > capacity {
            waves.push(std::mem::take(&mut wave));
        }
        let mut pos = 0;
        while pos < n {
            if wave.groups.len() == PREFILL_WAVE_SLOTS || wave.nslots == capacity {
                waves.push(std::mem::take(&mut wave));
            }
            if wave.nslots == 0 {
                wave.first_skip = pos;
            }
            let len = (n - pos).min(capacity - wave.nslots);
            wave.groups.push(PrefillGroup { expert, off: wave.nslots, len });
            wave.nslots += len;
            pos += len;
        }
    }
    if wave.nslots != 0 {
        waves.push(wave);
    }
    waves
}

/// Preserve the original dispatch for short tails. W8A8 reduces independent
/// 128-column groups in the same order for a given activation format. W8A16 can
/// split K across warps for short grids; only merge complete 256-row multiples.
fn projection_spans(chunks: &[GroupChunkSpec], imma: bool) -> SmallVec<[(usize, usize); 16]> {
    let mut spans = SmallVec::new();
    let mut offset = 0;
    let mut pending = chunks;
    while let Some(first) = pending.first() {
        let count = pending.iter().take(PROJECTION_CHUNKS)
            .take_while(|c| if imma {
                c.rows >= 32 && (c.rows == first.rows || first.rows < 256)
            } else { c.rows % 256 == 0 })
            .count();
        let n = count.max(1);
        let rows = if n == 1 { first.rows } else { pending[..n].iter().map(|c| c.rows).sum() };
        spans.push((offset, rows));
        offset += rows;
        pending = &pending[n..];
    }
    spans
}

const PREFILL_PIN_RESERVE: usize = PREFILL_READ_WAVES * PREFILL_WAVE_SLOTS;

/// One ordered NVMe queue per layer, shared by chunk and union prefill.
struct PrefillReads<'a, W> {
    layer: usize,
    rec_len: usize,
    waves: &'a [W],
    next: usize,
    seen: HashSet<u32>,
}

/// Bounded per-layer RAM pin set for prefill. Keeps at least
/// `PREFILL_PIN_RESERVE` RAM slots unpinned for in-flight NVMe reads so a
/// small class (e.g. class-1 MXFP4 with ~312 slots) can never deadlock.
struct LayerPins {
    class: usize,
    budget: usize,
    owned: HashSet<u32>,
}

impl LayerPins {
    fn new(class: usize, ram_slots: usize) -> Self {
        Self {
            class,
            budget: ram_slots.saturating_sub(PREFILL_PIN_RESERVE),
            owned: HashSet::new(),
        }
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
        Ok(true)
    }

    /// Remove ownership of a pinned slot without unpinning it (ownership is
    /// transferred to the stage buffer's RamPins batch).
    fn disown_take(&mut self, slot: u32) -> bool {
        self.owned.remove(&slot)
    }

    fn release_all(&mut self, store: &mut ExpertStore) -> EResult<()> {
        for slot in self.owned.drain() {
            store.unpin_ram_slot(self.class, slot)?;
        }
        Ok(())
    }
}

// Inline the full GPU decode block; larger hybrid CPU batches may spill.
type Routes<T> = SmallVec<[T; DECODE_ROWS * TOPK]>;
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
    // Simultaneous decode GPU + 24-core CPU split for transient RAM-hit experts.
    cpu_hybrid: Routes<HybridCpuTask>,
    cpu_z_absvq: bool,
    // GPU W1 schedule: resident, staged from RAM, then fetched from NVMe.
    // A repeated expert needs one copy but a distinct output for each token.
    ram_copies: Routes<(u64, usize, u32)>,
    hot_end: usize,
    ram_end: usize,
    gpu_end: usize,
    routes: DecodeRoutes,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillMath {
    Exact,
    // Use the same projection, recurrence, attention and MoE reductions for
    // any partition of an exact session (including single-token resumes).
    Stable,
    // MTP can project K,V alone, then run the last query and FFN as a
    // singleton. Their activation scales must not depend on those shapes.
    G128,
    Fast,
}

impl PrefillMath {
    pub(crate) fn main(imma: bool) -> Self {
        if imma { Self::Fast } else { Self::Exact }
    }

    pub(crate) fn mtp(imma: bool) -> Self {
        if imma { Self::G128 } else { Self::Exact }
    }

    fn projection_batch(self, rows: usize) -> usize {
        // Only the dispatch hint changes: GEMM still reads/writes exactly M.
        if self == Self::Stable { rows.max(DECODE_ROWS + 1) } else { rows }
    }

    fn imma(self) -> bool {
        matches!(self, Self::G128 | Self::Fast)
    }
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
    pub dynamic_topk: bool,
    pub nvme_tail_threshold: f32,
    pub expert_masks: u64,
    pub router_host_ids: &'a PinnedBuf,
    pub router_host_weights: &'a PinnedBuf,
    pub group_router_host_ids: &'a PinnedBuf,
    pub group_router_host_weights: &'a PinnedBuf,
    pub look_host_ids: &'a [PinnedBuf; 2],
    pub look_host_weights: &'a [PinnedBuf; 2],
    pub graphs: &'a EngineGraphs,
    pub mtp_argmax_done: &'a mut bool,
    pub(crate) math: PrefillMath,
    pub(crate) capture: Option<&'a crate::prefix_cache::TailCapture>,
    /// Multi-chunk prefill uses Q39.24 fixed-point combine in the chunk-major
    /// path too, making G=1 and grouped G>1 bit-identical.
    pub prefill_q39_combine: bool,
    // Match the four-row greedy verifier's projection and attention reductions
    // even when only the committed token survives the draft gate.
    pub(crate) short_verify: bool,
    pub(crate) tree: Option<TreeSpec>,
    pub(crate) imma_cache: Cell<Option<(u64, usize, usize, bool)>>,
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

fn read_host_f32(buf: &PinnedBuf, n: usize) -> EResult<Routes<f32>> {
    let bytes = buf.as_slice().get(..n * 4).ok_or("router weight overflow")?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

impl<'a> ForwardCtx<'a> {
    #[inline]
    fn p(&self, off: u64) -> u64 {
        self.scratch.p(off)
    }

    fn s8_group(&self, rows: usize) -> bool {
        // Reserve byte activations for high-throughput groups. Narrow logical
        // chunks keep the same precision even if grouped into a large launch.
        // Saliency requires the reference per-slot values before reduction.
        self.math == PrefillMath::Fast && !self.prof.collect_saliency && self.scratch.m_cap >= 256
            && rows >= 1024
    }

    // The three-stage 128x128 CTA needs aligned weights, K/128 divisible
    // by three, and enough work to hide staging. Keep g128 on narrow shapes.
    fn row_imma(&self, m: usize, n: usize, k: usize) -> bool {
        self.math == PrefillMath::Fast && self.scratch.m_cap >= 256 && m >= 256
            && n >= 1536 && k >= DIM && m % 128 == 0 && n % 128 == 0 && k % 384 == 0
    }

    /// Batch complete channel tiles for Q/K/V and the optional GDP gate.
    /// Short greedy verification must use the four-token reduction order.
    fn attention_projections(
        &self, x: u64, rows: usize, projections: &[(Int8Linear, u64)],
    ) -> EResult<()> {
        if self.math != PrefillMath::Stable && (1..=8).contains(&rows) && x & 31 == 0
            && projections.iter().all(|(w, _)| {
                w.k == DIM && w.n < 16384 && w.n % 16 == 0 && w.w & 15 == 0
            })
        {
            return self.gpu.attention_decode(x, rows, self.short_verify || rows >= 4, projections);
        }
        // At least a full 64x128 wave. A catch-up pass may request K,V
        // without Q; never project a skipped head or change decode arithmetic.
        let mut rest = projections;
        if self.math.imma() && rows >= 64 && rows % 64 == 0 && projections.len() >= 3 {
            let qkv = &projections[..3];
            let n = qkv.iter().map(|(w, _)| w.n).sum();
            let contiguous = qkv.windows(2).all(|pair| {
                let (a, b) = (pair[0].0, pair[1].0);
                b.w == a.w + (a.n * DIM) as u64 && b.scale == a.scale + (a.n * 4) as u64
            });
            if contiguous && qkv.iter().all(|(w, _)| w.k == DIM && w.n % 128 == 0)
                && Gpu::wide_imma(rows, n, DIM)
            {
                let row = self.row_imma(rows, n, DIM);
                let (q, s) = self.imma_input(x, rows, DIM, row)?;
                self.gpu.qkv_imma(qkv, q, s, rows, row)?;
                rest = &projections[3..];
            }
        }
        for &(w, out) in rest {
            self.int8_linear_opt(w.w, w.scale, x, out, rows, w.n, w.k, false)?;
        }
        Ok(())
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
        self.int8_linear_batch(w, scale, x, out, rows, n, k, out_f32, rows)
    }

    // The MTP tail can shrink M to one. Preserve the original GEMV, HMMA
    // or quantized IMMA arithmetic, including split-K on four-row verify.
    fn int8_linear_batch(
        &self,
        w: u64,
        scale: u64,
        x: u64,
        out: u64,
        rows: usize,
        n: usize,
        k: usize,
        out_f32: bool,
        batch: usize,
    ) -> EResult<()> {
        let batch = self.math.projection_batch(batch);
        let split_k = self.short_verify || (rows == 1 && batch == 4);
        if split_k && k == DIM && n < 16384 && !out_f32 && (w | x) & 15 == 0 {
            return self.gpu.verify_linear(w, scale, x, out, rows, n);
        }
        if self.math.imma() && batch >= 32 && k % 128 == 0 && (x & 15) == 0 {
            let row = !out_f32 && self.row_imma(rows, n, k);
            let (q, scales) = self.imma_input(x, rows, k, row)?;
            if row {
                return self.gpu.row_gemm(Int8Linear { w, scale, n, k }, q, scales, out, rows, false);
            }
            return self.gpu.int8_gemm_imma_g128(w, scale, q, scales, out, rows, n, k, out_f32);
        }
        // int8_gemm_dispatch may split K for quarter tiles on short grids.
        // N aligned to 24 tiles cannot enter that branch. For other widths
        // keep a single 64-row tile in M, independent of the checkpoint cut.
        if self.math == PrefillMath::Stable && k == DIM && n % (24 * 64) != 0 && rows > 64 {
            let stride = n * if out_f32 { 4 } else { 2 };
            for i in (0..rows).step_by(64) {
                self.gpu.int8_linear_batch(w, scale, x + (i * k * 2) as u64,
                    out + (i * stride) as u64, (rows - i).min(64), n, k, out_f32, batch)?;
            }
            return Ok(());
        }
        self.gpu.int8_linear_batch(w, scale, x, out, rows, n, k, out_f32, batch)
    }

    fn imma_input(&self, x: u64, rows: usize, k: usize, row: bool) -> EResult<(u64, u64)> {
        let lay = self.scratch.layout;
        // A row scale is not interchangeable with K/128 independent scales.
        let key = (x, rows, k, row);
        let q = self.p(lay.imma_x_q);
        // Only grouped MoE projections exceed M; dense_h is dead there.
        let scales = if rows > self.scratch.m_cap {
            debug_assert!(rows <= PROJECTION_CHUNKS * self.scratch.m_cap && k <= HIDDEN);
            self.p(lay.group_imma_scale)
        } else {
            self.p(lay.imma_x_scale)
        };
        if self.imma_cache.get() != Some(key) {
            if row {
                self.gpu.quantize_row(x, q, scales, rows, k)?;
            } else {
                self.gpu.quantize_bf16_to_int8_g128(x, q, scales, rows, k)?;
            }
            self.imma_cache.set(Some(key));
        }
        Ok((q, scales))
    }

    fn ffn_w1(&self, w: Int8Linear, x: u64, h: u64, rows: usize, batch: usize) -> EResult<()> {
        self.imma_cache.set(None);
        if self.math != PrefillMath::Stable && batch <= 8 && x & 31 == 0 && w.w & 15 == 0 {
            return self.gpu.ffn_decode(w, x, h, rows, self.short_verify || batch >= 4);
        }
        if self.math.imma() && Gpu::wide_imma(rows, w.n, w.k) && (x | h) & 15 == 0 {
            let row = self.row_imma(rows, w.n, w.k);
            let (q, scales) = self.imma_input(x, rows, w.k, row)?;
            if row {
                return self.gpu.row_gemm(w, q, scales, h, rows, true);
            }
            return self.gpu.ffn_imma(w, q, scales, h, rows);
        }
        self.int8_linear_batch(w.w, w.scale, x, h, rows, w.n, w.k, false, batch)?;
        self.gpu.clamped_relu2_inplace(h, rows * w.n)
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
        let class = self.store.ledger().class_of_layer(moe_idx);
        let rec_len = self.store.header().layers[moe_idx].record_size as usize;
        let h_rot_base = self.p(lay.moe_h_rot);
        let pf_stage_base = self.p(lay.pf_stage);
        // pf_stage is 73 MiB = 32 MXFP4 slots or 40 AbsVQ slots (records are
        // packed at the layer's exact record_size). Any leftover slack in
        // moe_h_rot beyond the FP16 output footprint is also idle during
        // the small-batch path and extends transient capacity at zero VRAM cost.
        let pf_stage_slots = crate::scratch::PREFILL_STAGE_BYTES / rec_len;
        let h_rot_small_footprint = rows * TOPK * HIDDEN * 2;
        let h_rot_total = self.scratch.m_cap * TOPK * HIDDEN * 2;
        let h_rot_extra_base = h_rot_base + h_rot_small_footprint as u64;
        let h_rot_extra_slots =
            h_rot_total.saturating_sub(h_rot_small_footprint) / rec_len;
        let transient_capacity = pf_stage_slots + h_rot_extra_slots;
        let allow_total_hot = !self.ram_only;
        let mut transient_next = 0usize;
        let (keep_slots, eff_weights) = if self.dynamic_topk
            && !self.ram_only
            && self.prof.stage() == crate::profiler::Stage::Decode
            && rows <= DECODE_ROWS
        {
            let hot = &self.hot;
            let store = &self.store;
            let (keep, ew, dropped, mass_sum, pruned_toks) = apply_dynamic_topk_routing(
                rows,
                ids_h,
                weights_h,
                self.nvme_tail_threshold,
                dynamic_k_min(),
                dynamic_min_rank(),
                dynamic_max_drop_mass(),
                |e| hot.get(moe_idx, e).is_some() || matches!(store.state(moe_idx, e), ExpertState::Ram(_)),
            );
            self.stats.dynamic_dropped += dropped;
            self.stats.dynamic_dropped_mass_sum += mass_sum;
            self.stats.dynamic_pruned_tokens += pruned_toks;
            (Some(keep), ew)
        } else {
            (None, weights_h.iter().copied().collect())
        };
        let mut routes = DecodeRoutes::new(&eff_weights);
        let mut hot_end = 0;
        let mut ram_end = rows * TOPK;
        let mut ram_order = Routes::new();
        let mut cold = Routes::new();
        let mut ram_copies = Routes::new();
        struct TransientRam {
            expert: usize,
            ram_slot: u32,
            slots: SmallVec<[u8; DECODE_ROWS]>,
        }
        let mut transient_ram: SmallVec<[TransientRam; DECODE_ROWS * TOPK]> = SmallVec::new();

        for (idx, &e_i) in ids_h.iter().enumerate() {
            let e = e_i as usize;
            self.stats.requests += 1;
            if keep_slots.as_ref().is_some_and(|k| !k[idx]) {
                routes.records[idx] = 0;
                routes.weights[idx] = 0.0;
                continue;
            }
            if let Some(tr) = transient_ram.iter_mut().find(|tr| tr.expert == e) {
                self.stats.ram_hits += 1;
                tr.slots.push(idx as u8);
                continue;
            }
            // Count one LFU access per unique (layer, expert) per decode block.
            let dest = self.hot.note_route(moe_idx, e);
            // An expert first seen in this block as RAM/NVMe is staged by DMA
            // (or transient pf_stage); later tokens referencing it must stay in
            // the cold group even if admission inserted it into HotCache.
            if dest != 0 {
                let st = self.store.state(moe_idx, e);
                if self.ram_only && !matches!(st, ExpertState::Ram(_)) {
                    return Err(format!(
                        "ram-only mode: staged expert layer {moe_idx} expert {e} is not RAM-resident (state {st:?})"
                    )
                    .into());
                }
                if matches!(st, ExpertState::Ram(_)) {
                    self.stats.ram_hits += 1;
                    ram_order.push(idx as u8);
                } else {
                    self.stats.nvme_misses += 1;
                    ram_end -= 1;
                    routes.order[ram_end] = idx as u8;
                }
                routes.records[idx] = dest;
                continue;
            }
            if let Some(slot) = self.hot.get(moe_idx, e) {
                self.hot.reserve(moe_idx, e)?;
                self.stats.vram_hits += 1;
                routes.records[idx] = self.hot.slot_ptr(moe_idx, slot);
                routes.order[hot_end] = idx as u8;
                hot_end += 1;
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
            // idle pf_stage arena (32 slots) or run simultaneously on 24-core CPU.
            let admitted_slot = self.hot.try_admit(moe_idx, e, allow_total_hot);
            if admitted_slot.is_none() {
                if let ExpertState::Ram(ram_slot) = st {
                    if self.prof.stage() == crate::profiler::Stage::Decode {
                        self.store.note_decode(moe_idx, e);
                    }
                    self.stats.ram_hits += 1;
                    let mut slots = SmallVec::new();
                    slots.push(idx as u8);
                    transient_ram.push(TransientRam { expert: e, ram_slot, slots });
                    continue;
                }
            }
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
            self.hot.stage_route(e, dest);
            routes.records[idx] = dest;
            match st {
                ExpertState::Ram(ram_slot) => {
                    ram_order.push(idx as u8);
                    if !self.store.pin_ram_slot(class, ram_slot)? {
                        return Err("failed to pin resident RAM slot".into());
                    }
                    if self.prof.stage() == crate::profiler::Stage::Decode {
                        self.store.note_decode(moe_idx, e);
                    }
                    ram_copies.push((dest, class, ram_slot));
                    self.stats.dma_bytes += rec_len as u64;
                    self.stats.ram_hits += 1;
                }
                ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                    cold.push((e_i as u32, Some(dest)));
                    self.stats.nvme_misses += 1;
                    ram_end -= 1;
                    routes.order[ram_end] = idx as u8;
                }
                ExpertState::Vram(_) | ExpertState::InFlightDma(_) => {
                    return Err(format!(
                        "unexpected store state for layer {moe_idx} expert {e}"
                    )
                    .into());
                }
            }
        }
        // Partition unique transient RAM-hit experts between simultaneous
        // CPU DDR5 execution and PCIe Gen5 H2D -> GPU execution.
        // Guard with `cold.is_empty()`: when NVMe cold fetches are active in
        // this layer, PCIe DMA of RAM hits already hides completely behind the
        // 400-800 us NVMe read, and CPU DDR5 traffic would contend with NVMe!
        let mut cpu_hybrid = Routes::new();
        let mut cpu_pins = Vec::new();
        let u = transient_ram.len();
        let total_ram = ram_copies.len() + u;
        let pct = hybrid_cpu_pct();
        let shadow = hybrid_cpu_shadow();
        let min_cov = hybrid_cpu_min_cov();
        let residency_ok = if self.ram_only || self.dynamic_topk || min_cov == 0 {
            true
        } else {
            let kept_total: usize = self
                .store
                .header()
                .layers
                .iter()
                .take(28)
                .map(|m| m.kept_experts().min(m.num_experts as usize))
                .sum();
            let resident = self.hot.slots_total()
                + self.store.ledger().ram_slots(0)
                + self.store.ledger().ram_slots(1);
            resident * 100 >= kept_total * min_cov
        };
        let backoff = CPU_HYBRID_BACKOFF.load(AtomicOrdering::Relaxed);
        let hybrid_not_backed_off = if backoff > 0 {
            CPU_HYBRID_BACKOFF.store(backoff - 1, AtomicOrdering::Relaxed);
            false
        } else {
            true
        };
                let allow_hybrid_math = self.math != PrefillMath::Stable || self.dynamic_topk;
                let allow_hybrid = cold.is_empty()
                    && residency_ok
                    && hybrid_not_backed_off
                    && self.prof.stage() == crate::profiler::Stage::Decode
                    && allow_hybrid_math
                    && rows <= DECODE_ROWS
                    && pct > 0
                    && total_ram > shadow
                    && u > 0;
        let n_cpu = if allow_hybrid {
            // Give 1-token (lowest PCIe amortization) experts to CPU first,
            // keeping multi-token experts on GPU where PCIe cost amortizes.
            // Keep at least `shadow` RAM experts on GPU to saturate the free
            // attention/shared/hot_w1 PCIe shadow, splitting only excess.
            transient_ram.sort_unstable_by_key(|tr| (tr.slots.len(), tr.expert));
            ((total_ram * pct + 50) / 100)
                .min(total_ram - shadow)
                .min(u)
        } else {
            0
        };
        if n_cpu > 0 {
            // Release previous block's GPU DMA pins before taking CPU pins so
            // boolean RAM pin slots are strictly disjoint across self.pins and cpu_pins.
            self.pins.release(self.store, true)?;
            for tr in &transient_ram[..n_cpu] {
                if !self.store.pin_ram_slot(class, tr.ram_slot)? {
                    return Err("failed to pin resident RAM slot for hybrid CPU lane".into());
                }
                cpu_pins.push((class as u8, tr.ram_slot));
                let mut tokens = [(0u8, 0f32); MAX_CPU_EXPERT_TOKENS];
                let mut count = 0usize;
                for &slot_u8 in &tr.slots {
                    let idx = slot_u8 as usize;
                    routes.records[idx] = 0;
                    routes.weights[idx] = 0.0;
                    tokens[count] = ((idx / TOPK) as u8, eff_weights[idx]);
                    count += 1;
                }
                self.stats.cpu_lane_experts += count as u64;
                cpu_hybrid.push(HybridCpuTask {
                    ram_slot: tr.ram_slot,
                    tokens,
                    count,
                });
            }
        }
        for tr in &transient_ram[n_cpu..] {
            let dest = if transient_next < transient_capacity {
                let ptr = if transient_next < pf_stage_slots {
                    pf_stage_base + (transient_next * rec_len) as u64
                } else {
                    h_rot_extra_base
                        + ((transient_next - pf_stage_slots) * rec_len) as u64
                };
                transient_next += 1;
                ptr
            } else {
                let slot = self.hot.reserve(moe_idx, tr.expert)?;
                self.hot.slot_ptr(moe_idx, slot)
            };
            if !self.store.pin_ram_slot(class, tr.ram_slot)? {
                return Err("failed to pin resident RAM slot".into());
            }
            ram_copies.push((dest, class, tr.ram_slot));
            self.stats.dma_bytes += rec_len as u64;
            for &slot_u8 in &tr.slots {
                let idx = slot_u8 as usize;
                routes.records[idx] = dest;
                ram_order.push(slot_u8);
            }
        }
        if self.prof.stage() == crate::profiler::Stage::Decode {
            let hot = &self.hot;
            self.store.record_decode(moe_idx, &ids_u32, |e| hot.get(moe_idx, e).is_some());
        } else {
            self.store.record_access(moe_idx, &ids_u32);
        }
        let cold_count = rows * TOPK - ram_end;
        let new_ram_end = hot_end + ram_order.len();
        let gpu_end = new_ram_end + cold_count;
        routes.order[hot_end..new_ram_end].copy_from_slice(&ram_order);
        if new_ram_end != ram_end && cold_count > 0 {
            routes.order.copy_within(ram_end..rows * TOPK, new_ram_end);
        }
        let cpu_z_absvq = !cpu_hybrid.is_empty()
            && ExpertFormat::from_u32(self.store.header().layers[moe_idx].format_w1)?
                == ExpertFormat::AbsVq4d256;
        Ok(PendingMoe {
            cold,
            layer: moe_idx,
            look_targets: Targets::new(),
            look_rows: rows,
            cpu_lane: false,
            gpu_counts: Vec::new(),
            cpu_per_token: Vec::new(),
            cpu_pins,
            cpu_hybrid,
            cpu_z_absvq,
            ram_copies,
            hot_end,
            ram_end: new_ram_end,
            gpu_end,
            routes,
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
        self.staging.uploads.moe_record_addrs.upload(self.gpu, &record_addrs)?;
        self.staging.uploads.moe_h_addrs.upload(self.gpu, &h_addrs)?;
        self.staging.uploads.moe_weights_dev.upload(self.gpu, &gpu_weights)?;
        Ok(PendingMoe {
            cold,
            layer: moe_idx,
            look_targets: Targets::new(),
            look_rows: rows,
            cpu_lane: true,
            gpu_counts,
            cpu_per_token,
            cpu_pins,
            cpu_hybrid: Routes::new(),
            cpu_z_absvq: false,
            ram_copies: Routes::new(),
            hot_end: 0,
            ram_end: 0,
            gpu_end: 0,
            routes: DecodeRoutes::new(&[]),
        })
    }

    /// Overlap the last four W2 payloads (~2.34 MiB) with W1, without
    /// splitting every DMA. Decode and grouped prefill never use stage 0 at
    /// the same time. The final pin event still covers both halves and NVMe.
    fn stage_decode_records(&mut self, pending: &PendingMoe) -> EResult<()> {
        self.pins.release(self.store, true)?;
        if pending.ram_copies.is_empty() {
            return Ok(());
        }
        let meta = &self.store.header().layers[pending.layer];
        let rec_len = meta.record_size as usize;
        let w1_len = meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
        let split = pending.ram_copies.len().saturating_sub(4);
        for (i, &(dest, class, ram_slot)) in pending.ram_copies.iter().enumerate() {
            if !self.store.pin_ram_slot(class, ram_slot)? {
                return Err("failed to pin RAM slot for DMA copy".into());
            }
            self.pins.add(class, ram_slot);
            let src = self.store.ram_slot_addr(class, ram_slot)? as *const u8;
            let len = if i < split { rec_len } else { w1_len };
            self.gpu.h2d(dest, unsafe { std::slice::from_raw_parts(src, len) }, &self.gpu.dma)?;
        }
        self.stage_dma_done[0].record(&self.gpu.dma)?;
        for &(dest, class, ram_slot) in &pending.ram_copies[split..] {
            let src = self.store.ram_slot_addr(class, ram_slot)? as *const u8;
            let tail = unsafe { std::slice::from_raw_parts(src.add(w1_len), rec_len - w1_len) };
            self.gpu.h2d(dest + w1_len as u64, tail, &self.gpu.dma)?;
        }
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
                nemochonk_store::poll_backoff();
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
            self.wait_decode_dma(false)?;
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
                    && self.hot.get(target.moe_idx, eu).is_none()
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
        // Keep io_uring busy while queuing the resident experts' DMA and W1.
        if !pending.cold.is_empty() {
            let ids: Routes<u32> = pending.cold.iter().map(|(e, _)| *e).collect();
            let _ = self.store.submit_prefetch(moe_idx, &ids)?;
        }
        if !pending.cpu_lane {
            self.stage_decode_records(&pending)?;
            if !pending.cpu_hybrid.is_empty() {
                // Full-duplex PCIe D2H of 6-12 KB moe_z/moe_z_rot on idle
                // stage_stream right after down_event, completely independent
                // of H2D DMA on gpu.dma and attention/shared on gpu.compute!
                let lay = self.scratch.layout;
                let (src_dev, d2h_bytes) = if pending.cpu_z_absvq {
                    (self.p(lay.moe_z_rot), rows * LATENT * 4)
                } else {
                    (self.p(lay.moe_z), rows * LATENT * 2)
                };
                self.gpu.stage_stream.wait_event(self.down_event)?;
                self.gpu.d2h(
                    &mut self.staging.z_download.as_mut_slice()[..d2h_bytes],
                    src_dev,
                    &self.gpu.stage_stream,
                )?;
                self.staging.z_ready.record(&self.gpu.stage_stream)?;
            }
        }
        pending.look_targets.extend_from_slice(targets);
        pending.look_rows = rows;
        if let Some(t) = t_prep {
            self.prof.add(Phase::HostPrep, t.elapsed());
        }
        Ok(pending)
    }

    fn wait_decode_dma(&mut self, w1_only: bool) -> EResult<()> {
        let event = if w1_only { &self.stage_dma_done[0] } else { self.pins.event() };
        let start = if self.prof.enabled { self.timers.begin(&self.gpu.compute) } else { None };
        self.gpu.compute.wait_event(event)?;
        if let Some(start) = start {
            self.timers.end(Phase::PcieDmaWait, start, &self.gpu.compute);
        }
        Ok(())
    }

    fn launch_routed_w1(&self, pending: &PendingMoe, range: std::ops::Range<usize>) -> EResult<()> {
        let lay = self.scratch.layout;
        let fmt = ExpertFormat::from_u32(self.store.header().layers[pending.layer].format_w1)?;
        let (mx, z) = match fmt {
            ExpertFormat::AbsVq4d256 => (false, lay.moe_z_rot),
            ExpertFormat::Mxfp4 => (true, lay.moe_z),
            other => return Err(format!("unsupported main W1 format {other:?}").into()),
        };
        self.gpu.routed_w1(&pending.routes, mx, self.p(z), self.p(lay.moe_h_rot), range)
    }

    fn forward_dsa(
        &self,
        dsa: &DsaWeights,
        x_attn: u64,
        cache_idx: usize,
        pos0: usize,
        rows: usize,
    ) -> EResult<()> {
        self.dsa_suffix(dsa, x_attn, cache_idx, pos0, rows, rows)
    }

    /// Append every key/value, then evaluate only the requested causal suffix.
    /// The main trunk needs all queries. MTP needs zero or just the last one.
    fn dsa_suffix(
        &self, dsa: &DsaWeights, x_attn: u64, cache_idx: usize,
        pos0: usize, batch_rows: usize, rows: usize,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        let total_keys = pos0.checked_add(batch_rows).ok_or("DSA position overflow")?;
        if total_keys > self.states.ctx {
            return Err("context capacity exceeded in DSA append".into());
        }
        let projections = [
            (dsa.wq, self.p(lay.dsa_q)),
            (dsa.wk, self.p(lay.dsa_k)),
            (dsa.wv, self.p(lay.dsa_v)),
        ];
        let skip = batch_rows - rows;
        let active = if skip == 0 { &projections[..] } else { &projections[1..] };
        self.attention_projections(x_attn, batch_rows, active)?;
        self.gpu.bf16_linear_batch(
            dsa.wk_idx.w, x_attn, self.p(lay.dsa_idx_wk), batch_rows, 128, DIM, false,
            self.math.projection_batch(batch_rows),
        )?;
        let cp = self.states.kv_ptr(cache_idx);
        self.gpu.dsa_kv_append(
            self.p(lay.dsa_k), self.p(lay.dsa_v), cp.k_q, cp.k_s, cp.v_q, cp.v_s, pos0, batch_rows,
        )?;
        let visible = match &self.states.stage {
            Some(stage) => stage.prepare(self.gpu, cp, cache_idx, pos0, total_keys, rows)?,
            None => Some(cp),
        };
        self.gpu.dsa_indexer_k_append_128(
            self.p(lay.dsa_idx_wk), dsa.k_norm_w, dsa.k_norm_b, cp.idx, pos0, batch_rows,
        )?;
        if rows == 0 {
            return Ok(());
        }

        let x = x_attn + (skip * DIM * 2) as u64;
        let pos0 = pos0 + skip;
        let attention_kv = |indices, n| match visible {
            Some(ptrs) => Ok(ptrs),
            None => self.states.stage.as_ref().unwrap().selected(
                self.gpu, cp, cache_idx, indices, n, total_keys, rows <= crate::state::MAX_VERIFY,
            ),
        };
        if skip != 0 {
            self.int8_linear_batch(
                dsa.wq.w, dsa.wq.scale, x, self.p(lay.dsa_q), rows, 4096, DIM, false, batch_rows,
            )?;
        }
        if total_keys > 2048 {
            self.gpu.layer_norm_bf16(
                x, dsa.q_norm_w, dsa.q_norm_b, self.p(lay.x_aux), rows, DIM, 1e-6,
            )?;
            self.int8_linear_batch(
                dsa.wq_b.w, dsa.wq_b.scale, self.p(lay.x_aux), self.p(lay.dsa_qidx),
                rows, 512, DIM, false, batch_rows,
            )?;
            self.gpu.bf16_linear_batch(
                dsa.wproj.w, x, self.p(lay.dsa_idx_wp), rows, 4, DIM, false, self.math.projection_batch(batch_rows),
            )?;
        }
        if let Some(tree) = self.tree {
            // Exact tree-masked DSA (M <= 8, skip == 0).
            // Use sparse top-2048 only when pos0 >= 2048 so every node has
            // >= 2049 strictly visible keys and -FLT_MAX siblings can never
            // enter top-2048; for pos0 < 2048 run dense tree-masked MQA.
            let splits = if self.math != PrefillMath::Stable {
                if rows <= 4 { 48 } else { 24 }
            } else {
                12
            };
            let partials = self.p(lay.dsa_partials_b);
            if pos0 >= 2048 {
                let (scores_base, tile) = self.scratch.score_tile(rows, total_keys);
                if tile < rows {
                    return Err("tree DSA score tile smaller than tree rows".into());
                }
                let topk_base = self.p(lay.dsa_topk_b);
                self.gpu.dsa_indexer_scores_tree(
                    self.p(lay.dsa_qidx), self.p(lay.dsa_idx_wp), cp.idx,
                    total_keys, pos0, rows, total_keys, tree.mask_packed, scores_base,
                )?;
                self.gpu.dsa_indexer_topk2048_batched(
                    scores_base, total_keys, pos0, rows, 2048, topk_base,
                )?;
                let cp = attention_kv(topk_base, rows)?;
                self.gpu.dsa_mqa_attn_nvfp4_batched(
                    self.p(lay.dsa_q), cp.k_q, cp.k_s, cp.v_q, cp.v_s, topk_base,
                    pos0, rows, splits, self.p(lay.dsa_attn), partials,
                )?;
            } else {
                let cp = attention_kv(0, rows)?;
                self.gpu.dsa_mqa_tree_batched(
                    self.p(lay.dsa_q), cp.k_q, cp.k_s, cp.v_q, cp.v_s,
                    pos0, rows, tree.mask_packed, splits, self.p(lay.dsa_attn), partials,
                )?;
            }
        } else if batch_rows == 1 && !self.short_verify && self.math != PrefillMath::Stable {
            let (idx_ptr, n_attend) = if total_keys > 2048 {
                self.gpu.dsa_indexer_scores(
                    self.p(lay.dsa_qidx), self.p(lay.dsa_idx_wp), cp.idx,
                    total_keys, pos0, self.p(lay.dsa_scores),
                )?;
                self.gpu.dsa_indexer_topk(
                    self.p(lay.dsa_scores), total_keys, 2048, self.p(lay.dsa_topk),
                )?;
                (self.p(lay.dsa_topk), 2048usize)
            } else {
                (0u64, total_keys)
            };
            let cp = attention_kv(idx_ptr, 1)?;
            self.gpu.dsa_mqa_attn(
                self.p(lay.dsa_q), cp.k_q, cp.k_s, cp.v_q, cp.v_s, idx_ptr, n_attend,
                self.p(lay.dsa_attn), self.p(lay.dsa_partials),
            )?;
        } else if self.math == PrefillMath::Fast && rows > 32 && pos0 >= 2048
            && total_keys > 196_608
            && lay.indexer_bytes >= rows.min(256) * 6 * 3584 * 8 + 8192
        {
            // Round A30: Exact fused streaming-threshold FP8 QMMA indexer (>131K)
            // + 2-stream double-buffered host K/V staging overlap (--kv-ram-active).
            use crate::scratch::DSA_BATCH;
            const STREAM_SPLITS: usize = 6;
            let topk_base = self.p(lay.gdp_k);
            let split_buf = self.p(lay.dense_h);
            let run_stream_idx = |off: usize, qn: usize| -> EResult<()> {
                let cnt_bytes = (qn * STREAM_SPLITS * 4 + 255) & !255;
                let cap = ((lay.indexer_bytes - cnt_bytes) / (qn * STREAM_SPLITS * 8)) & !63;
                let split_cnt = split_buf + (qn * STREAM_SPLITS * cap * 8) as u64;
                let q_idx_ptr = self.p(lay.dsa_qidx) + (off * 512 * 2) as u64;
                let w_h_ptr = self.p(lay.dsa_idx_wp) + (off * 4 * 2) as u64;
                self.gpu.indexer_qmma_stream_topk(
                    q_idx_ptr, w_h_ptr, cp.idx, total_keys, pos0 + off, qn,
                    STREAM_SPLITS, cap, split_buf, split_cnt, self.p(lay.x_aux),
                    topk_base + (off * 2048 * 4) as u64,
                )
            };

            if let Some(vis_cp) = visible {
                let sparse = 240usize.min(lay.indexer_bytes / (16 * 4 * 260 * 4)) & !15;
                let mut off = 0usize;
                while off < rows {
                    let qn = (rows - off).min(256);
                    run_stream_idx(off, qn)?;
                    off += qn;
                }
                let mut i = 0usize;
                while i < rows {
                    let full = (rows - i).min(sparse) / DSA_BATCH * DSA_BATCH;
                    let n = if full > 0 { full } else { (rows - i).min(DSA_BATCH) };
                    let offset = (i * 4096 * 2) as u64;
                    let q = self.p(lay.dsa_q) + offset;
                    let out = self.p(lay.dsa_attn) + offset;
                    let idx = topk_base + (i * 2048 * 4) as u64;
                    let partials = self.p(if n > DSA_BATCH { lay.dense_h } else { lay.dsa_partials_b });
                    if n >= DSA_BATCH {
                        self.gpu.dsa_mqa_top2048(
                            q, vis_cp.k_q, vis_cp.k_s, vis_cp.v_q, vis_cp.v_s, idx, n, out, partials, true,
                        )?;
                    } else {
                        let splits = if skip % DSA_BATCH + n <= 4 { 48 } else { 12 };
                        self.gpu.dsa_mqa_attn_nvfp4_batched(
                            q, vis_cp.k_q, vis_cp.k_s, vis_cp.v_q, vis_cp.v_s, idx, pos0 + i, n, splits, out, partials,
                        )?;
                    }
                    i += n;
                }
            } else {
                let stage = self.states.stage.as_ref().unwrap();
                let mut waves: Vec<(usize, usize)> = Vec::with_capacity(24);
                let mut wi = 0usize;
                while wi < rows {
                    let rem = rows - wi;
                    let n = if rem > crate::state::STAGE_HALF_ROWS && rem <= 32 {
                        DSA_BATCH
                    } else {
                        rem.min(crate::state::STAGE_HALF_ROWS)
                    };
                    waves.push((wi, n));
                    wi += n;
                }
                let b0 = rows.min(256);
                run_stream_idx(0, b0)?;
                self.gpu.idx_done.record(&self.gpu.compute)?;
                self.gpu.stage_stream.wait_event(&self.gpu.idx_done)?;

                let mut staged_cp = [cp; 2];
                let mut prefetched = 0usize;
                for w in 0..waves.len().min(2) {
                    let (off, n) = waves[w];
                    if off + n <= b0 {
                        let idx = topk_base + (off * 2048 * 4) as u64;
                        staged_cp[w & 1] = stage.stage_half_async(
                            self.gpu, cp, idx, n, total_keys, w & 1,
                        )?;
                        prefetched += 1;
                    }
                }

                let mut b1_synced = rows <= b0;
                if rows > b0 {
                    run_stream_idx(b0, rows - b0)?;
                    self.gpu.idx_done.record(&self.gpu.compute)?;
                }

                if prefetched < waves.len().min(2) {
                    self.gpu.stage_stream.wait_event(&self.gpu.idx_done)?;
                    b1_synced = true;
                    let w = prefetched;
                    let (off, n) = waves[w];
                    let idx = topk_base + (off * 2048 * 4) as u64;
                    staged_cp[w & 1] = stage.stage_half_async(
                        self.gpu, cp, idx, n, total_keys, w & 1,
                    )?;
                }

                for (w, &(off, n)) in waves.iter().enumerate() {
                    let b = w & 1;
                    self.gpu.compute.wait_event(&self.gpu.stage_done[b])?;
                    let cur_cp = staged_cp[b];
                    let offset = (off * 4096 * 2) as u64;
                    let q = self.p(lay.dsa_q) + offset;
                    let out = self.p(lay.dsa_attn) + offset;
                    let idx = topk_base + (off * 2048 * 4) as u64;
                    let partials = self.p(if n > DSA_BATCH { lay.dense_h } else { lay.dsa_partials_b });
                    if n >= DSA_BATCH {
                        self.gpu.dsa_mqa_top2048(
                            q, cur_cp.k_q, cur_cp.k_s, cur_cp.v_q, cur_cp.v_s, idx, n, out, partials, true,
                        )?;
                    } else {
                        let splits = if skip % DSA_BATCH + n <= 4 { 48 } else { 12 };
                        self.gpu.dsa_mqa_attn_nvfp4_batched(
                            q, cur_cp.k_q, cur_cp.k_s, cur_cp.v_q, cur_cp.v_s, idx, pos0 + off, n, splits, out, partials,
                        )?;
                    }
                    self.gpu.mqa_done[b].record(&self.gpu.compute)?;

                    if w + 2 < waves.len() {
                        let (noff, nn) = waves[w + 2];
                        self.gpu.stage_stream.wait_event(&self.gpu.mqa_done[b])?;
                        if !b1_synced && noff + nn > b0 {
                            self.gpu.stage_stream.wait_event(&self.gpu.idx_done)?;
                            b1_synced = true;
                        }
                        let nidx = topk_base + (noff * 2048 * 4) as u64;
                        staged_cp[b] = stage.stage_half_async(
                            self.gpu, cp, nidx, nn, total_keys, b,
                        )?;
                    }
                }
            }
        } else {
            use crate::scratch::DSA_BATCH;
            let batch = self.scratch.indexer_batch(batch_rows, total_keys);
            let (scores_base, tile) = self.scratch.score_tile(batch, total_keys);
            let topk_base = self.p(if batch > DSA_BATCH { lay.gdp_k } else { lay.dsa_topk_b });
            let mut bulk = self.scratch.mqa_batch();
            let mut sparse = 240usize.min(lay.indexer_bytes / (16 * 4 * 260 * 4)) & !15;
            if visible.is_none() {
                bulk = bulk.min(crate::state::STAGE_ROWS);
                sparse = sparse.min(crate::state::STAGE_ROWS);
            }
            let mut q_off = 0usize;
            while q_off < rows {
                let qn = (rows - q_off).min(batch);
                let base = pos0 + q_off;
                let stride = base + qn;
                if stride > 2048 {
                    for j in (0..qn).step_by(tile) {
                        let count = (qn - j).min(tile);
                        let q_idx_ptr = self.p(lay.dsa_qidx) + ((q_off + j) * 512 * 2) as u64;
                        let w_h_ptr = self.p(lay.dsa_idx_wp) + ((q_off + j) * 4 * 2) as u64;
                        if self.math == PrefillMath::Fast && qn > 32 {
                            self.gpu.indexer_qmma(
                                q_idx_ptr, w_h_ptr, cp.idx, total_keys, base + j, count, stride,
                                scores_base, self.p(lay.x_aux),
                            )?;
                        } else {
                            // Match the original final tile's score reduction tree.
                            let tile_rows = if self.math == PrefillMath::Stable { batch.max(33) }
                                else if skip == 0 { qn } else { skip % batch + 1 };
                            self.gpu.dsa_indexer_score_tile(
                                q_idx_ptr, w_h_ptr, cp.idx, total_keys, base + j, count, stride, scores_base, tile_rows,
                            )?;
                        }
                        self.gpu.dsa_indexer_topk2048_batched(
                            scores_base, stride, base + j, count, 2048, topk_base + (j * 2048 * 4) as u64,
                        )?;
                    }
                }
                // Only combine whole waves: the last 1..4 rows may use a
                // different softmax tree. Index lists live outside scores.
                let mut i = 0;
                while i < qn {
                    let limit = if self.math == PrefillMath::Fast && base + i >= 2048 { sparse } else { bulk };
                    let full = (qn - i).min(limit) / DSA_BATCH * DSA_BATCH;
                    let n = if full > 0 { full } else { (qn - i).min(DSA_BATCH) };
                    let offset = ((q_off + i) * 4096 * 2) as u64;
                    let q = self.p(lay.dsa_q) + offset;
                    let out = self.p(lay.dsa_attn) + offset;
                    let idx = if base + i + n > 2048 {
                        topk_base + (i * 2048 * 4) as u64
                    } else { 0 };
                    let partials = self.p(if n > DSA_BATCH { lay.dense_h } else { lay.dsa_partials_b });
                    let cp = attention_kv(idx, n)?;
                    if n >= DSA_BATCH && base + i >= 2048 {
                        self.gpu.dsa_mqa_top2048(
                            q, cp.k_q, cp.k_s, cp.v_q, cp.v_s, idx, n, out, partials,
                            self.math == PrefillMath::Fast,
                        )?;
                    } else {
                        let splits = if self.math != PrefillMath::Stable && skip % DSA_BATCH + n <= 4 { 48 } else { 12 };
                        self.gpu.dsa_mqa_attn_nvfp4_batched(
                            q, cp.k_q, cp.k_s, cp.v_q, cp.v_s, idx, base + i, n, splits, out, partials,
                        )?;
                    }
                    i += n;
                }
                q_off += qn;
            }
        }
        self.int8_linear_batch(
            dsa.wo.w, dsa.wo.scale, self.p(lay.dsa_attn), self.p(lay.trunk_out), rows, DIM, 4096, false, batch_rows,
        )?;
        Ok(())
    }

    fn forward_gdp(
        &self,
        gdp: &GdpWeights,
        x_attn: u64,
        gdp_idx: usize,
        pos0: usize,
        rows: usize,
        save_snapshots: bool,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        self.attention_projections(x_attn, rows, &[
            (gdp.wq, self.p(lay.gdp_q)),
            (gdp.wk, self.p(lay.gdp_k)),
            (gdp.wv, self.p(lay.gdp_v)),
            (gdp.wo_gate, self.p(lay.gdp_gate)),
        ])?;
        let stable = self.math == PrefillMath::Stable;
        self.gpu.decay_beta(
            x_attn, gdp, self.p(lay.gdp_decay), self.p(lay.gdp_beta), rows, stable,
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
        let recurrent = |state: crate::state::GdpPtrs, n| -> EResult<()> {
            if let Some(tree) = self.tree {
                self.gpu.gdp_conv_qkv_tree(self.scratch, gdp, state, sp, n, tree.parent_packed)?;
                return self.gpu.gdp_delta_tree(
                    self.p(lay.gdp_q_conv), self.p(lay.gdp_k_conv), self.p(lay.gdp_v_conv),
                    self.p(lay.gdp_gate), self.p(lay.gdp_decay), self.p(lay.gdp_beta),
                    gdp.a_log, gdp.dt_bias, gdp.o_norm, state.s, sp.s, self.p(lay.gdp_z),
                    n, tree.parent_packed,
                );
            }
            self.gpu.gdp_conv_qkv(self.scratch, gdp, state, sp, n)?;
            self.gpu.gdp_recurrent(
                self.p(lay.gdp_q_conv), self.p(lay.gdp_k_conv), self.p(lay.gdp_v_conv),
                self.p(lay.gdp_gate), self.p(lay.gdp_decay), self.p(lay.gdp_beta),
                gdp.a_log, gdp.dt_bias, gdp.o_norm, state.s, sp.s, self.p(lay.gdp_z), n, stable,
                self.math == PrefillMath::Fast,
            )
        };
        if let Some(cut) = self.capture.filter(|c| c.end == pos0 + rows) {
            // Do not split the final projection batch or change the normal WY
            // update. Fork only this layer's conv + recurrence on the exact
            // projected inputs, before the live state advances past the cut.
            let bytes = crate::state::GDP_LAYER_BYTES;
            debug_assert!(rows > 1 && !save_snapshots && lay.indexer_bytes >= bytes);
            let tmp = self.p(lay.dense_h);
            self.gpu.d2d(tmp, gs.s, bytes, &self.gpu.compute)?;
            recurrent(crate::state::GdpPtrs::at(tmp), rows - 1)?;
            cut.save_layer(self.gpu, gdp_idx, tmp)?;
        }
        recurrent(gs, rows)?;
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
        self.ffn_w1(df.w1, self.p(lay.x_ffn), self.p(lay.dense_h), rows, rows)?;
        self.int8_linear_opt(
            df.w2.w, df.w2.scale, self.p(lay.dense_h), self.p(lay.trunk_out), rows, DIM, 12288, false,
        )?;
        Ok(())
    }

    // Consecutive MoE blocks pass the next two normalized inputs directly
    // to the router and mixer. For grouped prefill those outputs alias the
    // current shared and routed deltas, now dead after the stream update.
    fn moe_residual(
        &self, bi: usize, streams: u64, routed: u64, shared: u64,
        attn: u64, shortcut: u64, rows: usize,
    ) -> EResult<()> {
        let blocks = &self.weights.blocks;
        let conn = blocks[bi].ffn_conn.unwrap().conn;
        if let Some(next) = blocks.get(bi + 1) {
            if let FfnWeights::Moe(m) = &next.ffn {
                return self.gpu.wide_update(
                    streams, conn, routed, shared, rows, next.attention, attn,
                    Some((m.shortcut_read_logit, m.shortcut_pre_norm, shortcut)),
                );
            }
        }
        self.gpu.wide_write_f32(
            streams, conn.write, conn.retention, routed, shared, streams, rows, DIM, 0.1,
        )
    }

    fn starts_moe(&self, bi: usize) -> bool {
        bi == 0 || !matches!(self.weights.blocks[bi - 1].ffn, FfnWeights::Moe(_))
    }

    fn start_hybrid_cpu_job(
        &mut self,
        pending: &PendingMoe,
        rows: usize,
    ) -> EResult<Option<CpuExpertJob>> {
        if pending.cpu_hybrid.is_empty() {
            return Ok(None);
        }
        self.staging.z_ready.synchronize()?;
        let n = rows * LATENT;
        let mut z_f32 = [0f32; DECODE_ROWS * LATENT];
        if pending.cpu_z_absvq {
            let src = &self.staging.z_download.as_slice()[..n * 4];
            for (dst, chunk) in z_f32[..n].iter_mut().zip(src.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        } else {
            let src = &self.staging.z_download.as_slice()[..n * 2];
            for (dst, chunk) in z_f32[..n].iter_mut().zip(src.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        let meta = &self.store.header().layers[pending.layer];
        let layout = ExpertLayout::from_layer_meta(meta)?;
        let class = self.store.ledger().class_of_layer(pending.layer);
        let rec_len = meta.record_size as usize;
        let mut tasks: SmallVec<[CpuExpertTask<'_>; DECODE_ROWS * TOPK]> =
            SmallVec::with_capacity(pending.cpu_hybrid.len());
        for h in &pending.cpu_hybrid {
            let addr = self.store.ram_slot_addr(class, h.ram_slot)? as *const u8;
            let record = unsafe { std::slice::from_raw_parts(addr, rec_len) };
            tasks.push(CpuExpertTask {
                record,
                tokens: h.tokens,
                count: h.count,
            });
        }
        let job = start_cpu_experts_async(
            &layout,
            &tasks,
            &z_f32[..n],
            pending.cpu_z_absvq,
            rows,
        )?;
        Ok(Some(job))
    }

    fn unpin_cpu_pins(&mut self, cpu_pins: &mut Vec<(u8, u32)>) -> EResult<()> {
        for (class_b, slot) in cpu_pins.drain(..) {
            self.store.unpin_ram_slot(class_b as usize, slot)?;
        }
        Ok(())
    }

    fn moe_experts_compute_gpu(
        &mut self,
        block: &crate::weights::BlockWeights,
        moe: &MoeWeights,
        pending: &mut PendingMoe,
        rows: usize,
        cpu_job: Option<CpuExpertJob>,
    ) -> EResult<()> {
        let moe_idx = block.moe_index.unwrap_or(0);
        let lay = self.scratch.layout;
        self.launch_routed_w1(pending, pending.ram_end..pending.gpu_end)?;
        let meta = &self.store.header().layers[moe_idx];
        let wo = meta.w1_weight_bytes as usize + meta.w1_scale_bytes as usize;
        let so = wo + meta.w2_weight_bytes as usize;
        self.gpu.routed_w2(
            &pending.routes, self.p(lay.moe_h_rot), wo, so, self.p(lay.moe_z_out), rows,
        )?;
        if let Some(job) = cpu_job {
            let mut cpu_out = [0f32; DECODE_ROWS * LATENT];
            let t_fin = Instant::now();
            let res = job.finish(&mut cpu_out[..rows * LATENT]);
            let fin_us = t_fin.elapsed().as_micros();
            if fin_us > 1200 {
                let s = CPU_HYBRID_SLOW_STREAK.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                if s >= 2 {
                    CPU_HYBRID_BACKOFF.store(64, AtomicOrdering::Relaxed);
                    CPU_HYBRID_SLOW_STREAK.store(0, AtomicOrdering::Relaxed);
                }
            } else {
                CPU_HYBRID_SLOW_STREAK.store(0, AtomicOrdering::Relaxed);
            }
            self.unpin_cpu_pins(&mut pending.cpu_pins)?;
            res?;
            self.staging.uploads.moe_cpu_out.upload(self.gpu, &cpu_out[..rows * LATENT])?;
            self.gpu.add_f32(
                self.p(lay.moe_z_out), self.p(lay.moe_cpu_out), self.p(lay.moe_z_out),
                rows * LATENT,
            )?;
        }
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.int8_linear_opt(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false,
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
            let mut cpu_out = vec![0f32; rows * LATENT];
            // Deduplicate unique experts across token rows and run on the
            // fast 23-worker VEX AVX2 CPU pool.
            let mut expert_tasks: Vec<(u32, [(u8, f32); MAX_CPU_EXPERT_TOKENS], usize)> =
                Vec::new();
            for m in 0..rows {
                for entry in &pending.cpu_per_token[m] {
                    if let Some((_, toks, cnt)) =
                        expert_tasks.iter_mut().find(|(e, _, c)| *e == entry.expert && *c < MAX_CPU_EXPERT_TOKENS)
                    {
                        toks[*cnt] = (m as u8, entry.weight);
                        *cnt += 1;
                    } else {
                        let mut toks = [(0u8, 0f32); MAX_CPU_EXPERT_TOKENS];
                        toks[0] = (m as u8, entry.weight);
                        expert_tasks.push((entry.expert, toks, 1));
                    }
                }
            }
            let mut tasks = Vec::with_capacity(expert_tasks.len());
            for &(expert, tokens, count) in &expert_tasks {
                let ram_slot = match self.store.state(moe_idx, expert as usize) {
                    ExpertState::Ram(s) => s,
                    other => {
                        return Err(format!(
                            "CPU lane expert {expert} not RAM-resident: {other:?}"
                        )
                        .into());
                    }
                };
                let src_addr = self.store.ram_slot_addr(class, ram_slot)? as *const u8;
                let record = unsafe { std::slice::from_raw_parts(src_addr, rec_len) };
                tasks.push(CpuExpertTask { record, tokens, count });
            }
            execute_cpu_experts_multi(&layout, &tasks, &z_f32, rows, &mut cpu_out)?;
            // Upload CPU partial and add it to z_out on the compute stream.
            self.staging.uploads.moe_cpu_out.upload(self.gpu, &cpu_out)?;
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
        let mut to_submit = SmallVec::<[u32; PREFILL_WAVE_SLOTS]>::new();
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
        pending: &[impl AsRef<[PrefillGroup]>],
        layer_pins: &mut LayerPins,
    ) -> EResult<usize> {
        let mut unpinned = 0usize;
        for wave in pending {
            for g in wave.as_ref() {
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
        reads: &mut PrefillReads<'_, impl AsRef<[PrefillGroup]>>,
        wi: usize,
        layer_pins: &mut LayerPins,
    ) -> EResult<()> {
        let moe_idx = reads.layer;
        let rec_len = reads.rec_len;
        let pending = &reads.waves[wi..];
        let wave = pending[0].as_ref();
        let seen = &mut reads.seen;
        let mut guard = 0usize;
        loop {
            let mut pending_submit = SmallVec::<[u32; PREFILL_WAVE_SLOTS]>::new();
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
                nemochonk_store::poll_backoff();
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
        let mut rec_ptrs = SmallVec::<[u64; PREFILL_WAVE_SLOTS]>::new();
        let mut offs = SmallVec::<[i32; PREFILL_WAVE_SLOTS]>::new();
        let mut lens = SmallVec::<[i32; PREFILL_WAVE_SLOTS]>::new();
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

    /// Reap without blocking while the GPU works. Protect completed records
    /// before reserving slots, and never skip an earlier wave at the QD limit.
    fn fill_prefill_reads(
        &mut self,
        reads: &mut PrefillReads<'_, impl AsRef<[PrefillGroup]>>,
        window: std::ops::Range<usize>,
        pins: &mut LayerPins,
    ) -> EResult<()> {
        let end = window.end.min(reads.waves.len());
        if reads.next >= end {
            return Ok(());
        }
        if self.store.pending_nvme() > 0 {
            let rep = self.store.poll_completions()?;
            self.stats.nvme_bytes += (rep.nvme_completed * reads.rec_len) as u64;
        }
        // A streamed prefix can have outstanding reads beyond this window.
        if self.pin_pending_wave_rams(reads.layer, &reads.waves[window.start..], pins)? != 0 {
            return Ok(());
        }
        while reads.next < end {
            let wave = reads.waves[reads.next].as_ref();
            if self.store.pending_nvme() + wave.len() > self.store.io_queue_depth() {
                break;
            }
            self.submit_prefill_wave(reads.layer, wave, &mut reads.seen)?;
            if wave.iter().any(|g| matches!(
                self.store.state(reads.layer, g.expert as usize), ExpertState::NvmeOnly
            )) {
                break;
            }
            reads.next += 1;
        }
        Ok(())
    }

    /// Start reads before `prepare` queues independent GPU work. Only union
    /// prefill also primes the two DMA banks there. The same FIFO, pin budget
    /// and error cleanup apply to either layout.
    #[allow(clippy::too_many_arguments)]
    fn prefill_cold_waves<W: AsRef<[PrefillGroup]>, T>(
        &mut self,
        layer: usize,
        class: usize,
        rec_len: usize,
        ram: &[W],
        nvme: &[W],
        prepare: impl FnOnce(&mut Self, &mut LayerPins) -> EResult<T>,
        mut run: impl FnMut(&mut Self, &W, usize, &mut LayerPins, &mut T) -> EResult<()>,
    ) -> EResult<()> {
        let mut pins = LayerPins::new(class, self.store.ledger().ram_slots(class));
        let mut reads = PrefillReads { layer, rec_len, waves: nvme, next: 0, seen: HashSet::new() };
        let result = (|| -> EResult<()> {
            // If not all RAM hits can be protected, defer *all* reads until
            // the RAM pass drains. Nothing may evict a queued RAM source.
            let early = !nvme.is_empty() && self.pin_pending_wave_rams(layer, ram, &mut pins)? == 0;
            if early {
                self.fill_prefill_reads(&mut reads, 0..2, &mut pins)?;
            }
            let mut staged = prepare(self, &mut pins)?;
            for (wi, wave) in ram.iter().enumerate() {
                run(self, wave, wi & 1, &mut pins, &mut staged)?;
                if early {
                    self.fill_prefill_reads(&mut reads, 0..PREFILL_FIFO_WAVES, &mut pins)?;
                }
            }
            if !early && !nvme.is_empty() {
                self.release_stage_buffer_pins(0)?;
                self.release_stage_buffer_pins(1)?;
                pins.release_all(self.store)?;
            }
            for (wi, wave) in nvme.iter().enumerate() {
                // Continue alternating across the RAM -> NVMe boundary.
                // Two FIFO waves can be in DMA, leaving three for reads.
                let buf = (ram.len() + wi) & 1;
                self.release_stage_buffer_pins(buf)?;
                let window = wi..wi + PREFILL_READ_WAVES;
                self.fill_prefill_reads(&mut reads, window.clone(), &mut pins)?;
                self.wait_prefill_wave_ram(&mut reads, wi, &mut pins)?;
                reads.next = reads.next.max(wi + 1);
                self.fill_prefill_reads(&mut reads, window, &mut pins)?;
                run(self, wave, buf, &mut pins, &mut staged)?;
            }
            Ok(())
        })();
        if result.is_err() {
            // A failed H2D can precede the new bank event. Drain partial
            // submissions before returning the corresponding host slots.
            let _ = self.gpu.dma.synchronize();
        }
        result.and(self.release_stage_buffer_pins(0))
            .and(self.release_stage_buffer_pins(1))
            .and(pins.release_all(self.store))
    }

    fn prefill_moe_grouped(
        &mut self,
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
        let ram_waves: SmallVec<[&[PrefillGroup]; 32]> = ram_cold.chunks(PREFILL_WAVE_SLOTS).collect();
        let nvme_waves: SmallVec<[&[PrefillGroup]; 32]> = nvme_cold.chunks(PREFILL_WAVE_SLOTS).collect();

        // Stage flat routing arrays through persistent pinned buffers, then
        // H2D on the compute stream for all batched W1/W2 launches.
        self.staging.uploads.pf_tok_ids.upload(self.gpu, &flat_ids)?;
        self.staging.uploads.pf_slot_ids.upload(self.gpu, &flat_slots)?;
        self.staging.uploads.pf_weights.upload(self.gpu, &flat_weights)?;
        if self.prof.collect_saliency {
            self.staging.uploads.pf_expert_ids.upload(self.gpu, ids_h)?;
        }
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
                moe_idx, class, rec_len, &ram_waves, &nvme_waves,
                |_, _| Ok(()),
                |this, wave, buf, pins, _| this.run_prefill_cold_wave(
                    moe_idx, wave, buf, w1_fmt, class, rec_len, w1_weights, w2_weights, w2_scales,
                    tok_ids_dev, slot_ids_dev, weights_dev, h_slots, z_slots, pins,
                ),
            )?;
        }

        if self.prof.collect_saliency {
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
        Ok(())
    }


    /// Run the wide readout for one grouped chunk's final post-block VRAM
    /// streams into `h_final`, and optionally compute logits (used for the
    /// final prompt chunk and MTP prefill seeding).
    pub(crate) fn finalize_group_chunk(
        &mut self,
        tok_off: usize,
        rows: usize,
        logits_mode: LogitsMode,
        streamed: bool,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        if streamed {
            // The final streaming pass stored BF16 readouts, not full streams.
            let src = self.scratch.streamed_output(tok_off, rows);
            self.gpu.d2d(self.p(lay.h_final), src, rows * DIM * 2, &self.gpu.compute)?;
            return self.compute_logits(rows, logits_mode);
        }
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

    fn plan_group<'b>(
        &mut self,
        layer: usize,
        rows: usize,
        w1_fmt: ExpertFormat,
        buckets: &'b mut [Vec<GroupEntry>],
        buffers: UnionBuffers,
        prefetched: &[u32; 16],
    ) -> EResult<GroupPlan<'b>> {
        // router_event has completed. The whole group is packed, including a
        // short last chunk. Bucket directly from the mapped buffers.
        let n = rows * TOPK;
        let (ids, _) = self.group_router_host_ids.as_slice()[..4 * n].as_chunks::<4>();
        let (weights, _) = self.group_router_host_weights.as_slice()[..4 * n].as_chunks::<4>();
        for bucket in buckets.iter_mut() {
            bucket.clear();
        }
        for (i, (&id, &w)) in ids.iter().zip(weights).enumerate() {
            let expert = u32::from_ne_bytes(id) as usize;
            let bucket = buckets.get_mut(expert).ok_or("invalid grouped router expert")?;
            bucket.push(GroupEntry { tok: (i / TOPK) as i32, weight: f32::from_ne_bytes(w) });
        }
        // Plan before taking any destination: only non-routed, same-layer
        // victims can be replaced by early DMA, never a queued hot reader.
        self.hot.plan_prefill(self.store.ledger(), layer, buckets);
        let mut all = SmallVec::<[u32; 512]>::new();
        let mut hot = SmallVec::<[u32; 512]>::new();
        let mut ram = SmallVec::<[u32; 512]>::new();
        let mut nvme = SmallVec::<[u32; 512]>::new();
        self.stats.requests += n as u64;
        for (e, routes) in buckets.iter().enumerate() {
            if routes.is_empty() {
                continue;
            }
            all.push(e as u32);
            let hits = routes.len() as u64;
            if self.hot.get(layer, e).is_some() {
                self.stats.vram_hits += hits;
                hot.push(e as u32);
            } else {
                match self.store.state(layer, e) {
                    ExpertState::Ram(_) => {
                        if prefetched[e / 32] & (1 << (e % 32)) == 0 {
                            self.stats.ram_hits += hits;
                        } else {
                            self.stats.nvme_misses += hits;
                        }
                        ram.push(e as u32);
                    }
                    ExpertState::NvmeOnly | ExpertState::InFlightNvme(_) => {
                        if self.ram_only {
                            return Err(format!("ram-only: missing expert {layer}:{e} in grouped prefill").into());
                        }
                        self.stats.nvme_misses += hits;
                        nvme.push(e as u32);
                    }
                    other => return Err(format!("unexpected grouped expert state {other:?}").into()),
                }
            }
        }
        self.store.record_access(layer, &all);
        if self.store.pending_nvme() != 0 {
            nvme.sort_by_key(|&e| !matches!(self.store.state(layer, e as usize), ExpertState::InFlightNvme(_)));
        }
        let meta = &self.store.header().layers[layer];
        let rec_len = meta.record_size as usize;
        if rec_len > RECORD_SIZE_MXFP4 {
            return Err("expert record exceeds prefill staging slot capacity".into());
        }
        let w1_scale = meta.w1_weight_bytes as u64;
        let w2_weight = w1_scale + meta.w1_scale_bytes as u64;
        let capacity = self.scratch.m_cap * TOPK;
        Ok(GroupPlan {
            buffers,
            layer,
            class: self.store.ledger().class_of_layer(layer),
            rec_len,
            w1_fmt,
            w1_scale,
            w2_weight,
            w2_scale: w2_weight + meta.w2_weight_bytes as u64,
            hot: build_group_waves(&hot, buckets, capacity),
            ram: build_group_waves(&ram, buckets, capacity),
            nvme: build_group_waves(&nvme, buckets, capacity),
            buckets,
        })
    }

    fn run_group_wave(&mut self, plan: &GroupPlan, wave: WaveBatch) -> EResult<()> {
        let gpu = self.gpu;
        let lay = self.scratch.layout;
        let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
        let h = plan.buffers.h;
        let x = plan.buffers.rot;
        let acc = plan.buffers.acc;
        let batch = &wave.batch;
        if plan.buffers.s8 {
            let mx = match plan.w1_fmt {
                ExpertFormat::AbsVq4d256 => false,
                ExpertFormat::Mxfp4 => true,
                other => return Err(format!("unsupported prefill W1 format {other:?}").into()),
            };
            gpu.w1_s8(mx, x, wave.tok_ids, batch, plan.w1_scale, h)?;
            gpu.w2_s8(h, wave.weights, batch, plan.w2_weight, plan.w2_scale, wave.tok_ids, acc)?;
        } else {
            match plan.w1_fmt {
                ExpertFormat::AbsVq4d256 if plan.buffers.packed => {
                    gpu.w1_packed(x, wave.tok_ids, batch, plan.w1_scale, h)?;
                }
                ExpertFormat::AbsVq4d256 => {
                    gpu.w1_batched_absvq4d_bf16(x, wave.tok_ids, batch, plan.w1_scale, h)?;
                }
                ExpertFormat::Mxfp4 => {
                    gpu.w1_batched_mxfp4_bf16(x, wave.tok_ids, batch, plan.w1_scale, h)?;
                }
                other => return Err(format!("unsupported prefill W1 format {other:?}").into()),
            }
            if self.prof.collect_saliency {
                let z = plan.buffers.slots;
                gpu.w2_batched_absvq8d16_slots_bf16(
                    h, wave.weights, batch, plan.w2_weight, plan.w2_scale, z,
                )?;
                gpu.reap_saliency_accum(
                    z, wave.expert_ids, wave.nslots, plan.layer as i32, self.p(lay.reap_saliency), LATENT,
                )?;
                gpu.scatter_add_slots_i64(z, wave.tok_ids, wave.nslots, acc, LATENT)?;
            } else {
                gpu.w2_batched_absvq8d16_q39_bf16(
                    h, wave.weights, batch, plan.w2_weight, plan.w2_scale, wave.tok_ids, acc,
                )?;
            }
        }
        if let Some(s) = start {
            self.timers.end(Phase::VramMoe, s, &gpu.compute);
        }
        Ok(())
    }

    /// No compute-stream uploads here: both the records and packed metadata
    /// for wave i depend only on the previous use of this bank (i - 2).
    fn stage_group_cold(
        &mut self,
        plan: &GroupPlan,
        wave: &GroupWave,
        buf: usize,
        pins: &mut LayerPins,
    ) -> EResult<WaveBatch> {
        let gpu = self.gpu;
        self.release_stage_buffer_pins(buf)?;
        gpu.dma.wait_event(&self.stage_compute_done[buf])?;
        let stage = self.p(self.scratch.layout.pf_stage)
            + (buf * PREFILL_WAVE_SLOTS * RECORD_SIZE_MXFP4) as u64;
        let class = plan.class;
        let mut recs = [0u64; PREFILL_WAVE_SLOTS];
        for (i, g) in wave.groups.iter().enumerate() {
            let e = g.expert as usize;
            let ExpertState::Ram(slot) = self.store.state(plan.layer, e) else {
                return Err(format!("grouped prefill expert {}:{e} not in RAM", plan.layer).into());
            };
            if !pins.disown_take(slot) {
                // A split bucket can read the same record in consecutive
                // waves. Transfer its pin to the *later* DMA fence.
                let prev = &mut self.wave_pins[buf ^ 1].slots[class];
                if let Some(j) = prev.iter().position(|&s| s == slot) {
                    prev.swap_remove(j);
                } else if self.store.ledger().is_ram_slot_pinned(class, slot)
                    || !self.store.pin_ram_slot(class, slot)?
                {
                    return Err("grouped prefill could not acquire DMA pin".into());
                }
            }
            self.wave_pins[buf].add(class, slot);
            let src = self.store.ram_slot_addr(class, slot)? as *const u8;
            let dst = self.hot.prefill_destination(self.store, plan.layer, e)
                .unwrap_or(stage + (i * RECORD_SIZE_MXFP4) as u64);
            gpu.h2d(dst, unsafe { std::slice::from_raw_parts(src, plan.rec_len) }, &gpu.dma)?;
            recs[i] = dst;
            self.stats.dma_bytes += plan.rec_len as u64;
        }
        let batch = self.staging.group.as_mut().unwrap().cold[buf].upload(
            gpu, &gpu.dma, wave, plan.buckets, &recs, self.prof.collect_saliency,
        )?;
        self.stage_dma_done[buf].record(&gpu.dma)?;
        self.wave_pins[buf].arm(&gpu.dma)?;
        Ok(batch)
    }

    fn consume_group_cold(&mut self, plan: &GroupPlan, batch: WaveBatch, buf: usize) -> EResult<()> {
        let stream = &self.gpu.compute;
        let start = self.prof.enabled.then(|| self.timers.begin(stream)).flatten();
        stream.wait_event(&self.stage_dma_done[buf])?;
        if let Some(s) = start {
            self.timers.end(Phase::PcieDmaWait, s, stream);
        }
        self.run_group_wave(plan, batch)?;
        self.stage_compute_done[buf].record(stream)?;
        Ok(())
    }

    /// Schedule storage and both PCIe banks before the causal mixer and shared FFN.
    fn prefill_moe_grouped_union(
        &mut self,
        plan: &GroupPlan,
        rows: usize,
        dense: impl FnOnce(&mut Self) -> EResult<()>,
    ) -> EResult<()> {
        let gpu = self.gpu;
        self.prefill_cold_waves(
            plan.layer, plan.class, plan.rec_len, &plan.ram, &plan.nvme,
            |this, pins| {
                let mut staged = [None, None];
                for (buf, wave) in plan.ram.iter().take(2).enumerate() {
                    staged[buf] = Some(this.stage_group_cold(plan, wave, buf, pins)?);
                }
                dense(this)?;
                gpu.zero_i64(plan.buffers.acc, rows * LATENT)?;
                for (wi, wave) in plan.hot.iter().enumerate() {
                    let mut recs = [0u64; PREFILL_WAVE_SLOTS];
                    for (i, g) in wave.groups.iter().enumerate() {
                        let slot = this.hot.get(plan.layer, g.expert as usize)
                            .ok_or("grouped hot expert missing HotCache slot")?;
                        recs[i] = this.hot.slot_ptr(plan.layer, slot);
                    }
                    let batch = this.staging.group.as_mut().unwrap().hot[wi & 1].upload(
                        gpu, &gpu.compute, wave, plan.buckets, &recs, this.prof.collect_saliency,
                    )?;
                    this.run_group_wave(plan, batch)?;
                }
                Ok(staged)
            },
            |this, wave, buf, pins, staged| {
                let batch = match staged[buf].take() {
                    Some(batch) => batch,
                    None => this.stage_group_cold(plan, wave, buf, pins)?,
                };
                this.consume_group_cold(plan, batch, buf)
            },
        )?;
        gpu.i64_to_f32_scale(plan.buffers.acc, plan.buffers.z, rows * LATENT)
    }

    fn group_linear(&self, w: Int8Linear, x: u64, out: u64, rows: usize) -> EResult<()> {
        // Each pointwise phase reuses dead storage, not cached data.
        self.imma_cache.set(None);
        self.int8_linear_opt(w.w, w.scale, x, out, rows, w.n, w.k, false)
    }

    fn prefill_mixer(&self, block: &BlockWeights, chunk: &GroupChunkSpec, x: u64) -> EResult<()> {
        self.imma_cache.set(None);
        match &block.mixer {
            MixerWeights::Gdp(g) => self.forward_gdp(g, x, block.gdp_index.unwrap(), chunk.start, chunk.rows, false),
            MixerWeights::Dsa(d) => self.forward_dsa(d, x, block.dsa_index.unwrap(), chunk.start, chunk.rows),
        }
    }

    fn prefill_plain_block(
        &self, block: &BlockWeights, chunk: &GroupChunkSpec, streams: u64,
    ) -> EResult<()> {
        let lay = self.scratch.layout;
        let rows = chunk.rows;
        self.gpu.wide_read_f32(
            streams, block.attention.conn.read, block.attention.norm_w,
            self.p(lay.x_attn), rows, DIM, 1e-5,
        )?;
        self.prefill_mixer(block, chunk, self.p(lay.x_attn))?;
        self.gpu.attention_residual(
            block, streams, self.p(lay.trunk_out), self.p(lay.x_ffn), rows,
        )?;
        if let FfnWeights::Dense(df) = &block.ffn {
            let conn = block.ffn_conn.unwrap().conn;
            self.dense_ffn(df, rows)?;
            self.gpu.wide_write_f32(
                streams, conn.write, conn.retention, self.p(lay.trunk_out),
                0, streams, rows, DIM, 0.1,
            )?;
        }
        Ok(())
    }

    fn shared_ffn(&self, moe: &MoeWeights, x: u64, h: u64, out: u64, rows: usize) -> EResult<()> {
        self.ffn_w1(moe.shared_w1, x, h, rows, rows)?;
        self.group_linear(moe.shared_w2, h, out, rows)
    }

    /// Per-chunk causal state, then independent pointwise projections. Both
    /// saved norms are dead by the time the shared FFN reuses their storage.
    fn group_dense_trunk(
        &mut self,
        block: &BlockWeights,
        moe: &MoeWeights,
        chunks: &[GroupChunkSpec],
        spans: &[(usize, usize)],
    ) -> EResult<()> {
        let gpu = self.gpu;
        let lay = self.scratch.layout;
        let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
        let streams = self.p(lay.group_streams);
        let shared = self.p(lay.group_shared_out);
        let mut off = 0;
        for chunk in chunks {
            let x = shared + (off * DIM * 2) as u64;
            self.prefill_mixer(block, chunk, x)?;
            let slice = streams + (off * 3 * DIM * 4) as u64;
            let dst = self.p(lay.group_moe_z_acc_i64) + (off * DIM * 2) as u64;
            gpu.attention_residual(block, slice, self.p(lay.trunk_out), dst, chunk.rows)?;
            off += chunk.rows;
        }
        let x = self.p(lay.group_moe_z_acc_i64);
        // W1/W2 expert waves haven't started. Their BF16 h buffer fits
        // TOPK chunks, more than a projection span (at most eight).
        let h = self.p(lay.moe_h_rot);
        for &(off, n) in spans {
            let start = (off * DIM * 2) as u64;
            self.shared_ffn(moe, x + start, h, shared + start, n)?;
        }
        if let Some(s) = start {
            self.timers.end(Phase::DenseTrunk, s, &gpu.compute);
        }
        Ok(())
    }

    /// Layer-major multi-chunk prefill across all 40 blocks. Each block runs
    /// all chunks in strict causal order so GDP/DSA state is updated exactly
    /// like chunk-major; MoE blocks split attention/shared/router (Phase 1),
    /// one unioned expert pass over the whole group (Phase 2), and batched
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
        let mut tok_off = Vec::with_capacity(g_len);
        let mut total_rows = 0usize;
        for spec in chunks {
            if spec.rows == 0
                || spec.rows > self.scratch.m_cap
                || spec.start + spec.rows > prompt_ids.len()
            {
                return Err("forward_main_group bad chunk spec".into());
            }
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
        let spans = projection_spans(chunks, self.math.imma());
        let mut buckets = vec![Vec::<GroupEntry>::new(); 512];
        let streams = self.p(lay.group_streams);
        let gpu = self.gpu;
        for (bi, block) in self.weights.blocks.iter().enumerate() {
            self.imma_cache.set(None);
            if let FfnWeights::Moe(moe) = &block.ffn {
                let layer = block.moe_index.unwrap();
                let w1_fmt = ExpertFormat::from_u32(self.store.header().layers[layer].format_w1)?;
                // Phase 1a. DIM BF16 values occupy exactly LATENT i64s.
                // Reuse the FP32 accumulator for 512 logits per row, then
                // for the down projection until its FWHT has consumed it.
                let shared = self.p(lay.group_shared_out);
                let shortcut = self.p(lay.group_moe_z_acc_i64);
                let z = self.p(lay.group_moe_z_acc);
                let rot = self.p(lay.group_moe_x_rot);
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                if self.starts_moe(bi) {
                    gpu.wide_dual_read_f32(
                        streams, block.attention.conn.read, block.attention.norm_w,
                        moe.shortcut_read_logit, moe.shortcut_pre_norm,
                        shared, shortcut, total_rows, DIM, 1e-5,
                    )?;
                }
                gpu.bf16_linear(moe.gate.w, shortcut, z, total_rows, 512, DIM, true)?;
                gpu.router_select_from_logits(
                    z, moe.router_biases, self.expert_masks, group_ids_dev, group_w_dev,
                    self.scratch.counters(), total_rows, layer as i32, 3.16,
                )?;
                self.router_event.record(&gpu.compute)?;
                if let Some(s) = start {
                    self.timers.end(Phase::RouterNorm, s, &gpu.compute);
                }

                // Queue the independent shortcut while the host waits for
                // routing, not after it has walked every expert bucket.
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                let s8 = self.s8_group(total_rows);
                let down = if w1_fmt == ExpertFormat::Mxfp4 { rot } else { z };
                for &(off, n) in &spans {
                    self.group_linear(
                        moe.down, shortcut + (off * DIM * 2) as u64,
                        down + (off * LATENT * 2) as u64, n,
                    )?;
                }
                if w1_fmt != ExpertFormat::Mxfp4 {
                    if s8 {
                        gpu.rotate_pack_w1_a8(z, rot, total_rows)?;
                    } else {
                        gpu.fwht_256_vec(z, rot, total_rows, LATENT)?;
                    }
                }
                if let Some(s) = start {
                    self.timers.end(Phase::DenseTrunk, s, &gpu.compute);
                }
                let wait = self.prof.enabled.then(Instant::now);
                self.router_event.synchronize()?;
                if let Some(t) = wait {
                    self.prof.add(Phase::RouterHostWait, t.elapsed());
                }
                let prep = self.prof.enabled.then(Instant::now);
                let plan = self.plan_group(layer, total_rows, w1_fmt, &mut buckets,
                    UnionBuffers {
                        rot, acc: shortcut, z, packed: false, s8,
                        h: self.p(lay.moe_h_rot), slots: self.p(lay.moe_z_slots),
                    }, &[0; 16])?;
                if let Some(t) = prep {
                    self.prof.add(Phase::HostPrep, t.elapsed());
                }
                self.prefill_moe_grouped_union(&plan, total_rows, |ctx| {
                    ctx.group_dense_trunk(block, moe, chunks, &spans)
                })?;

                // Phase 3. W1 no longer reads rot, and the Q39 sum has
                // already been converted to z. Both buffers can be reused.
                let start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                gpu.rms_norm_f32_to_bf16(z, moe.routed_norm, rot, total_rows, LATENT, 1e-5)?;
                for &(off, n) in &spans {
                    self.group_linear(
                        moe.up, rot + (off * LATENT * 2) as u64,
                        shortcut + (off * DIM * 2) as u64, n,
                    )?;
                }
                self.moe_residual(bi, streams, shortcut, shared, shared, shortcut, total_rows)?;
                if let Some(s) = start {
                    self.timers.end(Phase::DenseTrunk, s, &gpu.compute);
                }
            } else {
                // Non-MoE block: strict causal order per chunk.
                for (chunk, &tok0) in chunks.iter().zip(&tok_off) {
                    let streams_c = streams + (tok0 * 3 * DIM * 4) as u64;
                    let d_start = self.prof.enabled.then(|| self.timers.begin(&gpu.compute)).flatten();
                    self.prefill_plain_block(block, chunk, streams_c)?;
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
        let stable = self.math == PrefillMath::Stable;
        let graphs = self.graphs.blocks(rows, save_gdp_snapshots, self.short_verify)
            .filter(|_| !stable && self.capture.is_none() && self.tree.is_none());
        for bi in 0..nblocks {
            let block = self.weights.blocks[bi].clone();
            // Invalidate cached quantized activation at block boundaries so
            // reuse only happens across consecutive projections reading the
            // same written buffer (GDP/DSA input tiles).
            self.imma_cache.set(None);
            let block_graph = graphs.map(|g| &g[bi]);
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
            if self.starts_moe(bi) {
                if let FfnWeights::Moe(moe) = &block.ffn {
                    self.gpu.wide_dual_read_f32(
                        self.p(lay.streams), block.attention.conn.read, block.attention.norm_w,
                        moe.shortcut_read_logit, moe.shortcut_pre_norm,
                        self.p(lay.x_attn), self.p(lay.x_sc), rows, DIM, 1e-5,
                    )?;
                }
            }
            let router_graph = block_graph.and_then(|bg| bg.router_front.as_ref());
            if let Some(rf) = router_graph {
                rf.launch(&self.gpu.compute)?;
                self.router_event.record(&self.gpu.compute)?;
                if let Some(rp) = block_graph.and_then(|bg| bg.router_post.as_ref()) {
                    rp.launch(&self.gpu.compute)?;
                    if rows <= DECODE_ROWS {
                        self.down_event.record(&self.gpu.compute)?;
                    }
                }
            } else {
                if has_moe {
                    let moe = match &block.ffn {
                        FfnWeights::Moe(m) => m.clone(),
                        _ => unreachable!(),
                    };
                    let moe_idx = block.moe_index.unwrap_or(0);
                    self.gpu.bf16_linear_batch(
                        moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits),
                        rows, 512, DIM, true, self.math.projection_batch(rows),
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
                    if self.cpu_lane || rows <= DECODE_ROWS {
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
                if let MixerWeights::Dsa(d) = &block.mixer {
                    self.forward_dsa(d, self.p(lay.x_attn), block.dsa_index.unwrap_or(0), pos0, rows)?;
                }
                bg.core.launch(&self.gpu.compute)?;
            } else {
                match &block.mixer {
                    MixerWeights::Gdp(g) => {
                        self.forward_gdp(g, self.p(lay.x_attn), block.gdp_index.unwrap_or(0), pos0, rows, save_gdp_snapshots)?;
                    }
                    MixerWeights::Dsa(d) => {
                        self.forward_dsa(d, self.p(lay.x_attn), block.dsa_index.unwrap_or(0), pos0, rows)?;
                    }
                }
                self.gpu.attention_residual(
                    &block, self.p(lay.streams), self.p(lay.trunk_out), self.p(lay.x_ffn), rows,
                )?;
                match &block.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense(df) => {
                        let ffn = block.ffn_conn.unwrap();
                        self.dense_ffn(df, rows)?;
                        self.gpu.wide_write_f32(
                            self.p(lay.streams), ffn.conn.write, ffn.conn.retention,
                            self.p(lay.trunk_out), 0, self.p(lay.streams), rows, DIM, 0.1,
                        )?;
                    }
                    FfnWeights::Moe(moe) => {
                        self.shared_ffn(
                            moe, self.p(lay.x_ffn), self.p(lay.moe_shared_h),
                            self.p(lay.moe_shared_out), rows,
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
                if ((stable && !self.dynamic_topk) || rows > DECODE_ROWS) && !self.cpu_lane {
                    if let FfnWeights::Moe(moe) = &block.ffn {
                        self.prefill_moe_grouped(moe, moe_idx, &ids_h, &weights_h, rows)?;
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
                    // Queue both ready subsets before waiting on io_uring.
                    // Only the staged subset depends on the W1 DMA prefix.
                    let hot = 0..pending.hot_end;
                    let ram = pending.hot_end..pending.ram_end;
                    for (range, staged) in [(hot, false), (ram, true)] {
                        if range.is_empty() {
                            continue;
                        }
                        if staged {
                            self.wait_decode_dma(true)?;
                        }
                        let start = if self.prof.enabled {
                            self.timers.begin(&self.gpu.compute)
                        } else {
                            None
                        };
                        self.launch_routed_w1(&pending, range)?;
                        if let Some(start) = start {
                            self.timers.end(Phase::VramMoe, start, &self.gpu.compute);
                        }
                    }
                    // Submit k=1 lookahead BEFORE waiting on z_ready so layer
                    // bi+1 NVMe prefetch starts immediately.
                    if let Err(e) = self.submit_lookahead(&mut pending) {
                        let _ = self.unpin_cpu_pins(&mut pending.cpu_pins);
                        return Err(e);
                    }
                    // Launch simultaneous CPU execution on pure VRAM+RAM layers
                    // WHILE GPU runs hot+RAM W1/W2!
                    let mut cpu_job = match self.start_hybrid_cpu_job(&pending, rows) {
                        Ok(j) => j,
                        Err(e) => {
                            let _ = self.unpin_cpu_pins(&mut pending.cpu_pins);
                            return Err(e);
                        }
                    };
                    if let Err(e) = self.finish_moe(&mut pending, rows) {
                        drop(cpu_job);
                        let _ = self.unpin_cpu_pins(&mut pending.cpu_pins);
                        return Err(e);
                    }
                    let v_start = if self.prof.enabled {
                        self.timers.begin(&self.gpu.compute)
                    } else {
                        None
                    };
                    let compute_res = self.moe_experts_compute_gpu(
                        &block, &moe_c, &mut pending, rows, cpu_job.take(),
                    );
                    if let Err(e) = compute_res {
                        drop(cpu_job);
                        let _ = self.unpin_cpu_pins(&mut pending.cpu_pins);
                        return Err(e);
                    }
                    if let Some(s) = v_start {
                        self.timers.end(Phase::VramMoe, s, &self.gpu.compute);
                    }
                }
            }
            }
            if has_moe {
                self.moe_residual(
                    bi, self.p(lay.streams), self.p(lay.moe_routed_out), self.p(lay.moe_shared_out),
                    self.p(lay.x_attn), self.p(lay.x_sc), rows,
                )?;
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

    /// MTP appends all rows. Evaluate zero or one query in production,
    /// or every query for the full-batch parity test.
    pub(crate) fn forward_mtp(
        &mut self,
        rows: usize,
        mtp_pos0: usize,
        tokens: &[u32],
        h_in: u64,
        query_rows: usize,
        logits_only: bool,
        shortlist: Option<&crate::DraftShortlist>,
    ) -> EResult<()> {
        if rows == 0 || rows > self.scratch.m_cap || tokens.len() != rows
            || (query_rows > 1 && query_rows != rows)
        {
            return Err("forward_mtp bad rows/tokens".into());
        }
        let lay = self.scratch.layout;
        let mtp = self.weights.mtp.clone();
        self.weights
            .gather_embed(self.gpu, tokens, self.p(lay.embed), &self.gpu.compute)?;
        if let Some(g) = self.graphs.mtp.as_ref().filter(|_| {
            self.math != PrefillMath::Stable && self.graphs.enabled && query_rows == 1 && rows == 1
                && (h_in == self.p(lay.mtp_h_in) || h_in == self.p(lay.h_final))
        }) {
            let front = if h_in == self.p(lay.mtp_h_in) { &g.draft } else { &g.catchup };
            let tail = if shortlist.is_some() {
                g.shortlist.as_ref().ok_or("missing shortlisted MTP graph")?
            } else {
                &g.full
            };
            front.launch(&self.gpu.compute)?;
            self.forward_dsa(&mtp.dsa, self.p(lay.x_attn), crate::state::DSA_MTP_LAYER, mtp_pos0, 1)?;
            if logits_only {
                tail.logits.launch(&self.gpu.compute)?;
            } else {
                tail.argmax.launch(&self.gpu.compute)?;
                *self.mtp_argmax_done = true;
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
        self.dsa_suffix(
            &mtp.dsa, self.p(lay.x_attn), crate::state::DSA_MTP_LAYER, mtp_pos0, rows, query_rows,
        )?;
        if query_rows == 0 {
            return Ok(());
        }
        let batch = rows;
        let offset = ((batch - query_rows) * DIM * 2) as u64;
        let h0 = self.p(lay.mtp_h0) + offset;
        let rows = query_rows;
        self.gpu.rms_norm_bf16(
            h0, mtp.shortcut_pre_norm, self.p(lay.x_sc), rows, DIM, 1e-5,
        )?;
        let moe = &mtp.moe;
        self.gpu.bf16_linear_batch(
            moe.gate.w, self.p(lay.x_sc), self.p(lay.router_logits), rows, 512, DIM, true, self.math.projection_batch(batch),
        )?;
        self.gpu.router_select_from_logits(
            self.p(lay.router_logits), moe.router_biases, self.expert_masks,
            self.p(lay.moe_ids), self.p(lay.moe_weights), 0, rows, -1, 3.16,
        )?;
        self.int8_linear_batch(
            moe.down.w, moe.down.scale, self.p(lay.x_sc), self.p(lay.moe_z),
            rows, LATENT, DIM, false, batch,
        )?;
        self.gpu.fwht_256_vec(self.p(lay.moe_z), self.p(lay.moe_z_rot), rows, LATENT)?;
        self.gpu.vec_add_bf16(
            h0, self.p(lay.trunk_out), self.p(lay.mtp_h1), rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h1), mtp.ffn_norm, self.p(lay.x_ffn), rows, DIM, 1e-5,
        )?;
        self.ffn_w1(moe.shared_w1, self.p(lay.x_ffn), self.p(lay.moe_shared_h), rows, batch)?;
        self.int8_linear_batch(
            moe.shared_w2.w, moe.shared_w2.scale, self.p(lay.moe_shared_h),
            self.p(lay.moe_shared_out), rows, DIM, HIDDEN, false, batch,
        )?;
        self.gpu.mtp_experts(
            self.p(lay.moe_z_rot), self.p(lay.moe_ids), self.p(lay.moe_weights),
            self.weights.mtp_record_ptr(0)?, self.p(lay.moe_record_addrs),
            self.p(lay.moe_h_rot), self.p(lay.moe_z_out), rows,
        )?;
        self.gpu.rms_norm_f32_to_bf16(
            self.p(lay.moe_z_out), moe.routed_norm, self.p(lay.moe_z_norm), rows, LATENT, 1e-5,
        )?;
        self.int8_linear_batch(
            moe.up.w, moe.up.scale, self.p(lay.moe_z_norm), self.p(lay.moe_routed_out),
            rows, DIM, LATENT, false, batch,
        )?;
        self.gpu.vec_add3_bf16(
            self.p(lay.mtp_h1), self.p(lay.moe_routed_out), self.p(lay.moe_shared_out),
            self.p(lay.mtp_h2), rows * DIM,
        )?;
        self.gpu.rms_norm_bf16(
            self.p(lay.mtp_h2), mtp.mtp_norm, self.p(lay.mtp_h_out) + offset, rows, DIM, 1e-5,
        )?;
        let h_last = self.p(lay.mtp_h_out) + ((batch - 1) * DIM * 2) as u64;
        if let Some(short) = shortlist {
            return self.gpu.indexed_head(
                self.weights.output.w, self.weights.output.scale, h_last,
                self.p(lay.logits), short.ids.len(), short.device_ids.ptr(),
            );
        }
        self.gpu.int8_linear(
            self.weights.output.w, self.weights.output.scale, h_last,
            self.p(lay.logits), 1, VOCAB, DIM, true,
        )
    }
}
