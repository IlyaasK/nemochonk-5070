//! Static pre-allocated GPU activation scratch arena (zero per-token allocations).

use crate::ops::{EResult, Gpu};
use nemochonk_cuda as cuda;
use std::sync::Arc;

pub const DIM: usize = 3072;
pub const HIDDEN: usize = 4096;
pub const LATENT: usize = 768;
pub const TOPK: usize = 10;
pub const VOCAB: usize = 262144;
pub const LOGIT_ROWS: usize = 8;
pub const DSA_BATCH: usize = 16;
pub(crate) const SCORE_KEYS: usize = 131_072;
// 80 x 12 x 16 x 260 floats of partials occupy 15.2 MiB. Larger
// launches start displacing KV cache traffic on the 48 MiB L2.
pub(crate) const MQA_BATCH: usize = 80;
pub const PREFILL_WAVE_SLOTS: usize = 16;
/// Eight sets of streams also fit 32 chunks of (Q39, FP32) latents
/// or 48 chunks of BF16 readouts. Wider unions borrow the idle mixer.
pub const RESIDENT_CHUNKS: usize = 8;
pub(crate) const INLINE_CHUNKS: usize = RESIDENT_CHUNKS * DIM / LATENT;
pub(crate) const READOUT_CHUNKS: usize = RESIDENT_CHUNKS * 6;
pub const PREFILL_GROUP_MAX: usize = 64;
const _: () = assert!(DIM * 2 == LATENT * 8);
const _: () = assert!(READOUT_CHUNKS % PROJECTION_CHUNKS == 0);
pub const PREFILL_STAGE_BUFFERS: usize = 2;
/// One current wave plus two future reads, and space for the DMA banks.
pub const PREFILL_READ_WAVES: usize = 3;
pub const PREFILL_FIFO_WAVES: usize = PREFILL_STAGE_BUFFERS + PREFILL_READ_WAVES;
/// The dormant dense FFN workspace also holds eight chunks of W8A8
/// activations/scales during the grouped MoE pointwise projections.
pub const PROJECTION_CHUNKS: usize = 8;

/// One descriptor schedules at most eight 32-row panels. A very popular
/// expert should not serialize a whole wave behind just a few CTAs.
pub const WAVE_PANEL_ROWS: usize = 256;

pub const fn wave_bytes(m: usize) -> usize {
    // Each additional descriptor consumes a full panel of the slot budget.
    (PREFILL_WAVE_SLOTS + m * TOPK / WAVE_PANEL_ROWS) * 16 + m * TOPK * 12
}
pub const PREFILL_STAGE_SLOT_BYTES: usize = 2_285_568;
pub const PREFILL_STAGE_BYTES: usize =
    PREFILL_STAGE_BUFFERS * PREFILL_WAVE_SLOTS * PREFILL_STAGE_SLOT_BYTES;

#[derive(Debug, Clone, Copy)]
pub struct ScratchLayout {
    pub streams: u64,          // [M,3,3072] f32
    pub embed: u64,            // [M,3072] bf16
    pub x_attn: u64,           // [M,3072] bf16
    pub x_sc: u64,             // [M,3072] bf16
    pub x_ffn: u64,            // [M,3072] bf16
    pub x_aux: u64,            // [M,3072] bf16
    pub trunk_out: u64,        // [M,3072] bf16
    pub h_final: u64,          // [M,3072] bf16 (target_h)
    pub gdp_q: u64,            // [M,3072] bf16
    pub gdp_k: u64,            // [M,9216] bf16
    pub gdp_v: u64,            // [M,4608] bf16
    pub gdp_q_conv: u64,       // [M,3072] bf16
    pub gdp_k_conv: u64,       // [M,9216] bf16
    pub gdp_v_conv: u64,       // [M,4608] bf16
    pub gdp_gate: u64,         // [M,1536] bf16
    pub gdp_decay: u64,        // [M,24] f32
    pub gdp_beta: u64,         // [M,72] f32
    pub gdp_z: u64,            // [M,1536] bf16
    pub dsa_q: u64,            // [M,4096] bf16
    pub dsa_k: u64,            // [M,256] bf16
    pub dsa_v: u64,            // [M,256] bf16
    pub dsa_attn: u64,         // [M,4096] bf16
    pub dsa_qidx: u64,         // [M,512] bf16
    pub dsa_idx_wk: u64,       // [M,128] bf16
    pub dsa_idx_wp: u64,       // [M,4] bf16
    pub dsa_scores: u64,       // [ctx] f32
    pub dsa_scores_b: u64,     // [DSA_BATCH, min(ctx, SCORE_KEYS)] f32
    pub dsa_topk: u64,         // [2048] i32
    pub dsa_topk_b: u64,       // [DSA_BATCH, 2048] i32 (batched top-k)
    pub dsa_partials: u64,     // Split-MQA scratch: 16 heads x 48 splits x 260 f32
    pub dsa_partials_b: u64,   // [DSA_BATCH, 16, max(splits*260)] fits 16x12 and 4x48
    pub dense_h: u64,          // [M,12288] bf16
    pub imma_x_q: u64,         // [M,12288] i8 quantized activation workspace
    pub imma_x_scale: u64,     // [M,12288/128] f32 group scales
    pub group_imma_scale: u64, // after [8*M,4096] i8 at imma_x_q (aliases dense_h)
    pub indexer_bytes: usize,  // contiguous inactive FFN storage starting at dense_h
    pub moe_z: u64,            // [M,768] bf16
    pub moe_z_rot: u64,        // [M,768] f32
    pub moe_z_out: u64,        // [M,768] f32
    pub moe_z_slots: u64,      // [M*10,768] f32 per routed slot (non-atomic)
    pub moe_z_norm: u64,       // [M,768] bf16
    pub moe_routed_out: u64,   // [M,3072] bf16
    pub moe_shared_h: u64,     // [M,4096] bf16
    pub moe_shared_out: u64,   // [M,3072] bf16
    pub moe_ids: u64,          // [M,10] i32
    pub moe_weights: u64,      // [M,10] f32
    pub moe_weights_dev: u64,  // [M,10] f32
    pub moe_record_addrs: u64, // [M,10] u64
    pub moe_h_addrs: u64,      // [M,10] u64
    pub pf_tok_ids: u64,       // [M*10] i32 compact grouped routing
    pub pf_slot_ids: u64,      // [M*10] i32 routed slot (m*10+rank)
    pub pf_weights: u64,       // [M*10] f32 compact grouped weights
    pub pf_expert_ids: u64,    // [M*10] i32 routed slot -> logical expert id
    pub pf_stage: u64,         // 2 x PREFILL_WAVE_SLOTS ping-pong staged expert records
    pub group_slot_ids: u64,   // [M*10] immutable identity, independent of chunk-major slots
    pub group_uploads: u64,    // two packed routing banks each for hot and DMA waves
    pub group_streams: u64,    // [group_tokens,3,3072] f32 wide-residual streams
    pub group_moe_x_rot: u64,  // [group_tokens,768] f32 rotated (AbsVQ) / bf16 unrotated (MXFP4)
    pub group_moe_z_acc: u64,  // [group_tokens,768] f32 union-pass accumulator
    pub group_moe_z_acc_i64: u64, // [group_tokens,768] i64 Q39.24 deterministic union accumulator (0 if G<=1)
    pub group_shared_out: u64, // [group_tokens,3072] bf16 shared-FFN output kept on GPU (0 if G<=1)
    pub moe_h_rot: u64,        // [M,10,4096] BF16 prefill / FP16 GPU decode and MTP / F32 hybrid
    pub moe_cpu_out: u64,      // [M,768] f32 (CPU hybrid lane partial)
    pub moe_counters: u64,     // [28,512] u32
    pub reap_saliency: u64,    // [28,512] f32 REAP saliency accumulator
    pub router_logits: u64,    // [M,512] f32
    pub mtp_concat: u64,       // [M,6144] bf16
    pub mtp_h0: u64,           // [M,3072] bf16
    pub mtp_h1: u64,           // [M,3072] bf16
    pub mtp_h2: u64,           // [M,3072] bf16
    pub mtp_h_out: u64,        // [M,3072] bf16
    pub mtp_h_in: u64,         // [3072] bf16
    pub look_x: u64,           // [M,3072] bf16 (prefetch-ahead lookahead)
    pub look_ids: u64,         // [M,10] i32
    pub look_weights: u64,     // [M,10] f32
    pub logits: u64,           // [LOGIT_ROWS, 262144] f32
    pub probs: u64,            // [262144] f32
    pub mtp_draft_probs: u64,  // [3, 262144] f32 normalized draft distributions
    pub spec_probs: u64,       // [262144] f32 target distribution workspace
    pub spec_result: u64,      // 8 B: { i32 accepted, u32 next_tok } (<64 B readback)
    pub sample_id: u64,        // u32 token, then f32 greedy margin or stochastic peak
    pub sample_max: u64,       // f32
    pub group_tokens: usize,   // capacity of grouped-prefill buffers (0 if G<=1)
    pub total: usize,
}

struct B {
    off: u64,
}

impl B {
    fn a(&mut self, size: usize) -> u64 {
        self.off = (self.off + 255) & !255;
        let at = self.off;
        self.off += size as u64;
        at
    }
}

impl ScratchLayout {
    pub fn new(m_cap: usize, ctx: usize, group_chunks: usize) -> ScratchLayout {
        let m = m_cap;
        let group_chunks = if group_chunks > 1 { group_chunks.min(RESIDENT_CHUNKS) } else { 0 };
        let group_tokens = group_chunks.saturating_mul(m);
        let mut b = B { off: 0 };
        // Chunk-major and group-major forwards are mutually exclusive.
        // MTP readout needs the remaining group streams, not a separate copy.
        let streams = b.a(group_tokens.max(m) * 3 * DIM * 4);
        let group_streams = streams;
        let embed = b.a(m * DIM * 2);
        let x_attn = b.a(m * DIM * 2);
        let x_sc = b.a(m * DIM * 2);
        let x_ffn = b.a(m * DIM * 2);
        let x_aux = b.a(m * DIM * 2);
        let trunk_out = b.a(m * DIM * 2);
        let h_final = b.a(m * DIM * 2);
        // Each block has just one mixer on the compute stream. Keep gdp_k
        // outside their union: DSA uses it for the large-tile top-k indices.
        let gdp_k = b.a(m * 9216 * 2);
        let mixer_begin = b.off;
        let gdp_q = b.a(m * 3072 * 2);
        let gdp_v = b.a(m * 4608 * 2);
        let gdp_q_conv = b.a(m * 3072 * 2);
        let gdp_k_conv = b.a(m * 9216 * 2);
        let gdp_v_conv = b.a(m * 4608 * 2);
        let gdp_gate = b.a(m * 1536 * 2);
        let gdp_decay = b.a(m * 24 * 4);
        let gdp_beta = b.a(m * 72 * 4);
        let gdp_z = b.a(m * 1536 * 2);
        let gdp_end = b.off;
        b.off = mixer_begin;
        let dsa_q = b.a(m * 4096 * 2);
        let dsa_k = b.a(m * 256 * 2);
        let dsa_v = b.a(m * 256 * 2);
        let dsa_attn = b.a(m * 4096 * 2);
        let dsa_qidx = b.a(m * 512 * 2);
        let dsa_idx_wk = b.a(m * 128 * 2);
        let dsa_idx_wp = b.a(m * 4 * 2);
        let dsa_scores = b.a(ctx.min(SCORE_KEYS) * 4);
        let dsa_scores_b = b.a(DSA_BATCH * ctx.min(SCORE_KEYS) * 4);
        // Single-row decode and batched scoring never overlap. The 8 MiB
        // tile can hold even a full 1M-key row. Keep the A27a layout.
        let dsa_scores = if ctx > SCORE_KEYS { dsa_scores_b } else { dsa_scores };
        let dsa_topk = b.a(2048 * 4);
        let dsa_topk_b = b.a(DSA_BATCH * 2048 * 4);
        let dsa_partials = b.a(48 * 16 * 260 * 4);
        let dsa_partials_b = b.a(DSA_BATCH * 16 * 12 * 260 * 4);
        b.off = b.off.max(gdp_end);
        let imma_x_q = b.a(m * 12288);
        let imma_x_scale = b.a(m * (12288 / 128) * 4);
        let dense_h = b.a(m * 12288 * 2);
        let group_q_bytes = PROJECTION_CHUNKS * m * HIDDEN;
        let group_imma_scale = imma_x_q + group_q_bytes as u64;
        assert!(group_imma_scale + (group_q_bytes / 128 * 4) as u64 <= b.off);

        // Large DSA scores may overlap *both* incoming expert DMA banks.
        // Borrow only compute-stream FFN storage, dead while the mixer runs.
        // Together with dense_h this is 71 MiB at M=512; top-k borrows gdp_k.
        let moe_h_rot = b.a(m * TOPK * HIDDEN * 2);
        let moe_z_slots = b.a(m * TOPK * LATENT * 4);
        let moe_shared_h = b.a(m * HIDDEN * 2);
        let indexer_bytes = (b.off - dense_h) as usize;
        let moe_z = b.a(m * LATENT * 2);
        let moe_z_rot = b.a(m * LATENT * 4);
        let moe_z_out = b.a(m * LATENT * 4);
        let moe_z_norm = b.a(m * LATENT * 2);
        let moe_routed_out = b.a(m * DIM * 2);
        let moe_shared_out = b.a(m * DIM * 2);
        let moe_ids = b.a(m * TOPK * 4);
        let moe_weights = b.a(m * TOPK * 4);
        let moe_weights_dev = b.a(m * TOPK * 4);
        let moe_record_addrs = b.a(m * TOPK * 8);
        let moe_h_addrs = b.a(m * TOPK * 8);
        let pf_tok_ids = b.a(m * TOPK * 4);
        let pf_slot_ids = b.a(m * TOPK * 4);
        let pf_weights = b.a(m * TOPK * 4);
        let pf_expert_ids = b.a(m * TOPK * 4);
        let pf_stage = b.a(PREFILL_STAGE_BYTES);
        let group_slot_ids = b.a(if group_tokens > 0 { m * TOPK * 4 } else { 0 });
        let group_uploads = b.a(if group_tokens > 0 { 2 * PREFILL_STAGE_BUFFERS * wave_bytes(m) } else { 0 });
        // Grouped MoE is complete before MTP starts. Only group_streams
        // survives into per-chunk readout, so share this temporary arena.
        let group_begin = b.off;
        let group_moe_x_rot = b.a(group_tokens * LATENT * 4);
        let group_moe_z_acc = b.a(group_tokens * LATENT * 4);
        // Q39.24 fixed-point accumulator: 100% wave-order-invariant on GPU.
        let group_moe_z_acc_i64 = b.a(group_tokens * LATENT * 8);
        let group_shared_out = b.a(group_tokens * DIM * 2);
        let group_end = b.off;
        b.off = group_begin;
        let mtp_concat = b.a(m * 6144 * 2);
        let mtp_h0 = b.a(m * DIM * 2);
        let mtp_h1 = b.a(m * DIM * 2);
        let mtp_h2 = b.a(m * DIM * 2);
        let mtp_h_out = b.a(m * DIM * 2);
        b.off = b.off.max(group_end);
        let moe_cpu_out = b.a(m * LATENT * 4);
        let moe_counters = b.a(28 * 512 * 4);
        let reap_saliency = b.a(28 * 512 * 4);
        let router_logits = b.a(m * 512 * 4);
        let mtp_h_in = b.a(DIM * 2);
        // Lookahead consumes its input on compute before DSA can start.
        // Both it and the packed indexer queries fit in the norm workspace.
        let look_x = x_aux;
        let look_ids = b.a(m * TOPK * 4);
        let look_weights = b.a(m * TOPK * 4);
        let logits = b.a(LOGIT_ROWS * VOCAB * 4);
        let probs = b.a(VOCAB * 4);
        let mtp_draft_probs = b.a((LOGIT_ROWS - 1) * VOCAB * 4);
        let spec_probs = b.a(VOCAB * 4);
        let spec_result = b.a(8);
        let sample_id = b.a(256);
        let sample_max = b.a(256);
        let total = ((b.off + 255) & !255) as usize;
        ScratchLayout {
            streams,
            embed,
            x_attn,
            x_sc,
            x_ffn,
            x_aux,
            trunk_out,
            h_final,
            gdp_q,
            gdp_k,
            gdp_v,
            gdp_q_conv,
            gdp_k_conv,
            gdp_v_conv,
            gdp_gate,
            gdp_decay,
            gdp_beta,
            gdp_z,
            dsa_q,
            dsa_k,
            dsa_v,
            dsa_attn,
            dsa_qidx,
            dsa_idx_wk,
            dsa_idx_wp,
            dsa_scores,
            dsa_scores_b,
            dsa_topk,
            dsa_topk_b,
            dsa_partials,
            dsa_partials_b,
            dense_h,
            imma_x_q,
            imma_x_scale,
            group_imma_scale,
            indexer_bytes,
            moe_z,
            moe_z_rot,
            moe_z_out,
            moe_z_slots,
            moe_z_norm,
            moe_routed_out,
            moe_shared_h,
            moe_shared_out,
            moe_ids,
            moe_weights,
            moe_weights_dev,
            moe_record_addrs,
            moe_h_addrs,
            pf_tok_ids,
            pf_slot_ids,
            pf_weights,
            pf_expert_ids,
            pf_stage,
            group_slot_ids,
            group_uploads,
            group_streams,
            group_moe_x_rot,
            group_moe_z_acc,
            group_moe_z_acc_i64,
            group_shared_out,
            moe_h_rot,
            moe_cpu_out,
            moe_counters,
            reap_saliency,
            router_logits,
            mtp_concat,
            mtp_h0,
            mtp_h1,
            mtp_h2,
            mtp_h_out,
            mtp_h_in,
            look_x,
            look_ids,
            look_weights,
            logits,
            probs,
            mtp_draft_probs,
            spec_probs,
            spec_result,
            sample_id,
            sample_max,
            group_tokens,
            total,
        }
    }
}

/// Rollback is live only from speculative verification to restore, never
/// during prompt prefill. Keep MAX_VERIFY decode stream rows untouched and
/// borrow idle prefill-only scratch regions (streams tail + group MoE + moe_z_slots)
/// so M=8 (7-snapshot) verification requires 0 extra VRAM.
pub(crate) fn fits_snapshots(m: usize, chunks: usize) -> bool {
    let lb = crate::state::snapshot_layer_bytes();
    let g = if chunks > 1 { chunks.min(RESIDENT_CHUNKS) } else { 0 };
    let group_tokens = g * m;
    let s0_bytes = group_tokens.max(m) * 3 * DIM * 4;
    let s0_used = (crate::state::MAX_VERIFY * 3 * DIM * 4 + 255) & !255;
    let n0 = s0_bytes.saturating_sub(s0_used) / lb;
    let n1 = (group_tokens * (LATENT * 16 + DIM * 2)) / lb;
    let s2_used = (crate::state::MAX_VERIFY * TOPK * LATENT * 4 + 255) & !255;
    let n2 = (m * TOPK * LATENT * 4).saturating_sub(s2_used) / lb;
    n0 + n1 + n2 >= crate::state::GDP_LAYERS
}

pub struct Scratch {
    buf: Arc<cuda::DeviceBuf>,
    pub layout: ScratchLayout,
    pub m_cap: usize,
    pub ctx: usize,
    pub group_cap_chunks: usize,
}

impl Scratch {
    /// Routed BF16 deltas and final readouts survive the dense pass.
    /// The tail is consumed before the last router fence permits expert
    /// DMA into pf_stage. MTP has its own resident experts.
    pub(crate) fn streamed_output(&self, off: usize, rows: usize) -> u64 {
        let split = READOUT_CHUNKS * self.m_cap;
        if off < split {
            assert!(off + rows <= split);
            self.p(self.layout.group_streams) + (off * DIM * 2) as u64
        } else {
            assert!((off + rows - split) * DIM * 2 <= PREFILL_STAGE_BYTES);
            self.p(self.layout.pf_stage) + ((off - split) * DIM * 2) as u64
        }
    }

    /// Borrow only whole tensor-core tiles; the final launch may be shorter.
    pub(crate) fn indexer_batch(&self, rows: usize, keys: usize) -> usize {
        if rows <= DSA_BATCH {
            return DSA_BATCH;
        }
        let cap = (self.layout.indexer_bytes / (keys * 4)).min(self.m_cap) & !15;
        if cap >= 32 { cap } else { DSA_BATCH }
    }

    /// A full logical batch must reach MQA together to preserve its split
    /// count. For tiny M at deep positions, tile scores only, accumulating
    /// the indices in the same order. At M=512 even 16 x 1M fits dense_h.
    pub(crate) fn score_tile(&self, batch: usize, keys: usize) -> (u64, usize) {
        if batch > DSA_BATCH || (keys > SCORE_KEYS && batch * keys * 4 <= self.layout.indexer_bytes) {
            (self.p(self.layout.dense_h), batch)
        } else {
            (self.p(self.layout.dsa_scores_b), batch.min(DSA_BATCH * SCORE_KEYS / keys))
        }
    }

    /// After top-k, reuse dead score storage for complete 12-split waves.
    pub(crate) fn mqa_batch(&self) -> usize {
        let rows = self.layout.indexer_bytes / (16 * 12 * 260 * 4);
        rows.min(MQA_BATCH) / DSA_BATCH * DSA_BATCH
    }

    pub fn alloc(m_cap: usize, ctx: usize, group_chunks: usize) -> EResult<Scratch> {
        let layout = ScratchLayout::new(m_cap, ctx, group_chunks);
        let buf = Arc::new(cuda::DeviceBuf::alloc(layout.total)?);
        let group_cap_chunks = if group_chunks > 1 && m_cap > 0 {
            layout.group_tokens / m_cap
        } else {
            0
        };
        Ok(Scratch {
            buf,
            layout,
            m_cap,
            ctx,
            group_cap_chunks,
        })
    }
    #[inline]
    pub fn base(&self) -> u64 {
        self.buf.ptr() as u64
    }
    #[inline]
    pub fn p(&self, off: u64) -> u64 {
        self.base() + off
    }
    pub fn raw(&self) -> &cuda::DeviceBuf {
        &self.buf
    }
    pub(crate) fn snapshot_regions(&self) -> Option<(Arc<cuda::DeviceBuf>, [u64; 3], usize, usize)> {
        let lay = self.layout;
        let lb = crate::state::snapshot_layer_bytes();
        let s0_off = (lay.group_streams as usize + crate::state::MAX_VERIFY * 3 * DIM * 4 + 255) & !255;
        let s0_end = lay.embed as usize;
        let n0 = s0_end.saturating_sub(s0_off) / lb;
        if n0 >= crate::state::GDP_LAYERS {
            let b0 = self.base() + s0_off as u64;
            return Some((Arc::clone(&self.buf), [b0, b0, b0], crate::state::GDP_LAYERS, crate::state::GDP_LAYERS));
        }
        let s1_off = lay.group_moe_x_rot as usize;
        let s1_end = lay.moe_cpu_out as usize;
        let n1 = s1_end.saturating_sub(s1_off) / lb;
        let s2_off =
            (lay.moe_z_slots as usize + crate::state::MAX_VERIFY * TOPK * LATENT * 4 + 255) & !255;
        let s2_end = lay.moe_shared_h as usize;
        let n2 = s2_end.saturating_sub(s2_off) / lb;
        if n0 + n1 + n2 >= crate::state::GDP_LAYERS {
            let split1 = n0.min(crate::state::GDP_LAYERS);
            let split2 = (n0 + n1).min(crate::state::GDP_LAYERS);
            let b0 = self.base() + s0_off as u64;
            let b1 = self.base() + s1_off as u64;
            let b2 = self.base() + s2_off as u64;
            return Some((Arc::clone(&self.buf), [b0, b1, b2], split1, split2));
        }
        None
    }
    pub fn counters(&self) -> u64 {
        self.p(self.layout.moe_counters)
    }
    pub fn reap_saliency(&self) -> u64 {
        self.p(self.layout.reap_saliency)
    }
}

pub fn scratch_bytes(m_cap: usize, ctx: usize, group_chunks: usize) -> usize {
    ScratchLayout::new(m_cap, ctx, group_chunks).total
}

#[allow(dead_code)]
pub fn ctx_used(_gpu: &Gpu) {}
