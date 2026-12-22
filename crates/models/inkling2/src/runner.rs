//! `thinkingmachines/Inkling-2-Mini` Looped-48 MoE + 3-layer DSpark RTX 5070 (`sm_120a`) runner.
//!
//! Architecture highlights:
//! - **Killer RTX 5070 Layout**: ALL 12 looped core layers (`6..17`, `6.41 GiB`) + dense weights
//!   + 3-layer DSpark drafter permanently pinned in VRAM (`0` PCIe during all 36 core visits = 75%!).
//! - **2-slot double-buffered async PCIe staging** for prelude (`0..5`) & epilogue (`18..23`),
//!   transferring ONLY the unique routed experts per wave (`8` experts = `34 MiB` NVFP4 / `63 MiB` MXFP8
//!   for `M=1` decode!) overlapped with GPU compute on a high-priority DMA stream.
//! - **Exact Looped-48 Block Attention Residuals & Cross-Pass `MessageController`** (`passes 2 & 3`).
//! - **Exact NoPE + `rel_logits` + Sink + Channel Gate** attention with `log_scaling` tau and 4-tap `sconv`.
//! - **3-layer DSpark Drafter** (`local=[0,2]`, `global=[1]`, NeoX RoPE `theta=1e6`, non-causal `block_size=8`,
//!   taps `[5, 23, 41, 48]`, rank-256 Markov RNN, lossless Shared-Gumbel speculative verification,
//!   exact 3-tap sconv state rollback).

use crate::config::{Inkling2Config, VirtualVisit};
use crate::kernels::{Inkling2Kernels, MoeTile};
use crate::lamq_weights::{
    Inkling2WeightsFormat, LamqExpertBucket, LamqInkling2Weights, LamqLayerAttnKind, LamqLinear,
};
use crate::weights::{
    ControllerWeights, DSparkWeights, Inkling2Weights, LayerAttnDense, LayerMoEStorage, StageLayout,
};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, Event, PinnedBuf, Stream};
use nemochonk_kernels::{Bf16GemmKernels, GpuContext};
use nemochonk_quant_lowbit::{lamq::hadamard_factors, LowbitSm120Kernels};
use nemochonk_runtime::{
    gumbel::{sample_shared_gumbel, SampleConfig},
    EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary, InferenceAffinity,
    ModelRunner,
};
use nemochonk_tokenizer::{HfBpe, HfChatDialect, Tokenizer};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const SWA_RING_CAP: usize = 1032; // sliding_window (1024) + block_size (8) => zero rollback!
const MAX_VERIFY_COLS: usize = 8; // DSpark block_size = 8 (1 anchor + 7 drafts)
const PREFILL_CHUNK_NATIVE: usize = 384;
const PREFILL_CHUNK_LAMQ: usize = 128;
const ATTN_DECODE_SPLITS: usize = 16;

#[derive(Debug, Clone)]
pub struct Inkling2RunnerConfig {
    pub model_dir: PathBuf,
    pub ctx: usize,
    pub use_dspark: bool,
    pub vram_core_layers_override: Option<usize>,
    /// Optional explicit directory containing `mtp.safetensors` (useful when attaching
    /// DSpark to `Inkling-2-Mini-LAMQ-8.9GB`; auto-checks sibling `../Inkling-2-Mini/` if unset).
    pub dspark_dir: Option<PathBuf>,
    /// Optional cap on DSpark draft tokens per round (`1..=7`, default `7` = `block_size - 1`).
    pub draft_k: Option<usize>,
}

impl Inkling2RunnerConfig {
    pub fn from_dir(model_dir: impl AsRef<Path>, ctx: usize, use_dspark: bool) -> Self {
        Inkling2RunnerConfig {
            model_dir: model_dir.as_ref().to_path_buf(),
            ctx,
            use_dspark,
            vram_core_layers_override: None,
            dspark_dir: None,
            draft_k: None,
        }
    }

    fn resolve_mtp_path(&self, format: Inkling2WeightsFormat) -> Option<PathBuf> {
        if !self.use_dspark {
            return None;
        }
        if let Some(ref d) = self.dspark_dir {
            let p = d.join("mtp.safetensors");
            if p.exists() {
                return Some(p);
            }
        }
        let local = self.model_dir.join("mtp.safetensors");
        if local.exists() {
            return Some(local);
        }
        if format == Inkling2WeightsFormat::LamqTrellis {
            if let Some(parent) = self.model_dir.parent() {
                let sibling = parent.join("Inkling-2-Mini").join("mtp.safetensors");
                if sibling.exists() {
                    return Some(sibling);
                }
            }
        }
        None
    }
}

/// One streamed MoE wave: active global expert IDs, grouped tiles, and route row maps.
#[derive(Debug, Clone)]
pub struct MoeWave {
    pub experts: Vec<usize>,
    pub tiles: Vec<MoeTile>,
    pub w13_src_rows: Vec<i32>,
    pub w13_dst_rows: Vec<i32>,
    pub w2_rows: Vec<i32>,
}

/// Pure-CPU grouping of routed `(token, k) -> expert_id` into compact `MoeTile`s (max 8 routes/tile).
/// Works identically for VRAM-resident experts (all 128 in one wave) and streamed DDR5 waves!
pub fn build_moe_wave_plan(expert_ids: &[i32], top_k: usize, wave_cap: usize) -> Vec<MoeWave> {
    // Group route indices by global expert ID (deterministic sorted order).
    let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (route_idx, &eid) in expert_ids.iter().enumerate() {
        by_expert.entry(eid as usize).or_default().push(route_idx);
    }
    let active: Vec<(usize, Vec<usize>)> = by_expert.into_iter().collect();
    let cap = wave_cap.max(1);
    let mut waves = Vec::with_capacity(active.len().div_ceil(cap));

    for chunk in active.chunks(cap) {
        let mut experts = Vec::with_capacity(chunk.len());
        let mut tiles = Vec::new();
        let mut w13_src_rows = Vec::new();
        let mut w13_dst_rows = Vec::new();
        let mut w2_rows = Vec::new();

        for (local_slot, (eid, routes)) in chunk.iter().enumerate() {
            experts.push(*eid);
            for tile_routes in routes.chunks(8) {
                let start = w13_src_rows.len() as i32;
                for &r in tile_routes {
                    w13_src_rows.push((r / top_k) as i32);
                    w13_dst_rows.push(r as i32);
                    w2_rows.push(r as i32);
                }
                tiles.push(MoeTile {
                    expert_slot: local_slot as i32,
                    tile_start: start,
                    tile_len: tile_routes.len() as i32,
                });
            }
        }
        waves.push(MoeWave {
            experts,
            tiles,
            w13_src_rows,
            w13_dst_rows,
            w2_rows,
        });
    }
    waves
}

/// Build direct VRAM-resident tiles (`expert_slot = global_expert_id`).
pub fn build_vram_moe_tiles(
    expert_ids: &[i32],
    top_k: usize,
) -> (Vec<MoeTile>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (route_idx, &eid) in expert_ids.iter().enumerate() {
        by_expert.entry(eid as usize).or_default().push(route_idx);
    }
    let mut tiles = Vec::new();
    let mut w13_src_rows = Vec::new();
    let mut w13_dst_rows = Vec::new();
    let mut w2_rows = Vec::new();
    for (eid, routes) in by_expert {
        for tile_routes in routes.chunks(8) {
            let start = w13_src_rows.len() as i32;
            for &r in tile_routes {
                w13_src_rows.push((r / top_k) as i32);
                w13_dst_rows.push(r as i32);
                w2_rows.push(r as i32);
            }
            tiles.push(MoeTile {
                expert_slot: eid as i32,
                tile_start: start,
                tile_len: tile_routes.len() as i32,
            });
        }
    }
    (tiles, w13_src_rows, w13_dst_rows, w2_rows)
}

fn zero_device_buf(buf: &DeviceBuf) -> EResult<()> {
    let zeros = vec![0u8; buf.len()];
    buf.copy_from_host(&zeros)?;
    Ok(())
}

fn zero_device_buf_stream(gpu: &GpuContext, buf: &DeviceBuf, stream: &Stream) -> EResult<()> {
    let zeros = vec![0u8; buf.len()];
    gpu.h2d(buf.ptr(), &zeros, stream)
}

/// Upload all waves' tile metadata ONCE on `gpu.compute` via pinned staging.
/// Safe because `run_moe_layer` has just synchronized `gpu.compute` on `host_ids` D2H.
fn upload_tile_meta_async(
    gpu: &GpuContext,
    scratch: &mut TargetScratch,
    tiles: &[MoeTile],
    w13_src: &[i32],
    w13_dst: &[i32],
    w2_rows: &[i32],
) -> EResult<()> {
    let tb = unsafe {
        std::slice::from_raw_parts(
            tiles.as_ptr() as *const u8,
            std::mem::size_of_val(tiles),
        )
    };
    let sb =
        unsafe { std::slice::from_raw_parts(w13_src.as_ptr() as *const u8, w13_src.len() * 4) };
    let db =
        unsafe { std::slice::from_raw_parts(w13_dst.as_ptr() as *const u8, w13_dst.len() * 4) };
    let wb =
        unsafe { std::slice::from_raw_parts(w2_rows.as_ptr() as *const u8, w2_rows.len() * 4) };

    let o1 = tb.len();
    let o2 = o1 + sb.len();
    let o3 = o2 + db.len();
    let o4 = o3 + wb.len();
    let pin = scratch.meta_pin.as_mut_slice();
    pin[..o1].copy_from_slice(tb);
    pin[o1..o2].copy_from_slice(sb);
    pin[o2..o3].copy_from_slice(db);
    pin[o3..o4].copy_from_slice(wb);

    let pin_ro = scratch.meta_pin.as_slice();
    gpu.h2d(scratch.d_tiles.ptr(), &pin_ro[..o1], &gpu.compute)?;
    gpu.h2d(scratch.d_w13_src.ptr(), &pin_ro[o1..o2], &gpu.compute)?;
    gpu.h2d(scratch.d_w13_dst.ptr(), &pin_ro[o2..o3], &gpu.compute)?;
    gpu.h2d(scratch.d_w2_rows.ptr(), &pin_ro[o3..o4], &gpu.compute)?;
    Ok(())
}

struct TargetKvAndState {
    /// 40 local visits: `[SWA_RING_CAP, 8, 128]` BF16 each.
    local_k: Vec<DeviceBuf>,
    local_v: Vec<DeviceBuf>,
    /// 8 global visits: `[max_ctx, 8, 128]` BF16 each.
    global_k: Vec<DeviceBuf>,
    global_v: Vec<DeviceBuf>,
    /// 48-visit 3-tap sconv state: `[48, 3, 6656]` BF16 (`1.83 MiB`)!
    sconv_state: DeviceBuf,
    /// Double-buffered next sconv state during forward pass.
    sconv_next: DeviceBuf,
    /// Raw sconv inputs recorded during speculative verify: `[48, MAX_VERIFY_COLS, 6656]` BF16 (`4.88 MiB`).
    sconv_raw_verify: DeviceBuf,
    sconv_stride: usize,
    visits: usize,
}

impl TargetKvAndState {
    fn alloc(cfg: &Inkling2Config, max_ctx: usize) -> EResult<Self> {
        let kv_w = cfg.num_key_value_heads * cfg.head_dim * 2; // 2048 B
        let n_local = cfg.execution_local_count();
        let n_global = cfg.execution_global_count();
        let mut local_k = Vec::with_capacity(n_local);
        let mut local_v = Vec::with_capacity(n_local);
        for _ in 0..n_local {
            local_k.push(DeviceBuf::alloc(SWA_RING_CAP * kv_w)?);
            local_v.push(DeviceBuf::alloc(SWA_RING_CAP * kv_w)?);
        }
        let mut global_k = Vec::with_capacity(n_global);
        let mut global_v = Vec::with_capacity(n_global);
        for _ in 0..n_global {
            global_k.push(DeviceBuf::alloc(max_ctx * kv_w)?);
            global_v.push(DeviceBuf::alloc(max_ctx * kv_w)?);
        }
        let visits = cfg.execution_layer_count();
        let sconv_stride = cfg.sconv_state_width();
        let sconv_state = DeviceBuf::alloc(visits * 3 * sconv_stride * 2)?;
        let sconv_next = DeviceBuf::alloc(visits * 3 * sconv_stride * 2)?;
        let sconv_raw_verify = DeviceBuf::alloc(visits * MAX_VERIFY_COLS * sconv_stride * 2)?;
        zero_device_buf(&sconv_state)?;
        Ok(TargetKvAndState {
            local_k,
            local_v,
            global_k,
            global_v,
            sconv_state,
            sconv_next,
            sconv_raw_verify,
            sconv_stride,
            visits,
        })
    }

    fn reset(&self, gpu: &GpuContext) -> EResult<()> {
        zero_device_buf_stream(gpu, &self.sconv_state, &gpu.compute)
    }

    #[inline]
    fn state_visit_bytes(&self) -> usize {
        3 * self.sconv_stride * 2
    }
}

struct DSparkState {
    weights: DSparkWeights,
    /// Per-layer KV cache (local layers `[0, 2]` use cyclic `SWA_RING_CAP`, global `[1]` uses `max_ctx`).
    k_cache: Vec<DeviceBuf>,
    v_cache: Vec<DeviceBuf>,
    ring_caps: Vec<usize>,
    /// Last accepted target feature `f_rnn` (`[2304]` BF16) for next proposal block!
    last_f_rnn: DeviceBuf,
    /// Scratch for context injection (`M <= PREFILL_CHUNK`).
    ctx_mixed: DeviceBuf,   // [PREFILL_CHUNK, 2304] BF16
    ctx_kv: DeviceBuf,      // [PREFILL_CHUNK, 2048] BF16
    f_rnn_batch: DeviceBuf, // [PREFILL_CHUNK, 2304] BF16
    /// Scratch for 8-token draft block forward (`block_size = 8`).
    blk_x: DeviceBuf,        // [8, 2304] BF16
    blk_norm: DeviceBuf,     // [8, 2304] BF16
    blk_qkv: DeviceBuf,      // [8, 5120] BF16
    blk_q: DeviceBuf,        // [8, 3072] BF16
    blk_attn: DeviceBuf,     // [8, 3072] BF16
    blk_sub: DeviceBuf,      // [8, 2304] BF16
    blk_gu: DeviceBuf,       // [8, 18432] BF16
    blk_mid: DeviceBuf,      // [8, 9216] BF16
    /// Markov RNN scratch (`gamma = 7` steps).
    base_logits: DeviceBuf,  // [7, unpadded_vocab] BF16
    rnn_state_a: DeviceBuf,  // [256] BF16
    rnn_state_b: DeviceBuf,  // [256] BF16
    rnn_w1_row: DeviceBuf,   // [256] BF16 (512 B single-token row H2D from host markov_w1)
    rnn_in: DeviceBuf,       // [5120] BF16
    rnn_proj: DeviceBuf,     // [768] BF16
    rnn_latent: DeviceBuf,   // [256] BF16
    bias_logits: DeviceBuf,  // [unpadded_vocab] BF16
    step_logits: DeviceBuf,  // [unpadded_vocab] FP32
}

impl DSparkState {
    fn new(weights: DSparkWeights, max_ctx: usize) -> EResult<Self> {
        let c = &weights.cfg;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let kv_w = kv_dim * 2;
        let v = weights.unpadded_vocab_size;
        let blk = c.block_size;
        let gamma = c.gamma();
        let rank = c.markov_rank;

        let mut k_cache = Vec::with_capacity(c.num_hidden_layers);
        let mut v_cache = Vec::with_capacity(c.num_hidden_layers);
        let mut ring_caps = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let (cap, rcap) = if c.is_local(l) {
                (c.sliding_window_size + blk, c.sliding_window_size + blk)
            } else {
                (max_ctx, 0)
            };
            k_cache.push(DeviceBuf::alloc(cap * kv_w)?);
            v_cache.push(DeviceBuf::alloc(cap * kv_w)?);
            ring_caps.push(rcap);
        }

        let last_f_rnn = DeviceBuf::alloc(h * 2)?;
        zero_device_buf(&last_f_rnn)?;

        Ok(DSparkState {
            weights,
            k_cache,
            v_cache,
            ring_caps,
            last_f_rnn,
            ctx_mixed: DeviceBuf::alloc(PREFILL_CHUNK_NATIVE * h * 2)?,
            ctx_kv: DeviceBuf::alloc(PREFILL_CHUNK_NATIVE * 2 * kv_dim * 2)?,
            f_rnn_batch: DeviceBuf::alloc(PREFILL_CHUNK_NATIVE * h * 2)?,
            blk_x: DeviceBuf::alloc(blk * h * 2)?,
            blk_norm: DeviceBuf::alloc(blk * h * 2)?,
            blk_qkv: DeviceBuf::alloc(blk * (q_dim + 2 * kv_dim) * 2)?,
            blk_q: DeviceBuf::alloc(blk * q_dim * 2)?,
            blk_attn: DeviceBuf::alloc(blk * q_dim * 2)?,
            blk_sub: DeviceBuf::alloc(blk * h * 2)?,
            blk_gu: DeviceBuf::alloc(blk * 2 * f * 2)?,
            blk_mid: DeviceBuf::alloc(blk * f * 2)?,
            base_logits: DeviceBuf::alloc(gamma * v * 2)?,
            rnn_state_a: DeviceBuf::alloc(rank * 2)?,
            rnn_state_b: DeviceBuf::alloc(rank * 2)?,
            rnn_w1_row: DeviceBuf::alloc(rank * 2)?,
            rnn_in: DeviceBuf::alloc((2 * rank + 2 * h) * 2)?,
            rnn_proj: DeviceBuf::alloc(3 * rank * 2)?,
            rnn_latent: DeviceBuf::alloc(rank * 2)?,
            bias_logits: DeviceBuf::alloc(v * 2)?,
            step_logits: DeviceBuf::alloc(v * 4)?,
        })
    }
}

struct TargetScratch {
    // Residual blocks + partial + prelude save + message bank (all BF16 [M, H])
    partial: DeviceBuf,
    blocks: [DeviceBuf; 4],
    prelude_block0: DeviceBuf,
    prelude_partial: DeviceBuf,
    msg_bank: [DeviceBuf; 2],
    // Block Attention Residual FP32 streams ([4, M, H] for messages, [3, M, H] for streams & modulated)
    streams_f32: DeviceBuf,
    messages_f32: DeviceBuf,
    ctrl_out_f32: DeviceBuf,
    ctrl_norm_bf16: DeviceBuf,   // [3, M, 2*H] BF16
    ctrl_hidden_bf16: DeviceBuf, // [M, 64] BF16
    // Attention projections & buffers
    x_norm: DeviceBuf,       // [3, M, H] BF16 (Q/K/V normalized inputs)
    qkv_proj: DeviceBuf,     // [M, 8600] BF16
    k_proj_buf: DeviceBuf,   // [M, 1056] BF16 (global [wk, k_dyn] or local separate k)
    v_proj_buf: DeviceBuf,   // [M, 1056] BF16
    k_conv_out: DeviceBuf,   // [M, 1024] BF16
    v_conv_out: DeviceBuf,   // [M, 1024] BF16
    q_prep: DeviceBuf,       // [M, 3072] BF16
    r_prep: DeviceBuf,       // [M, 384] BF16
    rel_logits: DeviceBuf,   // [M, 24, 1024] BF16
    attn_out: DeviceBuf,     // [M, 3072] BF16
    attn_proj: DeviceBuf,    // [M, H] BF16
    attn_conv: DeviceBuf,    // [M, H] BF16
    part_out: DeviceBuf,     // [MAX_VERIFY_COLS, 24, SPLITS, 128] FP32
    part_m: DeviceBuf,       // [MAX_VERIFY_COLS, 24, SPLITS] FP32
    part_l: DeviceBuf,       // [MAX_VERIFY_COLS, 24, SPLITS] FP32
    // MoE buffers
    router_logits: DeviceBuf,  // [M, 128] FP32
    expert_ids: DeviceBuf,     // [M, 8] i32
    expert_weights: DeviceBuf, // [M, 8] f32
    x_q_codes: DeviceBuf,      // [M, H/2] u8
    x_q_scales: DeviceBuf,     // [M, H/16] u8
    x_q_amax: DeviceBuf,       // [M] f32
    w13_out: DeviceBuf,        // [M*8, 2*F] BF16
    mid_bf16: DeviceBuf,       // [M*8, F] BF16 (MXFP8 layers)
    mid_codes: DeviceBuf,      // [M*8, F/2] u8 (NVFP4 layers)
    mid_scales: DeviceBuf,     // [M*8, F/16] u8
    mid_amax: DeviceBuf,       // [M*8] f32
    w2_out: DeviceBuf,         // [M*8, H] BF16
    mlp_raw: DeviceBuf,        // [M, H] BF16
    // Grouped tile metadata on GPU (max M*8 tiles/routes across all waves, disjoint per wave!)
    d_tiles: DeviceBuf,
    d_w13_src: DeviceBuf,
    d_w13_dst: DeviceBuf,
    d_w2_rows: DeviceBuf,
    /// Pinned host staging for tile metadata (uploaded ONCE per layer on `gpu.compute`, zero race!).
    meta_pin: PinnedBuf,
    // 2-slot double-buffered async PCIe staging for streamed DDR5 MoE waves (Native only!)
    stage_slots: Option<[DeviceBuf; 2]>,
    /// Single pinned host buffer for ALL unique experts' `w13_amax` & `w2_amax` (128 * 4 * 2 = 1024 B).
    /// Written ONCE before wave loop; each wave DMAs its own disjoint read-only subslice (zero race!).
    stage_amax_pin: PinnedBuf,
    // LookAtMyQuant scratch buffers (~6.5 MiB, LAMQ only!)
    lamq: Option<LamqScratch>,
    // Target taps [4, M, H] BF16 for DSpark injection
    taps: DeviceBuf,
    // Logits [MAX_VERIFY_COLS, unpadded_vocab] FP32 + raw + argmax + device pos for CUDA graph
    raw_logits: DeviceBuf,
    logits_f32: DeviceBuf,
    argmax_ids: DeviceBuf,
    d_pos: DeviceBuf,
}

struct LamqScratch {
    rht_in_buf: DeviceBuf,      // [max_m, 3072] BF16
    lin_u_buf: DeviceBuf,       // [max_m, 3072] BF16
    lin_y_buf: DeviceBuf,       // [max_m, 3072] BF16
    head_bucket_out: DeviceBuf, // [MAX_VERIFY_COLS, max_bucket_rows] BF16
    moe_x_rot: DeviceBuf,       // [max_m, H] BF16
    moe_mid_rot: DeviceBuf,     // [max_m * 8, F] BF16
    moe_gather: DeviceBuf,      // [max_m, H] BF16
    moe_u: DeviceBuf,           // [max_m, 2*F] BF16
    moe_y: DeviceBuf,           // [max_m, 2*F] BF16
    moe_direct_rot: DeviceBuf,  // [MAX_VERIFY_COLS * 8, 2*F] BF16 (288 KiB, zero-sync decode/verify!)
}

impl LamqScratch {
    fn alloc(cfg: &Inkling2Config, max_m: usize, max_bucket_rows: usize) -> EResult<Self> {
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let max_lin = q_dim.max(h).max(2 * f);
        let max_routes = max_m * cfg.experts_per_token;
        Ok(LamqScratch {
            rht_in_buf: DeviceBuf::alloc(max_m * max_lin * 2)?,
            lin_u_buf: DeviceBuf::alloc(max_m * max_lin * 2)?,
            lin_y_buf: DeviceBuf::alloc(max_m * max_lin * 2)?,
            head_bucket_out: DeviceBuf::alloc(MAX_VERIFY_COLS * max_bucket_rows.max(1) * 2)?,
            moe_x_rot: DeviceBuf::alloc(max_m * h * 2)?,
            moe_mid_rot: DeviceBuf::alloc(max_routes * f * 2)?,
            moe_gather: DeviceBuf::alloc(max_m * h.max(f) * 2)?,
            moe_u: DeviceBuf::alloc(max_m * (2 * f).max(h) * 2)?,
            moe_y: DeviceBuf::alloc(max_m * (2 * f).max(h) * 2)?,
            moe_direct_rot: DeviceBuf::alloc(
                MAX_VERIFY_COLS * cfg.experts_per_token * (2 * f).max(h) * 2,
            )?,
        })
    }
}

impl TargetScratch {
    fn alloc(
        cfg: &Inkling2Config,
        stage_layout: &StageLayout,
        max_m: usize,
        format: Inkling2WeightsFormat,
        lamq_max_bucket_rows: usize,
    ) -> EResult<Self> {
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let n_q = cfg.num_attention_heads;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = n_q * cfg.head_dim;
        let r_dim = n_q * cfg.d_rel;
        let max_routes = max_m * cfg.experts_per_token;
        let v = cfg.unpadded_vocab_size;
        let stage_slots = if format == Inkling2WeightsFormat::NativeNvfp4Mxfp8 {
            Some([
                DeviceBuf::alloc(stage_layout.slot_bytes)?,
                DeviceBuf::alloc(stage_layout.slot_bytes)?,
            ])
        } else {
            None
        };
        let lamq = if format == Inkling2WeightsFormat::LamqTrellis {
            Some(LamqScratch::alloc(cfg, max_m, lamq_max_bucket_rows)?)
        } else {
            None
        };

        Ok(TargetScratch {
            partial: DeviceBuf::alloc(max_m * h * 2)?,
            blocks: [
                DeviceBuf::alloc(max_m * h * 2)?,
                DeviceBuf::alloc(max_m * h * 2)?,
                DeviceBuf::alloc(max_m * h * 2)?,
                DeviceBuf::alloc(max_m * h * 2)?,
            ],
            prelude_block0: DeviceBuf::alloc(max_m * h * 2)?,
            prelude_partial: DeviceBuf::alloc(max_m * h * 2)?,
            msg_bank: [
                DeviceBuf::alloc(max_m * h * 2)?,
                DeviceBuf::alloc(max_m * h * 2)?,
            ],
            streams_f32: DeviceBuf::alloc(3 * max_m * h * 4)?,
            messages_f32: DeviceBuf::alloc(4 * max_m * h * 4)?,
            ctrl_out_f32: DeviceBuf::alloc(3 * max_m * h * 4)?,
            ctrl_norm_bf16: DeviceBuf::alloc(3 * max_m * (2 * h) * 2)?,
            ctrl_hidden_bf16: DeviceBuf::alloc(max_m * 64 * 2)?,
            x_norm: DeviceBuf::alloc(3 * max_m * h * 2)?,
            qkv_proj: DeviceBuf::alloc(max_m * (q_dim + r_dim + q_dim + n_q + 2 * kv_dim) * 2)?,
            k_proj_buf: DeviceBuf::alloc(max_m * (kv_dim + cfg.num_key_value_heads * 4) * 2)?,
            v_proj_buf: DeviceBuf::alloc(max_m * (kv_dim + cfg.num_key_value_heads * 4) * 2)?,
            k_conv_out: DeviceBuf::alloc(max_m * kv_dim * 2)?,
            v_conv_out: DeviceBuf::alloc(max_m * kv_dim * 2)?,
            q_prep: DeviceBuf::alloc(max_m * q_dim * 2)?,
            r_prep: DeviceBuf::alloc(max_m * r_dim * 2)?,
            rel_logits: DeviceBuf::alloc(max_m * n_q * cfg.rel_extent * 2)?,
            attn_out: DeviceBuf::alloc(max_m * q_dim * 2)?,
            attn_proj: DeviceBuf::alloc(max_m * h * 2)?,
            attn_conv: DeviceBuf::alloc(max_m * h * 2)?,
            part_out: DeviceBuf::alloc(MAX_VERIFY_COLS * n_q * ATTN_DECODE_SPLITS * cfg.head_dim * 4)?,
            part_m: DeviceBuf::alloc(MAX_VERIFY_COLS * n_q * ATTN_DECODE_SPLITS * 4)?,
            part_l: DeviceBuf::alloc(MAX_VERIFY_COLS * n_q * ATTN_DECODE_SPLITS * 4)?,
            router_logits: DeviceBuf::alloc(max_m * cfg.num_routed_experts * 4)?,
            expert_ids: DeviceBuf::alloc(max_routes * 4)?,
            expert_weights: DeviceBuf::alloc(max_routes * 4)?,
            x_q_codes: DeviceBuf::alloc(max_m * (h / 2))?,
            x_q_scales: DeviceBuf::alloc(max_m * (h / 16))?,
            x_q_amax: DeviceBuf::alloc(max_m * 4)?,
            w13_out: DeviceBuf::alloc(max_routes * (2 * f) * 2)?,
            mid_bf16: DeviceBuf::alloc(max_routes * f * 2)?,
            mid_codes: DeviceBuf::alloc(max_routes * (f / 2))?,
            mid_scales: DeviceBuf::alloc(max_routes * (f / 16))?,
            mid_amax: DeviceBuf::alloc(max_routes * 4)?,
            w2_out: DeviceBuf::alloc(max_routes * h * 2)?,
            mlp_raw: DeviceBuf::alloc(max_m * h * 2)?,
            d_tiles: DeviceBuf::alloc(max_routes * std::mem::size_of::<MoeTile>())?,
            d_w13_src: DeviceBuf::alloc(max_routes * 4)?,
            d_w13_dst: DeviceBuf::alloc(max_routes * 4)?,
            d_w2_rows: DeviceBuf::alloc(max_routes * 4)?,
            meta_pin: PinnedBuf::alloc(max_routes * (std::mem::size_of::<MoeTile>() + 12))?,
            stage_slots,
            stage_amax_pin: PinnedBuf::alloc(1024)?,
            lamq,
            taps: DeviceBuf::alloc(4 * max_m * h * 2)?,
            raw_logits: DeviceBuf::alloc(MAX_VERIFY_COLS * v * 4)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_COLS * v * 4)?,
            argmax_ids: DeviceBuf::alloc(MAX_VERIFY_COLS * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
        })
    }
}

/// Pluggable weight backend: native NVFP4/MXFP8 OR 100%-VRAM LookAtMyQuant (`lamq_trellis` v4).
pub enum WeightBackend {
    Native(Box<Inkling2Weights>),
    Lamq(Box<LamqInkling2Weights>),
}

impl WeightBackend {
    #[inline]
    pub fn format(&self) -> Inkling2WeightsFormat {
        match self {
            WeightBackend::Native(_) => Inkling2WeightsFormat::NativeNvfp4Mxfp8,
            WeightBackend::Lamq(_) => Inkling2WeightsFormat::LamqTrellis,
        }
    }

    #[inline]
    fn embed_norm_ptr(&self) -> u64 {
        match self {
            WeightBackend::Native(w) => w.embed_norm.ptr(),
            WeightBackend::Lamq(w) => w.embed_norm.ptr(),
        }
    }

    #[inline]
    fn final_norm_ptr(&self) -> u64 {
        match self {
            WeightBackend::Native(w) => w.final_norm.ptr(),
            WeightBackend::Lamq(w) => w.final_norm.ptr(),
        }
    }

    #[inline]
    fn attn_res_attn_query_ptr(&self, idx: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.attn_res_attn_queries[idx].ptr(),
            WeightBackend::Lamq(w) => w.attn_res_attn_queries[idx].ptr(),
        }
    }

    #[inline]
    fn attn_res_mlp_query_ptr(&self, idx: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.attn_res_mlp_queries[idx].ptr(),
            WeightBackend::Lamq(w) => w.attn_res_mlp_queries[idx].ptr(),
        }
    }

    #[inline]
    fn attn_res_output_query_ptr(&self) -> u64 {
        match self {
            WeightBackend::Native(w) => w.attn_res_output_query.ptr(),
            WeightBackend::Lamq(w) => w.attn_res_output_query.ptr(),
        }
    }

    #[inline]
    fn loop_msg_query_ptr(&self, core_idx: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.loop_msg_queries.as_ref().unwrap()[core_idx].ptr(),
            WeightBackend::Lamq(w) => w.loop_msg_queries.as_ref().unwrap()[core_idx].ptr(),
        }
    }

    #[inline]
    fn layer_controllers(&self, l: usize) -> &[ControllerWeights; 4] {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].controllers.as_ref().unwrap(),
            WeightBackend::Lamq(w) => w.layers[l].controllers.as_ref().unwrap(),
        }
    }

    #[inline]
    fn layer_q_scale_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].q_scale.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].q_scale.ptr(),
        }
    }

    #[inline]
    fn layer_rel_scale_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].rel_scale.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].rel_scale.ptr(),
        }
    }

    #[inline]
    fn layer_rel_proj_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].rel_proj.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].rel_proj.ptr(),
        }
    }

    #[inline]
    fn layer_attn_sconv_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].attn_sconv_w.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].attn_sconv_w.ptr(),
        }
    }

    #[inline]
    fn layer_mlp_sconv_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].mlp_sconv_w.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].mlp_sconv_w.ptr(),
        }
    }

    #[inline]
    fn layer_mlp_norm_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].mlp_norm.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].mlp_norm.ptr(),
        }
    }

    #[inline]
    fn layer_gate_w_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].gate_w.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].gate_w.ptr(),
        }
    }

    #[inline]
    fn layer_gate_bias_ptr(&self, l: usize) -> u64 {
        match self {
            WeightBackend::Native(w) => w.dense_layers[l].gate_bias.ptr(),
            WeightBackend::Lamq(w) => w.layers[l].gate_bias.ptr(),
        }
    }
}

fn lamq_rht_in(
    lowbit: &LowbitSm120Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    x: u64,
    signs_in: u64,
    out: u64,
    rows: usize,
    n: usize,
) -> EResult<()> {
    let (a, b) = hadamard_factors(n)?;
    if b == 1 {
        lowbit.lamq_rht_sylvester(stream, x, signs_in, out, rows, n, true)
    } else {
        lowbit.lamq_rht_kronecker(stream, x, signs_in, lw.paley_ptr(b)?, out, rows, a, b, false)
    }
}

fn lamq_rht_out(
    lowbit: &LowbitSm120Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    u: u64,
    signs_out: u64,
    out: u64,
    rows: usize,
    m: usize,
) -> EResult<()> {
    let (a, b) = hadamard_factors(m)?;
    if b == 1 {
        lowbit.lamq_rht_sylvester(stream, u, signs_out, out, rows, m, false)
    } else {
        lowbit.lamq_rht_kronecker(stream, u, signs_out, lw.paley_ptr(b)?, out, rows, a, b, true)
    }
}

fn lamq_linear_from_rot(
    lowbit: &LowbitSm120Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    ls: &LamqScratch,
    lin: &LamqLinear,
    x_rot: u64,
    dst: u64,
    rows: usize,
) -> EResult<()> {
    let gemv_dst = if lin.out_rot { ls.lin_u_buf.ptr() } else { dst };
    if let Some(spec) = lin.format.rtr_spec() {
        lowbit.lamq_rtr_gemv(
            stream,
            x_rot,
            lin.codes.ptr(),
            lin.scales.ptr(),
            lw.lut_ptr(lin.format)?,
            gemv_dst,
            rows,
            lin.m,
            lin.n,
            spec,
            true,
        )?;
    } else if let Some(bits) = lin.format.lm_bits() {
        let levels = lin
            .levels
            .as_ref()
            .ok_or("missing Lloyd-Max levels in LamqLinear")?
            .ptr();
        lowbit.lamq_lm_gemv(
            stream,
            x_rot,
            lin.codes.ptr(),
            lin.scales.ptr(),
            levels,
            gemv_dst,
            rows,
            lin.m,
            lin.n,
            lin.row_bytes,
            bits,
        )?;
    } else {
        return Err(format!("unsupported LamqLinear format {:?}", lin.format).into());
    }
    if lin.out_rot {
        let s_out = lin
            .signs_out
            .as_ref()
            .ok_or("missing signs_out on out_rot LamqLinear")?
            .ptr();
        lamq_rht_out(lowbit, stream, lw, ls.lin_u_buf.ptr(), s_out, dst, rows, lin.m)?;
    }
    Ok(())
}

fn lamq_linear_exec(
    lowbit: &LowbitSm120Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    ls: &LamqScratch,
    lin: &LamqLinear,
    x: u64,
    dst: u64,
    rows: usize,
) -> EResult<()> {
    lamq_rht_in(lowbit, stream, lw, x, lin.signs_in.ptr(), ls.rht_in_buf.ptr(), rows, lin.n)?;
    lamq_linear_from_rot(lowbit, stream, lw, ls, lin, ls.rht_in_buf.ptr(), dst, rows)
}

#[allow(clippy::too_many_arguments)]
fn lamq_head_project(
    lowbit: &LowbitSm120Kernels,
    k: &Inkling2Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    ls: &LamqScratch,
    hidden_bf16: u64,
    rows: usize,
    dst_f32: u64,
    dst_bf16: u64,
    total_cols: usize,
    col_off: usize,
    mode: i32,
) -> EResult<()> {
    let h = lw.head.hidden_size;
    let vocab = lw.head.unpadded_vocab_size;
    for b in &lw.head.buckets {
        lamq_rht_in(lowbit, stream, lw, hidden_bf16, b.signs_in.ptr(), ls.rht_in_buf.ptr(), rows, h)?;
        if let Some(spec) = b.format.rtr_spec() {
            lowbit.lamq_rtr_gemv(
                stream,
                ls.rht_in_buf.ptr(),
                b.codes.ptr(),
                b.scales.ptr(),
                lw.lut_ptr(b.format)?,
                ls.head_bucket_out.ptr(),
                rows,
                b.rows,
                h,
                spec,
                true,
            )?;
        } else if let Some(bits) = b.format.lm_bits() {
            let levels = b
                .levels
                .as_ref()
                .ok_or("missing levels in LamqHeadBucket")?
                .ptr();
            lowbit.lamq_lm_gemv(
                stream,
                ls.rht_in_buf.ptr(),
                b.codes.ptr(),
                b.scales.ptr(),
                levels,
                ls.head_bucket_out.ptr(),
                rows,
                b.rows,
                h,
                b.row_bytes,
                bits,
            )?;
        } else {
            return Err(format!("unsupported LamqHeadBucket format {:?}", b.format).into());
        }
        k.scatter_vocab_cols(
            stream,
            ls.head_bucket_out.ptr(),
            b.order.ptr(),
            dst_f32,
            dst_bf16,
            rows,
            b.rows,
            vocab,
            total_cols,
            col_off,
            mode,
        )?;
    }
    Ok(())
}

pub struct Inkling2Runner {
    pub cfg: Inkling2Config,
    pub runner_cfg: Inkling2RunnerConfig,
    pub schedule: Vec<VirtualVisit>,
    pub tokenizer: Arc<HfBpe>,
    pub weights: WeightBackend,
    kv_state: TargetKvAndState,
    scratch: TargetScratch,
    dspark: Option<DSparkState>,
    k: Inkling2Kernels,
    lowbit: Option<LowbitSm120Kernels>,
    bf16: Bf16GemmKernels,
    /// Captured CUDA graph for 100%-VRAM LAMQ T=1 decode (all 48 visits + 200K head + argmax!).
    /// Declared BEFORE `gpu: GpuContext` so it destroys cleanly before the CUDA context.
    lamq_decode_graph: Option<cuda::GraphExec>,
    graphs_enabled: bool,
    gpu: GpuContext,
    model_id: String,
    prefill_chunk: usize,
    pos: usize,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_rounds: u64,
}

unsafe impl Send for Inkling2Runner {}

impl Inkling2Runner {
    pub fn new(runner_cfg: Inkling2RunnerConfig) -> EResult<Self> {
        let gpu = GpuContext::new()?;
        let cfg = Inkling2Config::load(&runner_cfg.model_dir)?;
        let format = Inkling2WeightsFormat::detect(&runner_cfg.model_dir)?;
        let schedule = cfg.virtual_schedule();

        let tok = Arc::new(HfBpe::from_file(
            runner_cfg.model_dir.join("tokenizer.json"),
            HfChatDialect::Inkling2,
            vec![cfg.eos_token_id, 200_010],
        )?);

        let k = Inkling2Kernels::load()?;
        let bf16 = Bf16GemmKernels::load()?;
        let lowbit = if format == Inkling2WeightsFormat::LamqTrellis {
            Some(LowbitSm120Kernels::load()?)
        } else {
            None
        };

        let stage_layout = StageLayout::for_config(&cfg);
        let kv_state = TargetKvAndState::alloc(&cfg, runner_cfg.ctx)?;
        let mtp_path = runner_cfg.resolve_mtp_path(format);
        let will_load_dspark = mtp_path.is_some() && cfg.dspark.is_some();

        let (weights, scratch, prefill_chunk) = match format {
            Inkling2WeightsFormat::NativeNvfp4Mxfp8 => {
                let scratch = TargetScratch::alloc(
                    &cfg,
                    &stage_layout,
                    PREFILL_CHUNK_NATIVE,
                    format,
                    0,
                )?;
                let core_total = cfg
                    .loop_cfg
                    .map(|lc| lc.core_end - lc.core_start)
                    .unwrap_or(0);
                // Auto-size VRAM-pinned core layers respecting the 1 GiB VRAM safety floor!
                // Note: kv_state & scratch are already allocated above, so only dense LLM + DSpark remain.
                let max_vram_core = if let Some(ov) = runner_cfg.vram_core_layers_override {
                    ov.min(core_total)
                } else {
                    let (free, _) = cuda::mem_get_info()?;
                    let floor = 1_050usize * (1 << 20);
                    let dense_overhead = 2_200 * (1 << 20);
                    let dspark_overhead = if will_load_dspark {
                        650 * (1 << 20) + runner_cfg.ctx * 4096
                    } else {
                        0
                    };
                    let per_core_nvfp4 = 550 * (1 << 20);
                    let avail = free.saturating_sub(floor + dense_overhead + dspark_overhead);
                    (avail / per_core_nvfp4).min(core_total)
                };
                let w = Inkling2Weights::load(&runner_cfg.model_dir, &cfg, max_vram_core)?;
                (WeightBackend::Native(Box::new(w)), scratch, PREFILL_CHUNK_NATIVE)
            }
            Inkling2WeightsFormat::LamqTrellis => {
                // 100% VRAM-resident on RTX 5070 12 GB (`~7.97 GiB` GPU weights, ZERO PCIe streaming!).
                let w = LamqInkling2Weights::load(&runner_cfg.model_dir, &cfg)?;
                let scratch = TargetScratch::alloc(
                    &cfg,
                    &stage_layout,
                    PREFILL_CHUNK_LAMQ,
                    format,
                    w.head.max_bucket_rows,
                )?;
                (WeightBackend::Lamq(Box::new(w)), scratch, PREFILL_CHUNK_LAMQ)
            }
        };

        let dspark = if let (Some(mtp), Some(dcfg)) = (mtp_path, cfg.dspark.as_ref()) {
            // Check VRAM headroom before loading optional DSpark (~620 MiB + KV) so high ctx never OOMs.
            let (vfree_now, _) = cuda::mem_get_info()?;
            let ds_need = 640usize * (1 << 20) + runner_cfg.ctx * 4096;
            let floor = 1usize << 30;
            if vfree_now < floor + ds_need {
                None
            } else {
                let dw = match &weights {
                    WeightBackend::Native(nw) => DSparkWeights::load(
                        mtp.parent().unwrap_or(&runner_cfg.model_dir),
                        dcfg,
                        cfg.unpadded_vocab_size,
                        &nw.unembed,
                        &bf16,
                        &gpu,
                    )?,
                    WeightBackend::Lamq(lw) => {
                        let lb = lowbit.as_ref().unwrap();
                        let ls = scratch.lamq.as_ref().unwrap();
                        let h = dcfg.hidden_size;
                        let rank = dcfg.markov_rank;
                        DSparkWeights::load_with_folder(
                            &mtp,
                            dcfg,
                            cfg.unpadded_vocab_size,
                            |d_ho_t, d_ho_b, fold_weight, fold_bias| {
                                // Fold bias: [1, 2304] -> [1, unpadded_vocab] BF16 (mode 1)
                                lamq_head_project(
                                    lb,
                                    &k,
                                    &gpu.compute,
                                    lw,
                                    ls,
                                    d_ho_b.ptr(),
                                    1,
                                    0,
                                    fold_bias.ptr(),
                                    1,
                                    0,
                                    1,
                                )?;
                                // Fold weight: 256 columns in chunks of MAX_VERIFY_COLS -> [vocab, 256] BF16 (mode 2)
                                let mut col0 = 0usize;
                                while col0 < rank {
                                    let chunk = (rank - col0).min(MAX_VERIFY_COLS);
                                    lamq_head_project(
                                        lb,
                                        &k,
                                        &gpu.compute,
                                        lw,
                                        ls,
                                        d_ho_t.ptr() + (col0 * h * 2) as u64,
                                        chunk,
                                        0,
                                        fold_weight.ptr(),
                                        rank,
                                        col0,
                                        2,
                                    )?;
                                    col0 += chunk;
                                }
                                gpu.compute.synchronize()?;
                                Ok(())
                            },
                        )?
                    }
                };
                Some(DSparkState::new(dw, runner_cfg.ctx)?)
            }
        } else {
            None
        };

        let model_id = runner_cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Inkling-2-Mini")
            .to_string();

        Ok(Inkling2Runner {
            cfg,
            runner_cfg,
            schedule,
            tokenizer: tok,
            weights,
            kv_state,
            scratch,
            dspark,
            k,
            lowbit,
            bf16,
            lamq_decode_graph: None,
            graphs_enabled: std::env::var("NEMOCHONK_NO_GRAPHS").as_deref() != Ok("1"),
            gpu,
            model_id,
            prefill_chunk,
            pos: 0,
            total_drafts: 0,
            total_accepted: 0,
            total_rounds: 0,
        })
    }

    pub fn weights_format(&self) -> Inkling2WeightsFormat {
        self.weights.format()
    }

    pub fn is_fully_vram_resident(&self) -> bool {
        match &self.weights {
            WeightBackend::Lamq(_) => true,
            WeightBackend::Native(w) => w.moe_layers.iter().all(LayerMoEStorage::is_vram_resident),
        }
    }

    pub fn pinned_core_layers(&self) -> usize {
        match &self.weights {
            WeightBackend::Native(w) => w.pinned_core_count,
            WeightBackend::Lamq(_) => self
                .cfg
                .loop_cfg
                .map(|lc| lc.core_end - lc.core_start)
                .unwrap_or(0),
        }
    }

    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    pub fn reset_stats(&mut self) {
        self.total_drafts = 0;
        self.total_accepted = 0;
        self.total_rounds = 0;
    }

    /// Run a greedy DSpark proposal block at the current frontier (for parity probing).
    pub fn draft_dspark_greedy(&mut self, anchor_id: u32, k_draft: usize) -> EResult<Vec<u32>> {
        self.gpu.make_current()?;
        let sc = SampleConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        };
        self.propose_dspark(anchor_id, self.pos, k_draft, sc)
    }

    /// Sequential token-by-token prefill logits (reference check against chunked prefill).
    pub fn prefill_logits_sequential(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.gpu.make_current()?;
        self.kv_state.reset(&self.gpu)?;
        self.pos = 0;
        let use_ds = self.dspark.is_some();
        for (i, &tid) in prompt_ids.iter().enumerate() {
            self.forward_target(&[tid], i, false, use_ds, false)?;
            if use_ds {
                self.inject_dspark_taps(1, 1, i)?;
            }
        }
        self.pos = prompt_ids.len();
        self.read_logits_rows(1)
    }

    /// Measure average wall & GPU decode latency per step (plus DSpark proposal latency if enabled).
    pub fn profile_decode_step(&mut self, tok: u32, iters: usize) -> EResult<String> {
        self.gpu.make_current()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            self.forward_target(&[tok], self.pos, true, false, false)?;
            let _ = self.greedy_argmax_rows(1)?;
            self.pos += 1;
        }
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let ds_str = if self.dspark.is_some() {
            let td = Instant::now();
            for _ in 0..iters {
                let _ = self.draft_dspark_greedy(tok, 3)?;
            }
            let ds_ms = td.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            format!(" | dspark_K3={ds_ms:.2} ms")
        } else {
            String::new()
        };
        // Also time a single layer's MoE vs full step to isolate MoE vs Dense+RHT+Head!
        let n_visits = self.schedule.len();
        let tm = Instant::now();
        for _ in 0..iters {
            for v in 0..n_visits {
                let l = self.schedule[v].physical_layer;
                self.run_moe_layer(l, 1)?;
            }
            self.gpu.compute.synchronize()?;
        }
        let moe_ms = tm.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let extra = if let WeightBackend::Lamq(lw) = &self.weights {
            let lb = self.lowbit.as_ref().unwrap();
            let ls = self.scratch.lamq.as_ref().unwrap();
            let th = Instant::now();
            for _ in 0..iters {
                lamq_head_project(
                    lb,
                    &self.k,
                    &self.gpu.compute,
                    lw,
                    ls,
                    self.scratch.x_norm.ptr(),
                    1,
                    self.scratch.raw_logits.ptr(),
                    0,
                    1,
                    0,
                    0,
                )?;
            }
            self.gpu.compute.synchronize()?;
            let head_ms = th.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let td = Instant::now();
            let h_bytes = (self.cfg.hidden_size * 2) as u64;
            let p72 = lw.paley_ptr(72)?;
            for _ in 0..iters {
                for v in 0..n_visits {
                    let l = self.schedule[v].physical_layer;
                    let a = &lw.layers[l].attn;
                    let x = self.scratch.x_norm.ptr();
                    let y = self.scratch.qkv_proj.ptr();
                    let rbuf = ls.rht_in_buf.ptr();
                    self.k.lamq_rht_in_batch5(
                        &self.gpu.compute,
                        x,
                        x,
                        x,
                        a.q_proj.signs_in.ptr(),
                        a.r_proj.signs_in.ptr(),
                        a.gate_proj.signs_in.ptr(),
                        a.k_proj.signs_in.ptr(),
                        a.v_proj.signs_in.ptr(),
                        p72,
                        rbuf,
                    )?;
                    lamq_linear_from_rot(lb, &self.gpu.compute, lw, ls, &a.q_proj, rbuf, y, 1)?;
                    lamq_linear_from_rot(lb, &self.gpu.compute, lw, ls, &a.r_proj, rbuf + h_bytes, y, 1)?;
                    lamq_linear_from_rot(lb, &self.gpu.compute, lw, ls, &a.gate_proj, rbuf + 2 * h_bytes, y, 1)?;
                    lamq_linear_from_rot(lb, &self.gpu.compute, lw, ls, &a.k_proj, rbuf + 3 * h_bytes, y, 1)?;
                    lamq_linear_from_rot(lb, &self.gpu.compute, lw, ls, &a.v_proj, rbuf + 4 * h_bytes, y, 1)?;
                    lamq_linear_exec(lb, &self.gpu.compute, lw, ls, &a.o_proj, self.scratch.attn_out.ptr(), self.scratch.attn_proj.ptr(), 1)?;
                }
            }
            self.gpu.compute.synchronize()?;
            let dense_lin_ms = td.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let tr = Instant::now();
            for _ in 0..iters {
                for v in 0..n_visits {
                    let l = self.schedule[v].physical_layer;
                    let a = &lw.layers[l].attn;
                    let x = self.scratch.x_norm.ptr();
                    let o = ls.rht_in_buf.ptr();
                    self.k.lamq_rht_in_batch5(
                        &self.gpu.compute,
                        x,
                        x,
                        x,
                        a.q_proj.signs_in.ptr(),
                        a.r_proj.signs_in.ptr(),
                        a.gate_proj.signs_in.ptr(),
                        a.k_proj.signs_in.ptr(),
                        a.v_proj.signs_in.ptr(),
                        p72,
                        o,
                    )?;
                    for lin in [&a.q_proj, &a.r_proj, &a.gate_proj, &a.k_proj, &a.v_proj] {
                        lamq_rht_out(lb, &self.gpu.compute, lw, ls.lin_u_buf.ptr(), lin.signs_out.as_ref().unwrap().ptr(), ls.lin_y_buf.ptr(), 1, lin.m)?;
                    }
                    lamq_rht_in(lb, &self.gpu.compute, lw, self.scratch.attn_out.ptr(), a.o_proj.signs_in.ptr(), o, 1, a.o_proj.n)?;
                    lamq_rht_out(lb, &self.gpu.compute, lw, ls.lin_u_buf.ptr(), a.o_proj.signs_out.as_ref().unwrap().ptr(), ls.lin_y_buf.ptr(), 1, a.o_proj.m)?;
                }
            }
            self.gpu.compute.synchronize()?;
            let rht_ms = tr.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            format!(" | [LAMQ breakdown: 48x_DenseLin={dense_lin_ms:.2}ms (of which RHT={rht_ms:.2}ms, GEMV={:.2}ms), Head={head_ms:.2}ms, Attn+Misc={:.2}ms]",
                (dense_lin_ms - rht_ms).max(0.0),
                (step_ms - moe_ms - dense_lin_ms - head_ms).max(0.0),
            )
        } else {
            String::new()
        };
        Ok(format!(
            "T=1 full={step_ms:.2} ms ({:.2} tok/s) | 48x_MoE={moe_ms:.2} ms | Dense+Attn+RHT+Head={:.2} ms{ds_str}{extra}",
            1000.0 / step_ms,
            (step_ms - moe_ms).max(0.0),
        ))
    }

    /// Host BF16 embedding lookup (`embed.weight` OR `embed_packed.safetensors` in RAM) -> H2D into `dst_ptr`.
    fn embed_lookup_h2d(&self, tokens: &[u32], dst_ptr: u64) -> EResult<()> {
        let buf = match &self.weights {
            WeightBackend::Native(w) => {
                let h = self.cfg.hidden_size;
                let mut out = vec![0u16; tokens.len() * h];
                for (i, &tid) in tokens.iter().enumerate() {
                    let row = (tid as usize).min(self.cfg.vocab_size - 1);
                    out[i * h..(i + 1) * h]
                        .copy_from_slice(&w.embed_weight[row * h..(row + 1) * h]);
                }
                out
            }
            WeightBackend::Lamq(w) => w.host_embed.decode_tokens_bf16(tokens),
        };
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 2) };
        self.gpu.h2d(dst_ptr, bytes, &self.gpu.compute)
    }

    /// Execute one MoE layer (Native VRAM/DDR5 streaming OR 100%-VRAM LAMQ Trellis/NVFP4!).
    fn run_moe_layer(&mut self, layer: usize, m: usize) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let top_k = self.cfg.experts_per_token;
        let routes = m * top_k;

        // 1. Router linear [M, 128] FP32 + top-8 biased sigmoid selection / unbiased logsigmoid renorm
        self.bf16.linear(
            &self.gpu.compute,
            self.weights.layer_gate_w_ptr(layer),
            self.scratch.x_norm.ptr(),
            self.scratch.router_logits.ptr(),
            m,
            self.cfg.num_routed_experts,
            h,
            true,
        )?;
        self.k.route_experts(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            self.weights.layer_gate_bias_ptr(layer),
            self.scratch.expert_ids.ptr(),
            self.scratch.expert_weights.ptr(),
            m,
            self.cfg.route_scale,
        )?;

        // Fast ZERO-SYNC GPU-direct paths for decode & verify!
        match &self.weights {
            WeightBackend::Lamq(lw) if m <= MAX_VERIFY_COLS => {
                let lb = self.lowbit.as_ref().unwrap();
                let ls = self.scratch.lamq.as_ref().unwrap();
                let moe = &lw.layers[layer].moe;
                let (ga, gb) = hadamard_factors(2 * f)?;
                let (da, db) = hadamard_factors(h)?;

                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    self.scratch.x_norm.ptr(),
                    moe.gu_signs_in.ptr(),
                    ls.moe_x_rot.ptr(),
                    m,
                    h,
                )?;
                self.k.lamq_moe_direct_gemv(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    ls.moe_x_rot.ptr(),
                    self.scratch.expert_ids.ptr(),
                    moe.gu_map_gpu.ptr(),
                    moe.gu_table_gpu.ptr(),
                    ls.moe_direct_rot.ptr(),
                    self.scratch.w13_out.ptr(),
                    routes,
                    top_k,
                    2 * f,
                    h,
                )?;
                self.k.lamq_rht_out_masked(
                    &self.gpu.compute,
                    ls.moe_direct_rot.ptr(),
                    moe.gu_signs_out.ptr(),
                    lw.paley_ptr(gb)?,
                    self.scratch.expert_ids.ptr(),
                    moe.gu_map_gpu.ptr(),
                    self.scratch.w13_out.ptr(),
                    routes,
                    ga,
                    gb,
                )?;
                self.k.capped_swiglu_split_bf16(
                    &self.gpu.compute,
                    self.scratch.w13_out.ptr(),
                    self.scratch.expert_weights.ptr(),
                    0,
                    self.scratch.mid_bf16.ptr(),
                    routes,
                    f,
                    self.cfg.mlp_gate_softcap,
                    self.cfg.mlp_up_softcap,
                )?;
                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    self.scratch.mid_bf16.ptr(),
                    moe.dn_signs_in.ptr(),
                    ls.moe_mid_rot.ptr(),
                    routes,
                    f,
                )?;
                self.k.lamq_moe_direct_gemv(
                    &self.gpu.compute,
                    self.scratch.mid_bf16.ptr(),
                    ls.moe_mid_rot.ptr(),
                    self.scratch.expert_ids.ptr(),
                    moe.dn_map_gpu.ptr(),
                    moe.dn_table_gpu.ptr(),
                    ls.moe_direct_rot.ptr(),
                    self.scratch.w2_out.ptr(),
                    routes,
                    1,
                    h,
                    f,
                )?;
                self.k.lamq_rht_out_masked(
                    &self.gpu.compute,
                    ls.moe_direct_rot.ptr(),
                    moe.dn_signs_out.ptr(),
                    lw.paley_ptr(db)?,
                    self.scratch.expert_ids.ptr(),
                    moe.dn_map_gpu.ptr(),
                    self.scratch.w2_out.ptr(),
                    routes,
                    da,
                    db,
                )?;
                return self.k.moe_combine_top8(
                    &self.gpu.compute,
                    self.scratch.w2_out.ptr(),
                    self.scratch.mlp_raw.ptr(),
                    m,
                    h,
                );
            }
            WeightBackend::Native(nw) if m == 1 => {
                if let LayerMoEStorage::VramNvfp4 {
                    w13_codes,
                    w13_scales,
                    w13_amax,
                    w13_denom,
                    w2_codes,
                    w2_scales,
                    w2_amax,
                    w2_denom,
                } = &nw.moe_layers[layer]
                {
                    // ZERO CPU-GPU SYNC for all VRAM-pinned core visits during M=1 decode!
                    self.k.build_vram_tiles_m1(
                        &self.gpu.compute,
                        self.scratch.expert_ids.ptr(),
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w13_src.ptr(),
                        self.scratch.d_w13_dst.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        top_k,
                    )?;
                    self.k.nvfp4_quant_fouroversix(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        self.scratch.x_q_codes.ptr(),
                        self.scratch.x_q_scales.ptr(),
                        self.scratch.x_q_amax.ptr(),
                        1,
                        h,
                    )?;
                    self.k.nvfp4_moe_gemm(
                        &self.gpu.compute,
                        self.scratch.x_q_codes.ptr(),
                        self.scratch.x_q_scales.ptr(),
                        self.scratch.x_q_amax.ptr(),
                        w13_codes.ptr(),
                        w13_scales.ptr(),
                        w13_amax.ptr(),
                        *w13_denom,
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w13_src.ptr(),
                        self.scratch.d_w13_dst.ptr(),
                        self.scratch.w13_out.ptr(),
                        2 * f,
                        h,
                        top_k,
                    )?;
                    self.k.capped_swiglu_nvfp4_quant(
                        &self.gpu.compute,
                        self.scratch.w13_out.ptr(),
                        self.scratch.expert_weights.ptr(),
                        0,
                        self.scratch.mid_codes.ptr(),
                        self.scratch.mid_scales.ptr(),
                        self.scratch.mid_amax.ptr(),
                        routes,
                        f,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    )?;
                    self.k.nvfp4_moe_gemm(
                        &self.gpu.compute,
                        self.scratch.mid_codes.ptr(),
                        self.scratch.mid_scales.ptr(),
                        self.scratch.mid_amax.ptr(),
                        w2_codes.ptr(),
                        w2_scales.ptr(),
                        w2_amax.ptr(),
                        *w2_denom,
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        self.scratch.w2_out.ptr(),
                        h,
                        f,
                        top_k,
                    )?;
                    return self.k.moe_combine_top8(
                        &self.gpu.compute,
                        self.scratch.w2_out.ptr(),
                        self.scratch.mlp_raw.ptr(),
                        1,
                        h,
                    );
                }
            }
            _ => {}
        }

        // Read compact expert_ids [M*8] (32..8192 B) to schedule exact unique-expert tiles & DMA waves!
        let mut host_ids = vec![0i32; routes];
        let id_bytes =
            unsafe { std::slice::from_raw_parts_mut(host_ids.as_mut_ptr() as *mut u8, routes * 4) };
        self.gpu.d2h(id_bytes, self.scratch.expert_ids.ptr(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;

        match &self.weights {
            WeightBackend::Lamq(lw) => {
                // 100% VRAM-RESIDENT LookAtMyQuant MoE (`0` PCIe on ALL 24 layers / 48 visits!).
                let lb = self.lowbit.as_ref().unwrap();
                let ls = self.scratch.lamq.as_ref().unwrap();
                let moe = &lw.layers[layer].moe;

                // Group routes by global expert ID (deterministic sorted order).
                let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (r, &eid) in host_ids.iter().enumerate() {
                    by_expert.entry(eid as usize).or_default().push(r);
                }

                // Pack ALL active experts' (src_tok_row, dst_route_row) ONCE before the loop
                // into `meta_pin` and upload ONCE on `gpu.compute` (zero host race, zero NULL-stream race!).
                let mut all_src = Vec::with_capacity(routes);
                let mut all_dst = Vec::with_capacity(routes);
                let mut spans = Vec::with_capacity(by_expert.len()); // (eid, off, len, single_src, single_dst)
                for (eid, rlist) in by_expert {
                    let off = all_src.len();
                    let len = rlist.len();
                    let s0 = rlist[0] / top_k;
                    let d0 = rlist[0];
                    for &r in &rlist {
                        all_src.push((r / top_k) as i32);
                        all_dst.push(r as i32);
                    }
                    spans.push((eid, off, len, s0, d0));
                }
                if m > 1 {
                    let sb = unsafe {
                        std::slice::from_raw_parts(all_src.as_ptr() as *const u8, all_src.len() * 4)
                    };
                    let db = unsafe {
                        std::slice::from_raw_parts(all_dst.as_ptr() as *const u8, all_dst.len() * 4)
                    };
                    let pin = self.scratch.meta_pin.as_mut_slice();
                    pin[..sb.len()].copy_from_slice(sb);
                    pin[sb.len()..sb.len() + db.len()].copy_from_slice(db);
                    let pin_ro = self.scratch.meta_pin.as_slice();
                    self.gpu.h2d(self.scratch.d_w13_src.ptr(), &pin_ro[..sb.len()], &self.gpu.compute)?;
                    self.gpu.h2d(
                        self.scratch.d_w13_dst.ptr(),
                        &pin_ro[sb.len()..sb.len() + db.len()],
                        &self.gpu.compute,
                    )?;
                }

                // Step A: Pre-rotate x_norm [M, H] once for `gu` rtr* experts (keep x_norm unrotated for nvfp4!).
                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    self.scratch.x_norm.ptr(),
                    moe.gu_signs_in.ptr(),
                    ls.moe_x_rot.ptr(),
                    m,
                    h,
                )?;

                // Step B: Execute `gu` ([2*F, H], split [gate(F), up(F)]) per active expert -> `w13_out [routes, 2*F]`.
                let out_dim_gu = 2 * f;
                for &(eid, off, len, s0, d0) in &spans {
                    let (fid, loc) = moe.gu_map[eid];
                    let bucket = moe
                        .gu_buckets
                        .get(&fid)
                        .ok_or_else(|| format!("layer {layer} gu missing fmt_id {fid}"))?;
                    let src_ids_ptr = self.scratch.d_w13_src.ptr() + (off * 4) as u64;
                    let dst_ids_ptr = self.scratch.d_w13_dst.ptr() + (off * 4) as u64;

                    match bucket {
                        LamqExpertBucket::Nvfp4 {
                            codes,
                            scales,
                            outer_scales,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => {
                            let x_in = if len == 1 {
                                self.scratch.x_norm.ptr() + (s0 * h * 2) as u64
                            } else {
                                self.k.gather_rows_bf16(
                                    &self.gpu.compute,
                                    self.scratch.x_norm.ptr(),
                                    src_ids_ptr,
                                    ls.moe_gather.ptr(),
                                    len,
                                    h,
                                )?;
                                ls.moe_gather.ptr()
                            };
                            let y_dst = if len == 1 {
                                self.scratch.w13_out.ptr() + (d0 * out_dim_gu * 2) as u64
                            } else {
                                ls.moe_y.ptr()
                            };
                            lb.lamq_nvfp4_passthrough(
                                &self.gpu.compute,
                                x_in,
                                codes.ptr() + (loc * codes_stride_bytes) as u64,
                                scales.ptr() + (loc * scales_stride_bytes) as u64,
                                outer_scales[loc],
                                y_dst,
                                len,
                                out_dim_gu,
                                h,
                            )?;
                            if len > 1 {
                                self.k.scatter_rows_bf16(
                                    &self.gpu.compute,
                                    ls.moe_y.ptr(),
                                    dst_ids_ptr,
                                    self.scratch.w13_out.ptr(),
                                    len,
                                    out_dim_gu,
                                )?;
                            }
                        }
                        LamqExpertBucket::Rtr {
                            format,
                            spec,
                            codes,
                            scales,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => {
                            let x_in = if len == 1 {
                                ls.moe_x_rot.ptr() + (s0 * h * 2) as u64
                            } else {
                                self.k.gather_rows_bf16(
                                    &self.gpu.compute,
                                    ls.moe_x_rot.ptr(),
                                    src_ids_ptr,
                                    ls.moe_gather.ptr(),
                                    len,
                                    h,
                                )?;
                                ls.moe_gather.ptr()
                            };
                            lb.lamq_rtr_gemv(
                                &self.gpu.compute,
                                x_in,
                                codes.ptr() + (loc * codes_stride_bytes) as u64,
                                scales.ptr() + (loc * scales_stride_bytes) as u64,
                                lw.lut_ptr(*format)?,
                                ls.moe_u.ptr(),
                                len,
                                out_dim_gu,
                                h,
                                *spec,
                                true,
                            )?;
                            let y_dst = if len == 1 {
                                self.scratch.w13_out.ptr() + (d0 * out_dim_gu * 2) as u64
                            } else {
                                ls.moe_y.ptr()
                            };
                            lamq_rht_out(
                                lb,
                                &self.gpu.compute,
                                lw,
                                ls.moe_u.ptr(),
                                moe.gu_signs_out.ptr(),
                                y_dst,
                                len,
                                out_dim_gu,
                            )?;
                            if len > 1 {
                                self.k.scatter_rows_bf16(
                                    &self.gpu.compute,
                                    ls.moe_y.ptr(),
                                    dst_ids_ptr,
                                    self.scratch.w13_out.ptr(),
                                    len,
                                    out_dim_gu,
                                )?;
                            }
                        }
                    }
                }

                // Step C: Split-halves Capped SwiGLU * gamma -> `mid_bf16 [routes, F]`!
                self.k.capped_swiglu_split_bf16(
                    &self.gpu.compute,
                    self.scratch.w13_out.ptr(),
                    self.scratch.expert_weights.ptr(),
                    0,
                    self.scratch.mid_bf16.ptr(),
                    routes,
                    f,
                    self.cfg.mlp_gate_softcap,
                    self.cfg.mlp_up_softcap,
                )?;

                // Step D: Pre-rotate `mid_bf16 [routes, F]` once for `dn` rtr* experts (keep `mid_bf16` for nvfp4!).
                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    self.scratch.mid_bf16.ptr(),
                    moe.dn_signs_in.ptr(),
                    ls.moe_mid_rot.ptr(),
                    routes,
                    f,
                )?;

                // Step E: Execute `dn` ([H, F]) per active expert -> `w2_out [routes, H]`.
                for &(eid, off, len, _s0, d0) in &spans {
                    let (fid, loc) = moe.dn_map[eid];
                    let bucket = moe
                        .dn_buckets
                        .get(&fid)
                        .ok_or_else(|| format!("layer {layer} dn missing fmt_id {fid}"))?;
                    let route_ids_ptr = self.scratch.d_w13_dst.ptr() + (off * 4) as u64;

                    match bucket {
                        LamqExpertBucket::Nvfp4 {
                            codes,
                            scales,
                            outer_scales,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => {
                            let x_in = if len == 1 {
                                self.scratch.mid_bf16.ptr() + (d0 * f * 2) as u64
                            } else {
                                self.k.gather_rows_bf16(
                                    &self.gpu.compute,
                                    self.scratch.mid_bf16.ptr(),
                                    route_ids_ptr,
                                    ls.moe_gather.ptr(),
                                    len,
                                    f,
                                )?;
                                ls.moe_gather.ptr()
                            };
                            let y_dst = if len == 1 {
                                self.scratch.w2_out.ptr() + (d0 * h * 2) as u64
                            } else {
                                ls.moe_y.ptr()
                            };
                            lb.lamq_nvfp4_passthrough(
                                &self.gpu.compute,
                                x_in,
                                codes.ptr() + (loc * codes_stride_bytes) as u64,
                                scales.ptr() + (loc * scales_stride_bytes) as u64,
                                outer_scales[loc],
                                y_dst,
                                len,
                                h,
                                f,
                            )?;
                            if len > 1 {
                                self.k.scatter_rows_bf16(
                                    &self.gpu.compute,
                                    ls.moe_y.ptr(),
                                    route_ids_ptr,
                                    self.scratch.w2_out.ptr(),
                                    len,
                                    h,
                                )?;
                            }
                        }
                        LamqExpertBucket::Rtr {
                            format,
                            spec,
                            codes,
                            scales,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => {
                            let x_in = if len == 1 {
                                ls.moe_mid_rot.ptr() + (d0 * f * 2) as u64
                            } else {
                                self.k.gather_rows_bf16(
                                    &self.gpu.compute,
                                    ls.moe_mid_rot.ptr(),
                                    route_ids_ptr,
                                    ls.moe_gather.ptr(),
                                    len,
                                    f,
                                )?;
                                ls.moe_gather.ptr()
                            };
                            lb.lamq_rtr_gemv(
                                &self.gpu.compute,
                                x_in,
                                codes.ptr() + (loc * codes_stride_bytes) as u64,
                                scales.ptr() + (loc * scales_stride_bytes) as u64,
                                lw.lut_ptr(*format)?,
                                ls.moe_u.ptr(),
                                len,
                                h,
                                f,
                                *spec,
                                true,
                            )?;
                            let y_dst = if len == 1 {
                                self.scratch.w2_out.ptr() + (d0 * h * 2) as u64
                            } else {
                                ls.moe_y.ptr()
                            };
                            lamq_rht_out(
                                lb,
                                &self.gpu.compute,
                                lw,
                                ls.moe_u.ptr(),
                                moe.dn_signs_out.ptr(),
                                y_dst,
                                len,
                                h,
                            )?;
                            if len > 1 {
                                self.k.scatter_rows_bf16(
                                    &self.gpu.compute,
                                    ls.moe_y.ptr(),
                                    route_ids_ptr,
                                    self.scratch.w2_out.ptr(),
                                    len,
                                    h,
                                )?;
                            }
                        }
                    }
                }
            }
            WeightBackend::Native(nw) => match &nw.moe_layers[layer] {
            LayerMoEStorage::VramNvfp4 {
                w13_codes,
                w13_scales,
                w13_amax,
                w13_denom,
                w2_codes,
                w2_scales,
                w2_amax,
                w2_denom,
            } => {
                // ZERO PCIe! All 12 core layers (75% of all 48 visits!) execute 100% in VRAM!
                let (tiles, w13_src, w13_dst, w2_rows) = build_vram_moe_tiles(&host_ids, top_k);
                upload_tile_meta_async(
                    &self.gpu,
                    &mut self.scratch,
                    &tiles,
                    &w13_src,
                    &w13_dst,
                    &w2_rows,
                )?;

                self.k.nvfp4_quant_fouroversix(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    self.scratch.x_q_codes.ptr(),
                    self.scratch.x_q_scales.ptr(),
                    self.scratch.x_q_amax.ptr(),
                    m,
                    h,
                )?;
                self.k.nvfp4_moe_gemm(
                    &self.gpu.compute,
                    self.scratch.x_q_codes.ptr(),
                    self.scratch.x_q_scales.ptr(),
                    self.scratch.x_q_amax.ptr(),
                    w13_codes.ptr(),
                    w13_scales.ptr(),
                    w13_amax.ptr(),
                    *w13_denom,
                    self.scratch.d_tiles.ptr(),
                    self.scratch.d_w13_src.ptr(),
                    self.scratch.d_w13_dst.ptr(),
                    self.scratch.w13_out.ptr(),
                    2 * f,
                    h,
                    tiles.len(),
                )?;
                self.k.capped_swiglu_nvfp4_quant(
                    &self.gpu.compute,
                    self.scratch.w13_out.ptr(),
                    self.scratch.expert_weights.ptr(),
                    0,
                    self.scratch.mid_codes.ptr(),
                    self.scratch.mid_scales.ptr(),
                    self.scratch.mid_amax.ptr(),
                    routes,
                    f,
                    self.cfg.mlp_gate_softcap,
                    self.cfg.mlp_up_softcap,
                )?;
                self.k.nvfp4_moe_gemm(
                    &self.gpu.compute,
                    self.scratch.mid_codes.ptr(),
                    self.scratch.mid_scales.ptr(),
                    self.scratch.mid_amax.ptr(),
                    w2_codes.ptr(),
                    w2_scales.ptr(),
                    w2_amax.ptr(),
                    *w2_denom,
                    self.scratch.d_tiles.ptr(),
                    self.scratch.d_w2_rows.ptr(),
                    self.scratch.d_w2_rows.ptr(),
                    self.scratch.w2_out.ptr(),
                    h,
                    f,
                    tiles.len(),
                )?;
            }
            LayerMoEStorage::PinnedNvfp4 {
                w13_codes,
                w13_scales,
                w13_amax,
                w13_denom,
                w2_codes,
                w2_scales,
                w2_amax,
                w2_denom,
            } => {
                // Start wave-0 DMA FIRST so it overlaps with M-row NVFP4 activation quantization!
                let sl = nw.stage_layout;
                let waves = build_moe_wave_plan(&host_ids, top_k, sl.nvfp4_cap);

                // Pack ALL waves' tiles, compact route indices, and expert amax ONCE before the loop!
                // Eliminates both NULL-stream races and host staging races completely by construction.
                let mut all_tiles = Vec::new();
                let mut all_w13_src = Vec::new();
                let mut all_compact = Vec::new();
                let mut all_orig_routes = Vec::new();
                let mut wave_spans = Vec::with_capacity(waves.len()); // (tile_off, tile_cnt, route_off, route_cnt, exp_off)
                let amax_pin = self.scratch.stage_amax_pin.as_mut_slice();
                let mut exp_cursor = 0usize;

                for wave in &waves {
                    let tile_off = all_tiles.len();
                    let route_off = all_w13_src.len();
                    let exp_off = exp_cursor;
                    for &eid in &wave.experts {
                        amax_pin[exp_cursor * 4..(exp_cursor + 1) * 4]
                            .copy_from_slice(&w13_amax[eid].to_le_bytes());
                        amax_pin[512 + exp_cursor * 4..512 + (exp_cursor + 1) * 4]
                            .copy_from_slice(&w2_amax[eid].to_le_bytes());
                        exp_cursor += 1;
                    }
                    all_tiles.extend_from_slice(&wave.tiles);
                    all_w13_src.extend_from_slice(&wave.w13_src_rows);
                    for j in 0..wave.w2_rows.len() {
                        all_compact.push(j as i32);
                    }
                    all_orig_routes.extend_from_slice(&wave.w2_rows);
                    wave_spans.push((
                        tile_off,
                        wave.tiles.len(),
                        route_off,
                        wave.w2_rows.len(),
                        exp_off,
                    ));
                }
                upload_tile_meta_async(
                    &self.gpu,
                    &mut self.scratch,
                    &all_tiles,
                    &all_w13_src,
                    &all_compact,
                    &all_orig_routes,
                )?;

                let comp_done = [Event::new()?, Event::new()?];
                let mut slot_busy = [false, false];

                // Queue async H2D of one wave's active experts + disjoint read-only amax slice on `gpu.dma`.
                let stage_wave = |gpu: &GpuContext,
                                  stage_slots: &[DeviceBuf; 2],
                                  amax_ro: &[u8],
                                  slot: usize,
                                  wave_experts: &[usize],
                                  exp_off: usize|
                 -> EResult<()> {
                    let base = stage_slots[slot].ptr();
                    let c13_all = w13_codes.as_slice();
                    let s13_all = w13_scales.as_slice();
                    let c2_all = w2_codes.as_slice();
                    let s2_all = w2_scales.as_slice();

                    for (loc, &eid) in wave_experts.iter().enumerate() {
                        let c13_sz = sl.nvfp4_w13_codes_per_exp;
                        let s13_sz = sl.nvfp4_w13_scales_per_exp;
                        let c2_sz = sl.nvfp4_w2_codes_per_exp;
                        let s2_sz = sl.nvfp4_w2_scales_per_exp;
                        gpu.h2d(
                            base + (sl.nvfp4_w13_codes_off + loc * c13_sz) as u64,
                            &c13_all[eid * c13_sz..(eid + 1) * c13_sz],
                            &gpu.dma,
                        )?;
                        gpu.h2d(
                            base + (sl.nvfp4_w13_scales_off + loc * s13_sz) as u64,
                            &s13_all[eid * s13_sz..(eid + 1) * s13_sz],
                            &gpu.dma,
                        )?;
                        gpu.h2d(
                            base + (sl.nvfp4_w2_codes_off + loc * c2_sz) as u64,
                            &c2_all[eid * c2_sz..(eid + 1) * c2_sz],
                            &gpu.dma,
                        )?;
                        gpu.h2d(
                            base + (sl.nvfp4_w2_scales_off + loc * s2_sz) as u64,
                            &s2_all[eid * s2_sz..(eid + 1) * s2_sz],
                            &gpu.dma,
                        )?;
                    }
                    let am_start = exp_off * 4;
                    let am_end = (exp_off + wave_experts.len()) * 4;
                    gpu.h2d(
                        base + sl.nvfp4_w13_amax_off as u64,
                        &amax_ro[am_start..am_end],
                        &gpu.dma,
                    )?;
                    gpu.h2d(
                        base + sl.nvfp4_w2_amax_off as u64,
                        &amax_ro[512 + am_start..512 + am_end],
                        &gpu.dma,
                    )?;
                    gpu.stage_done[slot].record(&gpu.dma)?;
                    Ok(())
                };

                let amax_ro = self.scratch.stage_amax_pin.as_slice();
                let stage_slots = self.scratch.stage_slots.as_ref().unwrap();
                if !waves.is_empty() {
                    stage_wave(
                        &self.gpu,
                        stage_slots,
                        amax_ro,
                        0,
                        &waves[0].experts,
                        wave_spans[0].4,
                    )?;
                }
                // Overlap M-row activation quantization on `gpu.compute` with wave-0 PCIe DMA!
                self.k.nvfp4_quant_fouroversix(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    self.scratch.x_q_codes.ptr(),
                    self.scratch.x_q_scales.ptr(),
                    self.scratch.x_q_amax.ptr(),
                    m,
                    h,
                )?;
                let tile_sz = std::mem::size_of::<MoeTile>();
                for (wi, &(tile_off, tile_cnt, route_off, route_cnt, _exp_off)) in
                    wave_spans.iter().enumerate()
                {
                    let slot = wi & 1;
                    self.gpu.compute.wait_event(&self.gpu.stage_done[slot])?;
                    if wi + 1 < waves.len() {
                        let next_slot = (wi + 1) & 1;
                        if slot_busy[next_slot] {
                            self.gpu.dma.wait_event(&comp_done[next_slot])?;
                        }
                        stage_wave(
                            &self.gpu,
                            stage_slots,
                            amax_ro,
                            next_slot,
                            &waves[wi + 1].experts,
                            wave_spans[wi + 1].4,
                        )?;
                    }
                    let base = stage_slots[slot].ptr();
                    let tiles_ptr = self.scratch.d_tiles.ptr() + (tile_off * tile_sz) as u64;
                    let w13_src_ptr = self.scratch.d_w13_src.ptr() + (route_off * 4) as u64;
                    let compact_ptr = self.scratch.d_w13_dst.ptr() + (route_off * 4) as u64;
                    let orig_ptr = self.scratch.d_w2_rows.ptr() + (route_off * 4) as u64;

                    // W13 writes compact rows [0..route_cnt]
                    self.k.nvfp4_moe_gemm(
                        &self.gpu.compute,
                        self.scratch.x_q_codes.ptr(),
                        self.scratch.x_q_scales.ptr(),
                        self.scratch.x_q_amax.ptr(),
                        base + sl.nvfp4_w13_codes_off as u64,
                        base + sl.nvfp4_w13_scales_off as u64,
                        base + sl.nvfp4_w13_amax_off as u64,
                        *w13_denom,
                        tiles_ptr,
                        w13_src_ptr,
                        compact_ptr,
                        self.scratch.w13_out.ptr(),
                        2 * f,
                        h,
                        tile_cnt,
                    )?;
                    // Capped SwiGLU runs ONLY on this wave's `route_cnt` compact rows!
                    self.k.capped_swiglu_nvfp4_quant(
                        &self.gpu.compute,
                        self.scratch.w13_out.ptr(),
                        self.scratch.expert_weights.ptr(),
                        orig_ptr,
                        self.scratch.mid_codes.ptr(),
                        self.scratch.mid_scales.ptr(),
                        self.scratch.mid_amax.ptr(),
                        route_cnt,
                        f,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    )?;
                    // W2 reads compact rows [0..route_cnt] and scatters to original route rows `orig_ptr`!
                    self.k.nvfp4_moe_gemm(
                        &self.gpu.compute,
                        self.scratch.mid_codes.ptr(),
                        self.scratch.mid_scales.ptr(),
                        self.scratch.mid_amax.ptr(),
                        base + sl.nvfp4_w2_codes_off as u64,
                        base + sl.nvfp4_w2_scales_off as u64,
                        base + sl.nvfp4_w2_amax_off as u64,
                        *w2_denom,
                        tiles_ptr,
                        compact_ptr,
                        orig_ptr,
                        self.scratch.w2_out.ptr(),
                        h,
                        f,
                        tile_cnt,
                    )?;
                    comp_done[slot].record(&self.gpu.compute)?;
                    slot_busy[slot] = true;
                }
            }
            LayerMoEStorage::PinnedMxfp8 {
                w13_fp8,
                w13_scales,
                w2_fp8,
                w2_scales,
            } => {
                let sl = nw.stage_layout;
                let waves = build_moe_wave_plan(&host_ids, top_k, sl.mxfp8_cap);

                let mut all_tiles = Vec::new();
                let mut all_w13_src = Vec::new();
                let mut all_compact = Vec::new();
                let mut all_orig_routes = Vec::new();
                let mut wave_spans = Vec::with_capacity(waves.len());
                for wave in &waves {
                    let tile_off = all_tiles.len();
                    let route_off = all_w13_src.len();
                    all_tiles.extend_from_slice(&wave.tiles);
                    all_w13_src.extend_from_slice(&wave.w13_src_rows);
                    for j in 0..wave.w2_rows.len() {
                        all_compact.push(j as i32);
                    }
                    all_orig_routes.extend_from_slice(&wave.w2_rows);
                    wave_spans.push((tile_off, wave.tiles.len(), route_off, wave.w2_rows.len()));
                }
                upload_tile_meta_async(
                    &self.gpu,
                    &mut self.scratch,
                    &all_tiles,
                    &all_w13_src,
                    &all_compact,
                    &all_orig_routes,
                )?;

                let comp_done = [Event::new()?, Event::new()?];
                let mut slot_busy = [false, false];

                let stage_slots = self.scratch.stage_slots.as_ref().unwrap();
                let stage_wave = |slot: usize, wave_experts: &[usize]| -> EResult<()> {
                    let base = stage_slots[slot].ptr();
                    let f13_all = w13_fp8.as_slice();
                    let s13_all = w13_scales.as_slice();
                    let f2_all = w2_fp8.as_slice();
                    let s2_all = w2_scales.as_slice();
                    for (loc, &eid) in wave_experts.iter().enumerate() {
                        let f13_sz = sl.mxfp8_w13_fp8_per_exp;
                        let s13_sz = sl.mxfp8_w13_scales_per_exp;
                        let f2_sz = sl.mxfp8_w2_fp8_per_exp;
                        let s2_sz = sl.mxfp8_w2_scales_per_exp;
                        self.gpu.h2d(
                            base + (sl.mxfp8_w13_fp8_off + loc * f13_sz) as u64,
                            &f13_all[eid * f13_sz..(eid + 1) * f13_sz],
                            &self.gpu.dma,
                        )?;
                        self.gpu.h2d(
                            base + (sl.mxfp8_w13_scales_off + loc * s13_sz) as u64,
                            &s13_all[eid * s13_sz..(eid + 1) * s13_sz],
                            &self.gpu.dma,
                        )?;
                        self.gpu.h2d(
                            base + (sl.mxfp8_w2_fp8_off + loc * f2_sz) as u64,
                            &f2_all[eid * f2_sz..(eid + 1) * f2_sz],
                            &self.gpu.dma,
                        )?;
                        self.gpu.h2d(
                            base + (sl.mxfp8_w2_scales_off + loc * s2_sz) as u64,
                            &s2_all[eid * s2_sz..(eid + 1) * s2_sz],
                            &self.gpu.dma,
                        )?;
                    }
                    self.gpu.stage_done[slot].record(&self.gpu.dma)?;
                    Ok(())
                };

                if !waves.is_empty() {
                    stage_wave(0, &waves[0].experts)?;
                }
                let tile_sz = std::mem::size_of::<MoeTile>();
                for (wi, &(tile_off, tile_cnt, route_off, route_cnt)) in
                    wave_spans.iter().enumerate()
                {
                    let slot = wi & 1;
                    self.gpu.compute.wait_event(&self.gpu.stage_done[slot])?;
                    if wi + 1 < waves.len() {
                        let next_slot = (wi + 1) & 1;
                        if slot_busy[next_slot] {
                            self.gpu.dma.wait_event(&comp_done[next_slot])?;
                        }
                        stage_wave(next_slot, &waves[wi + 1].experts)?;
                    }
                    let base = stage_slots[slot].ptr();
                    let tiles_ptr = self.scratch.d_tiles.ptr() + (tile_off * tile_sz) as u64;
                    let w13_src_ptr = self.scratch.d_w13_src.ptr() + (route_off * 4) as u64;
                    let compact_ptr = self.scratch.d_w13_dst.ptr() + (route_off * 4) as u64;
                    let orig_ptr = self.scratch.d_w2_rows.ptr() + (route_off * 4) as u64;

                    self.k.mxfp8_w8a16_moe_gemm(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        base + sl.mxfp8_w13_fp8_off as u64,
                        base + sl.mxfp8_w13_scales_off as u64,
                        tiles_ptr,
                        w13_src_ptr,
                        compact_ptr,
                        self.scratch.w13_out.ptr(),
                        2 * f,
                        h,
                        tile_cnt,
                    )?;
                    self.k.capped_swiglu_bf16(
                        &self.gpu.compute,
                        self.scratch.w13_out.ptr(),
                        self.scratch.expert_weights.ptr(),
                        orig_ptr,
                        self.scratch.mid_bf16.ptr(),
                        route_cnt,
                        f,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    )?;
                    self.k.mxfp8_w8a16_moe_gemm(
                        &self.gpu.compute,
                        self.scratch.mid_bf16.ptr(),
                        base + sl.mxfp8_w2_fp8_off as u64,
                        base + sl.mxfp8_w2_scales_off as u64,
                        tiles_ptr,
                        compact_ptr,
                        orig_ptr,
                        self.scratch.w2_out.ptr(),
                        h,
                        f,
                        tile_cnt,
                    )?;
                    comp_done[slot].record(&self.gpu.compute)?;
                    slot_busy[slot] = true;
                }
            }
            },
        }

        // Combine top-8 routed outputs in FP32 -> BF16 [M, H]
        self.k.moe_combine_top8(
            &self.gpu.compute,
            self.scratch.w2_out.ptr(),
            self.scratch.mlp_raw.ptr(),
            m,
            h,
        )
    }

    /// Execute one full Looped-48 forward pass for `tokens` (`1 <= M <= prefill_chunk`).
    /// When `record_verify_sconv` is true (`M <= MAX_VERIFY_COLS`), records raw sconv inputs
    /// without mutating `kv_state.sconv_state` so partial speculative acceptance commits cleanly!
    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_all_logits: bool,
        capture_taps: bool,
        record_verify_sconv: bool,
    ) -> EResult<()> {
        let m = tokens.len();
        assert!((1..=self.prefill_chunk).contains(&m));

        // 0. Embedding lookup -> x_norm (always host H2D before optional CUDA graph!)
        self.embed_lookup_h2d(tokens, self.scratch.x_norm.ptr())?;

        // Fast CUDA Graph capture/replay for 100%-VRAM LAMQ T=1 decode (ZERO launch overhead across all 48 visits!).
        let use_lamq_graph = self.graphs_enabled
            && self.weights.format() == Inkling2WeightsFormat::LamqTrellis
            && m == 1
            && !capture_taps
            && !record_verify_sconv;
        if use_lamq_graph {
            let pos_i32 = start_pos as i32;
            self.gpu
                .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), &self.gpu.compute)?;
            if self.lamq_decode_graph.is_none() {
                self.gpu.compute.synchronize()?;
                self.gpu
                    .compute
                    .begin_capture(cuda::CaptureMode::ThreadLocal)?;
                let cap_res = self.forward_target_gpu_body(
                    1,
                    0,
                    true,
                    false,
                    false,
                    self.scratch.d_pos.ptr(),
                );
                let graph = self.gpu.compute.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(&self.gpu.compute)?;
                self.lamq_decode_graph = Some(exec);
            }
            return Ok(self
                .lamq_decode_graph
                .as_ref()
                .unwrap()
                .launch(&self.gpu.compute)?);
        }

        self.forward_target_gpu_body(
            m,
            start_pos,
            capture_all_logits,
            capture_taps,
            record_verify_sconv,
            0,
        )
    }

    fn forward_target_gpu_body(
        &mut self,
        m: usize,
        start_pos: usize,
        capture_all_logits: bool,
        capture_taps: bool,
        record_verify_sconv: bool,
        pos_ptr: u64,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        let r_dim = n_q * self.cfg.d_rel;
        let mh_bytes = m * h * 2;
        let mh_f32_bytes = m * h * 4;
        let state_stride = self.kv_state.sconv_stride;
        let visit_state_bytes = self.kv_state.state_visit_bytes();
        let rank = self.cfg.loop_cfg.map(|lc| lc.gate_rank).unwrap_or(64);
        let core_start = self.cfg.loop_cfg.map(|lc| lc.core_start).unwrap_or(usize::MAX);
        let core_end = self.cfg.loop_cfg.map(|lc| lc.core_end).unwrap_or(usize::MAX);
        let tap_ids: [usize; 4] = self
            .cfg
            .dspark
            .as_ref()
            .map(|d| {
                [
                    d.target_layer_ids[0],
                    d.target_layer_ids[1],
                    d.target_layer_ids[2],
                    d.target_layer_ids[3],
                ]
            })
            .unwrap_or([5, 23, 41, 48]);

        // 0b. embed_norm(x_norm) -> partial
        self.k.rms_norm_bf16(
            &self.gpu.compute,
            self.scratch.x_norm.ptr(),
            self.weights.embed_norm_ptr(),
            self.scratch.partial.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        let mut num_blocks = 0usize;
        let mut has_prelude = false;
        let mut has_msg = false;

        for visit_idx in 0..self.schedule.len() {
            let v = self.schedule[visit_idx];
            let l = v.physical_layer;

            // Loop pass boundary transitions (exact match to model.py lines 787-799!)
            if l == core_start {
                if !has_prelude {
                    debug_assert_eq!(num_blocks, 1);
                    self.gpu.d2d(
                        self.scratch.prelude_block0.ptr(),
                        self.scratch.blocks[0].ptr(),
                        mh_bytes,
                        &self.gpu.compute,
                    )?;
                    self.gpu.d2d(
                        self.scratch.prelude_partial.ptr(),
                        self.scratch.partial.ptr(),
                        mh_bytes,
                        &self.gpu.compute,
                    )?;
                    has_prelude = true;
                } else {
                    // message_bank = [blocks[len(prelude_blocks)+1..], partial] = [blocks[2], partial]
                    debug_assert_eq!(num_blocks, 3);
                    self.gpu.d2d(
                        self.scratch.msg_bank[0].ptr(),
                        self.scratch.blocks[2].ptr(),
                        mh_bytes,
                        &self.gpu.compute,
                    )?;
                    self.gpu.d2d(
                        self.scratch.msg_bank[1].ptr(),
                        self.scratch.partial.ptr(),
                        mh_bytes,
                        &self.gpu.compute,
                    )?;
                    // Reset blocks & partial back to prelude state!
                    self.gpu.d2d(
                        self.scratch.blocks[0].ptr(),
                        self.scratch.prelude_block0.ptr(),
                        mh_bytes,
                        &self.gpu.compute,
                    )?;
                    self.gpu.d2d(
                        self.scratch.partial.ptr(),
                        self.scratch.prelude_partial.ptr(),
                        mh_bytes,
                        &self.gpu.compute,
                    )?;
                    num_blocks = 1;
                    has_msg = true;
                }
            } else if l == core_end {
                has_msg = false;
            }

            // Capture DSpark target taps at visits {5, 23, 41}
            if capture_taps {
                for (ti, &tid) in tap_ids[..3].iter().enumerate() {
                    if visit_idx == tid {
                        let dst = self.scratch.taps.ptr() + (ti * m * h * 2) as u64;
                        self.gpu.d2d(dst, self.scratch.partial.ptr(), mh_bytes, &self.gpu.compute)?;
                    }
                }
            }

            // 1. Attention input streams via Block Attention Residuals
            let n_attn_q = if v.is_local { 1 } else { 3 };
            if num_blocks > 0 {
                let mut srcs = Vec::with_capacity(num_blocks + 1);
                for b in 0..num_blocks {
                    srcs.push(self.scratch.blocks[b].ptr());
                }
                srcs.push(self.scratch.partial.ptr());
                self.k.block_attn_res(
                    &self.gpu.compute,
                    &srcs,
                    0,
                    self.weights.attn_res_attn_query_ptr(l - 1),
                    self.scratch.streams_f32.ptr(),
                    m,
                    h,
                    n_attn_q,
                    self.cfg.attn_res_normalize_values,
                )?;
            }

            // 2. Optional Cross-Pass MessageController (passes 2 & 3 on core layers 6..18)
            let mut active_streams_f32 = self.scratch.streams_f32.ptr();
            if has_msg {
                let core_idx = l - core_start;
                let msg_q = self.weights.loop_msg_query_ptr(core_idx);
                self.k.block_attn_res(
                    &self.gpu.compute,
                    &[self.scratch.msg_bank[0].ptr(), self.scratch.msg_bank[1].ptr()],
                    0,
                    msg_q,
                    self.scratch.messages_f32.ptr(),
                    m,
                    h,
                    4,
                    true,
                )?;
                let ctrls = self.weights.layer_controllers(l);
                self.k.controller_norm(
                    &self.gpu.compute,
                    self.scratch.streams_f32.ptr(),
                    self.scratch.messages_f32.ptr(),
                    self.scratch.ctrl_norm_bf16.ptr(),
                    m,
                    h,
                    3,
                    v.is_local,
                )?;
                for (s, ctrl) in ctrls.iter().enumerate().take(3) {
                    let norm_s = self.scratch.ctrl_norm_bf16.ptr() + (s * m * 2 * h * 2) as u64;
                    let dest_s = self.scratch.streams_f32.ptr()
                        + (if v.is_local { 0 } else { s } * mh_f32_bytes) as u64;
                    let msg_s = self.scratch.messages_f32.ptr() + (s * mh_f32_bytes) as u64;
                    let out_s = self.scratch.ctrl_out_f32.ptr() + (s * mh_f32_bytes) as u64;
                    self.bf16.linear(
                        &self.gpu.compute,
                        ctrl.down.ptr(),
                        norm_s,
                        self.scratch.ctrl_hidden_bf16.ptr(),
                        m,
                        rank,
                        2 * h,
                        false,
                    )?;
                    self.k.controller_mix(
                        &self.gpu.compute,
                        self.scratch.ctrl_hidden_bf16.ptr(),
                        ctrl.gain.ptr(),
                        ctrl.forget.ptr(),
                        dest_s,
                        msg_s,
                        out_s,
                        m,
                        h,
                        rank,
                    )?;
                }
                active_streams_f32 = self.scratch.ctrl_out_f32.ptr();
            }

            // 3. Attention input RMSNorm + Q/K/V/R/Gate/Sink projections + K/V sconv
            let s_in_base = self.kv_state.sconv_state.ptr() + (visit_idx * visit_state_bytes) as u64;
            let s_out_base = self.kv_state.sconv_next.ptr() + (visit_idx * visit_state_bytes) as u64;
            let raw_base = if record_verify_sconv {
                self.kv_state.sconv_raw_verify.ptr()
                    + (visit_idx * MAX_VERIFY_COLS * state_stride * 2) as u64
            } else {
                0
            };

            let is_lamq = self.weights.format() == Inkling2WeightsFormat::LamqTrellis;
            let (q_stride, r_col_off, gate_col_off, sink_col_off) = (
                if !is_lamq && v.is_local && !has_msg {
                    q_dim + r_dim + q_dim + n_q + 2 * kv_dim
                } else {
                    q_dim + r_dim + q_dim + n_q
                },
                q_dim,
                q_dim + r_dim,
                q_dim + r_dim + q_dim,
            );

            match &self.weights {
                WeightBackend::Native(nw) => match &nw.dense_layers[l].attn {
                    LayerAttnDense::Local {
                        attn_norm,
                        q_rg_s_kv,
                        k_sconv_w,
                        v_sconv_w,
                    } => {
                        if !has_msg {
                            if num_blocks == 0 {
                                self.k.rms_norm_bf16(
                                    &self.gpu.compute,
                                    self.scratch.partial.ptr(),
                                    attn_norm.ptr(),
                                    self.scratch.x_norm.ptr(),
                                    m,
                                    h,
                                    self.cfg.rms_norm_eps,
                                )?;
                            } else {
                                self.k.rms_norm_f32_to_bf16(
                                    &self.gpu.compute,
                                    active_streams_f32,
                                    attn_norm.ptr(),
                                    self.scratch.x_norm.ptr(),
                                    m,
                                    h,
                                    self.cfg.rms_norm_eps,
                                )?;
                            }
                            // Single fused [8600, 2304] GEMM!
                            self.bf16.linear(
                                &self.gpu.compute,
                                q_rg_s_kv.ptr(),
                                self.scratch.x_norm.ptr(),
                                self.scratch.qkv_proj.ptr(),
                                m,
                                q_stride,
                                h,
                                false,
                            )?;
                            let k_off = q_dim + r_dim + q_dim + n_q;
                            let v_off = k_off + kv_dim;
                            self.k.sconv_static(
                                &self.gpu.compute,
                                self.scratch.qkv_proj.ptr(),
                                s_in_base,
                                k_sconv_w.ptr(),
                                self.scratch.k_conv_out.ptr(),
                                s_out_base,
                                raw_base,
                                0,
                                0,
                                m,
                                kv_dim,
                                q_stride,
                                k_off,
                                state_stride,
                            )?;
                            self.k.sconv_static(
                                &self.gpu.compute,
                                self.scratch.qkv_proj.ptr(),
                                s_in_base + (kv_dim * 2) as u64,
                                v_sconv_w.ptr(),
                                self.scratch.v_conv_out.ptr(),
                                s_out_base + (kv_dim * 2) as u64,
                                if raw_base != 0 { raw_base + (kv_dim * 2) as u64 } else { 0 },
                                0,
                                0,
                                m,
                                kv_dim,
                                q_stride,
                                v_off,
                                state_stride,
                            )?;
                        } else {
                            // Local core pass 2 or 3: 3 distinct modulated streams (q, k, v) sharing attn_norm!
                            for s in 0..3 {
                                self.k.rms_norm_f32_to_bf16(
                                    &self.gpu.compute,
                                    active_streams_f32 + (s * mh_f32_bytes) as u64,
                                    attn_norm.ptr(),
                                    self.scratch.x_norm.ptr() + (s * mh_bytes) as u64,
                                    m,
                                    h,
                                    self.cfg.rms_norm_eps,
                                )?;
                            }
                            let q_rg_s_rows = q_dim + r_dim + q_dim + n_q;
                            let wk_byte_off = (q_rg_s_rows * h * 2) as u64;
                            let wv_byte_off = ((q_rg_s_rows + kv_dim) * h * 2) as u64;
                            self.bf16.linear(
                                &self.gpu.compute,
                                q_rg_s_kv.ptr(),
                                self.scratch.x_norm.ptr(),
                                self.scratch.qkv_proj.ptr(),
                                m,
                                q_rg_s_rows,
                                h,
                                false,
                            )?;
                            self.bf16.linear(
                                &self.gpu.compute,
                                q_rg_s_kv.ptr() + wk_byte_off,
                                self.scratch.x_norm.ptr() + mh_bytes as u64,
                                self.scratch.k_proj_buf.ptr(),
                                m,
                                kv_dim,
                                h,
                                false,
                            )?;
                            self.bf16.linear(
                                &self.gpu.compute,
                                q_rg_s_kv.ptr() + wv_byte_off,
                                self.scratch.x_norm.ptr() + (2 * mh_bytes) as u64,
                                self.scratch.v_proj_buf.ptr(),
                                m,
                                kv_dim,
                                h,
                                false,
                            )?;
                            self.k.sconv_static(
                                &self.gpu.compute,
                                self.scratch.k_proj_buf.ptr(),
                                s_in_base,
                                k_sconv_w.ptr(),
                                self.scratch.k_conv_out.ptr(),
                                s_out_base,
                                raw_base,
                                0,
                                0,
                                m,
                                kv_dim,
                                kv_dim,
                                0,
                                state_stride,
                            )?;
                            self.k.sconv_static(
                                &self.gpu.compute,
                                self.scratch.v_proj_buf.ptr(),
                                s_in_base + (kv_dim * 2) as u64,
                                v_sconv_w.ptr(),
                                self.scratch.v_conv_out.ptr(),
                                s_out_base + (kv_dim * 2) as u64,
                                if raw_base != 0 { raw_base + (kv_dim * 2) as u64 } else { 0 },
                                0,
                                0,
                                m,
                                kv_dim,
                                kv_dim,
                                0,
                                state_stride,
                            )?;
                        }
                    }
                    LayerAttnDense::Global {
                        q_input_norm,
                        k_input_norm,
                        v_input_norm,
                        q_rg_s,
                        k_proj_dyn,
                        v_proj_dyn,
                        k_sconv_static,
                        v_sconv_static,
                    } => {
                        let norms = [q_input_norm.ptr(), k_input_norm.ptr(), v_input_norm.ptr()];
                        for (s, &nw_ptr) in norms.iter().enumerate() {
                            self.k.rms_norm_f32_to_bf16(
                                &self.gpu.compute,
                                active_streams_f32 + (s * mh_f32_bytes) as u64,
                                nw_ptr,
                                self.scratch.x_norm.ptr() + (s * mh_bytes) as u64,
                                m,
                                h,
                                self.cfg.rms_norm_eps,
                            )?;
                        }
                        let kv_dyn_rows = kv_dim + n_kv * 4;
                        self.bf16.linear(
                            &self.gpu.compute,
                            q_rg_s.ptr(),
                            self.scratch.x_norm.ptr(),
                            self.scratch.qkv_proj.ptr(),
                            m,
                            q_stride,
                            h,
                            false,
                        )?;
                        self.bf16.linear(
                            &self.gpu.compute,
                            k_proj_dyn.ptr(),
                            self.scratch.x_norm.ptr() + mh_bytes as u64,
                            self.scratch.k_proj_buf.ptr(),
                            m,
                            kv_dyn_rows,
                            h,
                            false,
                        )?;
                        self.bf16.linear(
                            &self.gpu.compute,
                            v_proj_dyn.ptr(),
                            self.scratch.x_norm.ptr() + (2 * mh_bytes) as u64,
                            self.scratch.v_proj_buf.ptr(),
                            m,
                            kv_dyn_rows,
                            h,
                            false,
                        )?;
                        self.k.sconv_dynamic(
                            &self.gpu.compute,
                            self.scratch.k_proj_buf.ptr(),
                            s_in_base,
                            k_sconv_static.ptr(),
                            self.scratch.k_proj_buf.ptr(),
                            self.scratch.k_conv_out.ptr(),
                            s_out_base,
                            raw_base,
                            m,
                            kv_dim,
                            head_dim,
                            kv_dyn_rows,
                            0,
                            kv_dyn_rows,
                            kv_dim,
                            state_stride,
                        )?;
                        self.k.sconv_dynamic(
                            &self.gpu.compute,
                            self.scratch.v_proj_buf.ptr(),
                            s_in_base + (kv_dim * 2) as u64,
                            v_sconv_static.ptr(),
                            self.scratch.v_proj_buf.ptr(),
                            self.scratch.v_conv_out.ptr(),
                            s_out_base + (kv_dim * 2) as u64,
                            if raw_base != 0 { raw_base + (kv_dim * 2) as u64 } else { 0 },
                            m,
                            kv_dim,
                            head_dim,
                            kv_dyn_rows,
                            0,
                            kv_dyn_rows,
                            kv_dim,
                            state_stride,
                        )?;
                    }
                },
                WeightBackend::Lamq(lw) => {
                    let lb = self.lowbit.as_ref().unwrap();
                    let ls = self.scratch.lamq.as_ref().unwrap();
                    let attn = &lw.layers[l].attn;

                    // 3a. Input RMSNorm -> x_q, x_k, x_v pointers
                    let (x_q, x_k, x_v) = match &attn.kind {
                        LamqLayerAttnKind::Local { attn_norm, .. } => {
                            if !has_msg {
                                if num_blocks == 0 {
                                    self.k.rms_norm_bf16(
                                        &self.gpu.compute,
                                        self.scratch.partial.ptr(),
                                        attn_norm.ptr(),
                                        self.scratch.x_norm.ptr(),
                                        m,
                                        h,
                                        self.cfg.rms_norm_eps,
                                    )?;
                                } else {
                                    self.k.rms_norm_f32_to_bf16(
                                        &self.gpu.compute,
                                        active_streams_f32,
                                        attn_norm.ptr(),
                                        self.scratch.x_norm.ptr(),
                                        m,
                                        h,
                                        self.cfg.rms_norm_eps,
                                    )?;
                                }
                                let p0 = self.scratch.x_norm.ptr();
                                (p0, p0, p0)
                            } else {
                                for s in 0..3 {
                                    self.k.rms_norm_f32_to_bf16(
                                        &self.gpu.compute,
                                        active_streams_f32 + (s * mh_f32_bytes) as u64,
                                        attn_norm.ptr(),
                                        self.scratch.x_norm.ptr() + (s * mh_bytes) as u64,
                                        m,
                                        h,
                                        self.cfg.rms_norm_eps,
                                    )?;
                                }
                                let p0 = self.scratch.x_norm.ptr();
                                (p0, p0 + mh_bytes as u64, p0 + (2 * mh_bytes) as u64)
                            }
                        }
                        LamqLayerAttnKind::Global {
                            q_input_norm,
                            k_input_norm,
                            v_input_norm,
                            ..
                        } => {
                            let norms = [q_input_norm.ptr(), k_input_norm.ptr(), v_input_norm.ptr()];
                            for (s, &nw_ptr) in norms.iter().enumerate() {
                                self.k.rms_norm_f32_to_bf16(
                                    &self.gpu.compute,
                                    active_streams_f32 + (s * mh_f32_bytes) as u64,
                                    nw_ptr,
                                    self.scratch.x_norm.ptr() + (s * mh_bytes) as u64,
                                    m,
                                    h,
                                    self.cfg.rms_norm_eps,
                                )?;
                            }
                            let p0 = self.scratch.x_norm.ptr();
                            (p0, p0 + mh_bytes as u64, p0 + (2 * mh_bytes) as u64)
                        }
                    };

                    // 3b. Q / R / Gate (LAMQ) + Sink (exact BF16) into qkv_proj [M, q_stride]
                    // When m == 1, batch all 5 input RHTs (q, r, gate, k, v) into 1 5-SM launch AND write directly!
                    let rbuf = ls.rht_in_buf.ptr();
                    let h_bytes = (h * 2) as u64;
                    if m == 1 {
                        self.k.lamq_rht_in_batch5(
                            &self.gpu.compute,
                            x_q,
                            x_k,
                            x_v,
                            attn.q_proj.signs_in.ptr(),
                            attn.r_proj.signs_in.ptr(),
                            attn.gate_proj.signs_in.ptr(),
                            attn.k_proj.signs_in.ptr(),
                            attn.v_proj.signs_in.ptr(),
                            lw.paley_ptr(72)?,
                            rbuf,
                        )?;
                        let qp = self.scratch.qkv_proj.ptr();
                        lamq_linear_from_rot(lb, &self.gpu.compute, lw, ls, &attn.q_proj, rbuf, qp, 1)?;
                        lamq_linear_from_rot(
                            lb,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.r_proj,
                            rbuf + h_bytes,
                            qp + (r_col_off * 2) as u64,
                            1,
                        )?;
                        lamq_linear_from_rot(
                            lb,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.gate_proj,
                            rbuf + 2 * h_bytes,
                            qp + (gate_col_off * 2) as u64,
                            1,
                        )?;
                        self.bf16.linear(
                            &self.gpu.compute,
                            attn.sink_proj.ptr(),
                            x_q,
                            qp + (sink_col_off * 2) as u64,
                            1,
                            n_q,
                            h,
                            false,
                        )?;
                    } else {
                        lamq_linear_exec(
                            lb,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.q_proj,
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                        )?;
                        self.k.copy_strided_bf16(
                            &self.gpu.compute,
                            ls.lin_y_buf.ptr(),
                            self.scratch.qkv_proj.ptr(),
                            m,
                            q_dim,
                            q_stride,
                            0,
                        )?;

                        lamq_linear_exec(
                            lb,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.r_proj,
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                        )?;
                        self.k.copy_strided_bf16(
                            &self.gpu.compute,
                            ls.lin_y_buf.ptr(),
                            self.scratch.qkv_proj.ptr(),
                            m,
                            r_dim,
                            q_stride,
                            r_col_off,
                        )?;

                        lamq_linear_exec(
                            lb,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.gate_proj,
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                        )?;
                        self.k.copy_strided_bf16(
                            &self.gpu.compute,
                            ls.lin_y_buf.ptr(),
                            self.scratch.qkv_proj.ptr(),
                            m,
                            q_dim,
                            q_stride,
                            gate_col_off,
                        )?;

                        self.bf16.linear(
                            &self.gpu.compute,
                            attn.sink_proj.ptr(),
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                            n_q,
                            h,
                            false,
                        )?;
                        self.k.copy_strided_bf16(
                            &self.gpu.compute,
                            ls.lin_y_buf.ptr(),
                            self.scratch.qkv_proj.ptr(),
                            m,
                            n_q,
                            q_stride,
                            sink_col_off,
                        )?;
                    }

                    // 3c. K / V projections (LAMQ) + static or dynamic sconv
                    match &attn.kind {
                        LamqLayerAttnKind::Local {
                            k_sconv_w,
                            v_sconv_w,
                            ..
                        } => {
                            if m == 1 {
                                lamq_linear_from_rot(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    rbuf + 3 * h_bytes,
                                    self.scratch.k_proj_buf.ptr(),
                                    1,
                                )?;
                                lamq_linear_from_rot(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    rbuf + 4 * h_bytes,
                                    self.scratch.v_proj_buf.ptr(),
                                    1,
                                )?;
                            } else {
                                lamq_linear_exec(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    x_k,
                                    self.scratch.k_proj_buf.ptr(),
                                    m,
                                )?;
                                lamq_linear_exec(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    x_v,
                                    self.scratch.v_proj_buf.ptr(),
                                    m,
                                )?;
                            }
                            self.k.sconv_static(
                                &self.gpu.compute,
                                self.scratch.k_proj_buf.ptr(),
                                s_in_base,
                                k_sconv_w.ptr(),
                                self.scratch.k_conv_out.ptr(),
                                s_out_base,
                                raw_base,
                                0,
                                0,
                                m,
                                kv_dim,
                                kv_dim,
                                0,
                                state_stride,
                            )?;
                            self.k.sconv_static(
                                &self.gpu.compute,
                                self.scratch.v_proj_buf.ptr(),
                                s_in_base + (kv_dim * 2) as u64,
                                v_sconv_w.ptr(),
                                self.scratch.v_conv_out.ptr(),
                                s_out_base + (kv_dim * 2) as u64,
                                if raw_base != 0 { raw_base + (kv_dim * 2) as u64 } else { 0 },
                                0,
                                0,
                                m,
                                kv_dim,
                                kv_dim,
                                0,
                                state_stride,
                            )?;
                        }
                        LamqLayerAttnKind::Global {
                            k_sconv_static,
                            v_sconv_static,
                            k_sconv_weight_proj,
                            v_sconv_weight_proj,
                            ..
                        } => {
                            let dyn_dim = n_kv * 4;
                            let kv_dyn_rows = kv_dim + dyn_dim;

                            if m == 1 {
                                let kp = self.scratch.k_proj_buf.ptr();
                                let vp = self.scratch.v_proj_buf.ptr();
                                lamq_linear_from_rot(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    rbuf + 3 * h_bytes,
                                    kp,
                                    1,
                                )?;
                                self.bf16.linear(
                                    &self.gpu.compute,
                                    k_sconv_weight_proj.ptr(),
                                    x_k,
                                    kp + (kv_dim * 2) as u64,
                                    1,
                                    dyn_dim,
                                    h,
                                    false,
                                )?;
                                lamq_linear_from_rot(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    rbuf + 4 * h_bytes,
                                    vp,
                                    1,
                                )?;
                                self.bf16.linear(
                                    &self.gpu.compute,
                                    v_sconv_weight_proj.ptr(),
                                    x_v,
                                    vp + (kv_dim * 2) as u64,
                                    1,
                                    dyn_dim,
                                    h,
                                    false,
                                )?;
                            } else {
                                lamq_linear_exec(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    x_k,
                                    ls.lin_y_buf.ptr(),
                                    m,
                                )?;
                                self.k.copy_strided_bf16(
                                    &self.gpu.compute,
                                    ls.lin_y_buf.ptr(),
                                    self.scratch.k_proj_buf.ptr(),
                                    m,
                                    kv_dim,
                                    kv_dyn_rows,
                                    0,
                                )?;
                                self.bf16.linear(
                                    &self.gpu.compute,
                                    k_sconv_weight_proj.ptr(),
                                    x_k,
                                    ls.lin_y_buf.ptr(),
                                    m,
                                    dyn_dim,
                                    h,
                                    false,
                                )?;
                                self.k.copy_strided_bf16(
                                    &self.gpu.compute,
                                    ls.lin_y_buf.ptr(),
                                    self.scratch.k_proj_buf.ptr(),
                                    m,
                                    dyn_dim,
                                    kv_dyn_rows,
                                    kv_dim,
                                )?;

                                lamq_linear_exec(
                                    lb,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    x_v,
                                    ls.lin_y_buf.ptr(),
                                    m,
                                )?;
                                self.k.copy_strided_bf16(
                                    &self.gpu.compute,
                                    ls.lin_y_buf.ptr(),
                                    self.scratch.v_proj_buf.ptr(),
                                    m,
                                    kv_dim,
                                    kv_dyn_rows,
                                    0,
                                )?;
                                self.bf16.linear(
                                    &self.gpu.compute,
                                    v_sconv_weight_proj.ptr(),
                                    x_v,
                                    ls.lin_y_buf.ptr(),
                                    m,
                                    dyn_dim,
                                    h,
                                    false,
                                )?;
                                self.k.copy_strided_bf16(
                                    &self.gpu.compute,
                                    ls.lin_y_buf.ptr(),
                                    self.scratch.v_proj_buf.ptr(),
                                    m,
                                    dyn_dim,
                                    kv_dyn_rows,
                                    kv_dim,
                                )?;
                            }

                            self.k.sconv_dynamic(
                                &self.gpu.compute,
                                self.scratch.k_proj_buf.ptr(),
                                s_in_base,
                                k_sconv_static.ptr(),
                                self.scratch.k_proj_buf.ptr(),
                                self.scratch.k_conv_out.ptr(),
                                s_out_base,
                                raw_base,
                                m,
                                kv_dim,
                                head_dim,
                                kv_dyn_rows,
                                0,
                                kv_dyn_rows,
                                kv_dim,
                                state_stride,
                            )?;
                            self.k.sconv_dynamic(
                                &self.gpu.compute,
                                self.scratch.v_proj_buf.ptr(),
                                s_in_base + (kv_dim * 2) as u64,
                                v_sconv_static.ptr(),
                                self.scratch.v_proj_buf.ptr(),
                                self.scratch.v_conv_out.ptr(),
                                s_out_base + (kv_dim * 2) as u64,
                                if raw_base != 0 { raw_base + (kv_dim * 2) as u64 } else { 0 },
                                m,
                                kv_dim,
                                head_dim,
                                kv_dyn_rows,
                                0,
                                kv_dyn_rows,
                                kv_dim,
                                state_stride,
                            )?;
                        }
                    }
                }
            }

            // 4. Q/K/R L2-clip, V RMSNorm, global log_scaling tau, KV store, rel_logits proj
            let (kc_ptr, vc_ptr, win, rcap) = if v.is_local {
                (
                    self.kv_state.local_k[v.kv_cache_slot].ptr(),
                    self.kv_state.local_v[v.kv_cache_slot].ptr(),
                    self.cfg.sliding_window_size,
                    SWA_RING_CAP,
                )
            } else {
                (
                    self.kv_state.global_k[v.kv_cache_slot].ptr(),
                    self.kv_state.global_v[v.kv_cache_slot].ptr(),
                    0usize,
                    0usize,
                )
            };

            self.k.attn_prep_kv_store(
                &self.gpu.compute,
                self.scratch.qkv_proj.ptr(),
                self.scratch.qkv_proj.ptr(),
                self.scratch.k_conv_out.ptr(),
                self.scratch.v_conv_out.ptr(),
                self.weights.layer_q_scale_ptr(l),
                self.weights.layer_rel_scale_ptr(l),
                self.scratch.q_prep.ptr(),
                self.scratch.r_prep.ptr(),
                kc_ptr,
                vc_ptr,
                m,
                start_pos,
                n_q,
                n_kv,
                q_stride,
                q_stride,
                0,
                r_col_off,
                self.cfg.qk_l2_clip_threshold,
                self.cfg.rel_l2_clip_threshold,
                self.cfg.rms_norm_eps,
                !v.is_local,
                self.cfg.log_scaling_n_floor as f32,
                self.cfg.log_scaling_alpha,
                rcap,
                pos_ptr,
            )?;
            self.k.rel_logits_proj(
                &self.gpu.compute,
                self.scratch.r_prep.ptr(),
                self.weights.layer_rel_proj_ptr(l),
                self.scratch.rel_logits.ptr(),
                m,
                n_q,
                self.cfg.rel_extent,
            )?;

            // 5. NoPE + rel_logits + Sink + Channel Gate Attention
            if m <= MAX_VERIFY_COLS {
                let splits = if pos_ptr != 0 {
                    // Static splits for CUDA graph capture (empty splits cleanly emit l=0, m=-INF!)
                    if v.is_local { 5 } else { ATTN_DECODE_SPLITS }
                } else {
                    let kv_len = if v.is_local {
                        (start_pos + m).min(self.cfg.sliding_window_size)
                    } else {
                        start_pos + m
                    };
                    if v.is_local {
                        if kv_len <= 256 { 1 } else { 5 }
                    } else if kv_len <= 256 {
                        1
                    } else if kv_len <= 1024 {
                        4
                    } else {
                        ATTN_DECODE_SPLITS
                    }
                };
                self.k.attn_decode_split_merge(
                    &self.gpu.compute,
                    self.scratch.q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    self.scratch.rel_logits.ptr(),
                    self.scratch.qkv_proj.ptr(),
                    self.scratch.qkv_proj.ptr(),
                    self.scratch.part_out.ptr(),
                    self.scratch.part_m.ptr(),
                    self.scratch.part_l.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    start_pos,
                    n_q,
                    n_kv,
                    win,
                    self.cfg.rel_extent,
                    rcap,
                    splits,
                    q_stride,
                    gate_col_off,
                    q_stride,
                    sink_col_off,
                    pos_ptr,
                )?;
            } else {
                self.k.attn_prefill(
                    &self.gpu.compute,
                    self.scratch.q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    self.scratch.rel_logits.ptr(),
                    self.scratch.qkv_proj.ptr(),
                    self.scratch.qkv_proj.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    start_pos,
                    n_q,
                    n_kv,
                    win,
                    self.cfg.rel_extent,
                    rcap,
                    q_stride,
                    gate_col_off,
                    q_stride,
                    sink_col_off,
                )?;
            }

            // 6. wo_ud + attn_sconv
            match &self.weights {
                WeightBackend::Native(nw) => {
                    self.bf16.linear(
                        &self.gpu.compute,
                        nw.dense_layers[l].wo_ud.ptr(),
                        self.scratch.attn_out.ptr(),
                        self.scratch.attn_proj.ptr(),
                        m,
                        h,
                        q_dim,
                        false,
                    )?;
                }
                WeightBackend::Lamq(lw) => {
                    let lb = self.lowbit.as_ref().unwrap();
                    let ls = self.scratch.lamq.as_ref().unwrap();
                    lamq_linear_exec(
                        lb,
                        &self.gpu.compute,
                        lw,
                        ls,
                        &lw.layers[l].attn.o_proj,
                        self.scratch.attn_out.ptr(),
                        self.scratch.attn_proj.ptr(),
                        m,
                    )?;
                }
            }
            let attn_s_off = (2 * kv_dim * 2) as u64;
            self.k.sconv_static(
                &self.gpu.compute,
                self.scratch.attn_proj.ptr(),
                s_in_base + attn_s_off,
                self.weights.layer_attn_sconv_ptr(l),
                self.scratch.attn_conv.ptr(),
                s_out_base + attn_s_off,
                if raw_base != 0 { raw_base + attn_s_off } else { 0 },
                0,
                0,
                m,
                h,
                h,
                0,
                state_stride,
            )?;

            // 7. MLP Block Attention Residual (+ optional cross-pass MessageController for MLP)
            let boundary = v.is_attn_res_boundary;
            let mut mlp_srcs = Vec::with_capacity(num_blocks + 2);
            for b in 0..num_blocks {
                mlp_srcs.push(self.scratch.blocks[b].ptr());
            }
            mlp_srcs.push(self.scratch.partial.ptr());
            let mlp_addend = if boundary {
                mlp_srcs.push(self.scratch.attn_conv.ptr());
                0
            } else {
                self.scratch.attn_conv.ptr()
            };
            self.k.block_attn_res(
                &self.gpu.compute,
                &mlp_srcs,
                mlp_addend,
                self.weights.attn_res_mlp_query_ptr(l),
                self.scratch.streams_f32.ptr(),
                m,
                h,
                1,
                self.cfg.attn_res_normalize_values,
            )?;

            let mut mlp_stream_f32 = self.scratch.streams_f32.ptr();
            if has_msg {
                let ctrls = self.weights.layer_controllers(l);
                let msg3 = self.scratch.messages_f32.ptr() + (3 * mh_f32_bytes) as u64;
                self.k.controller_norm(
                    &self.gpu.compute,
                    self.scratch.streams_f32.ptr(),
                    msg3,
                    self.scratch.ctrl_norm_bf16.ptr(),
                    m,
                    h,
                    1,
                    false,
                )?;
                self.bf16.linear(
                    &self.gpu.compute,
                    ctrls[3].down.ptr(),
                    self.scratch.ctrl_norm_bf16.ptr(),
                    self.scratch.ctrl_hidden_bf16.ptr(),
                    m,
                    rank,
                    2 * h,
                    false,
                )?;
                self.k.controller_mix(
                    &self.gpu.compute,
                    self.scratch.ctrl_hidden_bf16.ptr(),
                    ctrls[3].gain.ptr(),
                    ctrls[3].forget.ptr(),
                    self.scratch.streams_f32.ptr(),
                    msg3,
                    self.scratch.ctrl_out_f32.ptr(),
                    m,
                    h,
                    rank,
                )?;
                mlp_stream_f32 = self.scratch.ctrl_out_f32.ptr();
            }

            // 8. mlp_norm + Sparse MoE (Native VRAM/DDR5 OR 100%-VRAM LAMQ!)
            self.k.rms_norm_f32_to_bf16(
                &self.gpu.compute,
                mlp_stream_f32,
                self.weights.layer_mlp_norm_ptr(l),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.run_moe_layer(l, m)?;

            // 9. Boundary block push + fused mlp_sconv & residual update
            if boundary {
                self.gpu.d2d(
                    self.scratch.blocks[num_blocks].ptr(),
                    self.scratch.partial.ptr(),
                    mh_bytes,
                    &self.gpu.compute,
                )?;
                num_blocks += 1;
            }
            let mlp_s_off = ((2 * kv_dim + h) * 2) as u64;
            let partial_in = if boundary { 0 } else { self.scratch.partial.ptr() };
            self.k.sconv_static(
                &self.gpu.compute,
                self.scratch.mlp_raw.ptr(),
                s_in_base + mlp_s_off,
                self.weights.layer_mlp_sconv_ptr(l),
                self.scratch.partial.ptr(),
                s_out_base + mlp_s_off,
                if raw_base != 0 { raw_base + mlp_s_off } else { 0 },
                self.scratch.attn_conv.ptr(),
                partial_in,
                m,
                h,
                h,
                0,
                state_stride,
            )?;
        }

        // If not speculative verify, commit sconv_next -> sconv_state immediately.
        if !record_verify_sconv {
            self.gpu.d2d(
                self.kv_state.sconv_state.ptr(),
                self.kv_state.sconv_next.ptr(),
                self.kv_state.sconv_state.len(),
                &self.gpu.compute,
            )?;
        }

        // 10. Final Block Attention Residual -> Final RMSNorm
        let mut final_srcs = Vec::with_capacity(num_blocks + 1);
        for b in 0..num_blocks {
            final_srcs.push(self.scratch.blocks[b].ptr());
        }
        final_srcs.push(self.scratch.partial.ptr());
        self.k.block_attn_res(
            &self.gpu.compute,
            &final_srcs,
            0,
            self.weights.attn_res_output_query_ptr(),
            self.scratch.streams_f32.ptr(),
            m,
            h,
            1,
            self.cfg.attn_res_normalize_values,
        )?;
        self.k.rms_norm_f32_to_bf16(
            &self.gpu.compute,
            self.scratch.streams_f32.ptr(),
            self.weights.final_norm_ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        if capture_taps && tap_ids[3] == self.schedule.len() {
            let dst = self.scratch.taps.ptr() + (3 * m * h * 2) as u64;
            self.gpu.d2d(dst, self.scratch.x_norm.ptr(), mh_bytes, &self.gpu.compute)?;
        }

        // 11. Unembed + softcap 30.0 * tanh(z / 30.0) over unpadded_vocab_size (200058)
        let v_unpad = self.cfg.unpadded_vocab_size;
        let (logit_rows, hidden_ptr) = if capture_all_logits {
            (m, self.scratch.x_norm.ptr())
        } else {
            (1, self.scratch.x_norm.ptr() + ((m - 1) * h * 2) as u64)
        };
        match &self.weights {
            WeightBackend::Native(nw) => {
                self.bf16.linear(
                    &self.gpu.compute,
                    nw.unembed.ptr(),
                    hidden_ptr,
                    self.scratch.raw_logits.ptr(),
                    logit_rows,
                    v_unpad,
                    h,
                    true,
                )?;
            }
            WeightBackend::Lamq(lw) => {
                let lb = self.lowbit.as_ref().unwrap();
                let ls = self.scratch.lamq.as_ref().unwrap();
                lamq_head_project(
                    lb,
                    &self.k,
                    &self.gpu.compute,
                    lw,
                    ls,
                    hidden_ptr,
                    logit_rows,
                    self.scratch.raw_logits.ptr(),
                    0,
                    1,
                    0,
                    0,
                )?;
            }
        }
        self.k.softcap_logits(
            &self.gpu.compute,
            self.scratch.raw_logits.ptr(),
            0,
            0,
            self.scratch.logits_f32.ptr(),
            logit_rows,
            v_unpad,
            v_unpad,
            0,
            false,
            self.cfg.final_logit_softcapping,
        )
    }

    /// Inject `count` committed target taps (`0..count` out of `tap_stride` rows) into DSpark's
    /// 3 KV caches and save the last token's `f_rnn` feature for the next proposal block!
    fn inject_dspark_taps(&mut self, tap_stride: usize, count: usize, start_pos: usize) -> EResult<()> {
        let Some(ds) = &self.dspark else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        let c = &ds.weights.cfg;
        let h = c.hidden_size;
        let n_q = c.num_attention_heads;
        let n_kv = c.num_key_value_heads;
        let kv_dim = n_kv * c.head_dim;

        for l in 0..c.num_hidden_layers {
            let lw = &ds.weights.layers[l];
            self.k.dspark_mix_rmsnorm(
                &self.gpu.compute,
                self.scratch.taps.ptr(),
                ds.weights.fuse_alpha[l],
                lw.dflare_norm.ptr(),
                ds.ctx_mixed.ptr(),
                count,
                tap_stride,
                h,
                c.rms_norm_eps,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.kv_proj_ctx.ptr(),
                ds.ctx_mixed.ptr(),
                ds.ctx_kv.ptr(),
                count,
                2 * kv_dim,
                h,
                false,
            )?;
            self.k.dspark_rope_kv_store(
                &self.gpu.compute,
                ds.ctx_kv.ptr(),
                0,
                lw.k_norm_ctx.ptr(),
                0,
                ds.k_cache[l].ptr(),
                ds.v_cache[l].ptr(),
                count,
                start_pos,
                n_q,
                n_kv,
                ds.ring_caps[l],
                0,
                c.rms_norm_eps,
                c.rope_theta,
            )?;
        }

        // Compute f_rnn for committed rows and keep the last row (index count - 1) in `last_f_rnn`.
        self.k.dspark_mix_rmsnorm(
            &self.gpu.compute,
            self.scratch.taps.ptr(),
            ds.weights.fuse_alpha[3],
            ds.weights.markov_dflare_norm.ptr(),
            ds.f_rnn_batch.ptr(),
            count,
            tap_stride,
            h,
            c.rms_norm_eps,
        )?;
        self.gpu.d2d(
            ds.last_f_rnn.ptr(),
            ds.f_rnn_batch.ptr() + ((count - 1) * h * 2) as u64,
            h * 2,
            &self.gpu.compute,
        )
    }

    /// Run 3-layer DSpark drafter + 7-step rank-256 Markov RNN to propose `k_draft` tokens (`<= 7`).
    fn propose_dspark(
        &mut self,
        anchor_id: u32,
        frontier: usize,
        k_draft: usize,
        sample_cfg: SampleConfig,
    ) -> EResult<Vec<u32>> {
        let ds = self.dspark.as_ref().expect("dspark enabled");
        let c = &ds.weights.cfg;
        let blk = c.block_size; // 8
        let gamma = k_draft.min(c.gamma());
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let n_q = c.num_attention_heads;
        let n_kv = c.num_key_value_heads;
        let q_dim = n_q * c.head_dim;
        let kv_dim = n_kv * c.head_dim;
        let v = ds.weights.unpadded_vocab_size;
        let rank = c.markov_rank;

        // 1. Build 8-token input block: row 0 = embed_norm(embed(anchor)), rows 1..8 = mask_embed!
        self.embed_lookup_h2d(&[anchor_id], self.scratch.x_norm.ptr())?;
        self.k.rms_norm_bf16(
            &self.gpu.compute,
            self.scratch.x_norm.ptr(),
            self.weights.embed_norm_ptr(),
            ds.blk_x.ptr(),
            1,
            h,
            self.cfg.rms_norm_eps,
        )?;
        for col in 1..blk {
            self.gpu.d2d(
                ds.blk_x.ptr() + (col * h * 2) as u64,
                ds.weights.mask_embed.ptr(),
                h * 2,
                &self.gpu.compute,
            )?;
        }

        // 2. Three dense BF16 DSpark layers (local=[0,2], global=[1], non-causal block_size=8)
        for l in 0..c.num_hidden_layers {
            let lw = &ds.weights.layers[l];
            let win = if c.is_local(l) { c.sliding_window_size } else { 0 };

            self.k.rms_norm_bf16(
                &self.gpu.compute,
                ds.blk_x.ptr(),
                lw.input_layernorm.ptr(),
                ds.blk_norm.ptr(),
                blk,
                h,
                c.rms_norm_eps,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.qkv_proj.ptr(),
                ds.blk_norm.ptr(),
                ds.blk_qkv.ptr(),
                blk,
                q_dim + 2 * kv_dim,
                h,
                false,
            )?;
            self.k.dspark_rope_kv_store(
                &self.gpu.compute,
                ds.blk_qkv.ptr(),
                lw.q_norm.ptr(),
                lw.k_norm.ptr(),
                ds.blk_q.ptr(),
                ds.k_cache[l].ptr(),
                ds.v_cache[l].ptr(),
                blk,
                frontier,
                n_q,
                n_kv,
                ds.ring_caps[l],
                1,
                c.rms_norm_eps,
                c.rope_theta,
            )?;
            self.k.dspark_noncausal_attn(
                &self.gpu.compute,
                ds.blk_q.ptr(),
                ds.k_cache[l].ptr(),
                ds.v_cache[l].ptr(),
                ds.blk_attn.ptr(),
                blk,
                frontier,
                n_q,
                n_kv,
                win,
                ds.ring_caps[l],
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.o_proj.ptr(),
                ds.blk_attn.ptr(),
                ds.blk_sub.ptr(),
                blk,
                h,
                q_dim,
                false,
            )?;
            self.k.add_bf16_inplace(&self.gpu.compute, ds.blk_x.ptr(), ds.blk_sub.ptr(), blk * h)?;

            self.k.rms_norm_bf16(
                &self.gpu.compute,
                ds.blk_x.ptr(),
                lw.post_attention_layernorm.ptr(),
                ds.blk_norm.ptr(),
                blk,
                h,
                c.rms_norm_eps,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.gate_up_proj.ptr(),
                ds.blk_norm.ptr(),
                ds.blk_gu.ptr(),
                blk,
                2 * f,
                h,
                false,
            )?;
            self.k.dspark_swiglu(&self.gpu.compute, ds.blk_gu.ptr(), ds.blk_mid.ptr(), blk, f)?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.down_proj.ptr(),
                ds.blk_mid.ptr(),
                ds.blk_sub.ptr(),
                blk,
                h,
                f,
                false,
            )?;
            self.k.add_bf16_inplace(&self.gpu.compute, ds.blk_x.ptr(), ds.blk_sub.ptr(), blk * h)?;
        }

        // 3. Final norm on draft rows 1..=gamma + base unembed [gamma, unpadded_vocab] BF16
        self.k.rms_norm_bf16(
            &self.gpu.compute,
            ds.blk_x.ptr() + (h * 2) as u64,
            ds.weights.norm.ptr(),
            ds.blk_norm.ptr(),
            gamma,
            h,
            c.rms_norm_eps,
        )?;
        match &self.weights {
            WeightBackend::Native(nw) => {
                self.bf16.linear(
                    &self.gpu.compute,
                    nw.unembed.ptr(),
                    ds.blk_norm.ptr(),
                    ds.base_logits.ptr(),
                    gamma,
                    v,
                    h,
                    false,
                )?;
            }
            WeightBackend::Lamq(lw) => {
                let lb = self.lowbit.as_ref().unwrap();
                let ls = self.scratch.lamq.as_ref().unwrap();
                lamq_head_project(
                    lb,
                    &self.k,
                    &self.gpu.compute,
                    lw,
                    ls,
                    ds.blk_norm.ptr(),
                    gamma,
                    0,
                    ds.base_logits.ptr(),
                    1,
                    0,
                    1,
                )?;
            }
        }

        // 4. Fresh zero-initialized rank-256 Markov RNN roll-out for `step in 0..gamma`
        zero_device_buf_stream(&self.gpu, &ds.rnn_state_a, &self.gpu.compute)?;
        let mut prev_tok = anchor_id;
        let mut drafts = Vec::with_capacity(gamma);
        let mut host_logits = if sample_cfg.temperature > 0.0 {
            vec![0.0f32; v]
        } else {
            Vec::new()
        };

        for step in 0..gamma {
            let (st_in, st_out) = if step & 1 == 0 {
                (ds.rnn_state_a.ptr(), ds.rnn_state_b.ptr())
            } else {
                (ds.rnn_state_b.ptr(), ds.rnn_state_a.ptr())
            };
            let hidden_step = ds.blk_norm.ptr() + (step * h * 2) as u64;
            let w1_row_idx = (prev_tok as usize).min(c.vocab_size - 1);
            let w1_slice = &ds.weights.markov_w1_host[w1_row_idx * rank..(w1_row_idx + 1) * rank];
            let w1_bytes = unsafe {
                std::slice::from_raw_parts(w1_slice.as_ptr() as *const u8, w1_slice.len() * 2)
            };
            self.gpu.h2d(ds.rnn_w1_row.ptr(), w1_bytes, &self.gpu.compute)?;
            self.k.dspark_rnn_inputs(
                &self.gpu.compute,
                st_in,
                ds.rnn_w1_row.ptr(),
                hidden_step,
                ds.last_f_rnn.ptr(),
                ds.rnn_in.ptr(),
                0,
                rank,
                h,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                ds.weights.rnn_proj_w.ptr(),
                ds.rnn_in.ptr(),
                ds.rnn_proj.ptr(),
                1,
                3 * rank,
                2 * rank + 2 * h,
                false,
            )?;
            self.k.dspark_rnn_gates(
                &self.gpu.compute,
                ds.rnn_proj.ptr(),
                ds.weights.rnn_proj_b.ptr(),
                st_in,
                st_out,
                ds.rnn_latent.ptr(),
                rank,
            )?;
            // Folded rank-256 projection -> [1, unpadded_vocab] BF16 + fold_bias
            self.bf16.linear(
                &self.gpu.compute,
                ds.weights.fold_weight.ptr(),
                ds.rnn_latent.ptr(),
                ds.bias_logits.ptr(),
                1,
                v,
                rank,
                false,
            )?;
            self.k.add_bias_bf16(&self.gpu.compute, ds.bias_logits.ptr(), ds.weights.fold_bias.ptr(), v)?;
            // Exact BF16 add + FP32 softcap 30.0
            let base_step = ds.base_logits.ptr() + (step * v * 2) as u64;
            self.k.softcap_logits(
                &self.gpu.compute,
                0,
                base_step,
                ds.bias_logits.ptr(),
                ds.step_logits.ptr(),
                1,
                v,
                v,
                v,
                true,
                self.cfg.final_logit_softcapping,
            )?;

            let next_id = if sample_cfg.temperature <= 0.0 {
                self.k.argmax_rows_f32(
                    &self.gpu.compute,
                    ds.step_logits.ptr(),
                    self.scratch.argmax_ids.ptr(),
                    1,
                    v,
                )?;
                let mut id = [0u32; 1];
                let b = unsafe { std::slice::from_raw_parts_mut(id.as_mut_ptr() as *mut u8, 4) };
                self.gpu.d2h(b, self.scratch.argmax_ids.ptr(), &self.gpu.compute)?;
                self.gpu.compute.synchronize()?;
                id[0]
            } else {
                let b = unsafe {
                    std::slice::from_raw_parts_mut(host_logits.as_mut_ptr() as *mut u8, v * 4)
                };
                self.gpu.d2h(b, ds.step_logits.ptr(), &self.gpu.compute)?;
                self.gpu.compute.synchronize()?;
                sample_shared_gumbel(&host_logits, (frontier + step) as u64, sample_cfg)
            };
            drafts.push(next_id);
            prev_tok = next_id;
        }
        Ok(drafts)
    }

    fn read_logits_rows(&self, rows: usize) -> EResult<Vec<f32>> {
        let n = rows * self.cfg.unpadded_vocab_size;
        let mut out = vec![0.0f32; n];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.gpu.d2h(bytes, self.scratch.logits_f32.ptr(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }

    fn greedy_argmax_rows(&self, rows: usize) -> EResult<Vec<u32>> {
        self.k.argmax_rows_f32(
            &self.gpu.compute,
            self.scratch.logits_f32.ptr(),
            self.scratch.argmax_ids.ptr(),
            rows,
            self.cfg.unpadded_vocab_size,
        )?;
        let mut out = vec![0u32; rows];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, rows * 4) };
        self.gpu.d2h(bytes, self.scratch.argmax_ids.ptr(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }
}

impl ModelRunner for Inkling2Runner {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context(&self) -> usize {
        self.runner_cfg.ctx
    }

    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.tokenizer.clone()
    }

    fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        self.gpu.make_current()?;
        let _aff = InferenceAffinity::enter();
        self.kv_state.reset(&self.gpu)?;
        self.pos = 0;
        let n = prompt_ids.len();
        if n == 0 {
            return Ok(0);
        }
        let use_ds = self.dspark.is_some();
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(self.prefill_chunk);
            self.forward_target(&prompt_ids[off..off + chunk], off, false, use_ds, false)?;
            if use_ds {
                self.inject_dspark_taps(chunk, chunk, off)?;
            }
            off += chunk;
        }
        self.pos = n;
        Ok(n)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.prefill_tokens(prompt_ids)?;
        self.read_logits_rows(1)
    }

    fn generate_stream_summary(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary> {
        self.gpu.make_current()?;
        let _aff = InferenceAffinity::enter();
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }

        let t_pre = Instant::now();
        self.prefill_tokens(prompt_ids)?;
        let sample_cfg = SampleConfig {
            temperature: opts.temperature,
            top_k: if opts.temperature > 0.0 { 64 } else { 0 },
            top_p: opts.top_p,
            min_p: 0.0,
            seed: opts.seed,
        };

        let first_tok = if opts.temperature <= 0.0 {
            self.greedy_argmax_rows(1)?[0]
        } else {
            let logits = self.read_logits_rows(1)?;
            sample_shared_gumbel(&logits, self.pos as u64, sample_cfg)
        };
        let prefill_secs = t_pre.elapsed().as_secs_f64();

        let tok = self.tokenizer.clone();
        let mut emitted = Vec::new();
        let mut full_text = String::new();
        let mut finish = GenFinish::Length;
        let max_tokens = opts.max_tokens;
        let emit_tok = |id: u32,
                        emitted: &mut Vec<u32>,
                        full_text: &mut String,
                        finish: &mut GenFinish,
                        on_token: &mut dyn FnMut(&GeneratedToken) -> bool|
         -> bool {
            let delta = tok.decode(&[id], false).unwrap_or_default();
            emitted.push(id);
            full_text.push_str(&delta);
            let keep = on_token(&GeneratedToken { id, text: delta });
            if tok.is_eos(id) {
                *finish = GenFinish::Stop;
                return false;
            }
            if !keep {
                *finish = GenFinish::Cancelled;
                return false;
            }
            if emitted.len() >= max_tokens {
                *finish = GenFinish::Length;
                return false;
            }
            true
        };

        if !emit_tok(first_tok, &mut emitted, &mut full_text, &mut finish, on_token) {
            return Ok(GenerationSummary {
                tokens: emitted,
                text: full_text,
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                decode_tokens: 0,
                prefill_secs,
                decode_secs: 0.0,
                used_spec: false,
                finish,
            });
        }

        let use_spec = self.dspark.is_some() && opts.use_mtp.unwrap_or(true);
        // Default K=3 on sparse 8/128 MoE (beats K=7 across math, code, and prose on RTX 5070!).
        let max_k = self
            .dspark
            .as_ref()
            .map(|d| d.weights.cfg.gamma())
            .unwrap_or(0)
            .min(MAX_VERIFY_COLS - 1)
            .min(self.runner_cfg.draft_k.unwrap_or(3));
        let mut cur_tok = first_tok;
        let t_dec = Instant::now();
        let mut decode_tokens = 0usize;

        while emitted.len() < opts.max_tokens && self.pos + 1 < self.runner_cfg.ctx {
            if use_spec && max_k >= 1 {
                let rem_budget = opts.max_tokens - emitted.len();
                let rem_ctx = self.runner_cfg.ctx - self.pos - 1;
                let k = max_k.min(rem_budget).min(rem_ctx);
                if k >= 1 {
                    let drafts = self.propose_dspark(cur_tok, self.pos, k, sample_cfg)?;
                    let mut verify_ids = Vec::with_capacity(k + 1);
                    verify_ids.push(cur_tok);
                    verify_ids.extend_from_slice(&drafts);
                    let w = verify_ids.len();

                    // Run target verify recording raw sconv inputs without mutating sconv_state!
                    self.forward_target(&verify_ids, self.pos, true, true, true)?;
                    let target_toks = if opts.temperature <= 0.0 {
                        self.greedy_argmax_rows(w)?
                    } else {
                        let logits = self.read_logits_rows(w)?;
                        let v = self.cfg.unpadded_vocab_size;
                        (0..w)
                            .map(|j| {
                                sample_shared_gumbel(
                                    &logits[j * v..(j + 1) * v],
                                    (self.pos + j) as u64,
                                    sample_cfg,
                                )
                            })
                            .collect()
                    };

                    let mut acc = 0usize;
                    while acc < k && target_toks[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let committed = acc + 1;
                    self.total_rounds += 1;
                    self.total_drafts += k as u64;
                    self.total_accepted += acc as u64;

                    // Exact 3-tap sconv state commit for `committed` accepted tokens!
                    self.k.sconv_commit_state(
                        &self.gpu.compute,
                        self.kv_state.sconv_state.ptr(),
                        self.kv_state.sconv_raw_verify.ptr(),
                        self.kv_state.sconv_next.ptr(),
                        self.kv_state.visits,
                        MAX_VERIFY_COLS,
                        self.kv_state.sconv_stride,
                        committed,
                    )?;
                    self.gpu.d2d(
                        self.kv_state.sconv_state.ptr(),
                        self.kv_state.sconv_next.ptr(),
                        self.kv_state.sconv_state.len(),
                        &self.gpu.compute,
                    )?;
                    // Inject ONLY committed target taps [0..committed] into DSpark KV & update last_f_rnn!
                    self.inject_dspark_taps(w, committed, self.pos)?;
                    self.pos += committed;

                    let mut keep_going = true;
                    for &d_tok in drafts.iter().take(acc) {
                        decode_tokens += 1;
                        if !emit_tok(d_tok, &mut emitted, &mut full_text, &mut finish, on_token) {
                            keep_going = false;
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }
                    let bonus = target_toks[acc];
                    decode_tokens += 1;
                    if !emit_tok(bonus, &mut emitted, &mut full_text, &mut finish, on_token) {
                        break;
                    }
                    cur_tok = bonus;
                    continue;
                }
            }

            // Single-token target decode
            self.forward_target(&[cur_tok], self.pos, true, false, false)?;
            let next_tok = if opts.temperature <= 0.0 {
                self.greedy_argmax_rows(1)?[0]
            } else {
                let logits = self.read_logits_rows(1)?;
                sample_shared_gumbel(&logits, self.pos as u64, sample_cfg)
            };
            self.pos += 1;
            decode_tokens += 1;
            if !emit_tok(next_tok, &mut emitted, &mut full_text, &mut finish, on_token) {
                break;
            }
            cur_tok = next_tok;
        }

        let decode_secs = t_dec.elapsed().as_secs_f64();
        Ok(GenerationSummary {
            tokens: emitted,
            text: full_text,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: 0,
            decode_tokens,
            prefill_secs,
            decode_secs,
            used_spec: use_spec,
            finish,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_wave_planner_groups_and_chunks_correctly() {
        // 2 tokens x top-8 = 16 routes hitting experts across 128
        let ids = vec![
            5, 12, 5, 3, 99, 100, 101, 102, // token 0 (note: duplicate 5 tests multi-route tile!)
            5, 12, 7, 3, 103, 104, 105, 106, // token 1
        ];
        // Wave cap = 4 -> 11 unique experts split into 3 waves (4, 4, 3)
        let waves = build_moe_wave_plan(&ids, 8, 4);
        assert_eq!(waves.len(), 3);
        assert_eq!(waves[0].experts, vec![3, 5, 7, 12]);
        assert_eq!(waves[1].experts, vec![99, 100, 101, 102]);
        assert_eq!(waves[2].experts, vec![103, 104, 105, 106]);

        // Verify total routes covered across all waves equals 16 with exact token/route mapping!
        let mut seen = vec![false; 16];
        for w in &waves {
            assert_eq!(w.w13_src_rows.len(), w.w13_dst_rows.len());
            assert_eq!(w.w13_src_rows.len(), w.w2_rows.len());
            for t in &w.tiles {
                assert!((1..=8).contains(&t.tile_len));
                for j in 0..t.tile_len as usize {
                    let idx = t.tile_start as usize + j;
                    let r = w.w13_dst_rows[idx] as usize;
                    assert_eq!(w.w13_src_rows[idx] as usize, r / 8);
                    assert_eq!(w.w2_rows[idx] as usize, r);
                    assert!(!seen[r]);
                    seen[r] = true;
                }
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }
}
