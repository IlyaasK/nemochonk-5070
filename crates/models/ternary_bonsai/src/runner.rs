//! Ternary-Bonsai-2.5-27B (`PTQ1_0` + `FWHT_1024` + `Q4_0` MTP) RTX 5070 runner.
//!
//! Hillclimb Round 2 Architecture:
//! - 100% VRAM-resident weights (`5.80 GiB` on RTX 5070 12 GB, 0 PCIe traffic during decode!)
//! - Unified Blackwell 572.4 TF `OMMA.SF` (`m16n8k64` FP4 Tensor Core) for ALL `M = 1..512`:
//!   - `M = 1..8`: Split-K 4-warp `bonsai_ptq1_0_decode_ommasf_kernel` (ZERO `dp4a` bottleneck ->
//!     `M = 1..6` all run at full GDDR7 memory bandwidth!)
//!   - `M > 8`: High-intensity double-buffered `64 N x 128 M` `bonsai_ptq1_0_prefill_ommasf_kernel`
//! - Fused 1-pass `FWHT_1024 -> NVFP4` and fused `SwiGLU + FWHT_1024 -> NVFP4`
//! - `N_K = 32` bank-conflict-free BF16 MMA FlashAttention-2 (`D = 256`) + 4x ILP GDN recurrence
//! - Vectorized `Q4_0` `dp4a` decode + `64 N x 64 M` BF16 MMA prefill for `blk.64.*` MTP
//! - Contiguous 2-call GDN snapshot rollback + Zero-Sync Single-Graph Chained MTP + Verify!

use crate::config::BonsaiConfig;
use crate::gguf::GgufFile;
use crate::kernels::{
    TernarySm120Kernels, ARGMAX_PROB_PARTS, ARGMAX_PROB_PART_BYTES, GDN_RING_SLOTS,
    GQA_IMMA_TILE_BYTES, Q8_BLOCK_BYTES, Q8_BLOCK_ELEMS,
};
use crate::tokenizer::BonsaiTokenizer;
use crate::weights::{BonsaiWeights, FullAttnLayerWeights, GdnLayerWeights, TrunkLayerWeights};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{CaptureMode, DeviceBuf};
use nemochonk_kernels::GpuContext;
use nemochonk_runtime::{
    gumbel::{sample_shared_gumbel, SampleConfig},
    DecodeGraphs, EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary,
    InferenceAffinity, ModelRunner,
};
use nemochonk_tokenizer::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const PREFILL_CHUNK: usize = 1024;
const MAX_VERIFY_M: usize = 6; // 1 anchor + up to 5 MTP drafts (all fit in 1 N=8 OMMA.SF tile!)
const MAX_MTP_DRAFTS: usize = MAX_VERIFY_M - 1;
const GQA_DECODE_SPLITS: usize = 32;
const GQA_IMMA_MAX_TILES: usize = 256; // 256 * 64 = 16,384 tokens -> 32.75 MiB workspace!

// DecodeGraphs segment IDs
const GRAPH_TRUNK: u8 = 1;
const GRAPH_TRUNK_GREEDY_M1: u8 = 2;
const GRAPH_MTP_STEP0: u8 = 3;
const GRAPH_MTP_CHAIN: u8 = 4;
const GRAPH_MTP_ROUND_GREEDY: u8 = 5;
const GRAPH_MTP_REFRESH: u8 = 6;

#[derive(Debug, Clone)]
pub struct BonsaiRunnerConfig {
    pub gguf_path: PathBuf,
    pub ctx: usize,
    pub use_mtp: bool,
    pub mtp_draft_n_max: usize,
    pub mtp_draft_p_min: f32,
    pub use_ommasf_prefill: bool,
}

impl BonsaiRunnerConfig {
    pub fn from_path(path: impl AsRef<Path>, ctx: usize, use_mtp: bool) -> EResult<Self> {
        let gguf_path = BonsaiConfig::resolve_gguf_path(path)?;
        Ok(BonsaiRunnerConfig {
            gguf_path,
            ctx,
            use_mtp,
            mtp_draft_n_max: 4,
            mtp_draft_p_min: 0.0,
            use_ommasf_prefill: true,
        })
    }
}

/// Zero-copy 6-slot contiguous recurrent GDN state ring for all 48 GDN layers.
/// MTP speculative rollback is a pure host index advance (`0` bytes copied, `0.000 ms`!).
struct GdnStates {
    num_layers: usize,
    ring_slots: usize,
    conv_layer_bytes: usize,
    ssm_layer_bytes: usize,
    conv_ring: DeviceBuf, // [ring_slots, 48, conv_layer_bytes]
    ssm_ring: DeviceBuf,  // [ring_slots, 48, ssm_layer_bytes]
    slot_idx: Vec<usize>,
}

impl GdnStates {
    fn alloc(cfg: &BonsaiConfig, alloc_snaps: bool) -> EResult<Self> {
        let conv_layer_bytes = (cfg.ssm_conv_kernel - 1) * cfg.ssm_conv_dim * 2;
        let ssm_layer_bytes = cfg.ssm_num_v_heads * cfg.ssm_head_dim * cfg.ssm_head_dim * 4;
        let mut slot_idx = Vec::with_capacity(cfg.num_trunk_layers);
        let mut count = 0usize;
        for il in 0..cfg.num_trunk_layers {
            if cfg.is_full_attention_layer(il) {
                slot_idx.push(usize::MAX);
            } else {
                slot_idx.push(count);
                count += 1;
            }
        }
        let ring_slots = if alloc_snaps { GDN_RING_SLOTS } else { 1 };
        let conv_ring = DeviceBuf::alloc(ring_slots * count * conv_layer_bytes)?;
        let ssm_ring = DeviceBuf::alloc(ring_slots * count * ssm_layer_bytes)?;
        Ok(GdnStates {
            num_layers: count,
            ring_slots,
            conv_layer_bytes,
            ssm_layer_bytes,
            conv_ring,
            ssm_ring,
            slot_idx,
        })
    }

    #[inline]
    fn conv_ring_ptr(&self, gslot: usize) -> u64 {
        self.conv_ring.ptr() + (gslot * self.conv_layer_bytes) as u64
    }

    #[inline]
    fn ssm_ring_ptr(&self, gslot: usize) -> u64 {
        self.ssm_ring.ptr() + (gslot * self.ssm_layer_bytes) as u64
    }

    #[inline]
    fn conv_ring_stride_elems(&self) -> u64 {
        ((self.num_layers * self.conv_layer_bytes) / 2) as u64
    }

    #[inline]
    fn ssm_ring_stride_elems(&self) -> u64 {
        ((self.num_layers * self.ssm_layer_bytes) / 4) as u64
    }

    fn clear_slot0(&self, stream: &cuda::Stream) -> EResult<()> {
        let slot_conv_bytes = self.num_layers * self.conv_layer_bytes;
        let slot_ssm_bytes = self.num_layers * self.ssm_layer_bytes;
        let zero_conv = vec![0u8; slot_conv_bytes];
        let zero_ssm = vec![0u8; slot_ssm_bytes];
        cuda::memcpy_h2d_async(
            self.conv_ring.ptr(),
            zero_conv.as_ptr(),
            slot_conv_bytes,
            Some(stream),
        )?;
        cuda::memcpy_h2d_async(
            self.ssm_ring.ptr(),
            zero_ssm.as_ptr(),
            slot_ssm_bytes,
            Some(stream),
        )?;
        stream.synchronize()?;
        Ok(())
    }
}

/// Full-Attention KV cache for the 16 trunk full-attn layers + optional 1 MTP layer.
struct FullAttnKvCache {
    k: Vec<DeviceBuf>,
    v: Vec<DeviceBuf>,
    slot_idx: Vec<usize>,
    mtp_k: Option<DeviceBuf>,
    mtp_v: Option<DeviceBuf>,
}

impl FullAttnKvCache {
    fn alloc(cfg: &BonsaiConfig, max_ctx: usize, has_mtp: bool) -> EResult<Self> {
        let layer_bytes = max_ctx * cfg.num_kv_heads * cfg.head_dim * 2;
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut slot_idx = Vec::with_capacity(cfg.num_trunk_layers);
        for il in 0..cfg.num_trunk_layers {
            if cfg.is_full_attention_layer(il) {
                slot_idx.push(k.len());
                k.push(DeviceBuf::alloc(layer_bytes)?);
                v.push(DeviceBuf::alloc(layer_bytes)?);
            } else {
                slot_idx.push(usize::MAX);
            }
        }
        let (mtp_k, mtp_v) = if has_mtp {
            (
                Some(DeviceBuf::alloc(layer_bytes)?),
                Some(DeviceBuf::alloc(layer_bytes)?),
            )
        } else {
            (None, None)
        };
        Ok(FullAttnKvCache {
            k,
            v,
            slot_idx,
            mtp_k,
            mtp_v,
        })
    }
}

/// Pre-allocated activation scratch arena (zero allocations inside token loops).
struct ScratchArena {
    tok_ids: DeviceBuf,      // [PREFILL_CHUNK] u32
    d_pos: DeviceBuf,        // [1] i32
    d_mtp_pos: DeviceBuf,    // [1] i32
    d_gdn_slot: DeviceBuf,   // [1] i32
    h: DeviceBuf,            // [PREFILL_CHUNK, 5120] BF16
    x_norm: DeviceBuf,       // [PREFILL_CHUNK, 5120] BF16
    x_q8: DeviceBuf,         // [MAX_VERIFY_M, 17408/32] BonsaiQ8Block
    x_fp4_codes: DeviceBuf,  // [PREFILL_CHUNK, 17408/2] u8
    x_fp4_scales: DeviceBuf, // [PREFILL_CHUNK, 17408/16] u8
    // GDN buffers
    gdn_qkv: DeviceBuf,       // [PREFILL_CHUNK, 10240] BF16
    gdn_qkv_conv: DeviceBuf,  // [PREFILL_CHUNK, 10240] BF16
    gdn_qk_norm: DeviceBuf,   // [PREFILL_CHUNK, 32, 128] F32
    gdn_log_decay: DeviceBuf, // [PREFILL_CHUNK, 48] F32
    gdn_decay: DeviceBuf,     // [PREFILL_CHUNK, 48] F32
    gdn_beta_act: DeviceBuf,  // [PREFILL_CHUNK, 48] F32
    gdn_z: DeviceBuf,         // [PREFILL_CHUNK, 6144] BF16
    gdn_alpha: DeviceBuf,     // [PREFILL_CHUNK, 48] F32
    gdn_beta: DeviceBuf,      // [PREFILL_CHUNK, 48] F32
    gdn_o: DeviceBuf,         // [PREFILL_CHUNK, 6144] BF16
    gdn_o_gated: DeviceBuf,   // [MAX_VERIFY_M, 6144] BF16 (only Q8_1 probe uses this!)
    // Full-Attn buffers
    attn_qg: DeviceBuf,      // [PREFILL_CHUNK, 12288] BF16
    attn_k: DeviceBuf,       // [PREFILL_CHUNK, 1024] BF16
    attn_v: DeviceBuf,       // [PREFILL_CHUNK, 1024] BF16
    attn_q: DeviceBuf,       // [PREFILL_CHUNK, 6144] BF16
    attn_out: DeviceBuf,     // [PREFILL_CHUNK, 6144] BF16
    gqa_kv_ws: DeviceBuf,    // [4, GQA_IMMA_MAX_TILES, GQA_IMMA_TILE_BYTES] (~32.75 MiB)
    part_out: DeviceBuf,     // [MAX_VERIFY_M, 24, GQA_DECODE_SPLITS, 256] F32
    part_m: DeviceBuf,       // [MAX_VERIFY_M, 24, GQA_DECODE_SPLITS] F32
    part_l: DeviceBuf,       // [MAX_VERIFY_M, 24, GQA_DECODE_SPLITS] F32
    // FFN + residual delta
    sub_out: DeviceBuf,      // [PREFILL_CHUNK, 5120] BF16
    ffn_gate: DeviceBuf,     // [PREFILL_CHUNK, 17408] BF16
    ffn_up: DeviceBuf,       // [PREFILL_CHUNK, 17408] BF16
    ffn_mid: DeviceBuf,      // [PREFILL_CHUNK, 17408] BF16 (used by MTP Q4_0 FFN)
    // MTP buffers
    mtp_e: DeviceBuf,        // [PREFILL_CHUNK, 5120] BF16
    mtp_concat: DeviceBuf,   // [PREFILL_CHUNK, 10240] BF16
    mtp_h: DeviceBuf,        // [PREFILL_CHUNK, 5120] BF16
    mtp_h_norm: DeviceBuf,   // [PREFILL_CHUNK, 5120] BF16
    last_h_nextn: DeviceBuf, // [1, 5120] BF16
    ver_h_nextn: DeviceBuf,  // [MAX_VERIFY_M, 5120] BF16
    // Logits & sampling
    logits_f32: DeviceBuf,   // [MAX_VERIFY_M, vocab] F32
    out_ids: DeviceBuf,      // [MAX_VERIFY_M] u32
    argmax_parts: DeviceBuf, // [ARGMAX_PROB_PARTS] ArgmaxProbPart
    argmax_id: DeviceBuf,    // [1] u32
    argmax_prob: DeviceBuf,  // [1] f32
}

impl ScratchArena {
    fn alloc(cfg: &BonsaiConfig) -> EResult<Self> {
        let m_max = PREFILL_CHUNK;
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let max_k = f.max(cfg.ssm_inner_size).max(2 * h);
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        Ok(ScratchArena {
            tok_ids: DeviceBuf::alloc(m_max * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
            d_mtp_pos: DeviceBuf::alloc(4)?,
            d_gdn_slot: DeviceBuf::alloc(4)?,
            h: DeviceBuf::alloc(m_max * h * 2)?,
            x_norm: DeviceBuf::alloc(m_max * h * 2)?,
            x_q8: DeviceBuf::alloc(MAX_VERIFY_M * (max_k / Q8_BLOCK_ELEMS) * Q8_BLOCK_BYTES)?,
            x_fp4_codes: DeviceBuf::alloc(m_max * (max_k / 2))?,
            x_fp4_scales: DeviceBuf::alloc(m_max * (max_k / 16))?,
            gdn_qkv: DeviceBuf::alloc(m_max * cfg.ssm_conv_dim * 2)?,
            gdn_qkv_conv: DeviceBuf::alloc(m_max * cfg.ssm_conv_dim * 2)?,
            gdn_qk_norm: DeviceBuf::alloc(m_max * 32 * 128 * 4)?,
            gdn_log_decay: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_decay: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_beta_act: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_z: DeviceBuf::alloc(m_max * cfg.ssm_inner_size * 2)?,
            gdn_alpha: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_beta: DeviceBuf::alloc(m_max * cfg.ssm_num_v_heads * 4)?,
            gdn_o: DeviceBuf::alloc(m_max * cfg.ssm_inner_size * 2)?,
            gdn_o_gated: DeviceBuf::alloc(MAX_VERIFY_M * cfg.ssm_inner_size * 2)?,
            attn_qg: DeviceBuf::alloc(m_max * q_dim * 2 * 2)?,
            attn_k: DeviceBuf::alloc(m_max * kv_dim * 2)?,
            attn_v: DeviceBuf::alloc(m_max * kv_dim * 2)?,
            attn_q: DeviceBuf::alloc(m_max * q_dim * 2)?,
            attn_out: DeviceBuf::alloc(m_max * q_dim * 2)?,
            gqa_kv_ws: DeviceBuf::alloc(4 * GQA_IMMA_MAX_TILES * GQA_IMMA_TILE_BYTES)?,
            part_out: DeviceBuf::alloc(
                MAX_VERIFY_M * cfg.num_q_heads * GQA_DECODE_SPLITS * cfg.head_dim * 4,
            )?,
            part_m: DeviceBuf::alloc(MAX_VERIFY_M * cfg.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            part_l: DeviceBuf::alloc(MAX_VERIFY_M * cfg.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            sub_out: DeviceBuf::alloc(m_max * h * 2)?,
            ffn_gate: DeviceBuf::alloc(m_max * f * 2)?,
            ffn_up: DeviceBuf::alloc(m_max * f * 2)?,
            ffn_mid: DeviceBuf::alloc(m_max * f * 2)?,
            mtp_e: DeviceBuf::alloc(m_max * h * 2)?,
            mtp_concat: DeviceBuf::alloc(m_max * 2 * h * 2)?,
            mtp_h: DeviceBuf::alloc(m_max * h * 2)?,
            mtp_h_norm: DeviceBuf::alloc(m_max * h * 2)?,
            last_h_nextn: DeviceBuf::alloc(h * 2)?,
            ver_h_nextn: DeviceBuf::alloc(MAX_VERIFY_M * h * 2)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_M * cfg.vocab_size * 4)?,
            out_ids: DeviceBuf::alloc(MAX_VERIFY_M * 4)?,
            argmax_parts: DeviceBuf::alloc(ARGMAX_PROB_PARTS * ARGMAX_PROB_PART_BYTES)?,
            argmax_id: DeviceBuf::alloc(4)?,
            argmax_prob: DeviceBuf::alloc(4)?,
        })
    }
}

pub struct TernaryBonsaiRunner {
    cfg: BonsaiConfig,
    runner_cfg: BonsaiRunnerConfig,
    // Drop order: graphs -> buffers -> kernels -> GpuContext (MUST be dropped LAST!).
    graphs: DecodeGraphs,
    scratch: ScratchArena,
    kv: FullAttnKvCache,
    gdn: GdnStates,
    weights: BonsaiWeights,
    kern: TernarySm120Kernels,
    gpu: GpuContext,
    tokenizer: Arc<dyn Tokenizer>,
    pos: usize,
    gdn_slot: usize,
    pub total_mtp_rounds: u64,
    pub total_mtp_drafts: u64,
    pub total_mtp_accepted: u64,
}

// SAFETY: Every public entry point calls `self.gpu.make_current()?` to bind the
// CUDA context to the calling thread before touching streams or device handles.
unsafe impl Send for TernaryBonsaiRunner {}

impl TernaryBonsaiRunner {
    pub fn load(runner_cfg: BonsaiRunnerConfig) -> EResult<Self> {
        let gguf = GgufFile::open(&runner_cfg.gguf_path)?;
        let cfg = BonsaiConfig::from_gguf(&gguf)?;
        let tokenizer = BonsaiTokenizer::from_gguf(&gguf)?.into_arc();

        let gpu = GpuContext::new()?;
        gpu.make_current()?;
        let kern = TernarySm120Kernels::load()?;
        let weights = BonsaiWeights::load_from_gguf(&gguf, &cfg, runner_cfg.use_mtp)?;
        let has_mtp = weights.mtp.is_some();
        let gdn = GdnStates::alloc(&cfg, has_mtp)?;
        let scratch = ScratchArena::alloc(&cfg)?;
        let mut runner_cfg = runner_cfg;
        let (vfree, _) = cuda::mem_get_info().unwrap_or((0, 0));
        let kv_layers = cfg.num_full_attn_trunk_layers() + usize::from(has_mtp);
        let bytes_per_tok = kv_layers * 2 * cfg.num_kv_heads * cfg.head_dim * 2;
        let safety_margin = 1_300_000_000usize;
        if vfree > safety_margin && bytes_per_tok > 0 {
            let max_fit = (vfree - safety_margin) / bytes_per_tok;
            if runner_cfg.ctx > max_fit {
                runner_cfg.ctx = max_fit.max(1024);
            }
        }
        let kv = FullAttnKvCache::alloc(&cfg, runner_cfg.ctx, has_mtp)?;

        Ok(TernaryBonsaiRunner {
            cfg,
            runner_cfg,
            graphs: DecodeGraphs::new(),
            scratch,
            kv,
            gdn,
            weights,
            kern,
            gpu,
            tokenizer,
            pos: 0,
            gdn_slot: 0,
            total_mtp_rounds: 0,
            total_mtp_drafts: 0,
            total_mtp_accepted: 0,
        })
    }

    pub fn config(&self) -> &BonsaiConfig {
        &self.cfg
    }

    pub fn weights_vram_bytes(&self) -> usize {
        self.weights.total_vram_bytes
    }

    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    pub fn runner_config(&self) -> &BonsaiRunnerConfig {
        &self.runner_cfg
    }

    pub fn set_use_ommasf_prefill(&mut self, enable: bool) {
        self.runner_cfg.use_ommasf_prefill = enable;
    }

    pub fn set_mtp_params(&mut self, n_max: usize, p_min: f32) {
        self.runner_cfg.mtp_draft_n_max = n_max;
        self.runner_cfg.mtp_draft_p_min = p_min;
    }

    pub fn reset_stats(&mut self) {
        self.total_mtp_rounds = 0;
        self.total_mtp_drafts = 0;
        self.total_mtp_accepted = 0;
    }

    /// Measure exact CUDA-event millisecond breakdown across `M = 1, 4, 512`.
    pub fn profile_ops(&mut self, ctx_pos: usize) -> EResult<()> {
        self.gpu.make_current()?;
        let s = &self.gpu.compute;
        let ev0 = cuda::Event::new()?;
        let ev1 = cuda::Event::new()?;
        let time_fn = |f: &mut dyn FnMut() -> EResult<()>| -> EResult<f64> {
            ev0.record(s)?;
            f()?;
            ev1.record(s)?;
            ev1.synchronize()?;
            Ok(cuda::Event::elapsed_ms(&ev0, &ev1)? as f64)
        };

        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let conv_dim = self.cfg.ssm_conv_dim;
        let v_dim = self.cfg.ssm_inner_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;

        let gdn0 = match &self.weights.layers[0] {
            TrunkLayerWeights::Gdn(lw) => lw,
            _ => unreachable!(),
        };
        let attn3 = match &self.weights.layers[3] {
            TrunkLayerWeights::FullAttn(lw) => lw,
            _ => unreachable!(),
        };

        for &m in &[1usize, 4, 512, 1024] {
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)?;
            self.ptq1_0_linear_prepared(gdn0.ffn_gate.ptr(), self.scratch.ffn_gate.ptr(), m, f, h)?;
            s.synchronize()?;

            let t_norm = time_fn(&mut || {
                self.kern.rmsnorm_f32w(
                    s,
                    self.scratch.h.ptr(),
                    0,
                    gdn0.attn_norm.ptr(),
                    self.scratch.x_norm.ptr(),
                    m,
                    h,
                    self.cfg.rms_norm_eps,
                )
            })?;
            let t_rot_h = time_fn(&mut || {
                self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)
            })?;
            let t_rot_f = time_fn(&mut || {
                self.kern.swiglu_fwht1024_nvfp4(
                    s,
                    self.scratch.ffn_gate.ptr(),
                    self.scratch.ffn_up.ptr(),
                    self.weights.signs_17408.ptr(),
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    m,
                    f,
                )
            })?;
            let t_ffn_gu = time_fn(&mut || {
                self.ptq1_0_linear_prepared(
                    gdn0.ffn_gate.ptr(),
                    self.scratch.ffn_gate.ptr(),
                    m,
                    f,
                    h,
                )?;
                self.ptq1_0_linear_prepared(gdn0.ffn_up.ptr(), self.scratch.ffn_up.ptr(), m, f, h)
            })?;
            let t_ffn_down = time_fn(&mut || {
                self.kern.swiglu_fwht1024_nvfp4(
                    s,
                    self.scratch.ffn_gate.ptr(),
                    self.scratch.ffn_up.ptr(),
                    self.weights.signs_17408.ptr(),
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    m,
                    f,
                )?;
                self.ptq1_0_linear_prepared(gdn0.ffn_down.ptr(), self.scratch.sub_out.ptr(), m, h, f)
            })?;
            let t_gdn_qkvg = time_fn(&mut || {
                self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)?;
                self.ptq1_0_linear_prepared(
                    gdn0.attn_qkv.ptr(),
                    self.scratch.gdn_qkv.ptr(),
                    m,
                    conv_dim,
                    h,
                )?;
                self.ptq1_0_linear_prepared(
                    gdn0.attn_gate.ptr(),
                    self.scratch.gdn_z.ptr(),
                    m,
                    v_dim,
                    h,
                )
            })?;
            let t_gdn_ab = time_fn(&mut || {
                self.kern.f32_linear_dual(
                    s,
                    gdn0.ssm_alpha.ptr(),
                    gdn0.ssm_beta.ptr(),
                    self.scratch.x_norm.ptr(),
                    self.scratch.gdn_alpha.ptr(),
                    self.scratch.gdn_beta.ptr(),
                    m,
                    48,
                    h,
                )
            })?;
            let t_gdn_rec = time_fn(&mut || {
                self.kern.gdn_conv1d_silu(
                    s,
                    self.scratch.gdn_qkv.ptr(),
                    gdn0.ssm_conv1d.ptr(),
                    self.gdn.conv_ring_ptr(0),
                    0,
                    self.scratch.gdn_qkv_conv.ptr(),
                    m,
                    conv_dim,
                    false,
                    self.gdn.ring_slots,
                    self.gdn.conv_ring_stride_elems(),
                )?;
                if m <= 8 {
                    self.kern.gdn_fused_decode(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_alpha.ptr(),
                        self.scratch.gdn_beta.ptr(),
                        gdn0.ssm_a.ptr(),
                        gdn0.ssm_dt_bias.ptr(),
                        self.gdn.ssm_ring_ptr(0),
                        0,
                        self.scratch.gdn_o.ptr(),
                        m,
                        false,
                        self.gdn.ring_slots,
                        self.gdn.ssm_ring_stride_elems(),
                    )
                } else {
                    self.kern.gdn_prep_qkd(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_alpha.ptr(),
                        self.scratch.gdn_beta.ptr(),
                        gdn0.ssm_a.ptr(),
                        gdn0.ssm_dt_bias.ptr(),
                        self.scratch.gdn_qk_norm.ptr(),
                        self.scratch.gdn_log_decay.ptr(),
                        self.scratch.gdn_decay.ptr(),
                        self.scratch.gdn_beta_act.ptr(),
                        m,
                    )?;
                    self.kern.gdn_wy_prefill(
                        s,
                        self.scratch.gdn_qkv_conv.ptr(),
                        self.scratch.gdn_qk_norm.ptr(),
                        self.scratch.gdn_log_decay.ptr(),
                        self.scratch.gdn_beta_act.ptr(),
                        self.gdn.ssm_ring_ptr(0),
                        0,
                        self.scratch.gdn_o.ptr(),
                        m,
                        self.gdn.ssm_ring_stride_elems(),
                    )
                }
            })?;
            let t_gdn_out = time_fn(&mut || {
                self.kern.gdn_silu_norm_fwht1024_nvfp4(
                    s,
                    self.scratch.gdn_o.ptr(),
                    self.scratch.gdn_z.ptr(),
                    gdn0.ssm_norm.ptr(),
                    self.weights.signs_6144.ptr(),
                    self.scratch.x_fp4_codes.ptr(),
                    self.scratch.x_fp4_scales.ptr(),
                    m,
                    self.cfg.hadamard.gdn_v_grouped,
                    self.cfg.rms_norm_eps,
                )?;
                self.ptq1_0_linear_prepared(
                    gdn0.ssm_out.ptr(),
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    v_dim,
                )
            })?;
            let t_attn_qkv = time_fn(&mut || {
                self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)?;
                self.ptq1_0_linear_prepared(
                    attn3.attn_q.ptr(),
                    self.scratch.attn_qg.ptr(),
                    m,
                    q_dim * 2,
                    h,
                )?;
                self.ptq1_0_linear_prepared(
                    attn3.attn_k.ptr(),
                    self.scratch.attn_k.ptr(),
                    m,
                    kv_dim,
                    h,
                )?;
                self.ptq1_0_linear_prepared(
                    attn3.attn_v.ptr(),
                    self.scratch.attn_v.ptr(),
                    m,
                    kv_dim,
                    h,
                )
            })?;
            let t_attn_core = time_fn(&mut || {
                self.kern.qk_prep_kv_store_d256(
                    s,
                    self.scratch.attn_qg.ptr(),
                    self.scratch.attn_k.ptr(),
                    self.scratch.attn_v.ptr(),
                    attn3.attn_q_norm.ptr(),
                    attn3.attn_k_norm.ptr(),
                    self.scratch.attn_q.ptr(),
                    self.kv.k[0].ptr(),
                    self.kv.v[0].ptr(),
                    m,
                    0,
                    ctx_pos,
                    self.cfg.rms_norm_eps,
                    self.cfg.rope_freq_base,
                )?;
                if m <= MAX_VERIFY_M {
                    self.kern.gqa_decode_split_merge_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        self.kv.k[0].ptr(),
                        self.kv.v[0].ptr(),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.part_out.ptr(),
                        self.scratch.part_m.ptr(),
                        self.scratch.part_l.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        0,
                        ctx_pos,
                        GQA_DECODE_SPLITS,
                    )
                } else {
                    self.kern.gqa_prefill_d256(
                        s,
                        self.scratch.attn_q.ptr(),
                        self.kv.k[0].ptr(),
                        self.kv.v[0].ptr(),
                        self.scratch.attn_qg.ptr(),
                        self.scratch.gqa_kv_ws.ptr(),
                        self.scratch.attn_out.ptr(),
                        m,
                        ctx_pos,
                        GQA_IMMA_MAX_TILES,
                    )
                }
            })?;
            let t_lm = if m <= MAX_VERIFY_M {
                time_fn(&mut || {
                    self.ptq1_0_lm_head(self.scratch.x_norm.ptr(), m)
                })?
            } else {
                0.0
            };
            let t_mtp = if self.weights.mtp.is_some() {
                let toks = vec![1000u32; m];
                time_fn(&mut || {
                    self.forward_mtp_direct(&toks, self.scratch.h.ptr(), ctx_pos, m <= MAX_VERIFY_M)
                })?
            } else {
                0.0
            };
            let est_64 = 64.0 * (t_ffn_gu + t_ffn_down + 2.0 * t_norm)
                + 48.0 * (t_gdn_qkvg + t_gdn_ab + t_gdn_rec + t_gdn_out)
                + 16.0 * (t_attn_qkv + t_attn_core + t_gdn_out)
                + t_lm;
            println!(
                "[profile M={m:<3} pos={ctx_pos}] 64L_est={est_64:6.2}ms | 64*ffn_gu={:5.2} 64*ffn_dn={:5.2} 48*gdn_qkvg={:5.2} 48*gdn_ab={:4.2} 48*gdn_rec={:5.2} 48*gdn_out={:5.2} 16*attn_qkv={:4.2} 16*attn_core={:5.2} lm={:4.2} mtp_1call={:5.2} | rot_h={:.3} rot_f={:.3}",
                64.0 * t_ffn_gu, 64.0 * t_ffn_down, 48.0 * t_gdn_qkvg, 48.0 * t_gdn_ab,
                48.0 * t_gdn_rec, 48.0 * t_gdn_out, 16.0 * t_attn_qkv, 16.0 * t_attn_core,
                t_lm, t_mtp, t_rot_h, t_rot_f
            );
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    pub fn probe_oracle(
        &mut self,
        prompt_ids: &[u32],
    ) -> EResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
        self.gpu.make_current()?;
        self.reset_state()?;
        let m = prompt_ids.len();
        assert!((1..=PREFILL_CHUNK).contains(&m));
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;

        let read_bf16_row = |buf_ptr: u64, row: usize| -> EResult<Vec<f32>> {
            let mut raw = vec![0u16; h];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), h * 2)
            };
            self.gpu.d2h(dst, buf_ptr + (row * h * 2) as u64, s)?;
            s.synchronize()?;
            Ok(raw
                .into_iter()
                .map(|b| f32::from_bits((b as u32) << 16))
                .collect())
        };

        let id_bytes =
            unsafe { std::slice::from_raw_parts(prompt_ids.as_ptr().cast::<u8>(), m * 4) };
        self.gpu.h2d(self.scratch.tok_ids.ptr(), id_bytes, s)?;
        self.kern.embed_ptq1_0(
            s,
            self.scratch.tok_ids.ptr(),
            self.weights.token_embd.ptr(),
            self.weights.signs_5120.ptr(),
            self.scratch.h.ptr(),
            m,
            h,
        )?;
        let embd_last = read_bf16_row(self.scratch.h.ptr(), m - 1)?;

        let mut layer0_last = Vec::new();
        let mut layer3_last = Vec::new();
        for (il, layer) in self.weights.layers.iter().enumerate() {
            match layer {
                TrunkLayerWeights::Gdn(lw) => {
                    self.forward_gdn_layer(il, lw, m, false, 0, false, false)?;
                }
                TrunkLayerWeights::FullAttn(lw) => {
                    self.forward_full_attn_layer(il, lw, m, 0, 0, false, false)?;
                }
            }
            if il == 0 {
                layer0_last = read_bf16_row(self.scratch.h.ptr(), m - 1)?;
            } else if il == 3 {
                layer3_last = read_bf16_row(self.scratch.h.ptr(), m - 1)?;
            }
        }

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.h.ptr(),
            0,
            self.weights.output_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        let final_norm_last = read_bf16_row(self.scratch.x_norm.ptr(), m - 1)?;

        let row_off = ((m - 1) * h * 2) as u64;
        self.ptq1_0_lm_head(self.scratch.x_norm.ptr() + row_off, 1)?;
        let trunk_logits = self.read_logits_rows(1)?;

        let mtp_logits = if self.weights.mtp.is_some() {
            let mut top1_id = 0u32;
            let mut top1_val = f32::NEG_INFINITY;
            for (i, &v) in trunk_logits.iter().enumerate() {
                if v > top1_val {
                    top1_val = v;
                    top1_id = i as u32;
                }
            }
            let mut mtp_toks = Vec::with_capacity(m);
            mtp_toks.extend_from_slice(&prompt_ids[1..]);
            mtp_toks.push(top1_id);
            self.gpu.d2d(
                self.scratch.h.ptr(),
                self.scratch.x_norm.ptr(),
                m * h * 2,
                s,
            )?;
            self.forward_mtp_direct(&mtp_toks, self.scratch.h.ptr(), 0, true)?;
            Some(self.read_logits_rows(1)?)
        } else {
            None
        };

        Ok((
            embd_last,
            layer0_last,
            layer3_last,
            final_norm_last,
            trunk_logits,
            mtp_logits,
        ))
    }

    pub fn reset_state(&mut self) -> EResult<()> {
        self.gdn.clear_slot0(&self.gpu.compute)?;
        self.pos = 0;
        self.gdn_slot = 0;
        let zero_i32 = 0i32;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &zero_i32.to_le_bytes(), &self.gpu.compute)?;
        Ok(())
    }

    #[inline]
    fn signs_ptr(&self, k: usize) -> EResult<u64> {
        if k == self.cfg.hidden_size {
            Ok(self.weights.signs_5120.ptr())
        } else if k == self.cfg.ssm_inner_size {
            Ok(self.weights.signs_6144.ptr())
        } else if k == self.cfg.intermediate_size {
            Ok(self.weights.signs_17408.ptr())
        } else {
            Err(format!("unsupported Hadamard input width {k}").into())
        }
    }

    /// 1-pass `FWHT_1024 -> NVFP4` (or `Q8_1` if `m == 1 && !use_ommasf_prefill` for Q8 probe).
    fn prep_rotated_input(&self, x_bf16: u64, m: usize, k: usize, gdn_v_perm: bool) -> EResult<()> {
        let s = &self.gpu.compute;
        let signs = self.signs_ptr(k)?;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern
                .fwht1024_q8_1(s, x_bf16, signs, self.scratch.x_q8.ptr(), 1, k, gdn_v_perm)
        } else {
            self.kern.fwht1024_nvfp4(
                s,
                x_bf16,
                signs,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                k,
                gdn_v_perm,
            )
        }
    }

    fn ptq1_0_linear_prepared(
        &self,
        w_ptq: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern
                .ptq1_0_gemv_m1_q8(s, w_ptq, self.scratch.x_q8.ptr(), y_bf16, n, k)
        } else if m <= 8 {
            self.kern.ptq1_0_decode_ommasf(
                s,
                w_ptq,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                y_bf16,
                m,
                n,
                k,
                false,
            )
        } else {
            self.kern.ptq1_0_prefill_ommasf(
                s,
                w_ptq,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                y_bf16,
                m,
                n,
                k,
                false,
            )
        }
    }

    fn ptq1_0_lm_head(&self, x_norm_ptr: u64, m: usize) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.fwht1024_q8_1(
                s,
                x_norm_ptr,
                self.weights.signs_5120.ptr(),
                self.scratch.x_q8.ptr(),
                1,
                h,
                false,
            )?;
            self.kern.ptq1_0_lm_head_m1_q8(
                s,
                self.weights.output.ptr(),
                self.scratch.x_q8.ptr(),
                self.scratch.logits_f32.ptr(),
                v,
                h,
            )
        } else {
            self.kern.fwht1024_nvfp4(
                s,
                x_norm_ptr,
                self.weights.signs_5120.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                false,
            )?;
            self.kern.ptq1_0_decode_ommasf(
                s,
                self.weights.output.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                self.scratch.logits_f32.ptr(),
                m,
                v,
                h,
                true,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ptq1_0_linear_dual_prepared(
        &self,
        w_a: u64,
        w_b: u64,
        y_a: u64,
        y_b: u64,
        m: usize,
        n_a: usize,
        n_b: usize,
        k: usize,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if m <= MAX_VERIFY_M
            && (self.runner_cfg.use_ommasf_prefill || m > 1)
            && k == 5120
            && n_a.is_multiple_of(16)
            && n_b.is_multiple_of(16)
        {
            self.kern.ptq1_0_decode_dual_k40(
                s,
                w_a,
                w_b,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                y_a,
                y_b,
                m,
                n_a,
                n_b,
            )
        } else {
            self.ptq1_0_linear_prepared(w_a, y_a, m, n_a, k)?;
            self.ptq1_0_linear_prepared(w_b, y_b, m, n_b, k)
        }
    }

    fn q4_0_linear(
        &self,
        w_q4: u64,
        x_bf16: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
        already_q8: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if m <= MAX_VERIFY_M {
            if !already_q8 {
                self.kern
                    .quantize_bf16_to_q8_1(s, x_bf16, self.scratch.x_q8.ptr(), m, k)?;
            }
            self.kern
                .q4_0_gemv_q8(s, w_q4, self.scratch.x_q8.ptr(), y_bf16, m, n, k)
        } else if m >= 32 && k.is_multiple_of(128) {
            // Alias into gdn_qkv (PREFILL_CHUNK * 10240 * 2 = 20.97 MB, 100% unused during MTP blk.64!)
            let x_e4m3 = self.scratch.gdn_qkv.ptr();
            let x_ue8m0 = x_e4m3 + ((m * k + 255) & !255) as u64;
            if !already_q8 {
                self.kern
                    .quantize_bf16_to_mxfp8(s, x_bf16, x_e4m3, x_ue8m0, m, k)?;
            }
            self.kern
                .q4_0_prefill_qmmasf(s, w_q4, x_e4m3, x_ue8m0, y_bf16, m, n, k)
        } else {
            self.kern
                .q4_0_prefill_mma_bf16(s, w_q4, x_bf16, y_bf16, m, n, k)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_gdn_layer(
        &self,
        il: usize,
        lw: &GdnLayerWeights,
        m: usize,
        save_snaps: bool,
        gdn_slot_ptr: u64,
        has_pending_sub: bool,
        defer_final_add: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let conv_dim = self.cfg.ssm_conv_dim;
        let v_dim = self.cfg.ssm_inner_size;
        let gslot = self.gdn.slot_idx[il];
        let sub_in = if has_pending_sub {
            self.scratch.sub_out.ptr()
        } else {
            0
        };

        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.rmsnorm_f32w(
                s,
                self.scratch.h.ptr(),
                sub_in,
                lw.attn_norm.ptr(),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)?;
        } else {
            // Fused 1-pass: (h += sub_in) -> RMSNorm -> x_norm (for alpha/beta) + *signs -> FWHT_1024 -> NVFP4!
            self.kern.add_rmsnorm_fwht1024_nvfp4(
                s,
                self.scratch.h.ptr(),
                sub_in,
                lw.attn_norm.ptr(),
                self.weights.signs_5120.ptr(),
                self.scratch.x_norm.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
        }

        self.kern.f32_linear_dual(
            s,
            lw.ssm_alpha.ptr(),
            lw.ssm_beta.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.gdn_alpha.ptr(),
            self.scratch.gdn_beta.ptr(),
            m,
            self.cfg.ssm_num_v_heads,
            h,
        )?;

        self.ptq1_0_linear_dual_prepared(
            lw.attn_qkv.ptr(),
            lw.attn_gate.ptr(),
            self.scratch.gdn_qkv.ptr(),
            self.scratch.gdn_z.ptr(),
            m,
            conv_dim,
            v_dim,
            h,
        )?;

        self.kern.gdn_conv1d_silu(
            s,
            self.scratch.gdn_qkv.ptr(),
            lw.ssm_conv1d.ptr(),
            self.gdn.conv_ring_ptr(gslot),
            gdn_slot_ptr,
            self.scratch.gdn_qkv_conv.ptr(),
            m,
            conv_dim,
            save_snaps,
            self.gdn.ring_slots,
            self.gdn.conv_ring_stride_elems(),
        )?;

        if m <= 8 {
            self.kern.gdn_fused_decode(
                s,
                self.scratch.gdn_qkv_conv.ptr(),
                self.scratch.gdn_alpha.ptr(),
                self.scratch.gdn_beta.ptr(),
                lw.ssm_a.ptr(),
                lw.ssm_dt_bias.ptr(),
                self.gdn.ssm_ring_ptr(gslot),
                gdn_slot_ptr,
                self.scratch.gdn_o.ptr(),
                m,
                save_snaps,
                self.gdn.ring_slots,
                self.gdn.ssm_ring_stride_elems(),
            )?;
        } else {
            self.kern.gdn_prep_qkd(
                s,
                self.scratch.gdn_qkv_conv.ptr(),
                self.scratch.gdn_alpha.ptr(),
                self.scratch.gdn_beta.ptr(),
                lw.ssm_a.ptr(),
                lw.ssm_dt_bias.ptr(),
                self.scratch.gdn_qk_norm.ptr(),
                self.scratch.gdn_log_decay.ptr(),
                self.scratch.gdn_decay.ptr(),
                self.scratch.gdn_beta_act.ptr(),
                m,
            )?;
            if m >= 32 && !save_snaps {
                self.kern.gdn_wy_prefill(
                    s,
                    self.scratch.gdn_qkv_conv.ptr(),
                    self.scratch.gdn_qk_norm.ptr(),
                    self.scratch.gdn_log_decay.ptr(),
                    self.scratch.gdn_beta_act.ptr(),
                    self.gdn.ssm_ring_ptr(gslot),
                    gdn_slot_ptr,
                    self.scratch.gdn_o.ptr(),
                    m,
                    self.gdn.ssm_ring_stride_elems(),
                )?;
            } else {
                self.kern.gdn_recurrence(
                    s,
                    self.scratch.gdn_qkv_conv.ptr(),
                    self.scratch.gdn_qk_norm.ptr(),
                    self.scratch.gdn_decay.ptr(),
                    self.scratch.gdn_beta_act.ptr(),
                    self.gdn.ssm_ring_ptr(gslot),
                    gdn_slot_ptr,
                    self.scratch.gdn_o.ptr(),
                    m,
                    save_snaps,
                    self.gdn.ring_slots,
                    self.gdn.ssm_ring_stride_elems(),
                )?;
            }
        }

        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.gdn_silu_norm(
                s,
                self.scratch.gdn_o.ptr(),
                self.scratch.gdn_z.ptr(),
                lw.ssm_norm.ptr(),
                self.scratch.gdn_o_gated.ptr(),
                m,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(
                self.scratch.gdn_o_gated.ptr(),
                m,
                v_dim,
                self.cfg.hadamard.gdn_v_grouped,
            )?;
        } else {
            self.kern.gdn_silu_norm_fwht1024_nvfp4(
                s,
                self.scratch.gdn_o.ptr(),
                self.scratch.gdn_z.ptr(),
                lw.ssm_norm.ptr(),
                self.weights.signs_6144.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                self.cfg.hadamard.gdn_v_grouped,
                self.cfg.rms_norm_eps,
            )?;
        }
        self.ptq1_0_linear_prepared(lw.ssm_out.ptr(), self.scratch.sub_out.ptr(), m, h, v_dim)?;

        self.forward_trunk_ffn_after_sub(
            &lw.post_attn_norm,
            &lw.ffn_gate,
            &lw.ffn_up,
            &lw.ffn_down,
            m,
            h,
            f,
            defer_final_add,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_full_attn_layer(
        &self,
        il: usize,
        lw: &FullAttnLayerWeights,
        m: usize,
        pos_ptr: u64,
        pos_offset: usize,
        has_pending_sub: bool,
        defer_final_add: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let kslot = self.kv.slot_idx[il];
        let sub_in = if has_pending_sub {
            self.scratch.sub_out.ptr()
        } else {
            0
        };

        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.rmsnorm_f32w(
                s,
                self.scratch.h.ptr(),
                sub_in,
                lw.attn_norm.ptr(),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)?;
        } else {
            self.kern.add_rmsnorm_fwht1024_nvfp4(
                s,
                self.scratch.h.ptr(),
                sub_in,
                lw.attn_norm.ptr(),
                self.weights.signs_5120.ptr(),
                0,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
        }
        self.ptq1_0_linear_prepared(lw.attn_q.ptr(), self.scratch.attn_qg.ptr(), m, q_dim * 2, h)?;
        self.ptq1_0_linear_dual_prepared(
            lw.attn_k.ptr(),
            lw.attn_v.ptr(),
            self.scratch.attn_k.ptr(),
            self.scratch.attn_v.ptr(),
            m,
            kv_dim,
            kv_dim,
            h,
        )?;

        self.kern.qk_prep_kv_store_d256(
            s,
            self.scratch.attn_qg.ptr(),
            self.scratch.attn_k.ptr(),
            self.scratch.attn_v.ptr(),
            lw.attn_q_norm.ptr(),
            lw.attn_k_norm.ptr(),
            self.scratch.attn_q.ptr(),
            self.kv.k[kslot].ptr(),
            self.kv.v[kslot].ptr(),
            m,
            pos_ptr,
            pos_offset,
            self.cfg.rms_norm_eps,
            self.cfg.rope_freq_base,
        )?;

        if m <= MAX_VERIFY_M {
            self.kern.gqa_decode_split_merge_d256(
                s,
                self.scratch.attn_q.ptr(),
                self.kv.k[kslot].ptr(),
                self.kv.v[kslot].ptr(),
                self.scratch.attn_qg.ptr(),
                self.scratch.part_out.ptr(),
                self.scratch.part_m.ptr(),
                self.scratch.part_l.ptr(),
                self.scratch.attn_out.ptr(),
                m,
                pos_ptr,
                pos_offset,
                GQA_DECODE_SPLITS,
            )?;
        } else {
            self.kern.gqa_prefill_d256(
                s,
                self.scratch.attn_q.ptr(),
                self.kv.k[kslot].ptr(),
                self.kv.v[kslot].ptr(),
                self.scratch.attn_qg.ptr(),
                self.scratch.gqa_kv_ws.ptr(),
                self.scratch.attn_out.ptr(),
                m,
                pos_offset,
                GQA_IMMA_MAX_TILES,
            )?;
        }

        self.prep_rotated_input(self.scratch.attn_out.ptr(), m, q_dim, false)?;
        self.ptq1_0_linear_prepared(lw.attn_output.ptr(), self.scratch.sub_out.ptr(), m, h, q_dim)?;

        self.forward_trunk_ffn_after_sub(
            &lw.post_attn_norm,
            &lw.ffn_gate,
            &lw.ffn_up,
            &lw.ffn_down,
            m,
            h,
            f,
            defer_final_add,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_ffn_after_sub(
        &self,
        post_attn_norm: &DeviceBuf,
        ffn_gate: &DeviceBuf,
        ffn_up: &DeviceBuf,
        ffn_down: &DeviceBuf,
        m: usize,
        h: usize,
        f: usize,
        defer_final_add: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.rmsnorm_f32w(
                s,
                self.scratch.h.ptr(),
                self.scratch.sub_out.ptr(),
                post_attn_norm.ptr(),
                self.scratch.x_norm.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            self.prep_rotated_input(self.scratch.x_norm.ptr(), m, h, false)?;
        } else {
            // Fused 1-pass: (h += sub_out) -> RMSNorm -> *signs -> FWHT_1024 -> NVFP4!
            self.kern.add_rmsnorm_fwht1024_nvfp4(
                s,
                self.scratch.h.ptr(),
                self.scratch.sub_out.ptr(),
                post_attn_norm.ptr(),
                self.weights.signs_5120.ptr(),
                0,
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
        }
        self.ptq1_0_linear_dual_prepared(
            ffn_gate.ptr(),
            ffn_up.ptr(),
            self.scratch.ffn_gate.ptr(),
            self.scratch.ffn_up.ptr(),
            m,
            f,
            f,
            h,
        )?;

        if !self.runner_cfg.use_ommasf_prefill && m == 1 {
            self.kern.swiglu_sep_bf16(
                s,
                self.scratch.ffn_gate.ptr(),
                self.scratch.ffn_up.ptr(),
                self.scratch.ffn_mid.ptr(),
                m * f,
            )?;
            self.prep_rotated_input(self.scratch.ffn_mid.ptr(), m, f, false)?;
        } else {
            self.kern.swiglu_fwht1024_nvfp4(
                s,
                self.scratch.ffn_gate.ptr(),
                self.scratch.ffn_up.ptr(),
                self.weights.signs_17408.ptr(),
                self.scratch.x_fp4_codes.ptr(),
                self.scratch.x_fp4_scales.ptr(),
                m,
                f,
            )?;
        }
        self.ptq1_0_linear_prepared(ffn_down.ptr(), self.scratch.sub_out.ptr(), m, h, f)?;
        if !defer_final_add {
            self.kern
                .add_inplace_bf16(s, self.scratch.h.ptr(), self.scratch.sub_out.ptr(), m * h)?;
        }
        Ok(())
    }

    fn enqueue_trunk_body(
        &self,
        m: usize,
        pos_ptr: u64,
        pos_offset: usize,
        gdn_slot_ptr: u64,
        compute_logits_rows: usize,
        save_gdn_snaps: bool,
    ) -> EResult<()> {
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;

        self.kern.embed_ptq1_0(
            s,
            self.scratch.tok_ids.ptr(),
            self.weights.token_embd.ptr(),
            self.weights.signs_5120.ptr(),
            self.scratch.h.ptr(),
            m,
            h,
        )?;

        let mut pending_sub = false;
        for (il, layer) in self.weights.layers.iter().enumerate() {
            match layer {
                TrunkLayerWeights::Gdn(lw) => {
                    self.forward_gdn_layer(il, lw, m, save_gdn_snaps, gdn_slot_ptr, pending_sub, true)?;
                }
                TrunkLayerWeights::FullAttn(lw) => {
                    self.forward_full_attn_layer(il, lw, m, pos_ptr, pos_offset, pending_sub, true)?;
                }
            }
            pending_sub = true;
        }

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.h.ptr(),
            if pending_sub { self.scratch.sub_out.ptr() } else { 0 },
            self.weights.output_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        if compute_logits_rows > 0 {
            let row_off = ((m - compute_logits_rows) * h * 2) as u64;
            self.ptq1_0_lm_head(self.scratch.x_norm.ptr() + row_off, compute_logits_rows)?;
        }
        Ok(())
    }

    fn forward_trunk(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        compute_logits_rows: usize,
        save_gdn_snaps: bool,
    ) -> EResult<()> {
        let m = token_ids.len();
        assert!((1..=PREFILL_CHUNK).contains(&m));
        let s = &self.gpu.compute;

        let id_bytes =
            unsafe { std::slice::from_raw_parts(token_ids.as_ptr().cast::<u8>(), m * 4) };
        self.gpu.h2d(self.scratch.tok_ids.ptr(), id_bytes, s)?;
        let slot_i32 = self.gdn_slot as i32;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &slot_i32.to_le_bytes(), s)?;

        let use_graph = self.graphs.enabled()
            && self.runner_cfg.use_ommasf_prefill
            && m <= MAX_VERIFY_M
            && compute_logits_rows == m;
        if use_graph {
            let pos_i32 = start_pos as i32;
            self.gpu
                .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), s)?;
            let key = (GRAPH_TRUNK, m as u8, save_gdn_snaps, false);
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
                return Ok(());
            }
            if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = self.enqueue_trunk_body(
                    m,
                    self.scratch.d_pos.ptr(),
                    0,
                    self.scratch.d_gdn_slot.ptr(),
                    compute_logits_rows,
                    save_gdn_snaps,
                );
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
                return Ok(());
            }
        }

        self.enqueue_trunk_body(
            m,
            0,
            start_pos,
            self.scratch.d_gdn_slot.ptr(),
            compute_logits_rows,
            save_gdn_snaps,
        )
    }

    /// Pure-GPU MTP `blk.64.*` body — supports custom `tok_ids_ptr`, `pos_offset`, and `argmax_out_id_ptr`!
    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_body(
        &self,
        m: usize,
        tok_ids_ptr: u64,
        h_in_ptr: u64,
        pos_ptr: u64,
        pos_offset: usize,
        compute_last_logits: bool,
        argmax_out_id_ptr: u64,
    ) -> EResult<()> {
        let Some(mw) = self.weights.mtp.as_ref() else {
            return Err("MTP weights not loaded".into());
        };
        let s = &self.gpu.compute;
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let mtp_k = self.kv.mtp_k.as_ref().unwrap().ptr();
        let mtp_v = self.kv.mtp_v.as_ref().unwrap().ptr();

        self.kern.embed_ptq1_0(
            s,
            tok_ids_ptr,
            self.weights.token_embd.ptr(),
            self.weights.signs_5120.ptr(),
            self.scratch.mtp_e.ptr(),
            m,
            h,
        )?;

        self.kern.mtp_concat_norm(
            s,
            self.scratch.mtp_e.ptr(),
            h_in_ptr,
            mw.enorm.ptr(),
            mw.hnorm.ptr(),
            self.scratch.mtp_concat.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.q4_0_linear(
            mw.eh_proj.ptr(),
            self.scratch.mtp_concat.ptr(),
            self.scratch.mtp_h.ptr(),
            m,
            h,
            2 * h,
            false,
        )?;

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.mtp_h.ptr(),
            0,
            mw.attn_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.q4_0_linear(
            mw.attn_q.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.attn_qg.ptr(),
            m,
            q_dim * 2,
            h,
            false,
        )?;
        self.q4_0_linear(
            mw.attn_k.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.attn_k.ptr(),
            m,
            kv_dim,
            h,
            true,
        )?;
        self.q4_0_linear(
            mw.attn_v.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.attn_v.ptr(),
            m,
            kv_dim,
            h,
            true,
        )?;

        self.kern.qk_prep_kv_store_d256(
            s,
            self.scratch.attn_qg.ptr(),
            self.scratch.attn_k.ptr(),
            self.scratch.attn_v.ptr(),
            mw.attn_q_norm.ptr(),
            mw.attn_k_norm.ptr(),
            self.scratch.attn_q.ptr(),
            mtp_k,
            mtp_v,
            m,
            pos_ptr,
            pos_offset,
            self.cfg.rms_norm_eps,
            self.cfg.rope_freq_base,
        )?;
        if m <= MAX_VERIFY_M {
            self.kern.gqa_decode_split_merge_d256(
                s,
                self.scratch.attn_q.ptr(),
                mtp_k,
                mtp_v,
                self.scratch.attn_qg.ptr(),
                self.scratch.part_out.ptr(),
                self.scratch.part_m.ptr(),
                self.scratch.part_l.ptr(),
                self.scratch.attn_out.ptr(),
                m,
                pos_ptr,
                pos_offset,
                GQA_DECODE_SPLITS,
            )?;
        } else {
            self.kern.gqa_prefill_d256(
                s,
                self.scratch.attn_q.ptr(),
                mtp_k,
                mtp_v,
                self.scratch.attn_qg.ptr(),
                self.scratch.gqa_kv_ws.ptr(),
                self.scratch.attn_out.ptr(),
                m,
                pos_offset,
                GQA_IMMA_MAX_TILES,
            )?;
        }
        self.q4_0_linear(
            mw.attn_output.ptr(),
            self.scratch.attn_out.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            q_dim,
            false,
        )?;

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.mtp_h.ptr(),
            self.scratch.sub_out.ptr(),
            mw.post_attn_norm.ptr(),
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.q4_0_linear(
            mw.ffn_gate.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.ffn_gate.ptr(),
            m,
            f,
            h,
            false,
        )?;
        self.q4_0_linear(
            mw.ffn_up.ptr(),
            self.scratch.x_norm.ptr(),
            self.scratch.ffn_up.ptr(),
            m,
            f,
            h,
            true,
        )?;
        self.kern.swiglu_sep_bf16(
            s,
            self.scratch.ffn_gate.ptr(),
            self.scratch.ffn_up.ptr(),
            self.scratch.ffn_mid.ptr(),
            m * f,
        )?;
        self.q4_0_linear(
            mw.ffn_down.ptr(),
            self.scratch.ffn_mid.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            f,
            false,
        )?;

        self.kern.rmsnorm_f32w(
            s,
            self.scratch.mtp_h.ptr(),
            self.scratch.sub_out.ptr(),
            mw.shared_head_norm.ptr(),
            self.scratch.mtp_h_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        if compute_last_logits {
            let row_off = ((m - 1) * h * 2) as u64;
            self.ptq1_0_lm_head(self.scratch.mtp_h_norm.ptr() + row_off, 1)?;
            if argmax_out_id_ptr != 0 {
                self.kern.argmax_prob_f32(
                    s,
                    self.scratch.logits_f32.ptr(),
                    self.scratch.argmax_parts.ptr(),
                    argmax_out_id_ptr,
                    self.scratch.argmax_prob.ptr(),
                    self.cfg.vocab_size,
                )?;
            }
        }
        Ok(())
    }

    fn forward_mtp_direct(
        &self,
        token_ids: &[u32],
        h_in_ptr: u64,
        mtp_pos: usize,
        compute_last_logits: bool,
    ) -> EResult<()> {
        let m = token_ids.len();
        let id_bytes =
            unsafe { std::slice::from_raw_parts(token_ids.as_ptr().cast::<u8>(), m * 4) };
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), id_bytes, &self.gpu.compute)?;
        self.enqueue_mtp_body(
            m,
            self.scratch.tok_ids.ptr(),
            h_in_ptr,
            0,
            mtp_pos,
            compute_last_logits,
            0,
        )
    }

    /// Graph-captured MTP KV refresh for `acc in 1..=MAX_MTP_DRAFTS` tokens using exact `ver_h_nextn`.
    fn forward_mtp_refresh_graphed(&mut self, drafts: &[u32], mtp_pos: usize) -> EResult<()> {
        let acc = drafts.len();
        let s = &self.gpu.compute;
        let id_bytes =
            unsafe { std::slice::from_raw_parts(drafts.as_ptr().cast::<u8>(), acc * 4) };
        self.gpu.h2d(self.scratch.tok_ids.ptr(), id_bytes, s)?;
        let pos_i32 = mtp_pos as i32;
        self.gpu
            .h2d(self.scratch.d_mtp_pos.ptr(), &pos_i32.to_le_bytes(), s)?;

        let key = (GRAPH_MTP_REFRESH, acc as u8, false, false);
        if self.graphs.enabled() {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
                return Ok(());
            }
            if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = self.enqueue_mtp_body(
                    acc,
                    self.scratch.tok_ids.ptr(),
                    self.scratch.ver_h_nextn.ptr(),
                    self.scratch.d_mtp_pos.ptr(),
                    0,
                    false,
                    0,
                );
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
                return Ok(());
            }
        }
        self.enqueue_mtp_body(
            acc,
            self.scratch.tok_ids.ptr(),
            self.scratch.ver_h_nextn.ptr(),
            0,
            mtp_pos,
            false,
            0,
        )
    }

    /// ZERO-SYNC Single-Graph Greedy MTP Round (`p_min == 0.0`):
    /// Executes `K` chained MTP draft steps -> `M = K+1` trunk verify -> `ver_h_nextn` copy ->
    /// `K+1` argmaxes in **ONE SINGLE CUDA GRAPH LAUNCH** + ONE `D2H` + ONE `sync`!
    fn mtp_round_greedy_graphed(
        &mut self,
        cur_tok: u32,
        cur_pos: usize,
        k: usize,
    ) -> EResult<(Vec<u32>, Vec<u32>)> {
        let w = k + 1;
        let s = &self.gpu.compute;
        let h_bytes = self.cfg.hidden_size * 2;
        let v_bytes = (self.cfg.vocab_size * 4) as u64;

        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), &cur_tok.to_le_bytes(), s)?;
        let pos_i32 = cur_pos as i32;
        let mtp_pos_i32 = (cur_pos - 1) as i32;
        let slot_i32 = self.gdn_slot as i32;
        self.gpu
            .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), s)?;
        self.gpu
            .h2d(self.scratch.d_mtp_pos.ptr(), &mtp_pos_i32.to_le_bytes(), s)?;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &slot_i32.to_le_bytes(), s)?;

        let key = (GRAPH_MTP_ROUND_GREEDY, k as u8, false, false);
        let run_body = |this: &Self| -> EResult<()> {
            let st = &this.gpu.compute;
            for step in 0..k {
                let h_in = if step == 0 {
                    this.scratch.last_h_nextn.ptr()
                } else {
                    this.scratch.mtp_h_norm.ptr()
                };
                this.enqueue_mtp_body(
                    1,
                    this.scratch.tok_ids.ptr() + (step * 4) as u64,
                    h_in,
                    this.scratch.d_mtp_pos.ptr(),
                    step,
                    true,
                    this.scratch.tok_ids.ptr() + ((step + 1) * 4) as u64,
                )?;
            }
            this.enqueue_trunk_body(
                w,
                this.scratch.d_pos.ptr(),
                0,
                this.scratch.d_gdn_slot.ptr(),
                w,
                true,
            )?;
            this.gpu.d2d(
                this.scratch.ver_h_nextn.ptr(),
                this.scratch.x_norm.ptr(),
                w * h_bytes,
                st,
            )?;
            for r in 0..w {
                this.kern.argmax_prob_f32(
                    st,
                    this.scratch.logits_f32.ptr() + (r as u64) * v_bytes,
                    this.scratch.argmax_parts.ptr(),
                    this.scratch.out_ids.ptr() + (r as u64) * 4,
                    this.scratch.argmax_prob.ptr(),
                    this.cfg.vocab_size,
                )?;
            }
            Ok(())
        };

        if self.graphs.enabled() {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
            } else if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = run_body(self);
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
            } else {
                run_body(self)?;
            }
        } else {
            run_body(self)?;
        }

        let mut drafts = vec![0u32; k];
        let mut target = vec![0u32; w];
        let d_dst =
            unsafe { std::slice::from_raw_parts_mut(drafts.as_mut_ptr().cast::<u8>(), k * 4) };
        let t_dst =
            unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast::<u8>(), w * 4) };
        self.gpu
            .d2h(d_dst, self.scratch.tok_ids.ptr() + 4, s)?;
        self.gpu.d2h(t_dst, self.scratch.out_ids.ptr(), s)?;
        s.synchronize()?;
        Ok((drafts, target))
    }

    /// Graph-captured single-token greedy decode (`no-mtp`): trunk + argmax in ONE graph!
    fn decode_m1_greedy_graphed(&mut self, cur_tok: u32, cur_pos: usize, save_h: bool) -> EResult<u32> {
        let s = &self.gpu.compute;
        let h_bytes = self.cfg.hidden_size * 2;
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), &cur_tok.to_le_bytes(), s)?;
        let pos_i32 = cur_pos as i32;
        let slot_i32 = self.gdn_slot as i32;
        self.gpu
            .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), s)?;
        self.gpu
            .h2d(self.scratch.d_gdn_slot.ptr(), &slot_i32.to_le_bytes(), s)?;

        let key = (GRAPH_TRUNK_GREEDY_M1, 1, save_h, false);
        let run_body = |this: &Self| -> EResult<()> {
            let st = &this.gpu.compute;
            this.enqueue_trunk_body(
                1,
                this.scratch.d_pos.ptr(),
                0,
                this.scratch.d_gdn_slot.ptr(),
                1,
                false,
            )?;
            if save_h {
                this.gpu.d2d(
                    this.scratch.last_h_nextn.ptr(),
                    this.scratch.x_norm.ptr(),
                    h_bytes,
                    st,
                )?;
            }
            this.kern.argmax_prob_f32(
                st,
                this.scratch.logits_f32.ptr(),
                this.scratch.argmax_parts.ptr(),
                this.scratch.out_ids.ptr(),
                this.scratch.argmax_prob.ptr(),
                this.cfg.vocab_size,
            )
        };

        if self.graphs.enabled() && self.runner_cfg.use_ommasf_prefill {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
            } else if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = run_body(self);
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
            } else {
                run_body(self)?;
            }
        } else {
            run_body(self)?;
        }

        let mut id_bytes = [0u8; 4];
        self.gpu.d2h(&mut id_bytes, self.scratch.out_ids.ptr(), s)?;
        s.synchronize()?;
        Ok(u32::from_le_bytes(id_bytes))
    }

    /// Run 1 graph-captured MTP draft step with probability cutoff (for `p_min > 0.0` or sampling).
    fn mtp_draft_step_graphed(&mut self, tok: u32, mtp_pos: usize, is_step0: bool) -> EResult<(u32, f32)> {
        let s = &self.gpu.compute;
        self.gpu
            .h2d(self.scratch.tok_ids.ptr(), &tok.to_le_bytes(), s)?;
        let pos_i32 = mtp_pos as i32;
        self.gpu
            .h2d(self.scratch.d_mtp_pos.ptr(), &pos_i32.to_le_bytes(), s)?;

        let seg = if is_step0 { GRAPH_MTP_STEP0 } else { GRAPH_MTP_CHAIN };
        let h_in = if is_step0 {
            self.scratch.last_h_nextn.ptr()
        } else {
            self.scratch.mtp_h_norm.ptr()
        };
        let key = (seg, 1, false, false);

        if self.graphs.enabled() {
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(s)?;
            } else if self.graphs.can_insert() {
                s.begin_capture(CaptureMode::ThreadLocal)?;
                let cap_res = self.enqueue_mtp_body(
                    1,
                    self.scratch.tok_ids.ptr(),
                    h_in,
                    self.scratch.d_mtp_pos.ptr(),
                    0,
                    true,
                    self.scratch.argmax_id.ptr(),
                );
                let graph = s.end_capture()?;
                cap_res?;
                let exec = graph.instantiate()?;
                exec.upload(s)?;
                exec.launch(s)?;
                self.graphs.insert(key, exec);
            } else {
                self.enqueue_mtp_body(
                    1,
                    self.scratch.tok_ids.ptr(),
                    h_in,
                    self.scratch.d_mtp_pos.ptr(),
                    0,
                    true,
                    self.scratch.argmax_id.ptr(),
                )?;
            }
        } else {
            self.enqueue_mtp_body(
                1,
                self.scratch.tok_ids.ptr(),
                h_in,
                0,
                mtp_pos,
                true,
                self.scratch.argmax_id.ptr(),
            )?;
        }

        let mut id_bytes = [0u8; 4];
        let mut prob_bytes = [0u8; 4];
        self.gpu.d2h(&mut id_bytes, self.scratch.argmax_id.ptr(), s)?;
        self.gpu
            .d2h(&mut prob_bytes, self.scratch.argmax_prob.ptr(), s)?;
        s.synchronize()?;
        Ok((u32::from_le_bytes(id_bytes), f32::from_le_bytes(prob_bytes)))
    }

    fn draft_mtp(
        &mut self,
        cur_tok: u32,
        cur_pos: usize,
        max_k: usize,
        p_min: f32,
    ) -> EResult<Vec<u32>> {
        let mut drafts = Vec::with_capacity(max_k);
        let mut tok = cur_tok;
        for step in 0..max_k {
            let mtp_pos = cur_pos - 1 + step;
            let (next_id, next_prob) = self.mtp_draft_step_graphed(tok, mtp_pos, step == 0)?;
            if step > 0 && p_min > 0.0 && next_prob < p_min {
                break;
            }
            drafts.push(next_id);
            if p_min > 0.0 && next_prob < p_min {
                break;
            }
            tok = next_id;
        }
        Ok(drafts)
    }

    fn greedy_argmax_rows(&self, rows: usize) -> EResult<Vec<u32>> {
        let s = &self.gpu.compute;
        let row_bytes = (self.cfg.vocab_size * 4) as u64;
        for r in 0..rows {
            self.kern.argmax_prob_f32(
                s,
                self.scratch.logits_f32.ptr() + (r as u64) * row_bytes,
                self.scratch.argmax_parts.ptr(),
                self.scratch.out_ids.ptr() + (r as u64) * 4,
                self.scratch.argmax_prob.ptr(),
                self.cfg.vocab_size,
            )?;
        }
        let mut out = vec![0u32; rows];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), rows * 4) };
        self.gpu.d2h(dst, self.scratch.out_ids.ptr(), s)?;
        s.synchronize()?;
        Ok(out)
    }

    fn read_logits_rows(&self, rows: usize) -> EResult<Vec<f32>> {
        let s = &self.gpu.compute;
        let n = rows * self.cfg.vocab_size;
        let mut out = vec![0.0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
        self.gpu.d2h(dst, self.scratch.logits_f32.ptr(), s)?;
        s.synchronize()?;
        Ok(out)
    }
}

impl ModelRunner for TernaryBonsaiRunner {
    fn model_id(&self) -> &str {
        &self.cfg.model_name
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
        let n = prompt_ids.len();
        if n == 0 {
            return Ok(0);
        }
        if n >= self.runner_cfg.ctx {
            return Err(format!(
                "prompt length {n} >= runner context {}",
                self.runner_cfg.ctx
            )
            .into());
        }
        self.reset_state()?;
        let h_bytes = self.cfg.hidden_size * 2;
        let has_mtp = self.weights.mtp.is_some();

        let step_chunk = if self.runner_cfg.use_ommasf_prefill {
            PREFILL_CHUNK
        } else {
            1
        };
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(step_chunk);
            let is_last = off + chunk == n;
            self.forward_trunk(
                &prompt_ids[off..off + chunk],
                off,
                usize::from(is_last),
                false,
            )?;

            if has_mtp {
                let mtp_rows = if is_last { chunk - 1 } else { chunk };
                if is_last {
                    let last_off = ((chunk - 1) * h_bytes) as u64;
                    self.gpu.d2d(
                        self.scratch.last_h_nextn.ptr(),
                        self.scratch.x_norm.ptr() + last_off,
                        h_bytes,
                        &self.gpu.compute,
                    )?;
                }
                if mtp_rows > 0 {
                    self.gpu.d2d(
                        self.scratch.h.ptr(),
                        self.scratch.x_norm.ptr(),
                        mtp_rows * h_bytes,
                        &self.gpu.compute,
                    )?;
                    self.forward_mtp_direct(
                        &prompt_ids[off + 1..off + 1 + mtp_rows],
                        self.scratch.h.ptr(),
                        off,
                        false,
                    )?;
                }
            }
            off += chunk;
        }
        self.gpu.compute.synchronize()?;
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
            top_k: if opts.temperature > 0.0 { 20 } else { 0 },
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

        let tok_ref = self.tokenizer.clone();
        let mut emitted = Vec::new();
        let mut full_text = String::new();
        let mut finish = GenFinish::Length;

        #[allow(clippy::too_many_arguments)]
        fn emit_one(
            id: u32,
            tok: &dyn Tokenizer,
            max_tokens: usize,
            emitted: &mut Vec<u32>,
            full_text: &mut String,
            finish: &mut GenFinish,
            on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
        ) -> bool {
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
        }

        if !emit_one(
            first_tok,
            tok_ref.as_ref(),
            opts.max_tokens,
            &mut emitted,
            &mut full_text,
            &mut finish,
            on_token,
        ) {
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

        let use_spec = self.weights.mtp.is_some()
            && opts.use_mtp.unwrap_or(self.runner_cfg.use_mtp)
            && self.runner_cfg.mtp_draft_n_max > 0;
        let max_k = self.runner_cfg.mtp_draft_n_max.clamp(1, MAX_MTP_DRAFTS);
        let p_min = self.runner_cfg.mtp_draft_p_min;
        let h_bytes = self.cfg.hidden_size * 2;

        let mut cur_tok = first_tok;
        let t_dec = Instant::now();
        let mut decode_tokens = 0usize;

        while emitted.len() < opts.max_tokens && self.pos + 1 < self.runner_cfg.ctx {
            if use_spec {
                let rem_budget = opts.max_tokens - emitted.len();
                let rem_ctx = self.runner_cfg.ctx - self.pos - 1;
                let k_cap = max_k.min(rem_budget).min(rem_ctx);
                if k_cap >= 1 {
                    let (drafts, target_toks) = if opts.temperature <= 0.0 && p_min <= 0.0 {
                        // Fast zero-sync single-graph path!
                        self.mtp_round_greedy_graphed(cur_tok, self.pos, k_cap)?
                    } else {
                        let drafts = self.draft_mtp(cur_tok, self.pos, k_cap, p_min)?;
                        let k = drafts.len();
                        let mut verify_ids = Vec::with_capacity(k + 1);
                        verify_ids.push(cur_tok);
                        verify_ids.extend_from_slice(&drafts);
                        let w = verify_ids.len();

                        self.forward_trunk(&verify_ids, self.pos, w, true)?;
                        self.gpu.d2d(
                            self.scratch.ver_h_nextn.ptr(),
                            self.scratch.x_norm.ptr(),
                            w * h_bytes,
                            &self.gpu.compute,
                        )?;

                        let target_toks = if opts.temperature <= 0.0 {
                            self.greedy_argmax_rows(w)?
                        } else {
                            let logits = self.read_logits_rows(w)?;
                            let v = self.cfg.vocab_size;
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
                        (drafts, target_toks)
                    };

                    let k = drafts.len();
                    let mut acc = 0usize;
                    while acc < k && target_toks[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let committed = acc + 1;

                    // Zero-copy GDN ring rollback: O(1) host pointer advance (0 bytes copied!)
                    self.gdn_slot = (self.gdn_slot + committed) % self.gdn.ring_slots;

                    self.gpu.d2d(
                        self.scratch.last_h_nextn.ptr(),
                        self.scratch.ver_h_nextn.ptr() + (acc * h_bytes) as u64,
                        h_bytes,
                        &self.gpu.compute,
                    )?;

                    if acc > 0 {
                        self.forward_mtp_refresh_graphed(&drafts[0..acc], self.pos)?;
                    }

                    self.total_mtp_rounds += 1;
                    self.total_mtp_drafts += k as u64;
                    self.total_mtp_accepted += acc as u64;
                    self.pos += committed;

                    let mut keep_going = true;
                    for &d_tok in &drafts[..acc] {
                        decode_tokens += 1;
                        if !emit_one(
                            d_tok,
                            tok_ref.as_ref(),
                            opts.max_tokens,
                            &mut emitted,
                            &mut full_text,
                            &mut finish,
                            on_token,
                        ) {
                            keep_going = false;
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }
                    let bonus = target_toks[acc];
                    decode_tokens += 1;
                    if !emit_one(
                        bonus,
                        tok_ref.as_ref(),
                        opts.max_tokens,
                        &mut emitted,
                        &mut full_text,
                        &mut finish,
                        on_token,
                    ) {
                        break;
                    }
                    cur_tok = bonus;
                    continue;
                }
            }

            // Plain 1-token decode path (CUDA-graphed!)
            let next_tok = if opts.temperature <= 0.0 {
                self.decode_m1_greedy_graphed(cur_tok, self.pos, use_spec)?
            } else {
                self.forward_trunk(&[cur_tok], self.pos, 1, false)?;
                if use_spec {
                    self.gpu.d2d(
                        self.scratch.last_h_nextn.ptr(),
                        self.scratch.x_norm.ptr(),
                        h_bytes,
                        &self.gpu.compute,
                    )?;
                }
                let logits = self.read_logits_rows(1)?;
                sample_shared_gumbel(&logits, self.pos as u64, sample_cfg)
            };
            self.pos += 1;
            decode_tokens += 1;
            if !emit_one(
                next_tok,
                tok_ref.as_ref(),
                opts.max_tokens,
                &mut emitted,
                &mut full_text,
                &mut finish,
                on_token,
            ) {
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
