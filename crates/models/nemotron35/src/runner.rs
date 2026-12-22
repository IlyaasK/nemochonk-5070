//! Complete `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` + Recursive MTP + `LiLiCorr` DFlash
//! inference runner for RTX 5070 (`sm_120a`).
//!
//! Architecture highlights:
//! - 88 hybrid layers: 40 Mamba-2 (`RecurrentSm120Kernels`) + 40 LatentMoE + 8 NoPE FP8-KV GQA
//! - 3-tier LatentMoE expert store (VRAM pool + pinned DDR5 + `io_uring` `O_DIRECT` NVMe)
//!   with hybrid GPU + VEX-AVX2 CPU execution overlapped with NVFP4 `shared_experts`
//! - Optional `--dynamic-topk` adaptive expert pruning
//! - Built-in 2-layer recursive MTP (`[enorm; hnorm] -> eh_proj -> Attn -> LatentMoE`)
//! - Official `LiLiCorr` DFlash 5-layer block-diffusion drafter (`block_size = 8`, 7 drafts/pass,
//!   taps `[1, 22, 43, 64, 85]`, 0 MoE fetches) with lossless Shared-Gumbel coupling
//! - Exact Mamba-2 state snapshot + cached-`in_proj` replay rollback on partial speculative acceptance

use crate::config::{DynamicTopKConfig, LayerKind, LiLiCorrConfig, Nemotron35Config};
use crate::expert_store::{
    execute_latent_expert_cpu_f32, pack_nemotron35_rpk2, ExpertLoc, LatentMoeStore,
    LatentMoeStoreConfig, EXPERT_RECORD_BYTES, LATENT_DIM, MOE_INTERMEDIATE, MTP_MOE_RAW_LAYER_IDX,
};
use crate::kernels::Nemotron35Kernels;
use crate::weights::{
    LatentMoEDenseWeights, LiLiCorrWeights, Nemotron35DenseWeights,
};
use nemochonk_cuda::{DeviceBuf, PinnedBuf, Stream};
use nemochonk_kernels::{
    AttnSm120Kernels, Bf16GemmKernels, GpuContext, Nvfp4Sm120Kernels, RecurrentSm120Kernels,
    SampleKernels,
};
use nemochonk_runtime::gumbel::{sample_shared_gumbel, SampleConfig};
use nemochonk_runtime::{
    EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary, InferenceAffinity,
    ModelRunner,
};
use nemochonk_tokenizer::{HfBpe, HfChatDialect, Tokenizer};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const MAX_VERIFY_COLS: usize = 8; // LiLiCorr block_size = 8 (1 anchor + 7 drafts)
const PREFILL_CHUNK: usize = 512;
const STAGE_EXPERT_SLOTS: usize = 16; // 2 banks x 8 experts (47.25 MiB) for PCIe Gen5 GPU+CPU F-split
const GQA_DECODE_SPLITS: usize = 16;
const LILICORR_RING_CAP: usize = 8192;
const LILICORR_MAX_TAPS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    /// Standard 1-token autoregressive decode.
    None,
    /// Built-in 2-layer recursive MTP drafter (`draft_k` in `1..=7`).
    Mtp { draft_k: usize },
    /// Official 5-layer `LiLiCorr` DFlash drafter (`draft_k = 7`, 0 MoE fetches).
    LiLiCorr { draft_k: usize },
}

#[derive(Debug, Clone)]
pub struct Nemotron35RunnerConfig {
    pub model_dir: PathBuf,
    pub rpk_path: PathBuf,
    pub draft_dir: Option<PathBuf>,
    pub ctx: usize,
    pub spec_mode: SpecMode,
    pub dynamic_topk: DynamicTopKConfig,
    pub ram_budget_bytes: Option<u64>,
    pub vram_budget_bytes: Option<u64>,
    pub cpu_threads: usize,
}

impl Nemotron35RunnerConfig {
    pub fn from_dir(model_dir: impl AsRef<Path>, ctx: usize) -> Self {
        let model_dir = model_dir.as_ref().to_path_buf();
        let rpk_path = model_dir.join("nemotron35_experts.rpk");
        let auto_draft = {
            let mut s = model_dir.as_os_str().to_os_string();
            s.push("-LiLiCorr");
            let p = PathBuf::from(s);
            if p.join("config.json").exists() || p.join("model.safetensors").exists() {
                Some(p)
            } else {
                None
            }
        };
        let spec_mode = if auto_draft.is_some() {
            SpecMode::LiLiCorr { draft_k: 3 }
        } else {
            SpecMode::Mtp { draft_k: 3 }
        };
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(20))
            .unwrap_or(12);
        Nemotron35RunnerConfig {
            model_dir,
            rpk_path,
            draft_dir: auto_draft,
            ctx,
            spec_mode,
            dynamic_topk: DynamicTopKConfig::default(),
            ram_budget_bytes: None,
            vram_budget_bytes: None,
            cpu_threads,
        }
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// CPU lookup of BF16 embeddings into packed little-endian byte slice (`ids.len() * H * 2`).
fn lookup_embeddings_cpu(ids: &[u32], emb_bf16: &[u16], h: usize, out_bytes: &mut [u8]) {
    assert_eq!(out_bytes.len(), ids.len() * h * 2);
    for (r, &tok) in ids.iter().enumerate() {
        let tid = tok as usize;
        let src = &emb_bf16[tid * h..(tid + 1) * h];
        let dst = &mut out_bytes[r * h * 2..(r + 1) * h * 2];
        for (i, &val) in src.iter().enumerate() {
            let le = val.to_le_bytes();
            dst[2 * i] = le[0];
            dst[2 * i + 1] = le[1];
        }
    }
}

/// 40-layer Mamba-2 recurrent & conv state + speculative rollback snapshots.
struct Mamba2State {
    conv: Vec<DeviceBuf>,        // 40 x [3, 10240] BF16 (2.34 MiB total)
    ssm: Vec<DeviceBuf>,         // 40 x [128, 64, 128] FP32 (160 MiB total)
    snap_conv: Vec<DeviceBuf>,   // Speculative pre-verify snapshot
    snap_ssm: Vec<DeviceBuf>,
    /// Saved `in_proj` `[MAX_VERIFY_COLS, 18560]` BF16 per Mamba-2 layer (11.8 MiB total)
    /// enabling exact O(1) Mamba-2 state rollback without re-running any GEMMs or MoE layers!
    verify_in_proj: Vec<DeviceBuf>,
    conv_bytes: usize,
    ssm_bytes: usize,
}

impl Mamba2State {
    fn alloc(cfg: &Nemotron35Config, with_rollback: bool) -> EResult<Self> {
        let n_mamba = cfg.mamba_layer_indices().len();
        let conv_bytes = (cfg.conv_kernel - 1) * cfg.mamba_conv_dim() * 2;
        let ssm_bytes = cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size * 4;
        let in_proj_bytes = MAX_VERIFY_COLS * cfg.mamba_in_proj_dim() * 2;

        let mut conv = Vec::with_capacity(n_mamba);
        let mut ssm = Vec::with_capacity(n_mamba);
        let mut snap_conv = Vec::new();
        let mut snap_ssm = Vec::new();
        let mut verify_in_proj = Vec::new();
        for _ in 0..n_mamba {
            conv.push(DeviceBuf::alloc(conv_bytes)?);
            ssm.push(DeviceBuf::alloc(ssm_bytes)?);
            if with_rollback {
                snap_conv.push(DeviceBuf::alloc(conv_bytes)?);
                snap_ssm.push(DeviceBuf::alloc(ssm_bytes)?);
                verify_in_proj.push(DeviceBuf::alloc(in_proj_bytes)?);
            }
        }
        Ok(Mamba2State {
            conv,
            ssm,
            snap_conv,
            snap_ssm,
            verify_in_proj,
            conv_bytes,
            ssm_bytes,
        })
    }

    fn reset(&self, k: &Nemotron35Kernels, stream: &Stream) -> EResult<()> {
        for (c, s) in self.conv.iter().zip(self.ssm.iter()) {
            k.zero_bytes(stream, c.ptr(), self.conv_bytes)?;
            k.zero_bytes(stream, s.ptr(), self.ssm_bytes)?;
        }
        Ok(())
    }

    fn snapshot(&self, gpu: &GpuContext) -> EResult<()> {
        for i in 0..self.conv.len() {
            gpu.d2d(
                self.snap_conv[i].ptr(),
                self.conv[i].ptr(),
                self.conv_bytes,
                &gpu.compute,
            )?;
            gpu.d2d(
                self.snap_ssm[i].ptr(),
                self.ssm[i].ptr(),
                self.ssm_bytes,
                &gpu.compute,
            )?;
        }
        Ok(())
    }

    fn restore_snapshot(&self, gpu: &GpuContext) -> EResult<()> {
        for i in 0..self.conv.len() {
            gpu.d2d(
                self.conv[i].ptr(),
                self.snap_conv[i].ptr(),
                self.conv_bytes,
                &gpu.compute,
            )?;
            gpu.d2d(
                self.ssm[i].ptr(),
                self.snap_ssm[i].ptr(),
                self.ssm_bytes,
                &gpu.compute,
            )?;
        }
        Ok(())
    }
}

/// FP8 E4M3FN KV caches (`4 KiB/tok` across all 8 backbone NoPE GQA layers + optional MTP L0).
struct Fp8KvCache {
    k: Vec<DeviceBuf>,
    v: Vec<DeviceBuf>,
    mtp_k: Option<DeviceBuf>,
    mtp_v: Option<DeviceBuf>,
}

impl Fp8KvCache {
    fn alloc(cfg: &Nemotron35Config, max_ctx: usize, with_mtp: bool) -> EResult<Self> {
        let n_attn = cfg.attention_layer_indices().len();
        let layer_bytes = max_ctx * cfg.num_key_value_heads * cfg.head_dim; // 1 B per FP8 elem
        let mut k = Vec::with_capacity(n_attn);
        let mut v = Vec::with_capacity(n_attn);
        for _ in 0..n_attn {
            k.push(DeviceBuf::alloc(layer_bytes)?);
            v.push(DeviceBuf::alloc(layer_bytes)?);
        }
        let (mtp_k, mtp_v) = if with_mtp {
            (Some(DeviceBuf::alloc(layer_bytes)?), Some(DeviceBuf::alloc(layer_bytes)?))
        } else {
            (None, None)
        };
        Ok(Fp8KvCache { k, v, mtp_k, mtp_v })
    }
}

/// Scratch buffers for backbone forward (`T <= PREFILL_CHUNK`) & hybrid LatentMoE dispatch.
struct ForwardScratch {
    x_resid: DeviceBuf,       // [PREFILL_CHUNK, H] BF16
    x_norm: DeviceBuf,        // [PREFILL_CHUNK, H] BF16
    sub_out: DeviceBuf,       // [PREFILL_CHUNK, H] BF16
    shared_mid: DeviceBuf,    // [PREFILL_CHUNK, 5376] BF16
    shared_out: DeviceBuf,    // [PREFILL_CHUNK, H] BF16
    // Mamba-2
    mamba_in_proj: DeviceBuf, // [PREFILL_CHUNK, 18560] BF16
    mamba_xbc: DeviceBuf,     // [PREFILL_CHUNK, 10240] BF16
    mamba_y: DeviceBuf,       // [PREFILL_CHUNK, 8192] BF16
    mamba_norm_y: DeviceBuf,  // [PREFILL_CHUNK, 8192] BF16
    // Attention
    qkv: DeviceBuf,           // [PREFILL_CHUNK, 4608] BF16
    attn_out: DeviceBuf,      // [PREFILL_CHUNK, 4096] BF16
    part_out: DeviceBuf,      // [MAX_VERIFY_COLS, 32, GQA_DECODE_SPLITS, 128] FP32
    part_m: DeviceBuf,        // [MAX_VERIFY_COLS, 32, GQA_DECODE_SPLITS] FP32
    part_l: DeviceBuf,        // [MAX_VERIFY_COLS, 32, GQA_DECODE_SPLITS] FP32
    // LatentMoE
    x_latent: DeviceBuf,      // [PREFILL_CHUNK, 1024] BF16
    router_logits: DeviceBuf, // [PREFILL_CHUNK, 512] FP32
    route_ids: DeviceBuf,     // [PREFILL_CHUNK, 22] i32
    route_weights: DeviceBuf, // [PREFILL_CHUNK, 22] f32
    route_active: DeviceBuf,  // [PREFILL_CHUNK] i32
    gpu_latent_acc: DeviceBuf,// [PREFILL_CHUNK, 1024] FP32
    cpu_latent_acc: DeviceBuf,// [PREFILL_CHUNK, 1024] FP32
    latent_out: DeviceBuf,    // [PREFILL_CHUNK, 1024] BF16
    // Batched GPU expert task arrays (up to MAX_GPU_TASKS per launch)
    task_tok: DeviceBuf,
    task_slot: DeviceBuf,
    task_up_s2: DeviceBuf,
    task_dn_scale: DeviceBuf,
    moe_inter: DeviceBuf,     // [MAX_GPU_TASKS, 2688] BF16
    max_gpu_tasks: usize,
    // Double-buffered PCIe Gen5 staging pool for RAM-resident experts (`16 * 3.096 MB = 47.25 MiB`)
    stage_experts: DeviceBuf,
    stage_task_pin: [PinnedBuf; 2], // [4 * max_gpu_tasks * 4 B] pinned host metadata per bank
    // MTP scratch (1..=MAX_VERIFY_COLS rows)
    mtp_embed: DeviceBuf,     // [MAX_VERIFY_COLS, H] BF16
    mtp_h_prev: DeviceBuf,    // [MAX_VERIFY_COLS, H] BF16
    mtp_concat: DeviceBuf,    // [MAX_VERIFY_COLS, 2*H] BF16
    // Logits
    logits_f32: DeviceBuf,    // [MAX_VERIFY_COLS, V] FP32
    // Host staging buffers
    host_emb_bytes: Vec<u8>,
    host_route_ids: Vec<i32>,
    host_route_weights: Vec<f32>,
    host_x_latent_bf16: Vec<u16>,
    host_x_latent_f32: Vec<f32>,
    host_cpu_acc_f32: Vec<f32>,
    host_logits_f32: Vec<f32>,
}

impl ForwardScratch {
    fn alloc(cfg: &Nemotron35Config) -> EResult<Self> {
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let t = PREFILL_CHUNK;
        let max_gpu_tasks = 512usize;
        Ok(ForwardScratch {
            x_resid: DeviceBuf::alloc(t * h * 2)?,
            x_norm: DeviceBuf::alloc(t * h * 2)?,
            sub_out: DeviceBuf::alloc(t * h * 2)?,
            shared_mid: DeviceBuf::alloc(t * cfg.moe_shared_expert_intermediate_size * 2)?,
            shared_out: DeviceBuf::alloc(t * h * 2)?,
            mamba_in_proj: DeviceBuf::alloc(t * cfg.mamba_in_proj_dim() * 2)?,
            mamba_xbc: DeviceBuf::alloc(t * cfg.mamba_conv_dim() * 2)?,
            mamba_y: DeviceBuf::alloc(t * cfg.mamba_d_inner() * 2)?,
            mamba_norm_y: DeviceBuf::alloc(t * cfg.mamba_d_inner() * 2)?,
            qkv: DeviceBuf::alloc(t * cfg.qkv_proj_dim() * 2)?,
            attn_out: DeviceBuf::alloc(t * cfg.num_attention_heads * cfg.head_dim * 2)?,
            part_out: DeviceBuf::alloc(
                MAX_VERIFY_COLS * cfg.num_attention_heads * GQA_DECODE_SPLITS * cfg.head_dim * 4,
            )?,
            part_m: DeviceBuf::alloc(
                MAX_VERIFY_COLS * cfg.num_attention_heads * GQA_DECODE_SPLITS * 4,
            )?,
            part_l: DeviceBuf::alloc(
                MAX_VERIFY_COLS * cfg.num_attention_heads * GQA_DECODE_SPLITS * 4,
            )?,
            x_latent: DeviceBuf::alloc(t * LATENT_DIM * 2)?,
            router_logits: DeviceBuf::alloc(t * cfg.n_routed_experts * 4)?,
            route_ids: DeviceBuf::alloc(t * cfg.num_experts_per_tok * 4)?,
            route_weights: DeviceBuf::alloc(t * cfg.num_experts_per_tok * 4)?,
            route_active: DeviceBuf::alloc(t * 4)?,
            gpu_latent_acc: DeviceBuf::alloc(t * LATENT_DIM * 4)?,
            cpu_latent_acc: DeviceBuf::alloc(t * LATENT_DIM * 4)?,
            latent_out: DeviceBuf::alloc(t * LATENT_DIM * 2)?,
            task_tok: DeviceBuf::alloc(max_gpu_tasks * 4)?,
            task_slot: DeviceBuf::alloc(max_gpu_tasks * 4)?,
            task_up_s2: DeviceBuf::alloc(max_gpu_tasks * 4)?,
            task_dn_scale: DeviceBuf::alloc(max_gpu_tasks * 4)?,
            moe_inter: DeviceBuf::alloc(max_gpu_tasks * MOE_INTERMEDIATE * 2)?,
            max_gpu_tasks,
            stage_experts: DeviceBuf::alloc(STAGE_EXPERT_SLOTS * EXPERT_RECORD_BYTES)?,
            stage_task_pin: [
                PinnedBuf::alloc((max_gpu_tasks * 16).next_multiple_of(4096))?,
                PinnedBuf::alloc((max_gpu_tasks * 16).next_multiple_of(4096))?,
            ],
            mtp_embed: DeviceBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            mtp_h_prev: DeviceBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            mtp_concat: DeviceBuf::alloc(MAX_VERIFY_COLS * 2 * h * 2)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_COLS * v * 4)?,
            host_emb_bytes: vec![0u8; t * h * 2],
            host_route_ids: vec![0i32; t * cfg.num_experts_per_tok],
            host_route_weights: vec![0.0f32; t * cfg.num_experts_per_tok],
            host_x_latent_bf16: vec![0u16; t * LATENT_DIM],
            host_x_latent_f32: vec![0.0f32; t * LATENT_DIM],
            host_cpu_acc_f32: vec![0.0f32; t * LATENT_DIM],
            host_logits_f32: vec![0.0f32; MAX_VERIFY_COLS * v],
        })
    }
}

/// Optional VRAM-resident `LiLiCorr` DFlash drafter state (`block_size = 8`, 5 layers).
struct LiLiCorrState {
    weights: LiLiCorrWeights,
    ctx_k: Vec<DeviceBuf>, // 5 x [8192, 8, 128] BF16
    ctx_v: Vec<DeviceBuf>,
    /// Captured target hidden taps `[PREFILL_CHUNK, 5 * H]` BF16.
    taps_buf: DeviceBuf,
    ctx_fused: DeviceBuf,  // [PREFILL_CHUNK, H] BF16
    ctx_kv_tmp: DeviceBuf, // [PREFILL_CHUNK, 6144] BF16
    blk_x: DeviceBuf,      // [MAX_VERIFY_COLS, H] BF16
    blk_norm: DeviceBuf,   // [MAX_VERIFY_COLS, H] BF16
    blk_conv_d: DeviceBuf, // [MAX_VERIFY_COLS, 4 * (H/16)] BF16
    blk_conv_y: DeviceBuf, // [MAX_VERIFY_COLS, H] BF16
    blk_qkv: DeviceBuf,    // [MAX_VERIFY_COLS, 6144] BF16
    blk_q: DeviceBuf,      // [MAX_VERIFY_COLS, 4096] BF16
    blk_k: DeviceBuf,      // [MAX_VERIFY_COLS, 1024] BF16
    blk_v: DeviceBuf,      // [MAX_VERIFY_COLS, 1024] BF16
    blk_attn: DeviceBuf,   // [MAX_VERIFY_COLS, 4096] BF16
    blk_sub: DeviceBuf,    // [MAX_VERIFY_COLS, H] BF16
    blk_gu: DeviceBuf,     // [MAX_VERIFY_COLS, 24576] BF16
    blk_mid: DeviceBuf,    // [MAX_VERIFY_COLS, 12288] BF16
    raw_logits: DeviceBuf, // [MAX_VERIFY_COLS, V] BF16
    cand_ids: DeviceBuf,   // [MAX_VERIFY_COLS, 8] u32
    cand_vals: DeviceBuf,  // [MAX_VERIFY_COLS, 8] f32
    // LiLiCorr 2-layer correlation head scratch
    lc_hproj: DeviceBuf,   // [MAX_VERIFY_COLS, 1024] BF16
    lc_lat_a: DeviceBuf,   // [64, 1024] BF16
    lc_lat_b: DeviceBuf,   // [64, 1024] BF16
    lc_qkv: DeviceBuf,     // [64, 3072] BF16
    lc_attn: DeviceBuf,    // [64, 1024] BF16
    lc_mlp_gu: DeviceBuf,  // [64, 8192] BF16
    lc_mlp_mid: DeviceBuf, // [64, 4096] BF16
    lc_corr: DeviceBuf,    // [64] f32
    out_drafts: DeviceBuf, // [MAX_VERIFY_COLS] u32
    pending_count: usize,
    pending_start_pos: usize,
}

impl LiLiCorrState {
    fn new(weights: LiLiCorrWeights) -> EResult<Self> {
        let c = &weights.cfg;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let kv_w = c.num_kv_heads * c.head_dim * 2;
        let qkv_w = (c.num_q_heads + 2 * c.num_kv_heads) * c.head_dim;
        let mut ctx_k = Vec::with_capacity(c.num_layers);
        let mut ctx_v = Vec::with_capacity(c.num_layers);
        for _ in 0..c.num_layers {
            ctx_k.push(DeviceBuf::alloc(LILICORR_RING_CAP * kv_w)?);
            ctx_v.push(DeviceBuf::alloc(LILICORR_RING_CAP * kv_w)?);
        }
        let w = MAX_VERIFY_COLS;
        let ld = c.lilicorr_hidden_size;
        let max_nodes = w * c.lilicorr_topk;
        Ok(LiLiCorrState {
            taps_buf: DeviceBuf::alloc(PREFILL_CHUNK * LILICORR_MAX_TAPS * h * 2)?,
            ctx_fused: DeviceBuf::alloc(PREFILL_CHUNK * h * 2)?,
            ctx_kv_tmp: DeviceBuf::alloc(PREFILL_CHUNK * qkv_w * 2)?,
            blk_x: DeviceBuf::alloc(w * h * 2)?,
            blk_norm: DeviceBuf::alloc(w * h * 2)?,
            blk_conv_d: DeviceBuf::alloc(w * 4 * (h / c.conv_group_size) * 2)?,
            blk_conv_y: DeviceBuf::alloc(w * h * 2)?,
            blk_qkv: DeviceBuf::alloc(w * qkv_w * 2)?,
            blk_q: DeviceBuf::alloc(w * c.num_q_heads * c.head_dim * 2)?,
            blk_k: DeviceBuf::alloc(w * c.num_kv_heads * c.head_dim * 2)?,
            blk_v: DeviceBuf::alloc(w * c.num_kv_heads * c.head_dim * 2)?,
            blk_attn: DeviceBuf::alloc(w * c.num_q_heads * c.head_dim * 2)?,
            blk_sub: DeviceBuf::alloc(w * h * 2)?,
            blk_gu: DeviceBuf::alloc(w * 2 * f * 2)?,
            blk_mid: DeviceBuf::alloc(w * f * 2)?,
            raw_logits: DeviceBuf::alloc(w * c.vocab_size * 2)?,
            cand_ids: DeviceBuf::alloc(w * c.lilicorr_topk * 4)?,
            cand_vals: DeviceBuf::alloc(w * c.lilicorr_topk * 4)?,
            lc_hproj: DeviceBuf::alloc(w * ld * 2)?,
            lc_lat_a: DeviceBuf::alloc(max_nodes * ld * 2)?,
            lc_lat_b: DeviceBuf::alloc(max_nodes * ld * 2)?,
            lc_qkv: DeviceBuf::alloc(max_nodes * 3 * ld * 2)?,
            lc_attn: DeviceBuf::alloc(max_nodes * ld * 2)?,
            lc_mlp_gu: DeviceBuf::alloc(max_nodes * 8 * ld * 2)?,
            lc_mlp_mid: DeviceBuf::alloc(max_nodes * 4 * ld * 2)?,
            lc_corr: DeviceBuf::alloc(max_nodes * 4)?,
            out_drafts: DeviceBuf::alloc(w * 4)?,
            weights,
            ctx_k,
            ctx_v,
            pending_count: 0,
            pending_start_pos: 0,
        })
    }

    fn reset(&mut self) {
        self.pending_count = 0;
        self.pending_start_pos = 0;
    }
}

pub struct Nemotron35Runner {
    model_id: String,
    cfg: Nemotron35Config,
    max_ctx: usize,
    spec_mode: SpecMode,
    dynamic_topk: DynamicTopKConfig,
    cpu_threads: usize,
    gpu: GpuContext,
    _sample: SampleKernels,
    attn: AttnSm120Kernels,
    recurrent: RecurrentSm120Kernels,
    nvfp4: Nvfp4Sm120Kernels,
    bf16: Bf16GemmKernels,
    n35: Nemotron35Kernels,
    weights: Nemotron35DenseWeights,
    store: LatentMoeStore,
    mamba: Mamba2State,
    kv: Fp8KvCache,
    scratch: ForwardScratch,
    lilicorr: Option<LiLiCorrState>,
    tokenizer: Arc<dyn Tokenizer>,
    /// Sequence of tokens currently reflected in `mamba` + `kv`.
    cached_tokens: Vec<u32>,
    /// Last backbone hidden state `[1, H]` BF16 (for built-in MTP drafting).
    last_hidden_ready: bool,
}

impl Nemotron35Runner {
    pub fn load(rcfg: Nemotron35RunnerConfig) -> EResult<Self> {
        let cfg = Nemotron35Config::load(&rcfg.model_dir)?;
        let max_ctx = rcfg.ctx.min(cfg.max_position_embeddings);

        let gpu = GpuContext::new()?;
        gpu.make_current()?;

        let sample = SampleKernels::new(cfg.vocab_size, MAX_VERIFY_COLS)?;
        let attn = AttnSm120Kernels::load()?;
        let recurrent = RecurrentSm120Kernels::load()?;
        let nvfp4 = Nvfp4Sm120Kernels::load()?;
        let bf16 = Bf16GemmKernels::load()?;
        let n35 = Nemotron35Kernels::load()?;

        let load_mtp = matches!(rcfg.spec_mode, SpecMode::Mtp { .. });
        let weights = Nemotron35DenseWeights::load(&rcfg.model_dir, &cfg, load_mtp)?;

        // Auto-pack `.rpk` v2 if not yet built.
        if !rcfg.rpk_path.exists() {
            pack_nemotron35_rpk2(&rcfg.model_dir, &rcfg.rpk_path, &cfg, weights.mtp.is_some())?;
        }

        // Load optional LiLiCorr DFlash drafter before computing remaining VRAM for expert cache.
        let lilicorr = if let (SpecMode::LiLiCorr { .. }, Some(ref ddir)) =
            (rcfg.spec_mode, &rcfg.draft_dir)
        {
            let lc_cfg = if ddir.join("config.json").exists() {
                LiLiCorrConfig::load(ddir)?
            } else {
                LiLiCorrConfig::default()
            };
            let lc_w = LiLiCorrWeights::load(ddir, &lc_cfg)?;
            Some(LiLiCorrState::new(lc_w)?)
        } else {
            None
        };

        let with_rollback = !matches!(rcfg.spec_mode, SpecMode::None);
        let mamba = Mamba2State::alloc(&cfg, with_rollback)?;
        let kv = Fp8KvCache::alloc(&cfg, max_ctx, weights.mtp.is_some())?;
        let scratch = ForwardScratch::alloc(&cfg)?;

        let mut store_cfg = LatentMoeStoreConfig::safe_defaults(&rcfg.rpk_path)?;
        if let Some(rb) = rcfg.ram_budget_bytes {
            store_cfg.ram_budget_bytes = rb;
        }
        if let Some(vb) = rcfg.vram_budget_bytes {
            store_cfg.vram_budget_bytes = vb;
        }
        let store = LatentMoeStore::open(store_cfg)?;

        let tok_path = rcfg.model_dir.join("tokenizer.json");
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(HfBpe::from_file(
            tok_path,
            HfChatDialect::Nemotron,
            cfg.eos_token_ids.clone(),
        )?);

        let effective_spec = match rcfg.spec_mode {
            SpecMode::LiLiCorr { draft_k } if lilicorr.is_some() => {
                SpecMode::LiLiCorr { draft_k: draft_k.clamp(1, 7) }
            }
            SpecMode::Mtp { draft_k } if weights.mtp.is_some() => {
                SpecMode::Mtp { draft_k: draft_k.clamp(1, 7) }
            }
            _ => SpecMode::None,
        };

        let model_id = rcfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4")
            .to_string();

        mamba.reset(&n35, &gpu.compute)?;
        gpu.compute.synchronize()?;

        Ok(Nemotron35Runner {
            model_id,
            cfg,
            max_ctx,
            spec_mode: effective_spec,
            dynamic_topk: rcfg.dynamic_topk,
            cpu_threads: rcfg.cpu_threads.max(1),
            gpu,
            _sample: sample,
            attn,
            recurrent,
            nvfp4,
            bf16,
            n35,
            weights,
            store,
            mamba,
            kv,
            scratch,
            lilicorr,
            tokenizer,
            cached_tokens: Vec::new(),
            last_hidden_ready: false,
        })
    }

    pub fn config(&self) -> &Nemotron35Config {
        &self.cfg
    }

    pub fn spec_mode(&self) -> SpecMode {
        self.spec_mode
    }

    fn reset_state(&mut self) -> EResult<()> {
        self.mamba.reset(&self.n35, &self.gpu.compute)?;
        self.cached_tokens.clear();
        self.last_hidden_ready = false;
        if let Some(ref mut lc) = self.lilicorr {
            lc.reset();
        }
        Ok(())
    }

    /// Execute one LatentMoE block (backbone or MTP L1):
    /// 1. `x_latent = fc1_latent_proj(x_norm)` and `router_logits = gate(x_norm)`
    /// 2. GPU sigmoid+bias top-22 / `--dynamic-topk` router
    /// 3. Overlapped NVFP4 `shared_experts` (`up -> relu2 -> down`) + GPU VRAM routed experts +
    ///    parallel VEX-AVX2 CPU execution of RAM-resident / `io_uring`-fetched routed experts
    /// 4. Merge GPU + CPU latent outputs -> `fc2_latent_proj` -> `sub_out`
    fn run_latent_moe_block(
        &mut self,
        dense: &LatentMoEDenseWeights,
        raw_layer_idx: u32,
        m: usize,
        x_norm_ptr: u64,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let k_top = self.cfg.num_experts_per_tok;
        let s_inter = self.cfg.moe_shared_expert_intermediate_size;

        // 1. Project to latent space [m, 1024] & compute FP32 router logits [m, 512]
        self.bf16.linear(
            &self.gpu.compute,
            dense.fc1_latent_proj.ptr(),
            x_norm_ptr,
            self.scratch.x_latent.ptr(),
            m,
            LATENT_DIM,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            dense.gate_weight.ptr(),
            x_norm_ptr,
            self.scratch.router_logits.ptr(),
            m,
            self.cfg.n_routed_experts,
            h,
            true,
        )?;
        self.n35.router_topk(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            dense.gate_bias.ptr(),
            self.scratch.route_ids.ptr(),
            self.scratch.route_weights.ptr(),
            self.scratch.route_active.ptr(),
            m,
            self.cfg.n_routed_experts,
            k_top,
            self.dynamic_topk.effective_min_k(k_top),
            self.dynamic_topk.effective_threshold(),
            self.cfg.routed_scaling_factor,
        )?;

        // 2. Shared expert (NVFP4 W4A16 + non-gated ReLU^2) runs right on GPU!
        let use_pdl = m <= MAX_VERIFY_COLS;
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            x_norm_ptr,
            dense.shared_up_codes.ptr(),
            dense.shared_up_scales.ptr(),
            self.scratch.shared_mid.ptr(),
            m,
            s_inter,
            h,
            dense.shared_up_s2,
            use_pdl,
        )?;
        self.n35.shared_relu2_bf16(&self.gpu.compute, self.scratch.shared_mid.ptr(), m * s_inter)?;
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.scratch.shared_mid.ptr(),
            dense.shared_down_codes.ptr(),
            dense.shared_down_scales.ptr(),
            self.scratch.shared_out.ptr(),
            m,
            h,
            s_inter,
            dense.shared_down_s2,
            use_pdl,
        )?;

        // Zero GPU FP32 latent accumulator for routed experts
        self.n35
            .zero_bytes(&self.gpu.compute, self.scratch.gpu_latent_acc.ptr(), m * LATENT_DIM * 4)?;

        // 3. Copy compact routing IDs, weights, and x_latent [m, 1024] to host
        let ids_bytes = m * k_top * 4;
        let lat_bytes = m * LATENT_DIM * 2;
        unsafe {
            let id_dst = std::slice::from_raw_parts_mut(
                self.scratch.host_route_ids.as_mut_ptr().cast::<u8>(),
                ids_bytes,
            );
            let w_dst = std::slice::from_raw_parts_mut(
                self.scratch.host_route_weights.as_mut_ptr().cast::<u8>(),
                ids_bytes,
            );
            let xl_dst = std::slice::from_raw_parts_mut(
                self.scratch.host_x_latent_bf16.as_mut_ptr().cast::<u8>(),
                lat_bytes,
            );
            self.gpu
                .d2h(id_dst, self.scratch.route_ids.ptr(), &self.gpu.compute)?;
            self.gpu
                .d2h(w_dst, self.scratch.route_weights.ptr(), &self.gpu.compute)?;
            self.gpu
                .d2h(xl_dst, self.scratch.x_latent.ptr(), &self.gpu.compute)?;
        }
        self.gpu.compute.synchronize()?;

        // Gather unique active experts for this layer
        let pack_layer = self
            .store
            .pack_layer_idx(raw_layer_idx)
            .ok_or_else(|| format!("missing pack_layer for raw_layer_idx {raw_layer_idx}"))?;
        let mut unique_experts = SmallVec::<[usize; 64]>::new();
        for tok in 0..m {
            for r in 0..k_top {
                let eid = self.scratch.host_route_ids[tok * k_top + r];
                if eid >= 0 {
                    let eu = eid as usize;
                    if !unique_experts.contains(&eu) {
                        unique_experts.push(eu);
                    }
                }
            }
        }

        // Ensure all active experts are at least RAM-resident via io_uring O_DIRECT
        let resolved = self.store.ensure_resident_batch(pack_layer, &unique_experts)?;
        let mut loc_map: HashMap<usize, ExpertLoc> = HashMap::with_capacity(resolved.len());
        for (e, loc) in resolved {
            loc_map.insert(e, loc);
        }

        // Partition tasks into GPU (VRAM-resident) vs CPU (RAM-resident)
        let mut gpu_tok = Vec::<i32>::new();
        let mut gpu_slot = Vec::<i32>::new();
        let mut gpu_up_s2 = Vec::<f32>::new();
        let mut gpu_dn_scale = Vec::<f32>::new();
        type TokenWeights = SmallVec<[(usize, f32); 8]>;
        type CpuExpertJob = (usize, u32, TokenWeights);
        // Group CPU tasks by expert so each 3 MB expert record is streamed ONCE across all hitting tokens!
        let mut cpu_by_expert: HashMap<usize, (u32, TokenWeights)> = HashMap::new();

        for tok in 0..m {
            for r in 0..k_top {
                let eid = self.scratch.host_route_ids[tok * k_top + r];
                if eid < 0 {
                    continue;
                }
                let e = eid as usize;
                let rw = self.scratch.host_route_weights[tok * k_top + r];
                let sc = self.store.scalars(pack_layer, e);
                match loc_map[&e] {
                    ExpertLoc::Vram { vram_slot, .. } => {
                        gpu_tok.push(tok as i32);
                        gpu_slot.push(vram_slot as i32);
                        gpu_up_s2.push(sc.up_weight_scale_2);
                        gpu_dn_scale.push(sc.down_weight_scale_2 * rw);
                    }
                    ExpertLoc::Ram(ram_slot) => {
                        cpu_by_expert
                            .entry(e)
                            .or_insert_with(|| (ram_slot, SmallVec::new()))
                            .1
                            .push((tok, rw));
                    }
                    ExpertLoc::NvmeOnly => unreachable!("ensure_resident_batch guarantees RAM/VRAM"),
                }
            }
        }

        // Launch GPU VRAM-resident expert tasks in chunks of max_gpu_tasks
        let vpool = self.store.vram_pool_ptr();
        let mut offset = 0usize;
        while offset < gpu_tok.len() {
            let cnt = (gpu_tok.len() - offset).min(self.scratch.max_gpu_tasks);
            unsafe {
                self.gpu.h2d(
                    self.scratch.task_tok.ptr(),
                    std::slice::from_raw_parts(gpu_tok[offset..].as_ptr().cast(), cnt * 4),
                    &self.gpu.compute,
                )?;
                self.gpu.h2d(
                    self.scratch.task_slot.ptr(),
                    std::slice::from_raw_parts(gpu_slot[offset..].as_ptr().cast(), cnt * 4),
                    &self.gpu.compute,
                )?;
                self.gpu.h2d(
                    self.scratch.task_up_s2.ptr(),
                    std::slice::from_raw_parts(gpu_up_s2[offset..].as_ptr().cast(), cnt * 4),
                    &self.gpu.compute,
                )?;
                self.gpu.h2d(
                    self.scratch.task_dn_scale.ptr(),
                    std::slice::from_raw_parts(gpu_dn_scale[offset..].as_ptr().cast(), cnt * 4),
                    &self.gpu.compute,
                )?;
            }
            self.n35.latent_moe_up_relu2(
                &self.gpu.compute,
                self.scratch.x_latent.ptr(),
                vpool,
                self.scratch.task_tok.ptr(),
                self.scratch.task_slot.ptr(),
                self.scratch.task_up_s2.ptr(),
                self.scratch.moe_inter.ptr(),
                cnt,
                MOE_INTERMEDIATE,
                LATENT_DIM,
            )?;
            self.n35.latent_moe_down_accum(
                &self.gpu.compute,
                self.scratch.moe_inter.ptr(),
                vpool,
                self.scratch.task_tok.ptr(),
                self.scratch.task_slot.ptr(),
                self.scratch.task_dn_scale.ptr(),
                self.scratch.gpu_latent_acc.ptr(),
                cnt,
                MOE_INTERMEDIATE,
                LATENT_DIM,
            )?;
            offset += cnt;
        }

        // Heterogeneously split RAM-resident experts across GPU PCIe Gen5 double-buffered staging
        // AND parallel VEX-AVX2 CPU workers concurrently!
        let all_ram_jobs: Vec<CpuExpertJob> = cpu_by_expert
            .into_iter()
            .map(|(e, (rs, toks))| (e, rs, toks))
            .collect();
        // ~65% GPU PCIe Gen5 + ~35% 20-core Arrow Lake VEX-AVX2 CPU balances both lanes!
        let gpu_split = if all_ram_jobs.len() >= 4 {
            (all_ram_jobs.len() * 65) / 100
        } else {
            0
        };
        let (gpu_stage_jobs, cpu_jobs) = all_ram_jobs.split_at(gpu_split);
        let has_cpu = !cpu_jobs.is_empty();

        if has_cpu {
            for i in 0..m * LATENT_DIM {
                self.scratch.host_x_latent_f32[i] = bf16_to_f32(self.scratch.host_x_latent_bf16[i]);
            }
            self.scratch.host_cpu_acc_f32[..m * LATENT_DIM].fill(0.0);
        }

        if !gpu_stage_jobs.is_empty() || has_cpu {
            let ram_arena_bytes = self.store.ram_arena_slice();
            let scalars_all = self.store.scalars_slice();
            let n_workers = if has_cpu {
                self.cpu_threads.min(cpu_jobs.len()).max(1)
            } else {
                0
            };
            let mut partials: Vec<Vec<f32>> = (0..n_workers)
                .map(|_| vec![0.0f32; m * LATENT_DIM])
                .collect();

            let gpu_ref = &self.gpu;
            let n35_ref = &self.n35;
            let x_lat_ref = &self.scratch.host_x_latent_f32[..m * LATENT_DIM];
            let stage_base = self.scratch.stage_experts.ptr();
            let x_latent_ptr = self.scratch.x_latent.ptr();
            let task_tok_ptr = self.scratch.task_tok.ptr();
            let task_slot_ptr = self.scratch.task_slot.ptr();
            let task_up_s2_ptr = self.scratch.task_up_s2.ptr();
            let task_dn_scale_ptr = self.scratch.task_dn_scale.ptr();
            let moe_inter_ptr = self.scratch.moe_inter.ptr();
            let gpu_latent_acc_ptr = self.scratch.gpu_latent_acc.ptr();
            let max_gpu_tasks = self.scratch.max_gpu_tasks;
            let stage_task_pin = &mut self.scratch.stage_task_pin;

            std::thread::scope(|s| -> EResult<()> {
                if has_cpu {
                    let chunk = cpu_jobs.len().div_ceil(n_workers);
                    for (w_idx, part) in partials.iter_mut().enumerate() {
                        let start = w_idx * chunk;
                        if start >= cpu_jobs.len() {
                            break;
                        }
                        let end = (start + chunk).min(cpu_jobs.len());
                        let slice = &cpu_jobs[start..end];
                        s.spawn(move || {
                            let mut x_sub = Vec::new();
                            let mut rw_sub = SmallVec::<[f32; 8]>::new();
                            let mut out_sub = Vec::new();
                            for (e, ram_slot, toks) in slice {
                                let off = (*ram_slot as usize) * EXPERT_RECORD_BYTES;
                                let rec = &ram_arena_bytes[off..off + EXPERT_RECORD_BYTES];
                                let sc = scalars_all[LatentMoeStore::eid(pack_layer, *e)];
                                let k_rows = toks.len();
                                x_sub.resize(k_rows * LATENT_DIM, 0.0);
                                out_sub.resize(k_rows * LATENT_DIM, 0.0);
                                out_sub.fill(0.0);
                                rw_sub.clear();
                                for (i, &(tok, rw)) in toks.iter().enumerate() {
                                    x_sub[i * LATENT_DIM..(i + 1) * LATENT_DIM].copy_from_slice(
                                        &x_lat_ref[tok * LATENT_DIM..(tok + 1) * LATENT_DIM],
                                    );
                                    rw_sub.push(rw);
                                }
                                execute_latent_expert_cpu_f32(
                                    &x_sub,
                                    rec,
                                    sc,
                                    &rw_sub,
                                    k_rows,
                                    &mut out_sub,
                                );
                                for (i, &(tok, _)) in toks.iter().enumerate() {
                                    let dst = &mut part[tok * LATENT_DIM..(tok + 1) * LATENT_DIM];
                                    let src = &out_sub[i * LATENT_DIM..(i + 1) * LATENT_DIM];
                                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                                        *d += v;
                                    }
                                }
                            }
                        });
                    }
                }

                // Double-buffered PCIe Gen5 H2D streaming + GPU execution of `gpu_stage_jobs`!
                let half_stage = STAGE_EXPERT_SLOTS / 2;
                let mut bank_in_flight = [false, false];
                let mut w_tok = Vec::<i32>::new();
                let mut w_slot = Vec::<i32>::new();
                let mut w_up_s2 = Vec::<f32>::new();
                let mut w_dn_scale = Vec::<f32>::new();

                for (wave_idx, wave) in gpu_stage_jobs.chunks(half_stage).enumerate() {
                    let bank = wave_idx & 1;
                    if bank_in_flight[bank] {
                        gpu_ref.dma.wait_event(&gpu_ref.compute_done[bank])?;
                    }
                    let slot_offset = bank * half_stage;
                    w_tok.clear();
                    w_slot.clear();
                    w_up_s2.clear();
                    w_dn_scale.clear();

                    for (j, (e, ram_slot, toks)) in wave.iter().enumerate() {
                        let dst_slot = slot_offset + j;
                        let dst_ptr = stage_base + (dst_slot * EXPERT_RECORD_BYTES) as u64;
                        let src_off = (*ram_slot as usize) * EXPERT_RECORD_BYTES;
                        gpu_ref.h2d(
                            dst_ptr,
                            &ram_arena_bytes[src_off..src_off + EXPERT_RECORD_BYTES],
                            &gpu_ref.dma,
                        )?;
                        let sc = scalars_all[LatentMoeStore::eid(pack_layer, *e)];
                        for &(tok, rw) in toks {
                            w_tok.push(tok as i32);
                            w_slot.push(dst_slot as i32);
                            w_up_s2.push(sc.up_weight_scale_2);
                            w_dn_scale.push(sc.down_weight_scale_2 * rw);
                        }
                    }
                    gpu_ref.stage_done[bank].record(&gpu_ref.dma)?;
                    gpu_ref.compute.wait_event(&gpu_ref.stage_done[bank])?;

                    let mut off = 0usize;
                    while off < w_tok.len() {
                        let cnt = (w_tok.len() - off).min(max_gpu_tasks);
                        // Pack into pinned host metadata buffer (sync bank before reuse)
                        if off > 0 || bank_in_flight[bank] {
                            gpu_ref.compute_done[bank].synchronize()?;
                        }
                        let pin = stage_task_pin[bank].as_mut_slice();
                        let b = cnt * 4;
                        unsafe {
                            pin[0..b].copy_from_slice(std::slice::from_raw_parts(
                                w_tok[off..].as_ptr().cast(),
                                b,
                            ));
                            pin[b..2 * b].copy_from_slice(std::slice::from_raw_parts(
                                w_slot[off..].as_ptr().cast(),
                                b,
                            ));
                            pin[2 * b..3 * b].copy_from_slice(std::slice::from_raw_parts(
                                w_up_s2[off..].as_ptr().cast(),
                                b,
                            ));
                            pin[3 * b..4 * b].copy_from_slice(std::slice::from_raw_parts(
                                w_dn_scale[off..].as_ptr().cast(),
                                b,
                            ));
                        }
                        gpu_ref.h2d(task_tok_ptr, &pin[0..b], &gpu_ref.compute)?;
                        gpu_ref.h2d(task_slot_ptr, &pin[b..2 * b], &gpu_ref.compute)?;
                        gpu_ref.h2d(task_up_s2_ptr, &pin[2 * b..3 * b], &gpu_ref.compute)?;
                        gpu_ref.h2d(task_dn_scale_ptr, &pin[3 * b..4 * b], &gpu_ref.compute)?;
                        n35_ref.latent_moe_up_relu2(
                            &gpu_ref.compute,
                            x_latent_ptr,
                            stage_base,
                            task_tok_ptr,
                            task_slot_ptr,
                            task_up_s2_ptr,
                            moe_inter_ptr,
                            cnt,
                            MOE_INTERMEDIATE,
                            LATENT_DIM,
                        )?;
                        n35_ref.latent_moe_down_accum(
                            &gpu_ref.compute,
                            moe_inter_ptr,
                            stage_base,
                            task_tok_ptr,
                            task_slot_ptr,
                            task_dn_scale_ptr,
                            gpu_latent_acc_ptr,
                            cnt,
                            MOE_INTERMEDIATE,
                            LATENT_DIM,
                        )?;
                        gpu_ref.compute_done[bank].record(&gpu_ref.compute)?;
                        bank_in_flight[bank] = true;
                        off += cnt;
                    }
                }
                Ok(())
            })?;

            if has_cpu {
                for part in &partials {
                    for (dst, &v) in self.scratch.host_cpu_acc_f32[..m * LATENT_DIM]
                        .iter_mut()
                        .zip(part.iter())
                    {
                        *dst += v;
                    }
                }

                let acc_bytes = m * LATENT_DIM * 4;
                unsafe {
                    self.gpu.h2d(
                        self.scratch.cpu_latent_acc.ptr(),
                        std::slice::from_raw_parts(
                            self.scratch.host_cpu_acc_f32.as_ptr().cast(),
                            acc_bytes,
                        ),
                        &self.gpu.compute,
                    )?;
                }
            }
        }

        // 4. Merge GPU + CPU latent outputs -> BF16 -> fc2_latent_proj [4096, 1024] -> sub_out
        self.n35.f32_merge_to_bf16(
            &self.gpu.compute,
            self.scratch.gpu_latent_acc.ptr(),
            if has_cpu {
                self.scratch.cpu_latent_acc.ptr()
            } else {
                0
            },
            self.scratch.latent_out.ptr(),
            m * LATENT_DIM,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            dense.fc2_latent_proj.ptr(),
            self.scratch.latent_out.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            LATENT_DIM,
            false,
        )?;
        Ok(())
    }

    /// Run the 88-layer backbone on `ids` (`m <= PREFILL_CHUNK`) starting at `start_pos`.
    /// If `compute_logits` is true, computes FP32 logits `[m, V]` into `scratch.logits_f32`.
    /// If `save_verify_mamba` is true, caches each Mamba-2 layer's `in_proj` for fast rollback.
    fn forward_backbone(
        &mut self,
        ids: &[u32],
        start_pos: usize,
        compute_logits: bool,
        save_verify_mamba: bool,
        capture_taps: bool,
    ) -> EResult<()> {
        let m = ids.len();
        assert!(m > 0 && m <= PREFILL_CHUNK);
        let h = self.cfg.hidden_size;
        let eps = self.cfg.layer_norm_epsilon;

        // 1. Embed on CPU (zero VRAM embedding table) -> H2D to x_resid
        let emb_bytes = m * h * 2;
        lookup_embeddings_cpu(
            ids,
            &self.weights.embeddings_bf16,
            h,
            &mut self.scratch.host_emb_bytes[..emb_bytes],
        );
        self.gpu.h2d(
            self.scratch.x_resid.ptr(),
            &self.scratch.host_emb_bytes[..emb_bytes],
            &self.gpu.compute,
        )?;

        // Tap indices for LiLiCorr DFlash ([1, 22, 43, 64, 85])
        let tap_layers: SmallVec<[usize; 5]> = self
            .lilicorr
            .as_ref()
            .map(|lc| lc.weights.cfg.target_layer_ids.iter().copied().collect())
            .unwrap_or_default();
        let tap_buf_ptr = self
            .lilicorr
            .as_ref()
            .filter(|_| capture_taps)
            .map_or(0, |lc| lc.taps_buf.ptr());
        let tap_stride = tap_layers.len() * h;

        // Initial layer-0 pre-norm
        let first_norm_ptr = self.layer_norm_ptr(0);
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.x_resid.ptr(),
            first_norm_ptr,
            self.scratch.x_norm.ptr(),
            m,
            h,
            eps,
            false,
        )?;

        for l in 0..self.cfg.num_layers() {
            let kind = self.cfg.layers[l];
            let slot = self.weights.kind_slot[l];

            let mut second_resid_ptr = 0u64;

            match kind {
                LayerKind::Mamba => {
                    let mw = &self.weights.mamba_layers[slot];
                    self.n35.fp8_linear_bf16(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        mw.in_proj_w.ptr(),
                        self.scratch.mamba_in_proj.ptr(),
                        m,
                        self.cfg.mamba_in_proj_dim(),
                        h,
                        mw.in_proj_scale,
                    )?;
                    if save_verify_mamba {
                        self.gpu.d2d(
                            self.mamba.verify_in_proj[slot].ptr(),
                            self.scratch.mamba_in_proj.ptr(),
                            m * self.cfg.mamba_in_proj_dim() * 2,
                            &self.gpu.compute,
                        )?;
                    }
                    self.recurrent.mamba2_conv1d_silu(
                        &self.gpu.compute,
                        self.scratch.mamba_in_proj.ptr(),
                        mw.conv1d_w.ptr(),
                        mw.conv1d_b.ptr(),
                        self.mamba.conv[slot].ptr(),
                        self.scratch.mamba_xbc.ptr(),
                        m,
                        self.cfg.mamba_conv_dim(),
                        self.cfg.mamba_in_proj_dim(),
                        self.cfg.mamba_d_inner(),
                    )?;
                    self.recurrent.mamba2_ssm_recurrence(
                        &self.gpu.compute,
                        self.scratch.mamba_xbc.ptr(),
                        self.scratch.mamba_in_proj.ptr(),
                        mw.a_log.ptr(),
                        mw.d_skip.ptr(),
                        mw.dt_bias.ptr(),
                        self.mamba.ssm[slot].ptr(),
                        self.scratch.mamba_y.ptr(),
                        m,
                    )?;
                    self.recurrent.mamba2_grouped_gated_rmsnorm(
                        &self.gpu.compute,
                        self.scratch.mamba_y.ptr(),
                        self.scratch.mamba_in_proj.ptr(),
                        mw.mixer_norm.ptr(),
                        self.scratch.mamba_norm_y.ptr(),
                        m,
                        eps,
                    )?;
                    self.n35.fp8_linear_bf16(
                        &self.gpu.compute,
                        self.scratch.mamba_norm_y.ptr(),
                        mw.out_proj_w.ptr(),
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        self.cfg.mamba_d_inner(),
                        mw.out_proj_scale,
                    )?;
                }
                LayerKind::Attention => {
                    let aw = &self.weights.attn_layers[slot];
                    let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
                    let qkv_dim = self.cfg.qkv_proj_dim();
                    self.n35.fp8_qkv_bf16(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        aw.qkv_w.ptr(),
                        self.scratch.qkv.ptr(),
                        m,
                        qkv_dim,
                        h,
                        q_dim,
                        kv_dim,
                        aw.q_scale,
                        aw.k_scale,
                        aw.v_scale,
                    )?;
                    self.n35.nope_fp8_kv_store(
                        &self.gpu.compute,
                        self.scratch.qkv.ptr(),
                        self.kv.k[slot].ptr(),
                        self.kv.v[slot].ptr(),
                        m,
                        start_pos,
                        self.cfg.num_attention_heads,
                        self.cfg.num_key_value_heads,
                        qkv_dim,
                        aw.kv_k_scale,
                        aw.kv_v_scale,
                    )?;
                    if m <= MAX_VERIFY_COLS {
                        let kv_len = start_pos + m;
                        let splits = if kv_len <= 128 {
                            1
                        } else if kv_len <= 1024 {
                            4
                        } else {
                            GQA_DECODE_SPLITS
                        };
                        self.n35.fp8_gqa_decode_split_merge(
                            &self.gpu.compute,
                            self.scratch.qkv.ptr(),
                            self.kv.k[slot].ptr(),
                            self.kv.v[slot].ptr(),
                            self.scratch.part_out.ptr(),
                            self.scratch.part_m.ptr(),
                            self.scratch.part_l.ptr(),
                            self.scratch.attn_out.ptr(),
                            m,
                            start_pos,
                            self.cfg.num_attention_heads,
                            self.cfg.num_key_value_heads,
                            qkv_dim,
                            splits,
                            aw.kv_k_scale,
                            aw.kv_v_scale,
                        )?;
                    } else {
                        self.n35.fp8_gqa_prefill(
                            &self.gpu.compute,
                            self.scratch.qkv.ptr(),
                            self.kv.k[slot].ptr(),
                            self.kv.v[slot].ptr(),
                            self.scratch.attn_out.ptr(),
                            m,
                            start_pos,
                            self.cfg.num_attention_heads,
                            self.cfg.num_key_value_heads,
                            qkv_dim,
                            aw.kv_k_scale,
                            aw.kv_v_scale,
                        )?;
                    }
                    self.n35.fp8_linear_bf16(
                        &self.gpu.compute,
                        self.scratch.attn_out.ptr(),
                        aw.o_proj_w.ptr(),
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        q_dim,
                        aw.o_proj_scale,
                    )?;
                }
                LayerKind::Moe => {
                    // Temporarily borrow weights via raw pointer to call &mut self helper cleanly.
                    let dense_ptr = &self.weights.moe_layers[slot] as *const LatentMoEDenseWeights;
                    // SAFETY: `run_latent_moe_block` never mutates `self.weights`.
                    let dense = unsafe { &*dense_ptr };
                    self.run_latent_moe_block(dense, l as u32, m, self.scratch.x_norm.ptr())?;
                    second_resid_ptr = self.scratch.shared_out.ptr();
                }
            }

            // Fused residual add + optional LiLiCorr tap capture + next layer pre-norm (or norm_f)
            let (tap_ptr, tap_col_off) = if tap_buf_ptr != 0 {
                if let Some(ti) = tap_layers.iter().position(|&tl| tl == l) {
                    (tap_buf_ptr, ti * h)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let next_norm_ptr = if l + 1 < self.cfg.num_layers() {
                self.layer_norm_ptr(l + 1)
            } else {
                self.weights.norm_f.ptr()
            };
            self.n35.resid_add_norm_bf16(
                &self.gpu.compute,
                self.scratch.x_resid.ptr(),
                self.scratch.sub_out.ptr(),
                second_resid_ptr,
                next_norm_ptr,
                self.scratch.x_norm.ptr(),
                tap_ptr,
                m,
                h,
                tap_stride,
                tap_col_off,
                eps,
            )?;
        }

        if capture_taps {
            if let Some(ref mut lc) = self.lilicorr {
                lc.pending_start_pos = start_pos;
                lc.pending_count = m;
            }
        }

        // Save post-norm hidden states for MTP if enabled:
        // when m <= MAX_VERIFY_COLS (decode/verify), save ALL m rows so partial acceptance rolls back cleanly
        // to row `n_keep - 1`; during large prefill chunks, save the last row at index 0.
        if self.weights.mtp.is_some() {
            if m <= MAX_VERIFY_COLS {
                self.gpu.d2d(
                    self.scratch.mtp_h_prev.ptr(),
                    self.scratch.x_norm.ptr(),
                    m * h * 2,
                    &self.gpu.compute,
                )?;
            } else {
                let last_off = ((m - 1) * h * 2) as u64;
                self.gpu.d2d(
                    self.scratch.mtp_h_prev.ptr(),
                    self.scratch.x_norm.ptr() + last_off,
                    h * 2,
                    &self.gpu.compute,
                )?;
            }
            self.last_hidden_ready = true;
        }

        if compute_logits {
            assert!(m <= MAX_VERIFY_COLS);
            self.n35.fp8_lm_head_f32(
                &self.gpu.compute,
                self.scratch.x_norm.ptr(),
                self.weights.lm_head_w.ptr(),
                self.scratch.logits_f32.ptr(),
                m,
                self.cfg.vocab_size,
                h,
                self.weights.lm_head_scale,
            )?;
        }
        Ok(())
    }

    fn layer_norm_ptr(&self, l: usize) -> u64 {
        let slot = self.weights.kind_slot[l];
        match self.cfg.layers[l] {
            LayerKind::Mamba => self.weights.mamba_layers[slot].norm.ptr(),
            LayerKind::Attention => self.weights.attn_layers[slot].norm.ptr(),
            LayerKind::Moe => self.weights.moe_layers[slot].norm.ptr(),
        }
    }

    /// Exact Mamba-2 state rollback after speculative verification when `n_keep < w_cols`.
    /// Replays only `mamba2_conv1d_silu` + `mamba2_ssm_recurrence` on cached `verify_in_proj`.
    fn rollback_mamba2_to_kept(&self, n_keep: usize) -> EResult<()> {
        self.mamba.restore_snapshot(&self.gpu)?;
        for (slot, mw) in self.weights.mamba_layers.iter().enumerate() {
            self.recurrent.mamba2_conv1d_silu(
                &self.gpu.compute,
                self.mamba.verify_in_proj[slot].ptr(),
                mw.conv1d_w.ptr(),
                mw.conv1d_b.ptr(),
                self.mamba.conv[slot].ptr(),
                self.scratch.mamba_xbc.ptr(),
                n_keep,
                self.cfg.mamba_conv_dim(),
                self.cfg.mamba_in_proj_dim(),
                self.cfg.mamba_d_inner(),
            )?;
            self.recurrent.mamba2_ssm_recurrence(
                &self.gpu.compute,
                self.scratch.mamba_xbc.ptr(),
                self.mamba.verify_in_proj[slot].ptr(),
                mw.a_log.ptr(),
                mw.d_skip.ptr(),
                mw.dt_bias.ptr(),
                self.mamba.ssm[slot].ptr(),
                self.scratch.mamba_y.ptr(),
                n_keep,
            )?;
        }
        Ok(())
    }

    /// Flush captured target hidden taps into LiLiCorr DFlash's 5-layer context KV rings.
    fn lilicorr_flush_taps(&mut self, keep_count: usize) -> EResult<()> {
        let Some(ref mut lc) = self.lilicorr else {
            return Ok(());
        };
        let rows = keep_count.min(lc.pending_count);
        if rows == 0 {
            lc.pending_count = 0;
            return Ok(());
        }
        let start_pos = lc.pending_start_pos;
        let c = &lc.weights.cfg;
        let h = c.hidden_size;
        let fc_k = c.target_layer_ids.len() * h;
        let q_dim = c.num_q_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            lc.taps_buf.ptr(),
            lc.weights.fc_codes.ptr(),
            lc.weights.fc_scales.ptr(),
            lc.ctx_fused.ptr(),
            rows,
            h,
            fc_k,
            lc.weights.fc_s2,
            false,
        )?;
        self.attn.rms_norm(
            &self.gpu.compute,
            lc.ctx_fused.ptr(),
            lc.weights.hidden_norm.ptr(),
            lc.ctx_fused.ptr(),
            rows,
            h,
            c.rms_norm_eps,
            false,
        )?;

        for l in 0..c.num_layers {
            let lw = &lc.weights.layers[l];
            self.bf16.linear(
                &self.gpu.compute,
                lw.qkv_proj.ptr(),
                lc.ctx_fused.ptr(),
                lc.ctx_kv_tmp.ptr(),
                rows,
                qkv_dim,
                h,
                false,
            )?;
            let k_ptr = lc.ctx_kv_tmp.ptr() + (q_dim * 2) as u64;
            let v_ptr = lc.ctx_kv_tmp.ptr() + ((q_dim + kv_dim) * 2) as u64;
            // Context K/V slice per row when rows == 1 is contiguous; for rows > 1 handle per row cleanly.
            for r in 0..rows {
                let row_off = (r * qkv_dim * 2) as u64;
                self.attn.dflash2_ctx_kv_store(
                    &self.gpu.compute,
                    k_ptr + row_off,
                    v_ptr + row_off,
                    lw.k_norm.ptr(),
                    lc.ctx_k[l].ptr(),
                    lc.ctx_v[l].ptr(),
                    1,
                    start_pos + r,
                    c.num_kv_heads,
                    LILICORR_RING_CAP,
                    c.rms_norm_eps,
                    c.rope_theta,
                )?;
            }
        }
        lc.pending_count = 0;
        Ok(())
    }

    /// Generate `draft_k` (up to 7) draft tokens in 1 forward pass via `LiLiCorr` DFlash (0 MoE fetches!).
    fn lilicorr_draft(
        &mut self,
        anchor_tok: u32,
        frontier: usize,
        draft_k: usize,
        sample_cfg: SampleConfig,
    ) -> EResult<SmallVec<[u32; 8]>> {
        let Some(ref lc) = self.lilicorr else {
            return Ok(SmallVec::new());
        };
        let c = &lc.weights.cfg;
        let k = draft_k.min(c.draft_tokens());
        let w = 1 + k; // [anchor, mask, mask, ...]
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_dim = c.num_q_heads * c.head_dim;
        let kv_dim = c.num_kv_heads * c.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let conv_d_dim = 4 * (h / c.conv_group_size);

        let mut block_ids = SmallVec::<[u32; 8]>::new();
        block_ids.push(anchor_tok);
        for _ in 0..k {
            block_ids.push(c.mask_token_id);
        }
        let emb_bytes = w * h * 2;
        lookup_embeddings_cpu(
            &block_ids,
            &self.weights.embeddings_bf16,
            h,
            &mut self.scratch.host_emb_bytes[..emb_bytes],
        );
        self.gpu.h2d(
            lc.blk_x.ptr(),
            &self.scratch.host_emb_bytes[..emb_bytes],
            &self.gpu.compute,
        )?;

        for l in 0..c.num_layers {
            let lw = &lc.weights.layers[l];
            self.attn.rms_norm(
                &self.gpu.compute,
                lc.blk_x.ptr(),
                lw.in_norm.ptr(),
                lc.blk_norm.ptr(),
                w,
                h,
                c.rms_norm_eps,
                false,
            )?;

            // Dynamic grouped attention conv (side 0)
            self.bf16.linear(
                &self.gpu.compute,
                lw.attn_conv_proj.ptr(),
                lc.blk_norm.ptr(),
                lc.blk_conv_d.ptr(),
                w,
                conv_d_dim,
                h,
                false,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                lc.blk_norm.ptr(),
                lc.blk_conv_d.ptr(),
                lw.attn_conv_base.ptr(),
                0,
                lc.blk_conv_y.ptr(),
                w,
                h,
                c.conv_group_size,
                0,
            )?;

            // QKV projection (BF16) -> QK norm + NEOX RoPE -> non-causal SWA
            self.bf16.linear(
                &self.gpu.compute,
                lw.qkv_proj.ptr(),
                lc.blk_conv_y.ptr(),
                lc.blk_qkv.ptr(),
                w,
                qkv_dim,
                h,
                false,
            )?;
            self.attn.qk_prep_kv_store(
                &self.gpu.compute,
                lc.blk_qkv.ptr(),
                lw.q_norm.ptr(),
                lw.k_norm.ptr(),
                lc.blk_q.ptr(),
                lc.blk_k.ptr(),
                lc.blk_v.ptr(),
                w,
                frontier,
                c.num_q_heads,
                c.num_kv_heads,
                qkv_dim,
                1.0,
                c.rms_norm_eps,
                c.rope_theta,
                -1, // ring_cap < 0 => exact slot = row (0..w, zero OOB & exact ordering!)
                false,
            )?;
            self.attn.dflash2_noncausal_swa(
                &self.gpu.compute,
                lc.blk_q.ptr(),
                lc.blk_k.ptr(),
                lc.blk_v.ptr(),
                lc.ctx_k[l].ptr(),
                lc.ctx_v[l].ptr(),
                lc.blk_attn.ptr(),
                w,
                frontier,
                c.num_q_heads,
                c.num_kv_heads,
                c.sliding_window,
                LILICORR_RING_CAP,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.o_proj.ptr(),
                lc.blk_attn.ptr(),
                lc.blk_sub.ptr(),
                w,
                h,
                q_dim,
                false,
            )?;
            // Dynamic conv side 1 + residual add into blk_x
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                lc.blk_sub.ptr(),
                lc.blk_conv_d.ptr(),
                lw.attn_conv_base.ptr(),
                lc.blk_x.ptr(),
                lc.blk_x.ptr(),
                w,
                h,
                c.conv_group_size,
                1,
            )?;

            // MLP block: post_norm -> mlp_conv side 0 -> NVFP4 SwiGLU -> mlp_conv side 1 + resid
            self.attn.rms_norm(
                &self.gpu.compute,
                lc.blk_x.ptr(),
                lw.post_norm.ptr(),
                lc.blk_norm.ptr(),
                w,
                h,
                c.rms_norm_eps,
                false,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.mlp_conv_proj.ptr(),
                lc.blk_norm.ptr(),
                lc.blk_conv_d.ptr(),
                w,
                conv_d_dim,
                h,
                false,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                lc.blk_norm.ptr(),
                lc.blk_conv_d.ptr(),
                lw.mlp_conv_base.ptr(),
                0,
                lc.blk_conv_y.ptr(),
                w,
                h,
                c.conv_group_size,
                0,
            )?;
            // Independent NVFP4 gate_proj & up_proj preserving each tensor's exact weight_scale_2!
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                lc.blk_conv_y.ptr(),
                lw.mlp_gate_codes.ptr(),
                lw.mlp_gate_scales.ptr(),
                lc.blk_mid.ptr(),
                w,
                f,
                h,
                lw.mlp_gate_s2,
                true,
            )?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                lc.blk_conv_y.ptr(),
                lw.mlp_up_codes.ptr(),
                lw.mlp_up_scales.ptr(),
                lc.blk_gu.ptr(),
                w,
                f,
                h,
                lw.mlp_up_s2,
                true,
            )?;
            // Pack [gate_r(f), up_r(f)] per row into lc.blk_gu [w, 2*f] (reverse order avoids overwrite!)
            for r in (0..w).rev() {
                self.gpu.d2d(
                    lc.blk_gu.ptr() + ((r * 2 * f + f) * 2) as u64,
                    lc.blk_gu.ptr() + ((r * f) * 2) as u64,
                    f * 2,
                    &self.gpu.compute,
                )?;
                self.gpu.d2d(
                    lc.blk_gu.ptr() + ((r * 2 * f) * 2) as u64,
                    lc.blk_mid.ptr() + ((r * f) * 2) as u64,
                    f * 2,
                    &self.gpu.compute,
                )?;
            }
            self.attn
                .swiglu_bf16(&self.gpu.compute, lc.blk_gu.ptr(), lc.blk_mid.ptr(), w, f)?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                lc.blk_mid.ptr(),
                lw.mlp_down_codes.ptr(),
                lw.mlp_down_scales.ptr(),
                lc.blk_sub.ptr(),
                w,
                h,
                f,
                lw.mlp_down_s2,
                true,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                lc.blk_sub.ptr(),
                lc.blk_conv_d.ptr(),
                lw.mlp_conv_base.ptr(),
                lc.blk_x.ptr(),
                lc.blk_x.ptr(),
                w,
                h,
                c.conv_group_size,
                1,
            )?;
        }

        // Final norm + NVFP4 lm_head on draft columns `1..w` (k rows!)
        let draft_h_ptr = lc.blk_x.ptr() + (h * 2) as u64;
        self.attn.rms_norm(
            &self.gpu.compute,
            draft_h_ptr,
            lc.weights.norm.ptr(),
            lc.blk_norm.ptr(),
            k,
            h,
            c.rms_norm_eps,
            false,
        )?;
        self.nvfp4.lm_head_w4a16(
            &self.gpu.compute,
            lc.blk_norm.ptr(),
            lc.weights.lm_head_codes.ptr(),
            lc.weights.lm_head_scales.ptr(),
            lc.raw_logits.ptr(),
            k,
            c.vocab_size,
            h,
            lc.weights.lm_head_s2,
            1.0,
            0.0,
            true,
        )?;
        self.n35.lilicorr_topk8(
            &self.gpu.compute,
            lc.raw_logits.ptr(),
            lc.cand_ids.ptr(),
            lc.cand_vals.ptr(),
            k,
            c.vocab_size,
            c.vocab_size,
        )?;

        // Optional 2-layer candidate-lattice correlation head (`lilicorr.*`)
        let corr_ptr = if let Some(ref head) = lc.weights.corr_head {
            let ld = c.lilicorr_hidden_size;
            let l_nodes = k * c.lilicorr_topk;
            self.bf16.linear(
                &self.gpu.compute,
                head.hidden_proj.ptr(),
                lc.blk_norm.ptr(),
                lc.lc_hproj.ptr(),
                k,
                ld,
                h,
                false,
            )?;
            self.n35.lilicorr_build_lattice(
                &self.gpu.compute,
                lc.lc_hproj.ptr(),
                head.tok_embed.as_ref().map_or(0, DeviceBuf::ptr),
                lc.cand_ids.ptr(),
                lc.lc_lat_a.ptr(),
                k,
                c.lilicorr_topk,
                ld,
            )?;
            for hl in &head.layers {
                self.attn.rms_norm(
                    &self.gpu.compute,
                    lc.lc_lat_a.ptr(),
                    hl.in_norm.ptr(),
                    lc.lc_lat_b.ptr(),
                    l_nodes,
                    ld,
                    c.rms_norm_eps,
                    false,
                )?;
                self.bf16.linear(
                    &self.gpu.compute,
                    hl.qkv_proj.ptr(),
                    lc.lc_lat_b.ptr(),
                    lc.lc_qkv.ptr(),
                    l_nodes,
                    3 * ld,
                    ld,
                    false,
                )?;
                self.n35.lilicorr_lattice_attn(
                    &self.gpu.compute,
                    lc.lc_qkv.ptr(),
                    lc.lc_attn.ptr(),
                    l_nodes,
                    c.lilicorr_num_heads,
                )?;
                self.bf16.linear(
                    &self.gpu.compute,
                    hl.o_proj.ptr(),
                    lc.lc_attn.ptr(),
                    lc.lc_lat_b.ptr(),
                    l_nodes,
                    ld,
                    ld,
                    false,
                )?;
                self.attn.add_inplace_bf16(
                    &self.gpu.compute,
                    lc.lc_lat_a.ptr(),
                    lc.lc_lat_b.ptr(),
                    l_nodes * ld,
                )?;
                self.attn.rms_norm(
                    &self.gpu.compute,
                    lc.lc_lat_a.ptr(),
                    hl.post_norm.ptr(),
                    lc.lc_lat_b.ptr(),
                    l_nodes,
                    ld,
                    c.rms_norm_eps,
                    false,
                )?;
                self.bf16.linear(
                    &self.gpu.compute,
                    hl.mlp_gu.ptr(),
                    lc.lc_lat_b.ptr(),
                    lc.lc_mlp_gu.ptr(),
                    l_nodes,
                    2 * hl.mlp_inter,
                    ld,
                    false,
                )?;
                self.attn.swiglu_bf16(
                    &self.gpu.compute,
                    lc.lc_mlp_gu.ptr(),
                    lc.lc_mlp_mid.ptr(),
                    l_nodes,
                    hl.mlp_inter,
                )?;
                self.bf16.linear(
                    &self.gpu.compute,
                    hl.mlp_down.ptr(),
                    lc.lc_mlp_mid.ptr(),
                    lc.lc_lat_b.ptr(),
                    l_nodes,
                    ld,
                    hl.mlp_inter,
                    false,
                )?;
                self.attn.add_inplace_bf16(
                    &self.gpu.compute,
                    lc.lc_lat_a.ptr(),
                    lc.lc_lat_b.ptr(),
                    l_nodes * ld,
                )?;
            }
            self.attn.rms_norm(
                &self.gpu.compute,
                lc.lc_lat_a.ptr(),
                head.norm.ptr(),
                lc.lc_lat_b.ptr(),
                l_nodes,
                ld,
                c.rms_norm_eps,
                false,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                head.out_proj.ptr(),
                lc.lc_lat_b.ptr(),
                lc.lc_corr.ptr(),
                l_nodes,
                1,
                ld,
                true,
            )?;
            lc.lc_corr.ptr()
        } else {
            0
        };

        self.n35.lilicorr_walk(
            &self.gpu.compute,
            lc.cand_ids.ptr(),
            lc.cand_vals.ptr(),
            corr_ptr,
            lc.out_drafts.ptr(),
            k,
            c.lilicorr_topk,
            c.lilicorr_logit_scale,
            frontier as u64,
            sample_cfg.temperature,
            sample_cfg.seed,
        )?;

        let mut host_drafts = [0u32; MAX_VERIFY_COLS];
        unsafe {
            let dst = std::slice::from_raw_parts_mut(host_drafts.as_mut_ptr().cast(), k * 4);
            self.gpu.d2h(dst, lc.out_drafts.ptr(), &self.gpu.compute)?;
        }
        self.gpu.compute.synchronize()?;
        Ok(host_drafts[..k].iter().copied().collect())
    }

    /// Populate MTP L0 calibrated FP8 KV cache (`mtp_k`/`mtp_v`) for committed positions
    /// `start_pos..start_pos + tokens.len()` using post-norm backbone hidden states at `h_rows_ptr`.
    fn mtp_populate_kv(
        &mut self,
        tokens: &[u32],
        h_rows_ptr: u64,
        start_pos: usize,
    ) -> EResult<()> {
        let Some(ref mtp) = self.weights.mtp else {
            return Ok(());
        };
        let (Some(ref mtp_k), Some(ref mtp_v)) = (&self.kv.mtp_k, &self.kv.mtp_v) else {
            return Ok(());
        };
        if tokens.is_empty() {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.layer_norm_epsilon;
        let qkv_dim = self.cfg.qkv_proj_dim();
        let mtp_k_ptr = mtp_k.ptr();
        let mtp_v_ptr = mtp_v.ptr();

        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(MAX_VERIFY_COLS);
            lookup_embeddings_cpu(
                &tokens[off..off + chunk],
                &self.weights.embeddings_bf16,
                h,
                &mut self.scratch.host_emb_bytes[..chunk * h * 2],
            );
            self.gpu.h2d(
                self.scratch.mtp_embed.ptr(),
                &self.scratch.host_emb_bytes[..chunk * h * 2],
                &self.gpu.compute,
            )?;
            let h_chunk_ptr = h_rows_ptr + (off * h * 2) as u64;
            self.n35.mtp_embed_concat_norm(
                &self.gpu.compute,
                self.scratch.mtp_embed.ptr(),
                h_chunk_ptr,
                mtp.l0_enorm.ptr(),
                mtp.l0_hnorm.ptr(),
                self.scratch.mtp_concat.ptr(),
                chunk,
                h,
                eps,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                mtp.l0_eh_proj.ptr(),
                self.scratch.mtp_concat.ptr(),
                self.scratch.x_resid.ptr(),
                chunk,
                h,
                2 * h,
                false,
            )?;
            self.attn.rms_norm(
                &self.gpu.compute,
                self.scratch.x_resid.ptr(),
                mtp.l0_norm.ptr(),
                self.scratch.sub_out.ptr(),
                chunk,
                h,
                eps,
                false,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                mtp.l0_qkv_proj.ptr(),
                self.scratch.sub_out.ptr(),
                self.scratch.qkv.ptr(),
                chunk,
                qkv_dim,
                h,
                false,
            )?;
            self.n35.nope_fp8_kv_store(
                &self.gpu.compute,
                self.scratch.qkv.ptr(),
                mtp_k_ptr,
                mtp_v_ptr,
                chunk,
                start_pos + off,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                qkv_dim,
                mtp.l0_kv_k_scale,
                mtp.l0_kv_v_scale,
            )?;
            off += chunk;
        }
        Ok(())
    }

    /// Generate `draft_k` recursive draft tokens using built-in 2-layer MTP (`L0 Attn -> L1 LatentMoE`).
    fn mtp_draft_recursive(
        &mut self,
        anchor_tok: u32,
        frontier: usize,
        draft_k: usize,
        sample_cfg: SampleConfig,
    ) -> EResult<SmallVec<[u32; 8]>> {
        if self.weights.mtp.is_none() || !self.last_hidden_ready {
            return Ok(SmallVec::new());
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.layer_norm_epsilon;
        let qkv_dim = self.cfg.qkv_proj_dim();
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;

        let mut drafts = SmallVec::<[u32; 8]>::new();
        let mut cur_tok = anchor_tok;

        for step in 0..draft_k {
            let pos = frontier + step;
            let mtp_ptr = self.weights.mtp.as_ref().unwrap() as *const crate::weights::MtpWeights;
            // SAFETY: `self.weights` is immutable during inference.
            let mtp = unsafe { &*mtp_ptr };

            // 1. Lookup cur_tok embedding -> [enorm(e); hnorm(h_prev)] -> eh_proj
            lookup_embeddings_cpu(
                &[cur_tok],
                &self.weights.embeddings_bf16,
                h,
                &mut self.scratch.host_emb_bytes[..h * 2],
            );
            self.gpu.h2d(
                self.scratch.mtp_embed.ptr(),
                &self.scratch.host_emb_bytes[..h * 2],
                &self.gpu.compute,
            )?;
            self.n35.mtp_embed_concat_norm(
                &self.gpu.compute,
                self.scratch.mtp_embed.ptr(),
                self.scratch.mtp_h_prev.ptr(),
                mtp.l0_enorm.ptr(),
                mtp.l0_hnorm.ptr(),
                self.scratch.mtp_concat.ptr(),
                1,
                h,
                eps,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                mtp.l0_eh_proj.ptr(),
                self.scratch.mtp_concat.ptr(),
                self.scratch.x_resid.ptr(),
                1,
                h,
                2 * h,
                false,
            )?;

            // 2. MTP L0: BF16 NoPE GQA Attention with calibrated FP8 KV cache
            self.attn.rms_norm(
                &self.gpu.compute,
                self.scratch.x_resid.ptr(),
                mtp.l0_norm.ptr(),
                self.scratch.x_norm.ptr(),
                1,
                h,
                eps,
                false,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                mtp.l0_qkv_proj.ptr(),
                self.scratch.x_norm.ptr(),
                self.scratch.qkv.ptr(),
                1,
                qkv_dim,
                h,
                false,
            )?;
            let mtp_k = self.kv.mtp_k.as_ref().unwrap().ptr();
            let mtp_v = self.kv.mtp_v.as_ref().unwrap().ptr();
            self.n35.nope_fp8_kv_store(
                &self.gpu.compute,
                self.scratch.qkv.ptr(),
                mtp_k,
                mtp_v,
                1,
                pos,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                qkv_dim,
                mtp.l0_kv_k_scale,
                mtp.l0_kv_v_scale,
            )?;
            let splits = if pos < 128 { 1 } else { 4 };
            self.n35.fp8_gqa_decode_split_merge(
                &self.gpu.compute,
                self.scratch.qkv.ptr(),
                mtp_k,
                mtp_v,
                self.scratch.part_out.ptr(),
                self.scratch.part_m.ptr(),
                self.scratch.part_l.ptr(),
                self.scratch.attn_out.ptr(),
                1,
                pos,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                qkv_dim,
                splits,
                mtp.l0_kv_k_scale,
                mtp.l0_kv_v_scale,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                mtp.l0_o_proj.ptr(),
                self.scratch.attn_out.ptr(),
                self.scratch.sub_out.ptr(),
                1,
                h,
                q_dim,
                false,
            )?;
            self.n35.resid_add_norm_bf16(
                &self.gpu.compute,
                self.scratch.x_resid.ptr(),
                self.scratch.sub_out.ptr(),
                0,
                mtp.l1_moe_dense.norm.ptr(),
                self.scratch.x_norm.ptr(),
                0,
                1,
                h,
                0,
                0,
                eps,
            )?;

            // 3. MTP L1: LatentMoE + final_layernorm
            self.run_latent_moe_block(&mtp.l1_moe_dense, MTP_MOE_RAW_LAYER_IDX, 1, self.scratch.x_norm.ptr())?;
            self.n35.resid_add_norm_bf16(
                &self.gpu.compute,
                self.scratch.x_resid.ptr(),
                self.scratch.sub_out.ptr(),
                self.scratch.shared_out.ptr(),
                mtp.l1_final_layernorm.ptr(),
                self.scratch.x_norm.ptr(),
                0,
                1,
                h,
                0,
                0,
                eps,
            )?;

            // Feed normalized hidden back into mtp_h_prev for next recursive draft step!
            self.gpu.d2d(
                self.scratch.mtp_h_prev.ptr(),
                self.scratch.x_norm.ptr(),
                h * 2,
                &self.gpu.compute,
            )?;

            // 4. Shared target FP8 lm_head -> sample draft token with Shared-Gumbel
            self.n35.fp8_lm_head_f32(
                &self.gpu.compute,
                self.scratch.x_norm.ptr(),
                self.weights.lm_head_w.ptr(),
                self.scratch.logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                self.weights.lm_head_scale,
            )?;
            let v_bytes = self.cfg.vocab_size * 4;
            unsafe {
                let dst = std::slice::from_raw_parts_mut(
                    self.scratch.host_logits_f32.as_mut_ptr().cast(),
                    v_bytes,
                );
                self.gpu
                    .d2h(dst, self.scratch.logits_f32.ptr(), &self.gpu.compute)?;
            }
            self.gpu.compute.synchronize()?;
            let next_tok = sample_shared_gumbel(
                &self.scratch.host_logits_f32[..self.cfg.vocab_size],
                pos as u64,
                sample_cfg,
            );
            drafts.push(next_tok);
            cur_tok = next_tok;
            if self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
        }
        Ok(drafts)
    }

    fn read_host_logits(&mut self, rows: usize) -> EResult<()> {
        let bytes = rows * self.cfg.vocab_size * 4;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(
                self.scratch.host_logits_f32.as_mut_ptr().cast(),
                bytes,
            );
            self.gpu
                .d2h(dst, self.scratch.logits_f32.ptr(), &self.gpu.compute)?;
        }
        self.gpu.compute.synchronize()?;
        Ok(())
    }

    fn prefill_prompt_internal(&mut self, prompt_ids: &[u32], need_last_logits: bool) -> EResult<usize> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() > self.max_ctx {
            return Err(format!(
                "prompt length {} exceeds max_ctx {}",
                prompt_ids.len(),
                self.max_ctx
            )
            .into());
        }

        // Prefix reuse check (exact match required for Mamba-2 recurrent state!)
        let common = self
            .cached_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let cached = if common == self.cached_tokens.len() && common < prompt_ids.len() {
            common
        } else {
            self.reset_state()?;
            0
        };

        let capture_taps = self.lilicorr.is_some();
        let mut pos = cached;
        let total = prompt_ids.len();

        while pos < total {
            let rem = total - pos;
            let is_last = rem <= PREFILL_CHUNK;
            let take = if is_last && need_last_logits && rem > 1 {
                rem - 1
            } else {
                rem.min(PREFILL_CHUNK)
            };
            let compute_logits = is_last && need_last_logits && take == 1 && pos + take == total;
            self.forward_backbone(
                &prompt_ids[pos..pos + take],
                pos,
                compute_logits,
                false,
                capture_taps,
            )?;
            if capture_taps {
                self.lilicorr_flush_taps(take)?;
            }
            if self.weights.mtp.is_some() {
                let h_ptr = self.scratch.x_norm.ptr();
                self.mtp_populate_kv(&prompt_ids[pos..pos + take], h_ptr, pos)?;
            }
            self.cached_tokens.extend_from_slice(&prompt_ids[pos..pos + take]);
            pos += take;
        }
        Ok(cached)
    }

    /// Reference token-by-token (`m=1`) prefill logits for `verify-prefill` agreement check.
    pub fn prefill_logits_sequential(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.gpu.make_current()?;
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        self.reset_state()?;
        let n = prompt_ids.len();
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            let need = pos + 1 == n;
            self.forward_backbone(&[tok], pos, need, false, false)?;
            self.cached_tokens.push(tok);
        }
        self.read_host_logits(1)?;
        Ok(self.scratch.host_logits_f32[..self.cfg.vocab_size].to_vec())
    }

    pub fn expert_store_slots(&self) -> (usize, usize) {
        (self.store.vram_slots(), self.store.ram_slots())
    }

    /// Run one LiLiCorr DFlash draft right after `prefill_logits` for parity probing.
    pub fn lilicorr_draft_probe(&mut self, next_tok: u32, k: usize) -> EResult<Vec<u32>> {
        self.gpu.make_current()?;
        let frontier = self.cached_tokens.len();
        let scfg = SampleConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        };
        let v = self.lilicorr_draft(next_tok, frontier, k, scfg)?;
        Ok(v.into_vec())
    }
}

// SAFETY: `Nemotron35Runner` is exclusively owned (or guarded by `Mutex<dyn ModelRunner>`)
// and calls `self.gpu.make_current()` at every public entry point.
unsafe impl Send for Nemotron35Runner {}

impl ModelRunner for Nemotron35Runner {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context(&self) -> usize {
        self.max_ctx
    }

    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        self.gpu.make_current()?;
        self.prefill_prompt_internal(prompt_ids, false)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.gpu.make_current()?;
        self.prefill_prompt_internal(prompt_ids, true)?;
        self.read_host_logits(1)?;
        Ok(self.scratch.host_logits_f32[..self.cfg.vocab_size].to_vec())
    }

    fn generate_stream_summary(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary> {
        let _affinity = InferenceAffinity::enter();
        self.gpu.make_current()?;

        let t0 = Instant::now();
        let cached_tokens = self.prefill_prompt_internal(prompt_ids, true)?;
        self.read_host_logits(1)?;
        let prefill_secs = t0.elapsed().as_secs_f64();

        let sample_cfg = SampleConfig {
            temperature: opts.temperature,
            top_k: 0,
            top_p: opts.top_p,
            min_p: 0.0,
            seed: opts.seed,
        };

        let active_spec = match opts.use_mtp {
            Some(false) => SpecMode::None,
            _ => self.spec_mode,
        };
        let used_spec = !matches!(active_spec, SpecMode::None);

        let mut generated = Vec::with_capacity(opts.max_tokens);
        let mut full_text = String::new();
        let mut finish = GenFinish::Length;
        let t_decode = Instant::now();

        let v = self.cfg.vocab_size;
        let mut cur_tok = sample_shared_gumbel(
            &self.scratch.host_logits_f32[..v],
            self.cached_tokens.len() as u64,
            sample_cfg,
        );

        let eos_ids = self.cfg.eos_token_ids.clone();
        let tok_ref = Arc::clone(&self.tokenizer);
        let mut emit = |tok: u32,
                        generated: &mut Vec<u32>,
                        full_text: &mut String,
                        finish: &mut GenFinish|
         -> EResult<bool> {
            if eos_ids.contains(&tok) {
                *finish = GenFinish::Stop;
                return Ok(false);
            }
            generated.push(tok);
            let piece = tok_ref.decode(&[tok], true)?;
            full_text.push_str(&piece);
            if !on_token(&GeneratedToken { id: tok, text: piece }) {
                *finish = GenFinish::Cancelled;
                return Ok(false);
            }
            if generated.len() >= opts.max_tokens {
                *finish = GenFinish::Length;
                return Ok(false);
            }
            Ok(true)
        };

        if opts.max_tokens == 0 {
            return Ok(GenerationSummary {
                tokens: generated,
                text: full_text,
                prompt_tokens: prompt_ids.len(),
                cached_tokens,
                decode_tokens: 0,
                prefill_secs,
                decode_secs: 0.0,
                used_spec,
                finish: GenFinish::Length,
            });
        }

        if !emit(cur_tok, &mut generated, &mut full_text, &mut finish)? {
            let decode_tokens = generated.len();
            return Ok(GenerationSummary {
                tokens: generated,
                text: full_text,
                prompt_tokens: prompt_ids.len(),
                cached_tokens,
                decode_tokens,
                prefill_secs,
                decode_secs: t_decode.elapsed().as_secs_f64(),
                used_spec,
                finish,
            });
        }

        while generated.len() < opts.max_tokens && self.cached_tokens.len() + 1 < self.max_ctx {
            let frontier = self.cached_tokens.len();
            let room = (opts.max_tokens - generated.len()).min(self.max_ctx - frontier - 1);

            match active_spec {
                SpecMode::None => {
                    self.forward_backbone(&[cur_tok], frontier, true, false, false)?;
                    self.cached_tokens.push(cur_tok);
                    self.read_host_logits(1)?;
                    cur_tok = sample_shared_gumbel(
                        &self.scratch.host_logits_f32[..v],
                        self.cached_tokens.len() as u64,
                        sample_cfg,
                    );
                    if !emit(cur_tok, &mut generated, &mut full_text, &mut finish)? {
                        break;
                    }
                }
                SpecMode::Mtp { draft_k } | SpecMode::LiLiCorr { draft_k } => {
                    let k = draft_k.min(room).min(MAX_VERIFY_COLS - 1);
                    let drafts = match active_spec {
                        SpecMode::LiLiCorr { .. } => {
                            self.lilicorr_draft(cur_tok, frontier, k, sample_cfg)?
                        }
                        SpecMode::Mtp { .. } => {
                            self.mtp_draft_recursive(cur_tok, frontier, k, sample_cfg)?
                        }
                        SpecMode::None => SmallVec::new(),
                    };

                    let mut verify_ids = SmallVec::<[u32; MAX_VERIFY_COLS]>::new();
                    verify_ids.push(cur_tok);
                    verify_ids.extend(drafts.iter().copied());
                    let w = verify_ids.len();

                    // Snapshot Mamba-2 state before speculative verify
                    self.mamba.snapshot(&self.gpu)?;
                    let capture_taps = matches!(active_spec, SpecMode::LiLiCorr { .. });
                    self.forward_backbone(&verify_ids, frontier, true, true, capture_taps)?;
                    self.read_host_logits(w)?;

                    // Lossless Shared-Gumbel verification across all w columns
                    let mut accepted = 0usize;
                    let mut bonus_tok = 0u32;
                    for col in 0..w {
                        let target_tok = sample_shared_gumbel(
                            &self.scratch.host_logits_f32[col * v..(col + 1) * v],
                            (frontier + col + 1) as u64,
                            sample_cfg,
                        );
                        bonus_tok = target_tok;
                        if col < drafts.len() && target_tok == drafts[col] {
                            accepted += 1;
                        } else {
                            break;
                        }
                    }

                    let n_keep = 1 + accepted;
                    if n_keep < w {
                        self.rollback_mamba2_to_kept(n_keep)?;
                    }
                    if capture_taps {
                        self.lilicorr_flush_taps(n_keep)?;
                    }
                    if matches!(active_spec, SpecMode::Mtp { .. }) {
                        // Populate MTP L0 FP8 KV cache for all committed tokens & roll back mtp_h_prev[0] to row `n_keep - 1`!
                        let h_buf = self.scratch.mtp_h_prev.ptr();
                        self.mtp_populate_kv(&verify_ids[..n_keep], h_buf, frontier)?;
                        if n_keep > 1 {
                            let h_bytes = self.cfg.hidden_size * 2;
                            self.gpu.d2d(
                                h_buf,
                                h_buf + ((n_keep - 1) * h_bytes) as u64,
                                h_bytes,
                                &self.gpu.compute,
                            )?;
                        }
                    }
                    self.cached_tokens
                        .extend_from_slice(&verify_ids[..n_keep]);

                    // Emit accepted drafts + bonus token
                    let mut keep_going = true;
                    for &dtok in &drafts[..accepted] {
                        if !emit(dtok, &mut generated, &mut full_text, &mut finish)? {
                            keep_going = false;
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }
                    cur_tok = bonus_tok;
                    if !emit(cur_tok, &mut generated, &mut full_text, &mut finish)? {
                        break;
                    }
                }
            }
        }

        let decode_tokens = generated.len();
        Ok(GenerationSummary {
            tokens: generated,
            text: full_text,
            prompt_tokens: prompt_ids.len(),
            cached_tokens,
            decode_tokens,
            prefill_secs,
            decode_secs: t_decode.elapsed().as_secs_f64(),
            used_spec,
            finish,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_embedding_lookup_packs_bf16_le_correctly() {
        let h = 4;
        let emb: Vec<u16> = vec![
            0x3f80, 0x4000, 0x4040, 0x4080, // tok 0
            0xbf80, 0xc000, 0xc040, 0xc080, // tok 1
            0x0000, 0x3f00, 0x40a0, 0x4100, // tok 2
        ];
        let mut out = vec![0u8; 2 * h * 2];
        lookup_embeddings_cpu(&[2, 0], &emb, h, &mut out);
        let decoded: Vec<u16> = out
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            decoded,
            vec![0x0000, 0x3f00, 0x40a0, 0x4100, 0x3f80, 0x4000, 0x4040, 0x4080]
        );
    }

    #[test]
    fn runner_config_defaults_are_sane() {
        let cfg = Nemotron35RunnerConfig::from_dir("/tmp/nonexistent_n35_dir", 32768);
        assert_eq!(cfg.ctx, 32768);
        assert_eq!(cfg.spec_mode, SpecMode::Mtp { draft_k: 3 });
        assert!(!cfg.dynamic_topk.enabled);
        assert_eq!(cfg.dynamic_topk.effective_min_k(22), 22);
        assert!((cfg.dynamic_topk.effective_threshold() - 1.0).abs() < 1e-6);
    }
}
