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
    apply_nvme_aware_dynamic_topk, execute_latent_expert_cpu_f32_with_scratch,
    pack_nemotron35_rpk2, CpuExpertScratch, ExpertLoc, LatentMoeStore, LatentMoeStoreConfig,
    EXPERT_RECORD_BYTES, LATENT_DIM, MOE_INTERMEDIATE, MTP_MOE_RAW_LAYER_IDX,
};
use crate::kernels::{GroupedTileDesc, Nemotron35Kernels};
use crate::weights::{
    LatentMoEDenseWeights, LiLiCorrWeights, Nemotron35DenseWeights,
};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, Stream};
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
const WAVE_INTER_SLOTS: usize = 2048; // 2048 * 2688 * 2 B = 10.5 MiB grouped MoE intermediate buffer
const WAVE_MAX_TILES: usize = 512;
const GQA_DECODE_SPLITS: usize = 16;
const LILICORR_RING_CAP: usize = 8192;
const LILICORR_MAX_TAPS: usize = 5;

/// One expert entry in a grouped GPU wave: `(pool_slot, up_s2, down_s2, &[(tok, route_weight)])`.
type GroupedWaveItem<'a> = (i32, f32, f32, &'a [(usize, f32)]);

#[inline]
fn n35_prof_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NEMOTRON35_PROF")
            .ok()
            .is_some_and(|v| v != "0" && !v.is_empty())
    })
}

fn use_w4a16_moe_prefill() -> bool {
    std::env::var("NEMOTRON35_MOE_W4A16")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[inline]
fn use_scalar_fp8_prefill() -> bool {
    std::env::var("NEMOTRON35_SCALAR_FP8")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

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
            SpecMode::LiLiCorr { draft_k: 5 }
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
    // FP8 QMMA dynamic activation quant scratch ([PREFILL_CHUNK, 8192] = 4 MiB)
    fp8_x: DeviceBuf,
    fp8_x_scale: DeviceBuf,
    // Grouped LatentMoE (OMMA.SF + W4A16 + Multi-token Decode) scratch
    x_lat_fp4: DeviceBuf,         // [PREFILL_CHUNK, 512] U8
    x_lat_scales: DeviceBuf,      // [PREFILL_CHUNK, 64] U8
    x_lat_inv_dx: DeviceBuf,      // [PREFILL_CHUNK] F32
    wave_tiles_up: DeviceBuf,     // [WAVE_MAX_TILES] GroupedTileDesc
    wave_tiles_dn: DeviceBuf,     // [WAVE_MAX_TILES] GroupedTileDesc
    wave_flat_tok: DeviceBuf,     // [WAVE_INTER_SLOTS] i32
    wave_flat_w: DeviceBuf,       // [WAVE_INTER_SLOTS] f32
    wave_inter: DeviceBuf,        // [WAVE_INTER_SLOTS, 2688] BF16 (10.5 MiB)
    wave_inter_fp4: DeviceBuf,    // [WAVE_INTER_SLOTS, 1344] U8 (2.6 MiB)
    wave_inter_scales: DeviceBuf, // [WAVE_INTER_SLOTS, 168] U8 (0.33 MiB)
    wave_inter_inv_dx: DeviceBuf, // [WAVE_INTER_SLOTS] F32
    // Double-buffered PCIe Gen5 staging pool for RAM-resident experts (`16 * 3.096 MB = 47.25 MiB`)
    stage_experts: DeviceBuf,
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
        let max_fp8_k = cfg.mamba_d_inner().max(h); // 8192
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
            fp8_x: DeviceBuf::alloc(t * max_fp8_k)?,
            fp8_x_scale: DeviceBuf::alloc(t * 4)?,
            x_lat_fp4: DeviceBuf::alloc(t * (LATENT_DIM / 2))?,
            x_lat_scales: DeviceBuf::alloc(t * (LATENT_DIM / 16))?,
            x_lat_inv_dx: DeviceBuf::alloc(t * 4)?,
            wave_tiles_up: DeviceBuf::alloc(WAVE_MAX_TILES * std::mem::size_of::<GroupedTileDesc>())?,
            wave_tiles_dn: DeviceBuf::alloc(WAVE_MAX_TILES * std::mem::size_of::<GroupedTileDesc>())?,
            wave_flat_tok: DeviceBuf::alloc(WAVE_INTER_SLOTS * 4)?,
            wave_flat_w: DeviceBuf::alloc(WAVE_INTER_SLOTS * 4)?,
            wave_inter: DeviceBuf::alloc(WAVE_INTER_SLOTS * MOE_INTERMEDIATE * 2)?,
            wave_inter_fp4: DeviceBuf::alloc(WAVE_INTER_SLOTS * (MOE_INTERMEDIATE / 2))?,
            wave_inter_scales: DeviceBuf::alloc(WAVE_INTER_SLOTS * (MOE_INTERMEDIATE / 16))?,
            wave_inter_inv_dx: DeviceBuf::alloc(WAVE_INTER_SLOTS * 4)?,
            stage_experts: DeviceBuf::alloc(STAGE_EXPERT_SLOTS * EXPERT_RECORD_BYTES)?,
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
    gpu: GpuContext,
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

    /// Dispatch FP8 linear: 286 TF SM120 `QMMA.SF` for `m >= 32`, exact W8A16 GEMV for `m < 32`.
    fn fp8_linear_dispatch(
        &self,
        x: u64,
        w: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        w_scale: f32,
    ) -> EResult<()> {
        if m >= 32 && !use_scalar_fp8_prefill() && n.is_multiple_of(128) && k.is_multiple_of(64) {
            self.n35.quant_bf16_to_fp8_row(
                &self.gpu.compute,
                x,
                self.scratch.fp8_x.ptr(),
                self.scratch.fp8_x_scale.ptr(),
                m,
                k,
            )?;
            self.n35.fp8_qmma_gemm_bf16(
                &self.gpu.compute,
                self.scratch.fp8_x.ptr(),
                self.scratch.fp8_x_scale.ptr(),
                w,
                y,
                m,
                n,
                k,
                w_scale,
            )
        } else {
            self.n35
                .fp8_linear_bf16(&self.gpu.compute, x, w, y, m, n, k, w_scale)
        }
    }

    /// Dispatch fused FP8 QKV projection: 286 TF SM120 `QMMA.SF` for `m >= 32`, exact W8A16 for `m < 32`.
    fn fp8_qkv_dispatch(
        &self,
        x: u64,
        w: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        q_dim: usize,
        kv_dim: usize,
        q_scale: f32,
        k_scale: f32,
        v_scale: f32,
    ) -> EResult<()> {
        if m >= 32
            && !use_scalar_fp8_prefill()
            && n.is_multiple_of(128)
            && q_dim.is_multiple_of(128)
            && kv_dim.is_multiple_of(128)
            && k.is_multiple_of(64)
        {
            self.n35.quant_bf16_to_fp8_row(
                &self.gpu.compute,
                x,
                self.scratch.fp8_x.ptr(),
                self.scratch.fp8_x_scale.ptr(),
                m,
                k,
            )?;
            self.n35.fp8_qmma_qkv_bf16(
                &self.gpu.compute,
                self.scratch.fp8_x.ptr(),
                self.scratch.fp8_x_scale.ptr(),
                w,
                y,
                m,
                n,
                k,
                q_dim,
                kv_dim,
                q_scale,
                k_scale,
                v_scale,
            )
        } else {
            self.n35.fp8_qkv_bf16(
                &self.gpu.compute,
                x,
                w,
                y,
                m,
                n,
                k,
                q_dim,
                kv_dim,
                q_scale,
                k_scale,
                v_scale,
            )
        }
    }

    /// Dispatch NVFP4 shared expert (`up -> relu2 -> down`):
    /// wide `w4a16_prefill_gemm` Tensor-Core GEMM for `m >= 32`, sliced-K PDL GEMM for `m < 32`.
    fn run_shared_expert(
        &self,
        dense: &LatentMoEDenseWeights,
        x_norm_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let s_inter = self.cfg.moe_shared_expert_intermediate_size;
        if m >= 128
            && m.is_multiple_of(128)
            && !use_w4a16_moe_prefill()
            && self.scratch.wave_inter_fp4.len() >= m * (s_inter / 2)
            && self.scratch.wave_inter_scales.len() >= m * (s_inter / 16)
        {
            // 472 TF SM120 OMMA.SF TMA shared expert! (10x faster than W4A16 prefill!)
            // Reuses idle wave_inter_fp4/wave_inter_scales scratch (0 extra VRAM!).
            let a_c = self.scratch.wave_inter_fp4.ptr();
            let a_s = self.scratch.wave_inter_scales.ptr();
            let dx_up = if dense.shared_up_in_scale > 0.0 {
                1.0 / dense.shared_up_in_scale
            } else {
                1.0
            };
            self.nvfp4.quantize_bf16_to_a4(
                &self.gpu.compute,
                x_norm_ptr,
                a_c,
                a_s,
                m,
                h,
                dx_up,
            )?;
            let a_map = Nvfp4Sm120Kernels::encode_tma_map(a_c, m, h)?;
            let w_map = Nvfp4Sm120Kernels::encode_tma_map(dense.shared_up_codes.ptr(), s_inter, h)?;
            self.nvfp4.w4a4_gemm_tma(
                &self.gpu.compute,
                &a_map,
                &w_map,
                a_s,
                dense.shared_up_scales.ptr(),
                self.scratch.shared_mid.ptr(),
                m,
                s_inter,
                h,
                dense.shared_up_s2 / dx_up,
            )?;
            self.n35
                .shared_relu2_bf16(&self.gpu.compute, self.scratch.shared_mid.ptr(), m * s_inter)?;
            let dx_dn = if dense.shared_down_in_scale > 0.0 {
                1.0 / dense.shared_down_in_scale
            } else {
                1.0
            };
            self.nvfp4.quantize_bf16_to_a4(
                &self.gpu.compute,
                self.scratch.shared_mid.ptr(),
                a_c,
                a_s,
                m,
                s_inter,
                dx_dn,
            )?;
            let a_map2 = Nvfp4Sm120Kernels::encode_tma_map(a_c, m, s_inter)?;
            let w_map2 =
                Nvfp4Sm120Kernels::encode_tma_map(dense.shared_down_codes.ptr(), h, s_inter)?;
            self.nvfp4.w4a4_gemm_tma(
                &self.gpu.compute,
                &a_map2,
                &w_map2,
                a_s,
                dense.shared_down_scales.ptr(),
                out_ptr,
                m,
                h,
                s_inter,
                dense.shared_down_s2 / dx_dn,
            )
        } else if m >= 32 {
            self.nvfp4.w4a16_prefill_gemm(
                &self.gpu.compute,
                x_norm_ptr,
                dense.shared_up_codes.ptr(),
                dense.shared_up_scales.ptr(),
                self.scratch.shared_mid.ptr(),
                m,
                s_inter,
                h,
                dense.shared_up_s2,
            )?;
            self.n35
                .shared_relu2_bf16(&self.gpu.compute, self.scratch.shared_mid.ptr(), m * s_inter)?;
            self.nvfp4.w4a16_prefill_gemm(
                &self.gpu.compute,
                self.scratch.shared_mid.ptr(),
                dense.shared_down_codes.ptr(),
                dense.shared_down_scales.ptr(),
                out_ptr,
                m,
                h,
                s_inter,
                dense.shared_down_s2,
            )
        } else {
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
            self.n35
                .shared_relu2_bf16(&self.gpu.compute, self.scratch.shared_mid.ptr(), m * s_inter)?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                self.scratch.shared_mid.ptr(),
                dense.shared_down_codes.ptr(),
                dense.shared_down_scales.ptr(),
                out_ptr,
                m,
                h,
                s_inter,
                dense.shared_down_s2,
                use_pdl,
            )
        }
    }

    /// Launch one wave of grouped experts residing at `pool_ptr` (`vram_pool` or `stage_experts`)
    /// using the optimal SM120 kernel (`decode_up/down` for `m <= 8`, `OMMA.SF` or `W4A16` for prefill).
    /// Automatically splits large waves into sub-batches fitting `WAVE_INTER_SLOTS` / `WAVE_MAX_TILES`.
    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_wave(
        gpu: &GpuContext,
        n35: &Nemotron35Kernels,
        scratch: &ForwardScratch,
        pool_ptr: u64,
        x_latent_bf16: u64,
        x_lat_fp4: u64,
        x_lat_scales: u64,
        x_lat_inv_dx: u64,
        accum_f32: u64,
        is_decode: bool,
        use_omma: bool,
        wave: &[GroupedWaveItem<'_>],
    ) -> EResult<()> {
        if wave.is_empty() {
            return Ok(());
        }
        let tile_cap = if is_decode { 4usize } else { 32usize };
        let mut tiles_up = Vec::<GroupedTileDesc>::with_capacity(64);
        let mut tiles_dn = Vec::<GroupedTileDesc>::with_capacity(64);
        let mut flat_tok = Vec::<i32>::with_capacity(512);
        let mut flat_w = Vec::<f32>::with_capacity(512);

        let flush = |tiles_up: &mut Vec<GroupedTileDesc>,
                     tiles_dn: &mut Vec<GroupedTileDesc>,
                     flat_tok: &mut Vec<i32>,
                     flat_w: &mut Vec<f32>|
         -> EResult<()> {
            if tiles_up.is_empty() {
                return Ok(());
            }
            let nt = tiles_up.len();
            let ns = flat_tok.len();
            unsafe {
                gpu.h2d(
                    scratch.wave_tiles_up.ptr(),
                    std::slice::from_raw_parts(
                        tiles_up.as_ptr().cast::<u8>(),
                        nt * std::mem::size_of::<GroupedTileDesc>(),
                    ),
                    &gpu.compute,
                )?;
                gpu.h2d(
                    scratch.wave_tiles_dn.ptr(),
                    std::slice::from_raw_parts(
                        tiles_dn.as_ptr().cast::<u8>(),
                        nt * std::mem::size_of::<GroupedTileDesc>(),
                    ),
                    &gpu.compute,
                )?;
                gpu.h2d(
                    scratch.wave_flat_tok.ptr(),
                    std::slice::from_raw_parts(flat_tok.as_ptr().cast::<u8>(), ns * 4),
                    &gpu.compute,
                )?;
                gpu.h2d(
                    scratch.wave_flat_w.ptr(),
                    std::slice::from_raw_parts(flat_w.as_ptr().cast::<u8>(), ns * 4),
                    &gpu.compute,
                )?;
            }
            if is_decode {
                n35.latent_moe_decode_up(
                    &gpu.compute,
                    x_latent_bf16,
                    pool_ptr,
                    scratch.wave_tiles_up.ptr(),
                    scratch.wave_flat_tok.ptr(),
                    scratch.wave_inter.ptr(),
                    nt,
                    MOE_INTERMEDIATE,
                    LATENT_DIM,
                )?;
                n35.latent_moe_decode_down(
                    &gpu.compute,
                    scratch.wave_inter.ptr(),
                    pool_ptr,
                    scratch.wave_tiles_dn.ptr(),
                    scratch.wave_flat_tok.ptr(),
                    scratch.wave_flat_w.ptr(),
                    accum_f32,
                    nt,
                    MOE_INTERMEDIATE,
                    LATENT_DIM,
                )?;
            } else if use_omma && x_lat_fp4 != 0 {
                n35.latent_moe_grouped_up_omma(
                    &gpu.compute,
                    x_lat_fp4,
                    x_lat_scales,
                    x_lat_inv_dx,
                    pool_ptr,
                    scratch.wave_tiles_up.ptr(),
                    scratch.wave_flat_tok.ptr(),
                    scratch.wave_inter.ptr(),
                    nt,
                    MOE_INTERMEDIATE,
                    LATENT_DIM,
                )?;
                n35.quant_bf16_to_nvfp4_rowmajor(
                    &gpu.compute,
                    scratch.wave_inter.ptr(),
                    scratch.wave_inter_fp4.ptr(),
                    scratch.wave_inter_scales.ptr(),
                    scratch.wave_inter_inv_dx.ptr(),
                    ns,
                    MOE_INTERMEDIATE,
                )?;
                n35.latent_moe_grouped_down_omma(
                    &gpu.compute,
                    scratch.wave_inter_fp4.ptr(),
                    scratch.wave_inter_scales.ptr(),
                    scratch.wave_inter_inv_dx.ptr(),
                    pool_ptr,
                    scratch.wave_tiles_dn.ptr(),
                    scratch.wave_flat_tok.ptr(),
                    scratch.wave_flat_w.ptr(),
                    accum_f32,
                    nt,
                    MOE_INTERMEDIATE,
                    LATENT_DIM,
                )?;
            } else {
                n35.latent_moe_grouped_up_w4a16(
                    &gpu.compute,
                    x_latent_bf16,
                    pool_ptr,
                    scratch.wave_tiles_up.ptr(),
                    scratch.wave_flat_tok.ptr(),
                    scratch.wave_inter.ptr(),
                    nt,
                    MOE_INTERMEDIATE,
                    LATENT_DIM,
                )?;
                n35.latent_moe_grouped_down_w4a16(
                    &gpu.compute,
                    scratch.wave_inter.ptr(),
                    pool_ptr,
                    scratch.wave_tiles_dn.ptr(),
                    scratch.wave_flat_tok.ptr(),
                    scratch.wave_flat_w.ptr(),
                    accum_f32,
                    nt,
                    MOE_INTERMEDIATE,
                    LATENT_DIM,
                )?;
            }
            tiles_up.clear();
            tiles_dn.clear();
            flat_tok.clear();
            flat_w.clear();
            Ok(())
        };

        for &(slot, up_s2, dn_s2, toks) in wave {
            for chunk in toks.chunks(tile_cap) {
                if flat_tok.len() + chunk.len() > WAVE_INTER_SLOTS || tiles_up.len() >= WAVE_MAX_TILES
                {
                    flush(&mut tiles_up, &mut tiles_dn, &mut flat_tok, &mut flat_w)?;
                }
                let off = flat_tok.len() as i32;
                let cnt = chunk.len() as i32;
                for &(tok, rw) in chunk {
                    flat_tok.push(tok as i32);
                    flat_w.push(rw);
                }
                tiles_up.push(GroupedTileDesc {
                    slot,
                    tok_off: off,
                    tok_cnt: cnt,
                    s2: up_s2,
                });
                tiles_dn.push(GroupedTileDesc {
                    slot,
                    tok_off: off,
                    tok_cnt: cnt,
                    s2: dn_s2,
                });
            }
        }
        flush(&mut tiles_up, &mut tiles_dn, &mut flat_tok, &mut flat_w)
    }

    /// Overlapped 3-tier Grouped `OMMA.SF` / `W4A16` prefill execution across all 512 expert buckets
    /// of one LatentMoE layer (shared by `pp512` and 4K-32K Super-Chunked Prefill!).
    /// Streams NVMe via the dedicated `PREFILL_RING_SLOTS` ring (preserving the Zipfian decode cache!)
    /// while overlapping `io_uring` `O_DIRECT` + double-buffered PCIe Gen5 H2D + SM120 GPU compute.
    #[allow(clippy::too_many_arguments)]
    fn execute_latent_moe_prefill_buckets(
        &mut self,
        pack_layer: usize,
        buckets: &[Vec<(usize, f32)>],
        x_latent_bf16: u64,
        x_lat_fp4: u64,
        x_lat_scales: u64,
        x_lat_inv_dx: u64,
        accum_f32: u64,
    ) -> EResult<()> {
        let use_omma = !use_w4a16_moe_prefill() && x_lat_fp4 != 0;
        let mut vram_experts = Vec::<(usize, i32)>::new();
        let mut ram_experts = Vec::<(usize, u32)>::new();
        let mut nvme_experts = Vec::<usize>::new();

        for (e, toks) in buckets.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            match self.store.location(pack_layer, e) {
                ExpertLoc::Vram { vram_slot, .. } => vram_experts.push((e, vram_slot as i32)),
                ExpertLoc::Ram(rs) => ram_experts.push((e, rs)),
                ExpertLoc::NvmeOnly => nvme_experts.push(e),
            }
        }

        // 1. Prime io_uring prefill streaming ring IMMEDIATELY so NVMe reads overlap VRAM + RAM compute!
        let prof = n35_prof_enabled();
        let t_moe0 = if prof { Some(Instant::now()) } else { None };
        let mut admit_us = 0u64;
        let mut wait_nvme_us = 0u64;
        let mut dma_sync_us = 0u64;
        let mut gpu_launch_us = 0u64;
        let mut free_ring = self.store.prefill_ring_slots();
        let ring_len = free_ring.len().max(1);
        let qd_cap = self.store.io_queue_depth().min(ring_len);
        // Compute minimum hit count threshold so only the top `layer_quota` hottest experts
        // in this layer are promoted into the balanced Zipfian RAM cache (0-byte swap!).
        let layer_quota = (self.store.cache_ram_slots() / self.store.header().layers.len().max(1)).max(8);
        let mut hit_counts: SmallVec<[u16; 64]> = SmallVec::new();
        for &e in &nvme_experts {
            hit_counts.push(buckets[e].len().min(u16::MAX as usize) as u16);
        }
        let min_hits_to_admit = if hit_counts.len() > layer_quota {
            let mut sorted = hit_counts;
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            sorted[layer_quota - 1].max(1)
        } else {
            1
        };
        let mut nvme_next = 0usize;
        while nvme_next < nvme_experts.len()
            && self.store.in_flight_nvme() < qd_cap
            && !free_ring.is_empty()
        {
            let e = nvme_experts[nvme_next];
            let slot = free_ring.pop().unwrap();
            let publish = self.store.cache_ram_slots() == self.store.ram_slots();
            self.store
                .submit_nvme_read_into_slot(pack_layer, e, slot, publish)?;
            nvme_next += 1;
        }

        // 2. Run ALL VRAM-resident experts immediately in 1 grouped GPU launch!
        if !vram_experts.is_empty() {
            let vpool = self.store.vram_pool_ptr();
            let wave: Vec<GroupedWaveItem<'_>> = vram_experts
                .iter()
                .map(|&(e, vs)| {
                    let sc = self.store.scalars(pack_layer, e);
                    (vs, sc.up_weight_scale_2, sc.down_weight_scale_2, buckets[e].as_slice())
                })
                .collect();
            Self::launch_grouped_wave(
                &self.gpu,
                &self.n35,
                &self.scratch,
                vpool,
                x_latent_bf16,
                x_lat_fp4,
                x_lat_scales,
                x_lat_inv_dx,
                accum_f32,
                false,
                use_omma,
                &wave,
            )?;
        }

        // 3. Double-buffered PCIe Gen5 H2D + Grouped GPU compute over RAM hits, then arriving NVMe waves!
        let half_stage = STAGE_EXPERT_SLOTS / 2;
        let stage_base = self.scratch.stage_experts.ptr();
        let mut bank_in_flight = [false, false];
        let mut wave_idx = 0usize;

        // 3a. Stream already-RAM-resident experts first
        for chunk in ram_experts.chunks(half_stage) {
            let bank = wave_idx & 1;
            wave_idx += 1;
            if bank_in_flight[bank] {
                self.gpu.dma.wait_event(&self.gpu.compute_done[bank])?;
            }
            let slot_off = bank * half_stage;
            let ram_bytes = self.store.ram_arena_slice();
            let mut wave = SmallVec::<[(i32, f32, f32, &[(usize, f32)]); 8]>::new();
            for (j, &(e, ram_slot)) in chunk.iter().enumerate() {
                let dst_slot = (slot_off + j) as i32;
                let dst_ptr = stage_base + (dst_slot as usize * EXPERT_RECORD_BYTES) as u64;
                let src_off = (ram_slot as usize) * EXPERT_RECORD_BYTES;
                self.gpu.h2d(
                    dst_ptr,
                    &ram_bytes[src_off..src_off + EXPERT_RECORD_BYTES],
                    &self.gpu.dma,
                )?;
                let sc = self.store.scalars(pack_layer, e);
                wave.push((dst_slot, sc.up_weight_scale_2, sc.down_weight_scale_2, buckets[e].as_slice()));
            }
            self.gpu.stage_done[bank].record(&self.gpu.dma)?;
            self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
            Self::launch_grouped_wave(
                &self.gpu,
                &self.n35,
                &self.scratch,
                stage_base,
                x_latent_bf16,
                x_lat_fp4,
                x_lat_scales,
                x_lat_inv_dx,
                accum_f32,
                false,
                use_omma,
                &wave,
            )?;
            self.gpu.compute_done[bank].record(&self.gpu.compute)?;
            bank_in_flight[bank] = true;
        }

        // 3b. Drain arriving NVMe completions in waves of `half_stage` (8 experts), refilling io_uring continuously!
        let mut bank_ring_slots: [SmallVec<[u32; 8]>; 2] = [SmallVec::new(), SmallVec::new()];
        let mut ready = SmallVec::<[(usize, u32); 8]>::new();
        let mut nvme_done = 0usize;
        while nvme_done < nvme_experts.len() {
            let tw0 = if prof { Some(Instant::now()) } else { None };
            ready.clear();
            let target = (nvme_experts.len() - nvme_done).min(half_stage);
            while ready.len() < target {
                let (_pl, e, rslot) = self.store.wait_nvme_one()?;
                ready.push((e, rslot));
                nvme_done += 1;
            }
            if let Some(t) = tw0 {
                wait_nvme_us += t.elapsed().as_micros() as u64;
            }
            let bank = wave_idx & 1;
            wave_idx += 1;
            let td0 = if prof { Some(Instant::now()) } else { None };
            if bank_in_flight[bank] {
                self.gpu.dma.wait_event(&self.gpu.compute_done[bank])?;
            }
            // Wait for previous H2D on this bank before reusing its ring slots for new NVMe reads!
            if !bank_ring_slots[bank].is_empty() {
                self.gpu.stage_done[bank].synchronize()?;
                for rs in bank_ring_slots[bank].drain(..) {
                    free_ring.push(rs);
                }
            }
            if let Some(t) = td0 {
                dma_sync_us += t.elapsed().as_micros() as u64;
            }
            // Refill io_uring immediately so PM9F1 NVMe stays at 100% queue depth!
            while nvme_next < nvme_experts.len()
                && self.store.in_flight_nvme() < qd_cap
                && !free_ring.is_empty()
            {
                let e = nvme_experts[nvme_next];
                let slot = free_ring.pop().unwrap();
                let publish = self.store.cache_ram_slots() == self.store.ram_slots();
                self.store
                    .submit_nvme_read_into_slot(pack_layer, e, slot, publish)?;
                nvme_next += 1;
            }

            // Zero-copy O(1) admission of hottest experts into balanced per-layer Zipfian RAM cache!
            let ta0 = if prof { Some(Instant::now()) } else { None };
            let mut keep_in_ring: SmallVec<[bool; 8]> = SmallVec::new();
            for &(e, rslot) in &ready {
                let hits = buckets[e].len().min(u16::MAX as usize) as u16;
                if let Some(freed_slot) = self.store.admit_prefill_zero_copy(
                    pack_layer,
                    e,
                    rslot,
                    hits,
                    min_hits_to_admit,
                ) {
                    free_ring.push(freed_slot);
                    keep_in_ring.push(false);
                } else {
                    keep_in_ring.push(true);
                }
            }
            if let Some(t) = ta0 {
                admit_us += t.elapsed().as_micros() as u64;
            }

            let tg0 = if prof { Some(Instant::now()) } else { None };
            let slot_off = bank * half_stage;
            let ram_bytes = self.store.ram_arena_slice();
            let mut wave = SmallVec::<[(i32, f32, f32, &[(usize, f32)]); 8]>::new();
            for (j, &(e, rslot)) in ready.iter().enumerate() {
                let dst_slot = (slot_off + j) as i32;
                let dst_ptr = stage_base + (dst_slot as usize * EXPERT_RECORD_BYTES) as u64;
                let src_off = (rslot as usize) * EXPERT_RECORD_BYTES;
                self.gpu.h2d(
                    dst_ptr,
                    &ram_bytes[src_off..src_off + EXPERT_RECORD_BYTES],
                    &self.gpu.dma,
                )?;
                let sc = self.store.scalars(pack_layer, e);
                wave.push((dst_slot, sc.up_weight_scale_2, sc.down_weight_scale_2, buckets[e].as_slice()));
                if keep_in_ring[j] {
                    bank_ring_slots[bank].push(rslot);
                }
            }
            self.gpu.stage_done[bank].record(&self.gpu.dma)?;
            self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
            Self::launch_grouped_wave(
                &self.gpu,
                &self.n35,
                &self.scratch,
                stage_base,
                x_latent_bf16,
                x_lat_fp4,
                x_lat_scales,
                x_lat_inv_dx,
                accum_f32,
                false,
                use_omma,
                &wave,
            )?;
            self.gpu.compute_done[bank].record(&self.gpu.compute)?;
            bank_in_flight[bank] = true;
            if let Some(t) = tg0 {
                gpu_launch_us += t.elapsed().as_micros() as u64;
            }
        }
        if let Some(t0) = t_moe0 {
            if pack_layer < 3 || pack_layer == 39 {
                eprintln!(
                    "N35_PROF prefill_moe L{pack_layer:02}: tot={:.1}ms vram={} ram={} nvme={} wait_nvme={:.1}ms dma_sync={:.1}ms admit={:.1}ms gpu={:.1}ms",
                    t0.elapsed().as_secs_f64() * 1e3,
                    vram_experts.len(),
                    ram_experts.len(),
                    nvme_experts.len(),
                    wait_nvme_us as f64 / 1e3,
                    dma_sync_us as f64 / 1e3,
                    admit_us as f64 / 1e3,
                    gpu_launch_us as f64 / 1e3,
                );
            }
        }

        // Ensure DMA from any remaining ring slots finishes before next layer reuses ring!
        for (b, slots) in bank_ring_slots.iter().enumerate() {
            if !slots.is_empty() {
                self.gpu.stage_done[b].synchronize()?;
            }
        }
        // Promote the single hottest resident expert in this layer to VRAM asynchronously!
        if self.store.vram_slots() > 0 {
            if let Some((best_e, _)) = buckets
                .iter()
                .enumerate()
                .filter(|(e, toks)| !toks.is_empty() && matches!(self.store.location(pack_layer, *e), ExpertLoc::Ram(_)))
                .max_by_key(|(_, toks)| toks.len())
            {
                let _ = self
                    .store
                    .promote_ram_to_vram(pack_layer, best_e, &[], &self.gpu.dma);
            }
        }
        Ok(())
    }

    /// Execute one LatentMoE block (backbone or MTP L1):
    /// - For prefill (`m > MAX_VERIFY_COLS`): overlapped `io_uring` prefill ring + Grouped `OMMA.SF`/`W4A16`!
    /// - For decode/verify (`m <= MAX_VERIFY_COLS`): NVMe-miss-aware `--dynamic-topk` + async `io_uring`
    ///   overlapped with multi-token grouped VRAM/PCIe GPU + zero-alloc 20T VEX-AVX2 CPU + Zipfian VRAM promotion!
    fn run_latent_moe_block(
        &mut self,
        dense: &LatentMoEDenseWeights,
        raw_layer_idx: u32,
        m: usize,
        x_norm_ptr: u64,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let k_top = self.cfg.num_experts_per_tok;
        let is_decode = m <= MAX_VERIFY_COLS;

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
        // In decode with NVMe-miss-aware --dynamic-topk, extract full top-22 on GPU and
        // apply cache-aware pruning on host so 100% of VRAM/RAM hits are kept!
        let (gpu_min_k, gpu_thresh) = if is_decode && self.dynamic_topk.enabled {
            (k_top, 1.0f32)
        } else {
            (
                self.dynamic_topk.effective_min_k(k_top),
                self.dynamic_topk.effective_threshold(),
            )
        };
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
            gpu_min_k,
            gpu_thresh,
            self.cfg.routed_scaling_factor,
        )?;

        // 2. Shared expert (NVFP4 W4A16 + non-gated ReLU^2) runs right on GPU!
        self.run_shared_expert(dense, x_norm_ptr, self.scratch.shared_out.ptr(), m)?;

        // Quantize x_latent -> row-major NVFP4 on GPU for prefill Grouped OMMA.SF!
        if !is_decode && !use_w4a16_moe_prefill() {
            self.n35.quant_bf16_to_nvfp4_rowmajor(
                &self.gpu.compute,
                self.scratch.x_latent.ptr(),
                self.scratch.x_lat_fp4.ptr(),
                self.scratch.x_lat_scales.ptr(),
                self.scratch.x_lat_inv_dx.ptr(),
                m,
                LATENT_DIM,
            )?;
        }

        // Zero GPU FP32 latent accumulator for routed experts
        self.n35
            .zero_bytes(&self.gpu.compute, self.scratch.gpu_latent_acc.ptr(), m * LATENT_DIM * 4)?;

        // 3. Copy compact routing IDs & weights (and x_latent for decode CPU lane) to host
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
            self.gpu
                .d2h(id_dst, self.scratch.route_ids.ptr(), &self.gpu.compute)?;
            self.gpu
                .d2h(w_dst, self.scratch.route_weights.ptr(), &self.gpu.compute)?;
            if is_decode {
                let xl_dst = std::slice::from_raw_parts_mut(
                    self.scratch.host_x_latent_bf16.as_mut_ptr().cast::<u8>(),
                    lat_bytes,
                );
                self.gpu
                    .d2h(xl_dst, self.scratch.x_latent.ptr(), &self.gpu.compute)?;
            }
        }
        self.gpu.compute.synchronize()?;

        let pack_layer = self
            .store
            .pack_layer_idx(raw_layer_idx)
            .ok_or_else(|| format!("missing pack_layer for raw_layer_idx {raw_layer_idx}"))?;

        // Prefill fast path (m > MAX_VERIFY_COLS, e.g., pp512): overlapped io_uring + Grouped OMMA.SF!
        if !is_decode {
            let mut buckets: Vec<Vec<(usize, f32)>> =
                (0..self.cfg.n_routed_experts).map(|_| Vec::new()).collect();
            for tok in 0..m {
                for r in 0..k_top {
                    let eid = self.scratch.host_route_ids[tok * k_top + r];
                    if eid >= 0 {
                        buckets[eid as usize]
                            .push((tok, self.scratch.host_route_weights[tok * k_top + r]));
                    }
                }
            }
            self.execute_latent_moe_prefill_buckets(
                pack_layer,
                &buckets,
                self.scratch.x_latent.ptr(),
                self.scratch.x_lat_fp4.ptr(),
                self.scratch.x_lat_scales.ptr(),
                self.scratch.x_lat_inv_dx.ptr(),
                self.scratch.gpu_latent_acc.ptr(),
            )?;
            self.n35.f32_merge_to_bf16(
                &self.gpu.compute,
                self.scratch.gpu_latent_acc.ptr(),
                0,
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
            return Ok(());
        }

        // ---- Decode / LiLiCorr Verify Path (m <= MAX_VERIFY_COLS) ----
        // Apply NVMe-miss-aware --dynamic-topk (100% VRAM/RAM hits kept + free batch piggyback!)
        let prof = n35_prof_enabled();
        let t_dec0 = if prof { Some(Instant::now()) } else { None };
        let mut dyn_dropped = 0usize;
        if self.dynamic_topk.enabled {
            let store_ref = &self.store;
            dyn_dropped = apply_nvme_aware_dynamic_topk(
                m,
                k_top,
                &mut self.scratch.host_route_ids[..m * k_top],
                &mut self.scratch.host_route_weights[..m * k_top],
                self.dynamic_topk,
                self.cfg.routed_scaling_factor,
                |e| store_ref.is_resident(pack_layer, e),
            );
        }

        type TokenWeights = SmallVec<[(usize, f32); 8]>;
        let mut by_expert: HashMap<usize, TokenWeights> = HashMap::with_capacity(64);
        let mut unique_experts = SmallVec::<[usize; 64]>::new();
        for tok in 0..m {
            for r in 0..k_top {
                let eid = self.scratch.host_route_ids[tok * k_top + r];
                if eid >= 0 {
                    let eu = eid as usize;
                    let entry = by_expert.entry(eu).or_insert_with(|| {
                        unique_experts.push(eu);
                        SmallVec::new()
                    });
                    entry.push((tok, self.scratch.host_route_weights[tok * k_top + r]));
                }
            }
        }

        // Partition into currently VRAM-resident, currently RAM-resident, and cold NVMe misses!
        let mut vram_jobs = SmallVec::<[(usize, i32); 32]>::new();
        let mut protect_vram = SmallVec::<[u32; 32]>::new();
        let mut ram_jobs = Vec::<(usize, u32)>::new();
        let mut nvme_misses = SmallVec::<[usize; 64]>::new();
        for &e in &unique_experts {
            match self.store.location(pack_layer, e) {
                ExpertLoc::Vram { vram_slot, .. } => {
                    vram_jobs.push((e, vram_slot as i32));
                    protect_vram.push(vram_slot);
                }
                ExpertLoc::Ram(rs) => ram_jobs.push((e, rs)),
                ExpertLoc::NvmeOnly => nvme_misses.push(e),
            }
        }

        // IMMEDIATELY submit async io_uring NVMe reads FIRST so NVMe overlaps 100% with VRAM + RAM compute!
        let nvme_submitted = self
            .store
            .start_decode_nvme_reads(pack_layer, &unique_experts)?;

        // 3a. Launch ALL VRAM-resident experts immediately via multi-token grouped decode kernel!
        if !vram_jobs.is_empty() {
            let vpool = self.store.vram_pool_ptr();
            let wave: Vec<GroupedWaveItem<'_>> = vram_jobs
                .iter()
                .map(|&(e, vs)| {
                    let sc = self.store.scalars(pack_layer, e);
                    (vs, sc.up_weight_scale_2, sc.down_weight_scale_2, by_expert[&e].as_slice())
                })
                .collect();
            Self::launch_grouped_wave(
                &self.gpu,
                &self.n35,
                &self.scratch,
                vpool,
                self.scratch.x_latent.ptr(),
                0,
                0,
                0,
                self.scratch.gpu_latent_acc.ptr(),
                true,
                false,
                &wave,
            )?;
        }

        // 3b. Run RAM-resident experts concurrently (65% GPU PCIe Gen5 + 35% 20T VEX-AVX2 CPU)
        //     WHILE io_uring is fetching `nvme_submitted` in the background!
        let gpu_split = if ram_jobs.len() >= 4 {
            (ram_jobs.len() * 65) / 100
        } else {
            0
        };
        let (gpu_ram_jobs, cpu_ram_jobs) = ram_jobs.split_at(gpu_split);
        let has_cpu = !cpu_ram_jobs.is_empty();

        if has_cpu {
            for i in 0..m * LATENT_DIM {
                self.scratch.host_x_latent_f32[i] = bf16_to_f32(self.scratch.host_x_latent_bf16[i]);
            }
            self.scratch.host_cpu_acc_f32[..m * LATENT_DIM].fill(0.0);
        }

        let half_stage = STAGE_EXPERT_SLOTS / 2;
        let stage_base = self.scratch.stage_experts.ptr();
        let mut bank_in_flight = [false, false];
        let mut wave_idx = 0usize;

        if !gpu_ram_jobs.is_empty() || has_cpu {
            let ram_arena_bytes = self.store.ram_arena_slice();
            let scalars_all = self.store.scalars_slice();
            let n_workers = if has_cpu {
                self.cpu_threads.min(cpu_ram_jobs.len()).max(1)
            } else {
                0
            };
            let mut partials: Vec<Vec<f32>> = (0..n_workers)
                .map(|_| vec![0.0f32; m * LATENT_DIM])
                .collect();

            let gpu_ref = &self.gpu;
            let n35_ref = &self.n35;
            let scratch_ref = &self.scratch;
            let x_lat_ref = &self.scratch.host_x_latent_f32[..m * LATENT_DIM];
            let by_expert_ref = &by_expert;

            std::thread::scope(|s| -> EResult<()> {
                if has_cpu {
                    let chunk = cpu_ram_jobs.len().div_ceil(n_workers);
                    for (w_idx, part) in partials.iter_mut().enumerate() {
                        let start = w_idx * chunk;
                        if start >= cpu_ram_jobs.len() {
                            break;
                        }
                        let end = (start + chunk).min(cpu_ram_jobs.len());
                        let slice = &cpu_ram_jobs[start..end];
                        s.spawn(move || {
                            let mut x_sub = Vec::new();
                            let mut rw_sub = SmallVec::<[f32; 8]>::new();
                            let mut out_sub = Vec::new();
                            let mut cpu_scratch = CpuExpertScratch::default();
                            for &(e, ram_slot) in slice {
                                let toks = &by_expert_ref[&e];
                                let off = (ram_slot as usize) * EXPERT_RECORD_BYTES;
                                let rec = &ram_arena_bytes[off..off + EXPERT_RECORD_BYTES];
                                let sc = scalars_all[LatentMoeStore::eid(pack_layer, e)];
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
                                execute_latent_expert_cpu_f32_with_scratch(
                                    &x_sub,
                                    rec,
                                    sc,
                                    &rw_sub,
                                    k_rows,
                                    &mut out_sub,
                                    &mut cpu_scratch,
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

                for chunk in gpu_ram_jobs.chunks(half_stage) {
                    let bank = wave_idx & 1;
                    wave_idx += 1;
                    if bank_in_flight[bank] {
                        gpu_ref.dma.wait_event(&gpu_ref.compute_done[bank])?;
                    }
                    let slot_off = bank * half_stage;
                    let mut wave = SmallVec::<[(i32, f32, f32, &[(usize, f32)]); 8]>::new();
                    for (j, &(e, ram_slot)) in chunk.iter().enumerate() {
                        let dst_slot = (slot_off + j) as i32;
                        let dst_ptr = stage_base + (dst_slot as usize * EXPERT_RECORD_BYTES) as u64;
                        let src_off = (ram_slot as usize) * EXPERT_RECORD_BYTES;
                        gpu_ref.h2d(
                            dst_ptr,
                            &ram_arena_bytes[src_off..src_off + EXPERT_RECORD_BYTES],
                            &gpu_ref.dma,
                        )?;
                        let sc = scalars_all[LatentMoeStore::eid(pack_layer, e)];
                        wave.push((
                            dst_slot,
                            sc.up_weight_scale_2,
                            sc.down_weight_scale_2,
                            by_expert_ref[&e].as_slice(),
                        ));
                    }
                    gpu_ref.stage_done[bank].record(&gpu_ref.dma)?;
                    gpu_ref.compute.wait_event(&gpu_ref.stage_done[bank])?;
                    Self::launch_grouped_wave(
                        gpu_ref,
                        n35_ref,
                        scratch_ref,
                        stage_base,
                        scratch_ref.x_latent.ptr(),
                        0,
                        0,
                        0,
                        scratch_ref.gpu_latent_acc.ptr(),
                        true,
                        false,
                        &wave,
                    )?;
                    gpu_ref.compute_done[bank].record(&gpu_ref.compute)?;
                    bank_in_flight[bank] = true;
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

        // 3c. Stream arriving NVMe completions immediately into double-buffered PCIe Gen5 -> GPU!
        let mut nvme_remaining = nvme_submitted.len();
        let t_nvme_wait = if prof { Some(Instant::now()) } else { None };
        let mut ready = SmallVec::<[(usize, u32); 8]>::new();
        while nvme_remaining > 0 {
            ready.clear();
            let batch_n = nvme_remaining.min(half_stage);
            for _ in 0..batch_n {
                let (_pl, e, rslot) = self.store.wait_nvme_one()?;
                ready.push((e, rslot));
                nvme_remaining -= 1;
            }
            let bank = wave_idx & 1;
            wave_idx += 1;
            if bank_in_flight[bank] {
                self.gpu.dma.wait_event(&self.gpu.compute_done[bank])?;
            }
            let slot_off = bank * half_stage;
            let ram_bytes = self.store.ram_arena_slice();
            let mut wave = SmallVec::<[(i32, f32, f32, &[(usize, f32)]); 8]>::new();
            for (j, &(e, rslot)) in ready.iter().enumerate() {
                let dst_slot = (slot_off + j) as i32;
                let dst_ptr = stage_base + (dst_slot as usize * EXPERT_RECORD_BYTES) as u64;
                let src_off = (rslot as usize) * EXPERT_RECORD_BYTES;
                self.gpu.h2d(
                    dst_ptr,
                    &ram_bytes[src_off..src_off + EXPERT_RECORD_BYTES],
                    &self.gpu.dma,
                )?;
                let sc = self.store.scalars(pack_layer, e);
                wave.push((dst_slot, sc.up_weight_scale_2, sc.down_weight_scale_2, by_expert[&e].as_slice()));
            }
            self.gpu.stage_done[bank].record(&self.gpu.dma)?;
            self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
            Self::launch_grouped_wave(
                &self.gpu,
                &self.n35,
                &self.scratch,
                stage_base,
                self.scratch.x_latent.ptr(),
                0,
                0,
                0,
                self.scratch.gpu_latent_acc.ptr(),
                true,
                false,
                &wave,
            )?;
            self.gpu.compute_done[bank].record(&self.gpu.compute)?;
            bank_in_flight[bank] = true;
        }

        if let Some(t0) = t_dec0 {
            if pack_layer == 0 || pack_layer == 10 || pack_layer == 39 {
                let nw_ms = t_nvme_wait.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                eprintln!(
                    "N35_PROF dec_moe L{pack_layer:02} m={m}: tot={:.2}ms uniq={} vram={} ram={} nvme={} drop={} nvme_tail={:.2}ms",
                    t0.elapsed().as_secs_f64() * 1e3,
                    unique_experts.len(),
                    vram_jobs.len(),
                    ram_jobs.len(),
                    nvme_submitted.len(),
                    dyn_dropped,
                    nw_ms,
                );
            }
        }
        // 3d. Active Zipfian VRAM promotion for the hottest RAM-hit expert in this layer!
        if self.store.vram_slots() > 0 {
            if let Some(&(hot_e, _)) = ram_jobs.iter().max_by_key(|&&(e, _)| by_expert[&e].len()) {
                let _ = self.store.promote_ram_to_vram(
                    pack_layer,
                    hot_e,
                    &protect_vram,
                    &self.gpu.dma,
                );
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
                    self.fp8_linear_dispatch(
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
                    self.n35.mamba2_ssm_recurrence_fast(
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
                    self.fp8_linear_dispatch(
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
                    self.fp8_qkv_dispatch(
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
                    } else if m >= 32 && !use_scalar_fp8_prefill() {
                        self.n35.fp8_gqa_prefill_qmma(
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
                    self.fp8_linear_dispatch(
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
            self.n35.mamba2_ssm_recurrence_fast(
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
            if rows >= 64
                && qkv_dim.is_multiple_of(64)
                && h.is_multiple_of(32)
                && ((lw.qkv_proj.ptr() | lc.ctx_fused.ptr() | lc.ctx_kv_tmp.ptr()) & 15) == 0
            {
                self.n35.bf16_gemm_hmma(
                    &self.gpu.compute,
                    lw.qkv_proj.ptr(),
                    lc.ctx_fused.ptr(),
                    lc.ctx_kv_tmp.ptr(),
                    rows,
                    qkv_dim,
                    h,
                    false,
                )?;
            } else {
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
            }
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

    /// Layer-Major Super-Chunked Prefill (`T = 513 ..= 32768`):
    /// Walks all 88 layers ONCE per super-chunk so all 40 LatentMoE layers stream the
    /// 60 GB NVMe experts ONLY ONCE across 4K-32K tokens (10x-20x prefill speedup!),
    /// while Mamba-2 and Attention run in strict causal 512-token sub-chunks using 286 TF
    /// FP8 `QMMA.SF` and `x_resid [T, 4096]` streams cleanly from host RAM (zero extra VRAM!).
    fn forward_backbone_super_chunk(
        &mut self,
        ids: &[u32],
        start_pos: usize,
        capture_taps: bool,
    ) -> EResult<()> {
        let total_t = ids.len();
        assert!(total_t > PREFILL_CHUNK);
        let h = self.cfg.hidden_size;
        let eps = self.cfg.layer_norm_epsilon;
        let k_top = self.cfg.num_experts_per_tok;
        let row_bytes = h * 2;
        let use_w4a16 = use_w4a16_moe_prefill();

        // Allocate temporary per-super-chunk GPU latent buffers (dropped on exit so decode keeps 100% VRAM!)
        let super_x_lat_bf16 = if use_w4a16 {
            Some(DeviceBuf::alloc(total_t * LATENT_DIM * 2)?)
        } else {
            None
        };
        let super_x_fp4 = if !use_w4a16 {
            Some(DeviceBuf::alloc(total_t * (LATENT_DIM / 2))?)
        } else {
            None
        };
        let super_x_scales = if !use_w4a16 {
            Some(DeviceBuf::alloc(total_t * (LATENT_DIM / 16))?)
        } else {
            None
        };
        let super_x_inv_dx = if !use_w4a16 {
            Some(DeviceBuf::alloc(total_t * 4)?)
        } else {
            None
        };
        let super_gpu_acc = DeviceBuf::alloc(total_t * LATENT_DIM * 4)?;

        // Host residual stream [total_t, H] BF16 (64 MiB @ 8K, 256 MiB @ 32K).
        // Use PinnedBuf when safely above MIN_AVAILABLE_RAM so H2D/D2H runs at 53.8 GB/s PCIe Gen5
        // instead of ~12 GB/s pageable staging bounce!
        let resid_bytes = total_t * row_bytes;
        let mut pinned_resid = if cuda::check_ram_floor(resid_bytes).is_ok() {
            cuda::PinnedBuf::alloc(resid_bytes).ok()
        } else {
            None
        };
        let mut pageable_resid = if pinned_resid.is_none() {
            vec![0u8; resid_bytes]
        } else {
            Vec::new()
        };
        let host_x_resid: &mut [u8] = match pinned_resid {
            Some(ref mut p) => p.as_mut_slice(),
            None => &mut pageable_resid,
        };
        lookup_embeddings_cpu(ids, &self.weights.embeddings_bf16, h, host_x_resid);

        // Optional LiLiCorr tap capture for the last min(total_t, LILICORR_RING_CAP) tokens
        let tap_layers: SmallVec<[usize; 5]> = self
            .lilicorr
            .as_ref()
            .filter(|_| capture_taps)
            .map(|lc| lc.weights.cfg.target_layer_ids.iter().copied().collect())
            .unwrap_or_default();
        let tap_keep_start = total_t.saturating_sub(LILICORR_RING_CAP);
        let tap_keep_len = total_t - tap_keep_start;
        let mut host_taps: Vec<Vec<u8>> = if !tap_layers.is_empty() {
            (0..tap_layers.len())
                .map(|_| vec![0u8; tap_keep_len * row_bytes])
                .collect()
        } else {
            Vec::new()
        };

        let mut super_route_ids = vec![0i32; total_t * k_top];
        let mut super_route_weights = vec![0.0f32; total_t * k_top];
        let mut buckets: Vec<Vec<(usize, f32)>> =
            (0..self.cfg.n_routed_experts).map(|_| Vec::new()).collect();

        let mut mamba_ms = 0.0f64;
        let mut m_h2d = 0.0f64;
        let mut m_proj = 0.0f64;
        let mut m_conv = 0.0f64;
        let mut m_ssm = 0.0f64;
        let mut m_norm = 0.0f64;
        let mut attn_ms = 0.0f64;
        let mut moe_p1_ms = 0.0f64;
        let mut mp1_lin = 0.0f64;
        let mut mp1_sh = 0.0f64;
        let mut mp1_io = 0.0f64;
        let mut moe_p2_ms = 0.0f64;
        let mut moe_p3_ms = 0.0f64;
        let sc_prof = n35_prof_enabled();
        for l in 0..self.cfg.num_layers() {
            let t_l0 = if sc_prof { Some(Instant::now()) } else { None };
            let kind = self.cfg.layers[l];
            let slot = self.weights.kind_slot[l];
            let norm_ptr = self.layer_norm_ptr(l);
            let tap_idx = tap_layers.iter().position(|&tl| tl == l);

            match kind {
                LayerKind::Mamba => {
                    let mw_ptr = &self.weights.mamba_layers[slot] as *const crate::weights::Mamba2LayerWeights;
                    let mw = unsafe { &*mw_ptr };
                    let in_proj_dim = self.cfg.mamba_in_proj_dim();
                    let can_batch_1024 = !use_scalar_fp8_prefill()
                        && in_proj_dim.is_multiple_of(128)
                        && h.is_multiple_of(64)
                        && 1024 * in_proj_dim * 2 + 1024 * h * 2 + 1024 * 4
                            <= STAGE_EXPERT_SLOTS * EXPERT_RECORD_BYTES
                        && 1024 * h * 2 <= WAVE_INTER_SLOTS * MOE_INTERMEDIATE * 2
                        && 1024 * h <= PREFILL_CHUNK * self.cfg.mamba_d_inner().max(h);
                    let mut off = 0usize;
                    while off < total_t {
                        let use_1024 = can_batch_1024 && (total_t - off) > PREFILL_CHUNK;
                        let m_big = if use_1024 {
                            (total_t - off).min(1024)
                        } else {
                            (total_t - off).min(PREFILL_CHUNK)
                        };
                        let in_proj_big_ptr = if use_1024 {
                            self.scratch.stage_experts.ptr()
                        } else {
                            self.scratch.mamba_in_proj.ptr()
                        };
                        let x_norm_big_ptr = if use_1024 {
                            self.scratch.stage_experts.ptr() + (1024 * in_proj_dim * 2) as u64
                        } else {
                            self.scratch.x_norm.ptr()
                        };
                        let fp8_scale_big_ptr = if use_1024 {
                            x_norm_big_ptr + (1024 * h * 2) as u64
                        } else {
                            self.scratch.fp8_x_scale.ptr()
                        };
                        let x_resid_big_ptr = if use_1024 {
                            self.scratch.wave_inter.ptr()
                        } else {
                            self.scratch.x_resid.ptr()
                        };
                        let big_byte_off = off * row_bytes;
                        let big_byte_len = m_big * row_bytes;
                        let t0 = if sc_prof { Some(Instant::now()) } else { None };
                        self.gpu.h2d(
                            x_resid_big_ptr,
                            &host_x_resid[big_byte_off..big_byte_off + big_byte_len],
                            &self.gpu.compute,
                        )?;
                        self.attn.rms_norm(
                            &self.gpu.compute,
                            x_resid_big_ptr,
                            norm_ptr,
                            x_norm_big_ptr,
                            m_big,
                            h,
                            eps,
                            false,
                        )?;
                        if let Some(t) = t0 {
                            self.gpu.compute.synchronize()?;
                            m_h2d += t.elapsed().as_secs_f64() * 1e3;
                        }
                        let t1 = if sc_prof { Some(Instant::now()) } else { None };
                        if use_1024 {
                            self.n35.quant_bf16_to_fp8_row(
                                &self.gpu.compute,
                                x_norm_big_ptr,
                                self.scratch.fp8_x.ptr(),
                                fp8_scale_big_ptr,
                                m_big,
                                h,
                            )?;
                            self.n35.fp8_qmma_gemm_bf16(
                                &self.gpu.compute,
                                self.scratch.fp8_x.ptr(),
                                fp8_scale_big_ptr,
                                mw.in_proj_w.ptr(),
                                in_proj_big_ptr,
                                m_big,
                                in_proj_dim,
                                h,
                                mw.in_proj_scale,
                            )?;
                        } else {
                            self.fp8_linear_dispatch(
                                x_norm_big_ptr,
                                mw.in_proj_w.ptr(),
                                in_proj_big_ptr,
                                m_big,
                                in_proj_dim,
                                h,
                                mw.in_proj_scale,
                            )?;
                        }
                        if let Some(t) = t1 {
                            self.gpu.compute.synchronize()?;
                            m_proj += t.elapsed().as_secs_f64() * 1e3;
                        }
                        let mut sub = 0usize;
                        while sub < m_big {
                            let m = (m_big - sub).min(PREFILL_CHUNK);
                            let in_proj_ptr = in_proj_big_ptr + (sub * in_proj_dim * 2) as u64;
                            let x_resid_ptr = x_resid_big_ptr + (sub * row_bytes) as u64;
                            let byte_off = (off + sub) * row_bytes;
                            let byte_len = m * row_bytes;
                            let t2 = if sc_prof { Some(Instant::now()) } else { None };
                            self.n35.mamba2_conv1d_silu_fast(
                                &self.gpu.compute,
                                in_proj_ptr,
                                mw.conv1d_w.ptr(),
                                mw.conv1d_b.ptr(),
                                self.mamba.conv[slot].ptr(),
                                self.scratch.mamba_xbc.ptr(),
                                m,
                                self.cfg.mamba_conv_dim(),
                                in_proj_dim,
                                self.cfg.mamba_d_inner(),
                            )?;
                            if let Some(t) = t2 {
                                self.gpu.compute.synchronize()?;
                                m_conv += t.elapsed().as_secs_f64() * 1e3;
                            }
                            let t3 = if sc_prof { Some(Instant::now()) } else { None };
                            self.n35.mamba2_ssm_recurrence_fast(
                                &self.gpu.compute,
                                self.scratch.mamba_xbc.ptr(),
                                in_proj_ptr,
                                mw.a_log.ptr(),
                                mw.d_skip.ptr(),
                                mw.dt_bias.ptr(),
                                self.mamba.ssm[slot].ptr(),
                                self.scratch.mamba_y.ptr(),
                                m,
                            )?;
                            if let Some(t) = t3 {
                                self.gpu.compute.synchronize()?;
                                m_ssm += t.elapsed().as_secs_f64() * 1e3;
                            }
                            let t4 = if sc_prof { Some(Instant::now()) } else { None };
                            self.recurrent.mamba2_grouped_gated_rmsnorm(
                                &self.gpu.compute,
                                self.scratch.mamba_y.ptr(),
                                in_proj_ptr,
                                mw.mixer_norm.ptr(),
                                self.scratch.mamba_norm_y.ptr(),
                                m,
                                eps,
                            )?;
                            if let Some(t) = t4 {
                                self.gpu.compute.synchronize()?;
                                m_norm += t.elapsed().as_secs_f64() * 1e3;
                            }
                            let t5 = if sc_prof { Some(Instant::now()) } else { None };
                            self.fp8_linear_dispatch(
                                self.scratch.mamba_norm_y.ptr(),
                                mw.out_proj_w.ptr(),
                                self.scratch.sub_out.ptr(),
                                m,
                                h,
                                self.cfg.mamba_d_inner(),
                                mw.out_proj_scale,
                            )?;
                            if let Some(t) = t5 {
                                self.gpu.compute.synchronize()?;
                                m_proj += t.elapsed().as_secs_f64() * 1e3;
                            }
                            let t6 = if sc_prof { Some(Instant::now()) } else { None };
                            self.n35.resid_add_norm_bf16(
                                &self.gpu.compute,
                                x_resid_ptr,
                                self.scratch.sub_out.ptr(),
                                0,
                                0,
                                0,
                                0,
                                m,
                                h,
                                0,
                                0,
                                eps,
                            )?;
                            self.gpu.d2h(
                                &mut host_x_resid[byte_off..byte_off + byte_len],
                                x_resid_ptr,
                                &self.gpu.compute,
                            )?;
                            self.gpu.compute.synchronize()?;
                            if let Some(t) = t6 {
                                m_h2d += t.elapsed().as_secs_f64() * 1e3;
                            }
                            if let Some(ti) = tap_idx {
                                let cur = off + sub;
                                let s0 = cur.max(tap_keep_start);
                                let s1 = (cur + m).min(total_t);
                                if s0 < s1 {
                                    let dst0 = (s0 - tap_keep_start) * row_bytes;
                                    let src0 = s0 * row_bytes;
                                    let len = (s1 - s0) * row_bytes;
                                    host_taps[ti][dst0..dst0 + len]
                                        .copy_from_slice(&host_x_resid[src0..src0 + len]);
                                }
                            }
                            sub += m;
                        }
                        off += m_big;
                    }
                    if let Some(t) = t_l0 {
                        mamba_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
                LayerKind::Attention => {
                    let aw_ptr = &self.weights.attn_layers[slot] as *const crate::weights::AttnLayerWeights;
                    let aw = unsafe { &*aw_ptr };
                    let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
                    let qkv_dim = self.cfg.qkv_proj_dim();
                    let mut off = 0usize;
                    while off < total_t {
                        let m = (total_t - off).min(PREFILL_CHUNK);
                        let byte_off = off * row_bytes;
                        let byte_len = m * row_bytes;
                        self.gpu.h2d(
                            self.scratch.x_resid.ptr(),
                            &host_x_resid[byte_off..byte_off + byte_len],
                            &self.gpu.compute,
                        )?;
                        self.attn.rms_norm(
                            &self.gpu.compute,
                            self.scratch.x_resid.ptr(),
                            norm_ptr,
                            self.scratch.x_norm.ptr(),
                            m,
                            h,
                            eps,
                            false,
                        )?;
                        self.fp8_qkv_dispatch(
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
                            start_pos + off,
                            self.cfg.num_attention_heads,
                            self.cfg.num_key_value_heads,
                            qkv_dim,
                            aw.kv_k_scale,
                            aw.kv_v_scale,
                        )?;
                        if m >= 32 && !use_scalar_fp8_prefill() {
                            self.n35.fp8_gqa_prefill_qmma(
                                &self.gpu.compute,
                                self.scratch.qkv.ptr(),
                                self.kv.k[slot].ptr(),
                                self.kv.v[slot].ptr(),
                                self.scratch.attn_out.ptr(),
                                m,
                                start_pos + off,
                                self.cfg.num_attention_heads,
                                self.cfg.num_key_value_heads,
                                qkv_dim,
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
                                start_pos + off,
                                self.cfg.num_attention_heads,
                                self.cfg.num_key_value_heads,
                                qkv_dim,
                                aw.kv_k_scale,
                                aw.kv_v_scale,
                            )?;
                        }
                        self.fp8_linear_dispatch(
                            self.scratch.attn_out.ptr(),
                            aw.o_proj_w.ptr(),
                            self.scratch.sub_out.ptr(),
                            m,
                            h,
                            q_dim,
                            aw.o_proj_scale,
                        )?;
                        self.n35.resid_add_norm_bf16(
                            &self.gpu.compute,
                            self.scratch.x_resid.ptr(),
                            self.scratch.sub_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            m,
                            h,
                            0,
                            0,
                            eps,
                        )?;
                        self.gpu.d2h(
                            &mut host_x_resid[byte_off..byte_off + byte_len],
                            self.scratch.x_resid.ptr(),
                            &self.gpu.compute,
                        )?;
                        self.gpu.compute.synchronize()?;
                        if let Some(ti) = tap_idx {
                            let s0 = off.max(tap_keep_start);
                            let s1 = (off + m).min(total_t);
                            if s0 < s1 {
                                let dst0 = (s0 - tap_keep_start) * row_bytes;
                                let src0 = s0 * row_bytes;
                                let len = (s1 - s0) * row_bytes;
                                host_taps[ti][dst0..dst0 + len]
                                    .copy_from_slice(&host_x_resid[src0..src0 + len]);
                            }
                        }
                        off += m;
                    }
                    if let Some(t) = t_l0 {
                        attn_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
                LayerKind::Moe => {
                    let dense_ptr = &self.weights.moe_layers[slot] as *const LatentMoEDenseWeights;
                    let dense = unsafe { &*dense_ptr };
                    let pack_layer = self
                        .store
                        .pack_layer_idx(l as u32)
                        .ok_or_else(|| format!("missing pack_layer for raw_layer_idx {l}"))?;

                    // Phase 1: Sub-chunk norm -> fc1_latent -> quant -> gate -> router + shared_expert (+ resid add!)
                    let mut off = 0usize;
                    while off < total_t {
                        let m = (total_t - off).min(PREFILL_CHUNK);
                        let byte_off = off * row_bytes;
                        let byte_len = m * row_bytes;
                        self.gpu.h2d(
                            self.scratch.x_resid.ptr(),
                            &host_x_resid[byte_off..byte_off + byte_len],
                            &self.gpu.compute,
                        )?;
                        self.attn.rms_norm(
                            &self.gpu.compute,
                            self.scratch.x_resid.ptr(),
                            norm_ptr,
                            self.scratch.x_norm.ptr(),
                            m,
                            h,
                            eps,
                            false,
                        )?;
                        let xl_dst_ptr = if let Some(ref buf) = super_x_lat_bf16 {
                            buf.ptr() + (off * LATENT_DIM * 2) as u64
                        } else {
                            self.scratch.x_latent.ptr()
                        };
                        let t_m0 = if sc_prof { Some(Instant::now()) } else { None };
                        if m >= 64
                            && LATENT_DIM.is_multiple_of(64)
                            && h.is_multiple_of(32)
                            && ((dense.fc1_latent_proj.ptr()
                                | self.scratch.x_norm.ptr()
                                | xl_dst_ptr)
                                & 15)
                                == 0
                        {
                            self.n35.bf16_gemm_hmma(
                                &self.gpu.compute,
                                dense.fc1_latent_proj.ptr(),
                                self.scratch.x_norm.ptr(),
                                xl_dst_ptr,
                                m,
                                LATENT_DIM,
                                h,
                                false,
                            )?;
                        } else {
                            self.bf16.linear(
                                &self.gpu.compute,
                                dense.fc1_latent_proj.ptr(),
                                self.scratch.x_norm.ptr(),
                                xl_dst_ptr,
                                m,
                                LATENT_DIM,
                                h,
                                false,
                            )?;
                        }
                        if let (Some(ref fp4), Some(ref sc), Some(ref idx)) =
                            (&super_x_fp4, &super_x_scales, &super_x_inv_dx)
                        {
                            self.n35.quant_bf16_to_nvfp4_rowmajor(
                                &self.gpu.compute,
                                xl_dst_ptr,
                                fp4.ptr() + (off * (LATENT_DIM / 2)) as u64,
                                sc.ptr() + (off * (LATENT_DIM / 16)) as u64,
                                idx.ptr() + (off * 4) as u64,
                                m,
                                LATENT_DIM,
                            )?;
                        }
                        if m >= 64
                            && self.cfg.n_routed_experts.is_multiple_of(64)
                            && h.is_multiple_of(32)
                            && ((dense.gate_weight.ptr()
                                | self.scratch.x_norm.ptr()
                                | self.scratch.router_logits.ptr())
                                & 15)
                                == 0
                        {
                            self.n35.bf16_gemm_hmma(
                                &self.gpu.compute,
                                dense.gate_weight.ptr(),
                                self.scratch.x_norm.ptr(),
                                self.scratch.router_logits.ptr(),
                                m,
                                self.cfg.n_routed_experts,
                                h,
                                true,
                            )?;
                        } else {
                            self.bf16.linear(
                                &self.gpu.compute,
                                dense.gate_weight.ptr(),
                                self.scratch.x_norm.ptr(),
                                self.scratch.router_logits.ptr(),
                                m,
                                self.cfg.n_routed_experts,
                                h,
                                true,
                            )?;
                        }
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
                        if let Some(t) = t_m0 {
                            self.gpu.compute.synchronize()?;
                            mp1_lin += t.elapsed().as_secs_f64() * 1e3;
                        }
                        let t_ms = if sc_prof { Some(Instant::now()) } else { None };
                        // Shared expert runs immediately and adds directly into x_resid!
                        self.run_shared_expert(
                            dense,
                            self.scratch.x_norm.ptr(),
                            self.scratch.shared_out.ptr(),
                            m,
                        )?;
                        if let Some(t) = t_ms {
                            self.gpu.compute.synchronize()?;
                            mp1_sh += t.elapsed().as_secs_f64() * 1e3;
                        }
                        let t_mio = if sc_prof { Some(Instant::now()) } else { None };
                        self.n35.resid_add_norm_bf16(
                            &self.gpu.compute,
                            self.scratch.x_resid.ptr(),
                            self.scratch.shared_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            m,
                            h,
                            0,
                            0,
                            eps,
                        )?;
                        let ids_bytes = m * k_top * 4;
                        unsafe {
                            let id_dst = std::slice::from_raw_parts_mut(
                                super_route_ids[off * k_top..].as_mut_ptr().cast::<u8>(),
                                ids_bytes,
                            );
                            let w_dst = std::slice::from_raw_parts_mut(
                                super_route_weights[off * k_top..].as_mut_ptr().cast::<u8>(),
                                ids_bytes,
                            );
                            self.gpu
                                .d2h(id_dst, self.scratch.route_ids.ptr(), &self.gpu.compute)?;
                            self.gpu
                                .d2h(w_dst, self.scratch.route_weights.ptr(), &self.gpu.compute)?;
                        }
                        self.gpu.d2h(
                            &mut host_x_resid[byte_off..byte_off + byte_len],
                            self.scratch.x_resid.ptr(),
                            &self.gpu.compute,
                        )?;
                        self.gpu.compute.synchronize()?;
                        if let Some(t) = t_mio {
                            mp1_io += t.elapsed().as_secs_f64() * 1e3;
                        }
                        off += m;
                    }
                    let t_p2 = if sc_prof {
                        moe_p1_ms += t_l0.unwrap().elapsed().as_secs_f64() * 1e3;
                        Some(Instant::now())
                    } else {
                        None
                    };

                    // Phase 2: Bucket ALL total_t * 22 routes -> ONE sequential io_uring pass + Grouped OMMA.SF!
                    for b in &mut buckets {
                        b.clear();
                    }
                    for tok in 0..total_t {
                        for r in 0..k_top {
                            let eid = super_route_ids[tok * k_top + r];
                            if eid >= 0 {
                                buckets[eid as usize]
                                    .push((tok, super_route_weights[tok * k_top + r]));
                            }
                        }
                    }
                    self.n35.zero_bytes(
                        &self.gpu.compute,
                        super_gpu_acc.ptr(),
                        total_t * LATENT_DIM * 4,
                    )?;
                    self.execute_latent_moe_prefill_buckets(
                        pack_layer,
                        &buckets,
                        super_x_lat_bf16.as_ref().map_or(0, DeviceBuf::ptr),
                        super_x_fp4.as_ref().map_or(0, DeviceBuf::ptr),
                        super_x_scales.as_ref().map_or(0, DeviceBuf::ptr),
                        super_x_inv_dx.as_ref().map_or(0, DeviceBuf::ptr),
                        super_gpu_acc.ptr(),
                    )?;

                    // Phase 3: Sub-chunk merge -> fc2_latent_proj -> add routed output into host_x_resid!
                    let t_p3 = if sc_prof {
                        moe_p2_ms += t_p2.unwrap().elapsed().as_secs_f64() * 1e3;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let mut off = 0usize;
                    while off < total_t {
                        let m = (total_t - off).min(PREFILL_CHUNK);
                        let byte_off = off * row_bytes;
                        let byte_len = m * row_bytes;
                        self.n35.f32_merge_to_bf16(
                            &self.gpu.compute,
                            super_gpu_acc.ptr() + (off * LATENT_DIM * 4) as u64,
                            0,
                            self.scratch.latent_out.ptr(),
                            m * LATENT_DIM,
                        )?;
                        if m >= 64
                            && h.is_multiple_of(64)
                            && LATENT_DIM.is_multiple_of(32)
                            && ((dense.fc2_latent_proj.ptr()
                                | self.scratch.latent_out.ptr()
                                | self.scratch.sub_out.ptr())
                                & 15)
                                == 0
                        {
                            self.n35.bf16_gemm_hmma(
                                &self.gpu.compute,
                                dense.fc2_latent_proj.ptr(),
                                self.scratch.latent_out.ptr(),
                                self.scratch.sub_out.ptr(),
                                m,
                                h,
                                LATENT_DIM,
                                false,
                            )?;
                        } else {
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
                        }
                        self.gpu.h2d(
                            self.scratch.x_resid.ptr(),
                            &host_x_resid[byte_off..byte_off + byte_len],
                            &self.gpu.compute,
                        )?;
                        self.n35.resid_add_norm_bf16(
                            &self.gpu.compute,
                            self.scratch.x_resid.ptr(),
                            self.scratch.sub_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            m,
                            h,
                            0,
                            0,
                            eps,
                        )?;
                        self.gpu.d2h(
                            &mut host_x_resid[byte_off..byte_off + byte_len],
                            self.scratch.x_resid.ptr(),
                            &self.gpu.compute,
                        )?;
                        self.gpu.compute.synchronize()?;
                        if let Some(ti) = tap_idx {
                            let s0 = off.max(tap_keep_start);
                            let s1 = (off + m).min(total_t);
                            if s0 < s1 {
                                let dst0 = (s0 - tap_keep_start) * row_bytes;
                                let src0 = s0 * row_bytes;
                                let len = (s1 - s0) * row_bytes;
                                host_taps[ti][dst0..dst0 + len]
                                    .copy_from_slice(&host_x_resid[src0..src0 + len]);
                            }
                        }
                        off += m;
                    }
                    if let Some(t) = t_p3 {
                        moe_p3_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
        }
        if sc_prof {
            eprintln!(
                "N35_PROF super_breakdown total={total_t}: mamba={mamba_ms:.1}ms (io={m_h2d:.1} proj={m_proj:.1} conv={m_conv:.1} ssm={m_ssm:.1} norm={m_norm:.1}) attn={attn_ms:.1}ms moe_p1={moe_p1_ms:.1}ms (lin={mp1_lin:.1} sh={mp1_sh:.1} io={mp1_io:.1}) moe_p2={moe_p2_ms:.1}ms moe_p3={moe_p3_ms:.1}ms"
            );
        }

        // Flush captured LiLiCorr taps into ctx_k/ctx_v in PREFILL_CHUNK sub-chunks
        if !host_taps.is_empty() {
            let n_taps = tap_layers.len();
            let mut off = 0usize;
            while off < tap_keep_len {
                let m = (tap_keep_len - off).min(PREFILL_CHUNK);
                let mut interleaved = vec![0u8; m * n_taps * row_bytes];
                for r in 0..m {
                    for (ti, tap) in host_taps.iter().enumerate().take(n_taps) {
                        let src = (off + r) * row_bytes;
                        let dst = (r * n_taps + ti) * row_bytes;
                        interleaved[dst..dst + row_bytes]
                            .copy_from_slice(&tap[src..src + row_bytes]);
                    }
                }
                    if let Some(ref mut lc) = self.lilicorr {
                        self.gpu
                            .h2d(lc.taps_buf.ptr(), &interleaved, &self.gpu.compute)?;
                        lc.pending_start_pos = start_pos + tap_keep_start + off;
                        lc.pending_count = m;
                    }
                self.lilicorr_flush_taps(m)?;
                off += m;
            }
        }

        // Populate MTP L0 KV cache & save last normalized hidden state if built-in MTP is loaded
        if self.weights.mtp.is_some() {
            let mut off = 0usize;
            while off < total_t {
                let m = (total_t - off).min(PREFILL_CHUNK);
                let byte_off = off * row_bytes;
                self.gpu.h2d(
                    self.scratch.x_resid.ptr(),
                    &host_x_resid[byte_off..byte_off + m * row_bytes],
                    &self.gpu.compute,
                )?;
                self.attn.rms_norm(
                    &self.gpu.compute,
                    self.scratch.x_resid.ptr(),
                    self.weights.norm_f.ptr(),
                    self.scratch.x_norm.ptr(),
                    m,
                    h,
                    eps,
                    false,
                )?;
                let h_ptr = self.scratch.x_norm.ptr();
                self.mtp_populate_kv(&ids[off..off + m], h_ptr, start_pos + off)?;
                if off + m == total_t {
                    let last_off = ((m - 1) * h * 2) as u64;
                    self.gpu.d2d(
                        self.scratch.mtp_h_prev.ptr(),
                        self.scratch.x_norm.ptr() + last_off,
                        h * 2,
                        &self.gpu.compute,
                    )?;
                    self.last_hidden_ready = true;
                }
                off += m;
            }
        }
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

        // Compute dynamic super-chunk cap that always leaves >= 1.05 GiB VRAM free!
        let super_cap = match cuda::mem_get_info() {
            Ok((free, _)) => {
                let headroom = free
                    .saturating_sub(cuda::MIN_FREE_VRAM)
                    .saturating_sub(64 << 20);
                // ~4.625 KiB/tok VRAM for OMMA.SF (fp4 512 + scales 64 + inv_dx 4 + f32 acc 4096)
                // or ~6.144 KiB/tok for W4A16 (bf16 2048 + f32 acc 4096).
                let per_tok = if use_w4a16_moe_prefill() { 6144 } else { 4672 };
                let max_t = (headroom / per_tok).min(32_768);
                // Align down to PREFILL_CHUNK (512)
                (max_t / PREFILL_CHUNK) * PREFILL_CHUNK
            }
            Err(_) => 4096,
        }
        .max(PREFILL_CHUNK);
        if n35_prof_enabled() {
            eprintln!("N35_PROF super_chunk total={total} super_cap={super_cap}");
        }

        while pos < total {
            let rem = total - pos;
            let body_rem = if need_last_logits && rem > 1 {
                rem - 1
            } else {
                rem
            };
            if body_rem > PREFILL_CHUNK && super_cap > PREFILL_CHUNK {
                let take = body_rem.min(super_cap);
                self.forward_backbone_super_chunk(&prompt_ids[pos..pos + take], pos, capture_taps)?;
                self.cached_tokens
                    .extend_from_slice(&prompt_ids[pos..pos + take]);
                pos += take;
                continue;
            }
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

    /// Reference chunk-512 prefill logits (bypasses `forward_backbone_super_chunk`) for parity testing.
    pub fn prefill_logits_chunked512(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.gpu.make_current()?;
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        self.reset_state()?;
        let total = prompt_ids.len();
        let mut pos = 0usize;
        while pos < total {
            let rem = total - pos;
            let take = if rem > 1 && rem <= PREFILL_CHUNK {
                rem - 1
            } else {
                rem.min(PREFILL_CHUNK)
            };
            let need = pos + take == total;
            self.forward_backbone(&prompt_ids[pos..pos + take], pos, need, false, false)?;
            self.cached_tokens.extend_from_slice(&prompt_ids[pos..pos + take]);
            pos += take;
        }
        self.read_host_logits(1)?;
        Ok(self.scratch.host_logits_f32[..self.cfg.vocab_size].to_vec())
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
        let cached = self.prefill_prompt_internal(prompt_ids, false)?;
        self.gpu.compute.synchronize()?;
        Ok(cached)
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

        let adaptive_k_enabled = std::env::var("NEMOTRON35_ADAPTIVE_K")
            .ok()
            .is_none_or(|v| v != "0");
        let mut cur_draft_k = match active_spec {
            SpecMode::LiLiCorr { draft_k } | SpecMode::Mtp { draft_k } => draft_k.clamp(1, 7),
            SpecMode::None => 0,
        };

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
                    let eff_k = if adaptive_k_enabled && matches!(active_spec, SpecMode::LiLiCorr { .. }) {
                        cur_draft_k
                    } else {
                        draft_k
                    };
                    let k = eff_k.min(room).min(MAX_VERIFY_COLS - 1);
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
                    if n35_prof_enabled() {
                        eprintln!("N35_PROF spec_round frontier={frontier} k={k} acc={accepted}");
                    }

                    // Adaptive LiLiCorr K in [3..=7] based on exact acceptance feedback!
                    if adaptive_k_enabled && matches!(active_spec, SpecMode::LiLiCorr { .. }) {
                        if accepted >= k.saturating_sub(1) && cur_draft_k < 7 {
                            cur_draft_k += 1;
                        } else if accepted <= 1 && cur_draft_k > 3 {
                            cur_draft_k -= 1;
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
