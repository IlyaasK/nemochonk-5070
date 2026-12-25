//! Qwen4-35B-A3B (`NVFP4` + `EXL3-v3-12GB`) RTX 5070 (`sm_120a`) 100%-MFU inference runner.
//!
//! Breakthroughs:
//! - **2048-token Layer-Major Super-Chunked Prefill** (16x less PCIe amplification on NVFP4 cold experts!)
//! - **Chunkwise Parallel WY GDN Prefill** (`chunk=32`, BF16 Tensor Core `m16n8k16` across all 30 GDN layers!)
//! - **Tensor-Core FP4-KV QSA FlashAttention-2 Prefill** (`BM=32, BN=32, D=256`, 0 `part_out` scratch!)
//! - **Grouped SM120 `OMMA.SF` (`m16n8k64`, 572.4 TF peak) Fused `gate+up+SwiGLU` & `down+accum` MoE Prefill**
//! - **Dynamic Zipfian LFU-LRU Hot-Expert VRAM Cache** across all 40 layers (0 extra RAM, 0 extra PCIe reads!)
//! - **Simultaneous 16-Core VEX-AVX2 CPU + PCIe Gen5 Split** on cold NVFP4 experts (`cpu_routed` fused in GPU combine!)
//! - **Fast GPU-Resident MTP** (0.09 ms device-side D2D GDN snapshot + double-buffered GPU-accumulated experts!)
//! - **Pluggable `Qwen4-35B-A3B-EXL3-v3-12GB` (~92–100% VRAM!) Backend** (`mul1` FP16 Tensor-Core prefill +
//!   fused 2-bpw EXL3 MoE + async `O_DIRECT`/`pread` EXL3 `ngram_embedding.safetensors` PLE!)

use crate::config::{qwen4_token_ids, Qwen4Config, Qwen4LayerKind};
use crate::exl3_weights::{
    Exl3Linear, Qwen4Exl3AttnWeights, Qwen4Exl3Weights, Qwen4WeightsFormat,
};
use crate::kernels::{Qwen4OmmaTile, Qwen4PupsMoeTile, Qwen4Sm120Kernels};
use crate::ple::{AsyncPleReader, PleNgramState, PlePrefetchHandle};
use crate::pups_weights::{PupsQ8Linear, Qwen4PupsAttnWeights, Qwen4PupsHcWeights, Qwen4PupsWeights};
use crate::weights::{
    ExpertLoc, Qwen4AttnWeights, Qwen4ExpertLayout, Qwen4HcWeights,
    Qwen4MtpWeights, Qwen4QsaWeights, Qwen4Weights,
};

type ExpertHitList = Vec<(usize, f32, usize)>; // (tok, weight, rank_0_to_7)
type GroupedExpertRec = (usize, u32, ExpertHitList);
type GroupedLaunchEntry<'a> = (usize, u64, &'a [(usize, f32, usize)]);
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_kernels::{
    AttnSm120Kernels, Bf16GemmKernels, GpuContext, RecurrentSm120Kernels, SampleKernels,
};
use nemochonk_quant_lowbit::{
    build_dense_cta_descs, DenseCtaDesc, Exl3MoeTile, Exl3SassKernels, Exl3SassShard,
    LowbitSm120Kernels,
};
use nemochonk_runtime::{
    gumbel::{sample_shared_gumbel, SampleConfig},
    EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary, InferenceAffinity,
    ModelRunner,
};
use nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32;
use nemochonk_tokenizer::{HfBpe, HfChatDialect, Tokenizer};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const DEFAULT_PREFILL_CHUNK: usize = 2048;
const QSA_SPARSE_CHUNK: usize = 128;
const QSA_DECODE_SPLITS: usize = 8;
const STAGE_EXPERT_SLOTS: usize = 32; // 32 * 1.6875 MiB = 54 MiB double-buffered PCIe staging
const MAX_VERIFY_ROWS: usize = 4;
const TC_ATTN_MIN_TOKENS: usize = 16;
const MOE_GROUPED_MIN_TOKENS: usize = 64;
const MAX_WAVE_SLOTS: usize = 4096;

#[inline]
fn env_prefill_chunk() -> usize {
    std::env::var("PUPS_PREFILL_CHUNK")
        .or_else(|_| std::env::var("QWEN4_PREFILL_CHUNK"))
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(512, 4096))
        .unwrap_or(DEFAULT_PREFILL_CHUNK)
}

#[inline]
fn env_pups_unpack_overlap() -> bool {
    std::env::var("PUPS_UNPACK_OVERLAP").as_deref() != Ok("0")
}

/// Resolve Qwen4 `tokenizer.json`, checking root first and falling back to `tokenizer-compat/tokenizer.json`.
pub fn resolve_qwen4_tokenizer_path(model_dir: &Path) -> PathBuf {
    let direct = model_dir.join("tokenizer.json");
    if direct.exists() {
        direct
    } else {
        model_dir.join("tokenizer-compat").join("tokenizer.json")
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4RunnerConfig {
    pub model_dir: PathBuf,
    pub ctx: usize,
    pub use_mtp: bool,
    /// Offload a fraction of cold DDR5 routed experts directly onto VEX-AVX2 CPU cores in parallel with GPU.
    pub use_cpu_f_split: bool,
    pub cpu_f_split_threads: usize,
    pub vram_hot_experts_override: Option<usize>,
}

impl Qwen4RunnerConfig {
    pub fn from_dir(model_dir: impl AsRef<Path>, ctx: usize, use_mtp: bool) -> Self {
        Qwen4RunnerConfig {
            model_dir: model_dir.as_ref().to_path_buf(),
            ctx,
            use_mtp,
            // PCIe Gen5 full-rate async streaming avoids 2-core CPU bottleneck & ensures bit-exact MTP parity!
            use_cpu_f_split: false,
            cpu_f_split_threads: 16,
            vram_hot_experts_override: None,
        }
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Execute one routed NVFP4 SwiGLU expert on CPU using strictly VEX-encoded AVX2+FMA,
/// accumulating `route_weight * down(silu(gate(x)) * up(x))` into `out_f32 [H]`.
#[allow(clippy::too_many_arguments)]
pub fn eval_cpu_nvfp4_expert_f32(
    x_f32: &[f32],
    record: &[u8],
    layout: &Qwen4ExpertLayout,
    gate_s2: f32,
    up_s2: f32,
    down_s2: f32,
    route_weight: f32,
    out_f32: &mut [f32],
) {
    let h = layout.h_dim;
    let i = layout.i_dim;
    let gu_c = i * (h / 2);
    let gu_s = i * (h / 16);
    let dn_c = h * (i / 2);
    let dn_s = h * (i / 16);

    let mut gate = vec![0.0f32; i];
    let mut up = vec![0.0f32; i];
    nvfp4_matmul_f32(
        x_f32,
        &record[layout.gate_codes..layout.gate_codes + gu_c],
        &record[layout.gate_scales..layout.gate_scales + gu_s],
        gate_s2,
        1,
        i,
        h,
        &mut gate,
    );
    nvfp4_matmul_f32(
        x_f32,
        &record[layout.up_codes..layout.up_codes + gu_c],
        &record[layout.up_scales..layout.up_scales + gu_s],
        up_s2,
        1,
        i,
        h,
        &mut up,
    );
    for idx in 0..i {
        gate[idx] = silu_f32(gate[idx]) * up[idx];
    }
    let mut down = vec![0.0f32; h];
    nvfp4_matmul_f32(
        &gate,
        &record[layout.down_codes..layout.down_codes + dn_c],
        &record[layout.down_scales..layout.down_scales + dn_s],
        down_s2,
        1,
        h,
        i,
        &mut down,
    );
    for idx in 0..h {
        out_f32[idx] += route_weight * down[idx];
    }
}

pub enum Qwen4WeightsKind {
    Native(Box<Qwen4Weights>),
    Exl3(Box<Qwen4Exl3Weights>),
    PackOfPups(Box<Qwen4PupsWeights>),
}

/// Wrapper preserving `runner.weights.mtp` compatibility for callers while supporting
/// `NativeNvfp4`, `Exl3` (`Qwen4-35B-A3B-EXL3-v3-12GB`), and `PackOfPups` (`LoyalAI/Pack-of-Pups`)!
pub struct Qwen4WeightsBackend {
    pub mtp: Option<Qwen4MtpWeights>,
    pub kind: Qwen4WeightsKind,
}

impl Qwen4WeightsBackend {
    pub fn format(&self) -> Qwen4WeightsFormat {
        match &self.kind {
            Qwen4WeightsKind::Native(_) => Qwen4WeightsFormat::NativeNvfp4,
            Qwen4WeightsKind::Exl3(_) => Qwen4WeightsFormat::Exl3,
            Qwen4WeightsKind::PackOfPups(_) => Qwen4WeightsFormat::PackOfPups,
        }
    }

    #[inline]
    fn fill_embed_bf16(&self, tokens: &[u32], dst_u16: &mut [u16], h: usize) {
        match &self.kind {
            Qwen4WeightsKind::Native(w) => {
                for (row, &tid) in tokens.iter().enumerate() {
                    let src = &w.embed_tokens_cpu[(tid as usize) * h..(tid as usize + 1) * h];
                    dst_u16[row * h..(row + 1) * h].copy_from_slice(src);
                }
            }
            Qwen4WeightsKind::Exl3(w) => {
                for (row, &tid) in tokens.iter().enumerate() {
                    let src = &w.embed_tokens_cpu[(tid as usize) * h..(tid as usize + 1) * h];
                    dst_u16[row * h..(row + 1) * h].copy_from_slice(src);
                }
            }
            Qwen4WeightsKind::PackOfPups(w) => {
                for (row, &tid) in tokens.iter().enumerate() {
                    w.embed_lookup_bf16(tid, &mut dst_u16[row * h..(row + 1) * h]);
                }
            }
        }
    }

    #[inline]
    fn embed_tokens_cpu(&self) -> &[u16] {
        match &self.kind {
            Qwen4WeightsKind::Native(w) => &w.embed_tokens_cpu,
            Qwen4WeightsKind::Exl3(w) => &w.embed_tokens_cpu,
            Qwen4WeightsKind::PackOfPups(_) => panic!("PackOfPups uses Q8 CPU embeddings"),
        }
    }

    #[inline]
    fn final_hc(&self) -> &Qwen4HcWeights {
        match &self.kind {
            Qwen4WeightsKind::Native(w) => &w.final_hc,
            Qwen4WeightsKind::Exl3(w) => &w.final_hc,
            Qwen4WeightsKind::PackOfPups(_) => panic!("PackOfPups uses Q8 HC"),
        }
    }

    #[inline]
    fn layer_attn_hc(&self, l: usize) -> &Qwen4HcWeights {
        match &self.kind {
            Qwen4WeightsKind::Native(w) => &w.layers[l].attn_hc,
            Qwen4WeightsKind::Exl3(w) => &w.layers[l].attn_hc,
            Qwen4WeightsKind::PackOfPups(_) => panic!("PackOfPups uses Q8 HC"),
        }
    }

    #[inline]
    fn layer_mlp_hc(&self, l: usize) -> &Qwen4HcWeights {
        match &self.kind {
            Qwen4WeightsKind::Native(w) => &w.layers[l].mlp_hc,
            Qwen4WeightsKind::Exl3(w) => &w.layers[l].mlp_hc,
            Qwen4WeightsKind::PackOfPups(_) => panic!("PackOfPups uses Q8 HC"),
        }
    }

    #[inline]
    fn layer_ple(&self, l: usize) -> Option<&crate::weights::Qwen4PleDenseWeights> {
        match &self.kind {
            Qwen4WeightsKind::Native(w) => w.layers[l].ple.as_ref(),
            Qwen4WeightsKind::Exl3(w) => w.layers[l].ple.as_ref(),
            Qwen4WeightsKind::PackOfPups(_) => None,
        }
    }
}

struct GdnLayerState {
    conv_state: DeviceBuf, // [3, 8192] BF16
    ssm_state: DeviceBuf,  // [32, 128, 128] FP32 (2 MiB/layer)
}

struct QsaLayerKv {
    k_codes: DeviceBuf,
    k_scales: DeviceBuf,
    v_codes: DeviceBuf,
    v_scales: DeviceBuf,
    idx_k_tail: DeviceBuf,
    idx_k_blocks: DeviceBuf,
}

impl QsaLayerKv {
    fn alloc(max_ctx: usize) -> EResult<Self> {
        let max_blocks = max_ctx.div_ceil(4).max(1);
        Ok(QsaLayerKv {
            k_codes: DeviceBuf::alloc(max_ctx * 2 * 128)?,
            k_scales: DeviceBuf::alloc(max_ctx * 2 * 16)?,
            v_codes: DeviceBuf::alloc(max_ctx * 2 * 128)?,
            v_scales: DeviceBuf::alloc(max_ctx * 2 * 16)?,
            idx_k_tail: DeviceBuf::alloc(4 * 128 * 2)?,
            idx_k_blocks: DeviceBuf::alloc(max_blocks * 128 * 2)?,
        })
    }
}

struct Qwen4State {
    gdn: Vec<GdnLayerState>,
    qsa: Vec<QsaLayerKv>,
    slot_idx: Vec<usize>,
    ple_conv_state: DeviceBuf,
    ple_ngram: PleNgramState,
    mtp_qsa_kv: Option<QsaLayerKv>,
    /// Fast device-side GDN + PLE snapshot buffer for MTP rollback (`0.09 ms` D2D instead of `60 MiB` D2H!).
    gdn_snap_dev: Option<DeviceBuf>,
}

impl Qwen4State {
    fn alloc(cfg: &Qwen4Config, max_ctx: usize, has_mtp: bool) -> EResult<Self> {
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        let mut slot_idx = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            match cfg.layer_kinds[l] {
                Qwen4LayerKind::Gdn => {
                    slot_idx.push(gdn.len());
                    gdn.push(GdnLayerState {
                        conv_state: DeviceBuf::alloc(3 * 8192 * 2)?,
                        ssm_state: DeviceBuf::alloc(32 * 128 * 128 * 4)?,
                    });
                }
                Qwen4LayerKind::Qsa => {
                    slot_idx.push(qsa.len());
                    qsa.push(QsaLayerKv::alloc(max_ctx)?);
                }
            }
        }
        let ple_state_len = (cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ngram_size; // 9
        let ple_conv_state = DeviceBuf::alloc(ple_state_len * cfg.hc_dim() * 2)?;
        let mtp_qsa_kv = if has_mtp {
            Some(QsaLayerKv::alloc(max_ctx)?)
        } else {
            None
        };
        let gdn_snap_dev = if has_mtp {
            let per_gdn = 3 * 8192 * 2 + 32 * 128 * 128 * 4;
            let total = gdn.len() * per_gdn + ple_conv_state.len();
            // Only allocate device snapshot if >= 1.1 GiB VRAM remains free!
            let (free, _) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
            if free > nemochonk_cuda::MIN_FREE_VRAM + total + (128 << 20) {
                Some(DeviceBuf::alloc(total)?)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Qwen4State {
            gdn,
            qsa,
            slot_idx,
            ple_conv_state,
            ple_ngram: PleNgramState::new(cfg.eos_token_id),
            mtp_qsa_kv,
            gdn_snap_dev,
        })
    }

    fn zero_all_gpu(&mut self, cfg: &Qwen4Config, gpu: &GpuContext, zero_dev_ptr: u64) -> EResult<()> {
        for g in &self.gdn {
            gpu.d2d(g.conv_state.ptr(), zero_dev_ptr, g.conv_state.len(), &gpu.compute)?;
            gpu.d2d(g.ssm_state.ptr(), zero_dev_ptr, g.ssm_state.len(), &gpu.compute)?;
        }
        gpu.d2d(
            self.ple_conv_state.ptr(),
            zero_dev_ptr,
            self.ple_conv_state.len(),
            &gpu.compute,
        )?;
        self.ple_ngram = PleNgramState::new(cfg.eos_token_id);
        Ok(())
    }
}

/// Zero-overhead aliased pointer view inside `Scratch::streams_norm`.
#[derive(Debug, Clone, Copy)]
struct AliasedPtr(u64);

impl AliasedPtr {
    #[inline]
    fn ptr(&self) -> u64 {
        self.0
    }
}

/// Aliased compact scratch (`streams_norm` aliases `work_4096_{a,b}`, wave-bounded MoE scratch!).
#[derive(Clone, Copy)]
struct Elastic4kView {
    streams: u64,
    streams_norm: u64,
    work_8192_a: u64,
    work_8192_b: u64,
    pups_s8_x: u64,
    work_4096_c: u64,
    emb_bf16: u64,
    sub_in: u64,
    sub_out: u64,
    shared_out: u64,
    shared_gu: u64,
    shared_mid: u64,
    x_q_codes: u64,
    // Disjoint-in-time aliases inside shared_out / shared_gu:
    qsa_idx_qk: u64,
    qsa_idx_q: u64,
    qsa_k_raw: u64,
    qsa_v_raw: u64,
    router_logits: u64,
    // Misc [400..408 MiB]
    hc_lowrank: u64,
    pups_s8_sc: u64,
    pups_s8_sum: u64,
    x_q_scales: u64,
    gdn_a: u64,
    gdn_b: u64,
    top_ids: u64,
    top_weights: u64,
    omma_src: [u64; 2],
    omma_dst: [u64; 2],
    omma_wts: [u64; 2],
    omma_tiles: [u64; 2],
    pups_inj_part: u64,
    hc_inject_raw: u64,
    hc_inject_gates: u64,
    shared_gate_raw: u64,
    x_q_s2: u64,
}

impl Elastic4kView {
    fn from_base(base: u64) -> Self {
        const MB: u64 = 1 << 20;
        const KB: u64 = 1 << 10;
        let misc = base + 400 * MB;
        Elastic4kView {
            streams: base,
            streams_norm: base + 64 * MB,
            work_8192_a: base + 128 * MB,
            work_8192_b: base + 192 * MB,
            pups_s8_x: base + 256 * MB,
            work_4096_c: base + 288 * MB,
            emb_bf16: base + 320 * MB,
            sub_in: base + 336 * MB,
            sub_out: base + 352 * MB,
            shared_out: base + 368 * MB,
            shared_gu: base + 384 * MB,
            shared_mid: base + 392 * MB,
            x_q_codes: base + 396 * MB,
            qsa_idx_qk: base + 368 * MB,
            qsa_idx_q: base + 373 * MB,
            qsa_k_raw: base + 377 * MB,
            qsa_v_raw: base + 384 * MB,
            router_logits: base + 388 * MB,
            hc_lowrank: misc,
            pups_s8_sc: misc + 2 * MB,
            pups_s8_sum: misc + 3 * MB,
            x_q_scales: misc + 4 * MB,
            gdn_a: misc + 4 * MB + 512 * KB,
            gdn_b: misc + 4 * MB + 768 * KB,
            top_ids: misc + 5 * MB,
            top_weights: misc + 5 * MB + 128 * KB,
            omma_src: [misc + 5 * MB + 256 * KB, misc + 5 * MB + 384 * KB],
            omma_dst: [misc + 5 * MB + 512 * KB, misc + 5 * MB + 640 * KB],
            omma_wts: [misc + 5 * MB + 768 * KB, misc + 5 * MB + 896 * KB],
            omma_tiles: [misc + 6 * MB, misc + 6 * MB + 128 * KB],
            pups_inj_part: misc + 6 * MB + 256 * KB,
            hc_inject_raw: misc + 6 * MB + 512 * KB,
            hc_inject_gates: misc + 6 * MB + 576 * KB,
            shared_gate_raw: misc + 6 * MB + 640 * KB,
            x_q_s2: misc + 6 * MB + 704 * KB,
        }
    }
}

struct Scratch {
    emb_bf16: DeviceBuf,       // [M, H] (8 MiB at 2048)
    streams: DeviceBuf,        // [M, 4*H] (32 MiB at 2048)
    streams_norm: DeviceBuf,   // [M, 4*H] (32 MiB at 2048; aliases work_4096_{a,b} & MoE wave_buf!)
    /// Aliased [M, 8192] BF16 buffers (32 MiB each at 2048): reused across HC, GDN, QSA, PLE, EXL3!
    work_8192_a: DeviceBuf,
    work_8192_b: DeviceBuf,
    hc_lowrank: DeviceBuf,     // [M, 256] (1 MiB)
    hc_inject_raw: DeviceBuf,  // [M, 4] BF16
    hc_inject_gates: DeviceBuf,// [M, 4] F32
    sub_in: DeviceBuf,         // [M, H] (8 MiB)
    sub_out: DeviceBuf,        // [M, H] (8 MiB)
    // GDN / QSA shared [M, 4096] buffers (a+b alias `streams_norm`, saving 32 MiB @ 2K / 64 MiB @ 4K!)
    work_4096_a: AliasedPtr,   // gdn_z / qsa_q
    work_4096_b: AliasedPtr,   // gdn_o / qsa_gate
    work_4096_c: DeviceBuf,    // qsa_attn_out / exl3_xh
    gdn_a: DeviceBuf,          // [M, 32]
    gdn_b: DeviceBuf,          // [M, 32]
    // QSA small buffers
    qsa_k_raw: DeviceBuf,      // [M, 512] (2 MiB)
    qsa_v_raw: DeviceBuf,      // [M, 512] (2 MiB)
    qsa_part_out: DeviceBuf,   // [QSA_SPARSE_CHUNK, 16, SPLITS, 256] F32 (16 MiB!)
    qsa_part_m: DeviceBuf,     // [QSA_SPARSE_CHUNK, 16, SPLITS] F32
    qsa_part_l: DeviceBuf,     // [QSA_SPARSE_CHUNK, 16, SPLITS] F32
    qsa_idx_qk: DeviceBuf,     // [M, 640] BF16 (2.5 MiB)
    qsa_idx_q: DeviceBuf,      // [M, 4, 128] BF16 (2 MiB)
    qsa_idx_scores: DeviceBuf, // [QSA_SPARSE_CHUNK, max_blocks] F32
    qsa_sel_blocks: DeviceBuf, // [QSA_SPARSE_CHUNK, 512] I32
    qsa_sel_counts: DeviceBuf, // [QSA_SPARSE_CHUNK] I32
    // MoE scratch
    router_logits: DeviceBuf,  // [M, 256] F32 (2 MiB)
    top_ids: DeviceBuf,        // [M, 8] I32
    top_weights: DeviceBuf,    // [M, 8] F32
    shared_gate_raw: DeviceBuf,// [M] BF16
    shared_gu: DeviceBuf,      // [M, 1024] BF16 (4 MiB)
    shared_mid: DeviceBuf,     // [M, 512] BF16 (2 MiB)
    shared_out: DeviceBuf,     // [M, 2048] BF16 (8 MiB)
    routed_f32: DeviceBuf,     // [M, 2048] F32 (16 MiB)
    zero_routed_dev: DeviceBuf,// [M, 2048] F32 (16 MiB)
    cpu_routed_dev: DeviceBuf, // [MAX_VERIFY_ROWS, 2048] F32 (32 KiB)
    cpu_routed_pin: PinnedBuf, // [MAX_VERIFY_ROWS, 2048] F32 (32 KiB)
    cpu_sub_in_pin: PinnedBuf, // [MAX_VERIFY_ROWS, 2048] BF16 (16 KiB)
    router_pin: PinnedBuf,
    router_done: nemochonk_cuda::Event,
    emb_pin: PinnedBuf,
    moe_mid: DeviceBuf,        // [M*8, 512] BF16 (16 MiB)
    // Grouped OMMA.SF NVFP4 MoE activation quant & tile buffers (~6.8 MiB)
    x_q_codes: DeviceBuf,      // [M, H/2] (2 MiB)
    x_q_scales: DeviceBuf,     // [M, H/16] (256 KiB)
    x_q_s2: DeviceBuf,         // [M] F32
    mid_q_codes: DeviceBuf,    // [M*8, I/2] (4 MiB)
    mid_q_scales: DeviceBuf,   // [M*8, I/16] (512 KiB)
    mid_q_s2: DeviceBuf,       // [M*8] F32
    omma_tiles: [DeviceBuf; 2],// [1024] Qwen4OmmaTile (32 KiB each)
    omma_src: [DeviceBuf; 2],  // [M*8] I32
    omma_dst: [DeviceBuf; 2],  // [M*8] I32
    omma_wts: [DeviceBuf; 2],  // [M*8] F32
    omma_meta_pin: [PinnedBuf; 2],
    // Decode double-buffered slot metadata
    slot_rec_ptrs: [DeviceBuf; 2],
    slot_gate_s2: [DeviceBuf; 2],
    slot_up_s2: [DeviceBuf; 2],
    slot_down_s2: [DeviceBuf; 2],
    slot_weights: [DeviceBuf; 2],
    slot_tok_ids: [DeviceBuf; 2],
    slot_out_ids: [DeviceBuf; 2],
    slot_meta_pin: [PinnedBuf; 2],
    /// Double-buffered PCIe staging pool for cold experts (`STAGE_EXPERT_SLOTS * rec_bytes`).
    stage_experts: DeviceBuf,
    disk_stage_pin: [PinnedBuf; 2],
    // MTP scratch
    mtp_last_streams: DeviceBuf,       // [MAX_VERIFY_ROWS, 8192] BF16
    mtp_exp_gu_stage: [DeviceBuf; 2],  // double-buffered [1024, 2048] BF16
    mtp_exp_dn_stage: [DeviceBuf; 2],  // double-buffered [2048, 512] BF16
    mtp_exp_out_f32: DeviceBuf,        // [2048] F32
    // Output logits
    final_hidden: DeviceBuf,           // [M, 2048] BF16
    logits_f32: DeviceBuf,             // [MAX_VERIFY_ROWS, vocab_size] F32
    exl3_lm_bf16: Option<DeviceBuf>,   // [MAX_VERIFY_ROWS, vocab_size] BF16 (EXL3 only!)
    // Pack-of-Pups Q8 IMMA & direct-ternary scratch (None on Native/EXL3!)
    pups_s8_x: Option<DeviceBuf>,        // [M, 8192] i8 (16 MiB)
    pups_s8_sc: Option<DeviceBuf>,       // [M, 64] f32
    pups_s8_sum: Option<DeviceBuf>,      // [M, 64] i32
    pups_mid_s8: Option<DeviceBuf>,      // [M*8, 512] i8 (8 MiB)
    pups_mid_sc: Option<DeviceBuf>,      // [M*8, 4] f32
    pups_d_pos: Option<DeviceBuf>,       // [1] i32 for CUDA-Graph indirect QSA pos
    pups_inj_part: Option<DeviceBuf>,    // [M, 4, 4] f32 (128 KiB) zero-atomic block_inject partials
    pups_x_rep4: Option<DeviceBuf>,      // [4, 8192] bf16 (64 KiB) 4x L2-slice broadcast replication
    pups_wave_ptrs: Option<[DeviceBuf; 2]>,     // [256] u64 per bank for 2-phase L2-hot unpack
    pups_wave_ptrs_pin: Option<[PinnedBuf; 2]>, // [256] u64 pinned host staging
    pups_promo_pin: Option<PinnedBuf>,          // 40 * rec_bytes pinned staging for batched post-prefill swap
    exl3_sk2_partial: Option<DeviceBuf>,        // [32 * 4 * 2 * 256] f32 = 256 KiB for sk2 split-K
    exl3_sk2_barriers: Option<DeviceBuf>,       // [32 * 4] u32 = 512 B (zero-init once; self-resets!)
    exl3_promo_pin: Option<PinnedBuf>,          // 16 * rec_bytes pinned staging for EXL3 post-prefill swap
    alias_pups: bool,
    elastic: Option<Elastic4kView>,
}

impl Scratch {
    #[inline] fn p_emb_bf16(&self) -> u64 { self.elastic.map_or(self.emb_bf16.ptr(), |e| e.emb_bf16) }
    #[inline] fn p_streams(&self) -> u64 { self.elastic.map_or(self.streams.ptr(), |e| e.streams) }
    #[inline] fn p_streams_norm(&self) -> u64 { self.elastic.map_or(self.streams_norm.ptr(), |e| e.streams_norm) }
    #[inline] fn p_work_8192_a(&self) -> u64 { self.elastic.map_or(self.work_8192_a.ptr(), |e| e.work_8192_a) }
    #[inline] fn p_work_8192_b(&self) -> u64 { self.elastic.map_or(self.work_8192_b.ptr(), |e| e.work_8192_b) }
    #[inline] fn p_work_4096_a(&self) -> u64 { self.elastic.map_or(self.work_4096_a.ptr(), |e| e.streams_norm) }
    #[inline] fn p_work_4096_b(&self) -> u64 { self.elastic.map_or(self.work_4096_b.ptr(), |e| e.streams_norm + (32 << 20)) }
    #[inline] fn p_work_4096_c(&self) -> u64 { self.elastic.map_or(self.work_4096_c.ptr(), |e| e.work_4096_c) }
    #[inline] fn p_hc_lowrank(&self) -> u64 { self.elastic.map_or(self.hc_lowrank.ptr(), |e| e.hc_lowrank) }
    #[inline] fn p_hc_inject_raw(&self) -> u64 { self.elastic.map_or(self.hc_inject_raw.ptr(), |e| e.hc_inject_raw) }
    #[inline] fn p_hc_inject_gates(&self) -> u64 { self.elastic.map_or(self.hc_inject_gates.ptr(), |e| e.hc_inject_gates) }
    #[inline] fn p_sub_in(&self) -> u64 { self.elastic.map_or(self.sub_in.ptr(), |e| e.sub_in) }
    #[inline] fn p_sub_out(&self) -> u64 { self.elastic.map_or(self.sub_out.ptr(), |e| e.sub_out) }
    #[inline] fn p_gdn_a(&self) -> u64 { self.elastic.map_or(self.gdn_a.ptr(), |e| e.gdn_a) }
    #[inline] fn p_gdn_b(&self) -> u64 { self.elastic.map_or(self.gdn_b.ptr(), |e| e.gdn_b) }
    #[inline] fn p_qsa_k_raw(&self) -> u64 { self.elastic.map_or(self.qsa_k_raw.ptr(), |e| e.qsa_k_raw) }
    #[inline] fn p_qsa_v_raw(&self) -> u64 { self.elastic.map_or(self.qsa_v_raw.ptr(), |e| e.qsa_v_raw) }
    #[inline] fn p_qsa_idx_qk(&self) -> u64 { self.elastic.map_or(self.qsa_idx_qk.ptr(), |e| e.qsa_idx_qk) }
    #[inline] fn p_qsa_idx_q(&self) -> u64 { self.elastic.map_or(self.qsa_idx_q.ptr(), |e| e.qsa_idx_q) }
    #[inline] fn p_qsa_part_out(&self) -> u64 {
        if self.alias_pups { self.p_work_8192_b() } else { self.qsa_part_out.ptr() }
    }
    #[inline] fn p_router_logits(&self) -> u64 { self.elastic.map_or(self.router_logits.ptr(), |e| e.router_logits) }
    #[inline] fn p_top_ids(&self) -> u64 { self.elastic.map_or(self.top_ids.ptr(), |e| e.top_ids) }
    #[inline] fn p_top_weights(&self) -> u64 { self.elastic.map_or(self.top_weights.ptr(), |e| e.top_weights) }
    #[inline] fn p_shared_gate_raw(&self) -> u64 { self.elastic.map_or(self.shared_gate_raw.ptr(), |e| e.shared_gate_raw) }
    #[inline] fn p_shared_gu(&self) -> u64 { self.elastic.map_or(self.shared_gu.ptr(), |e| e.shared_gu) }
    #[inline] fn p_shared_mid(&self) -> u64 { self.elastic.map_or(self.shared_mid.ptr(), |e| e.shared_mid) }
    #[inline] fn p_shared_out(&self) -> u64 { self.elastic.map_or(self.shared_out.ptr(), |e| e.shared_out) }
    #[inline] fn p_routed_f32(&self, m: usize) -> u64 {
        if self.alias_pups || self.elastic.is_some() {
            if m >= MOE_GROUPED_MIN_TOKENS {
                self.p_work_8192_b()
            } else {
                self.p_work_8192_b() + (16 << 20)
            }
        } else {
            self.routed_f32.ptr()
        }
    }
    #[inline] fn p_x_q_codes(&self) -> u64 { self.elastic.map_or(self.x_q_codes.ptr(), |e| e.x_q_codes) }
    #[inline] fn p_x_q_scales(&self) -> u64 { self.elastic.map_or(self.x_q_scales.ptr(), |e| e.x_q_scales) }
    #[inline] fn p_x_q_s2(&self) -> u64 { self.elastic.map_or(self.x_q_s2.ptr(), |e| e.x_q_s2) }
    #[inline] fn p_omma_tiles(&self, b: usize) -> u64 { self.elastic.map_or(self.omma_tiles[b].ptr(), |e| e.omma_tiles[b]) }
    #[inline] fn p_omma_src(&self, b: usize) -> u64 { self.elastic.map_or(self.omma_src[b].ptr(), |e| e.omma_src[b]) }
    #[inline] fn p_omma_dst(&self, b: usize) -> u64 { self.elastic.map_or(self.omma_dst[b].ptr(), |e| e.omma_dst[b]) }
    #[inline] fn p_omma_wts(&self, b: usize) -> u64 { self.elastic.map_or(self.omma_wts[b].ptr(), |e| e.omma_wts[b]) }
    #[inline] fn p_final_hidden(&self) -> u64 { self.elastic.map_or(self.final_hidden.ptr(), |e| e.sub_in) }
    #[inline] fn p_pups_s8_x(&self) -> u64 { self.elastic.map_or(self.pups_s8_x.as_ref().unwrap().ptr(), |e| e.pups_s8_x) }
    #[inline] fn p_pups_s8_sc(&self) -> u64 { self.elastic.map_or(self.pups_s8_sc.as_ref().unwrap().ptr(), |e| e.pups_s8_sc) }
    #[inline] fn p_pups_s8_sum(&self) -> u64 { self.elastic.map_or(self.pups_s8_sum.as_ref().unwrap().ptr(), |e| e.pups_s8_sum) }
    #[inline] fn p_pups_inj_part(&self) -> u64 { self.elastic.map_or(self.pups_inj_part.as_ref().unwrap().ptr(), |e| e.pups_inj_part) }
}

impl Scratch {
    fn alloc(
        cfg: &Qwen4Config,
        max_chunk: usize,
        max_ctx: usize,
        rec_bytes: usize,
        has_mtp: bool,
        is_exl3: bool,
        is_pups: bool,
        stage_slots_override: Option<usize>,
        alias_pups: bool,
        pin_4k: bool,
    ) -> EResult<Self> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_dim();
        let i = cfg.moe_intermediate_size;
        let max_blocks = max_ctx.div_ceil(4).max(1);
        let pin_chunk = if is_pups && pin_4k {
            max_chunk.max(4096)
        } else {
            max_chunk
        };
        let max_slots = max_chunk * cfg.num_experts_per_tok;
        let pin_slots = pin_chunk * cfg.num_experts_per_tok;
        let max_wave_slots = if is_exl3 {
            max_slots
        } else {
            max_slots.min(MAX_WAVE_SLOTS)
        };
        let max_decode_slots = MAX_VERIFY_ROWS * cfg.num_experts_per_tok;
        let max_omma_tiles = cfg.num_experts + pin_slots.div_ceil(64) + 64;
        let omma_tile_sz = std::mem::size_of::<Qwen4OmmaTile>();
        let omma_pin_bytes =
            (max_omma_tiles * omma_tile_sz + pin_slots * 12).next_multiple_of(4096);
        let mtp_gu_sz = if has_mtp { 2 * i * h * 2 } else { 4096 };
        let mtp_dn_sz = if has_mtp { h * i * 2 } else { 4096 };
        let disk_pin_sz = if is_exl3 || is_pups {
            4096
        } else {
            (STAGE_EXPERT_SLOTS / 2) * rec_bytes
        };
        let stage_bytes = match stage_slots_override {
            Some(0) => 4096,
            Some(n) => n * rec_bytes,
            None => STAGE_EXPERT_SLOTS * rec_bytes,
        };
        let streams_norm = DeviceBuf::alloc(max_chunk * hc * 2)?;
        let work_4096_a = AliasedPtr(streams_norm.ptr());
        let work_4096_b = AliasedPtr(streams_norm.ptr() + (max_chunk * 4096 * 2) as u64);

        Ok(Scratch {
            emb_bf16: DeviceBuf::alloc(max_chunk * h * 2)?,
            streams: DeviceBuf::alloc(max_chunk * hc * 2)?,
            streams_norm,
            work_8192_a: DeviceBuf::alloc(max_chunk * hc * 2)?,
            work_8192_b: DeviceBuf::alloc(max_chunk * hc * 2)?,
            hc_lowrank: DeviceBuf::alloc(max_chunk * cfg.hc_lowrank * 2)?,
            hc_inject_raw: DeviceBuf::alloc(max_chunk * cfg.hc_count * 2)?,
            hc_inject_gates: DeviceBuf::alloc(max_chunk * cfg.hc_count * 4)?,
            sub_in: DeviceBuf::alloc(max_chunk * h * 2)?,
            sub_out: DeviceBuf::alloc(max_chunk * h * 2)?,
            work_4096_a,
            work_4096_b,
            work_4096_c: DeviceBuf::alloc(max_chunk * 4096 * 2)?,
            gdn_a: DeviceBuf::alloc(max_chunk * 32 * 2)?,
            gdn_b: DeviceBuf::alloc(max_chunk * 32 * 2)?,
            qsa_k_raw: DeviceBuf::alloc(max_chunk * 512 * 2)?,
            qsa_v_raw: DeviceBuf::alloc(max_chunk * 512 * 2)?,
            qsa_part_out: if alias_pups {
                DeviceBuf::alloc(4096)?
            } else {
                DeviceBuf::alloc(QSA_SPARSE_CHUNK * 16 * QSA_DECODE_SPLITS * 256 * 4)?
            },
            qsa_part_m: DeviceBuf::alloc(QSA_SPARSE_CHUNK * 16 * QSA_DECODE_SPLITS * 4)?,
            qsa_part_l: DeviceBuf::alloc(QSA_SPARSE_CHUNK * 16 * QSA_DECODE_SPLITS * 4)?,
            qsa_idx_qk: DeviceBuf::alloc(max_chunk * 640 * 2)?,
            qsa_idx_q: DeviceBuf::alloc(max_chunk * 512 * 2)?,
            qsa_idx_scores: DeviceBuf::alloc(QSA_SPARSE_CHUNK * max_blocks * 4)?,
            qsa_sel_blocks: DeviceBuf::alloc(QSA_SPARSE_CHUNK * cfg.indexer_top_blocks().max(1) * 4)?,
            qsa_sel_counts: DeviceBuf::alloc(QSA_SPARSE_CHUNK * 4)?,
            router_logits: DeviceBuf::alloc(max_chunk * cfg.num_experts * 4)?,
            top_ids: DeviceBuf::alloc(max_slots * 4)?,
            top_weights: DeviceBuf::alloc(max_slots * 4)?,
            shared_gate_raw: DeviceBuf::alloc(max_chunk * 2)?,
            shared_gu: DeviceBuf::alloc(max_chunk * 2 * cfg.shared_expert_intermediate_size * 2)?,
            shared_mid: DeviceBuf::alloc(max_chunk * cfg.shared_expert_intermediate_size * 2)?,
            shared_out: DeviceBuf::alloc(max_chunk * h * 2)?,
            routed_f32: if alias_pups {
                DeviceBuf::alloc(4096)?
            } else {
                DeviceBuf::alloc(max_chunk * h * 4)?
            },
            zero_routed_dev: if is_pups {
                // Pack-of-Pups uses `pups_zero_f32_kernel` -> saves 16 MiB VRAM (+19 experts)!
                let z = DeviceBuf::alloc(4096)?;
                z.copy_from_host(&[0u8; 4096])?;
                z
            } else {
                let z = DeviceBuf::alloc(max_chunk * h * 4)?;
                z.copy_from_host(&vec![0u8; max_chunk * h * 4])?;
                z
            },
            cpu_routed_dev: DeviceBuf::alloc(MAX_VERIFY_ROWS * h * 4)?,
            cpu_routed_pin: PinnedBuf::alloc((MAX_VERIFY_ROWS * h * 4).next_multiple_of(4096))?,
            cpu_sub_in_pin: PinnedBuf::alloc((MAX_VERIFY_ROWS * h * 2).next_multiple_of(4096))?,
            router_pin: PinnedBuf::alloc((pin_slots * 8).next_multiple_of(4096))?,
            router_done: nemochonk_cuda::Event::new_sync()?,
            emb_pin: PinnedBuf::alloc((pin_chunk * h * 2).next_multiple_of(4096))?,
            moe_mid: DeviceBuf::alloc(max_wave_slots * i * 2)?,
            x_q_codes: DeviceBuf::alloc(max_chunk * (h / 2))?,
            x_q_scales: DeviceBuf::alloc(max_chunk * (h / 16))?,
            x_q_s2: DeviceBuf::alloc(max_chunk * 4)?,
            mid_q_codes: DeviceBuf::alloc(max_wave_slots * (i / 2))?,
            mid_q_scales: DeviceBuf::alloc(max_wave_slots * (i / 16))?,
            mid_q_s2: DeviceBuf::alloc(max_wave_slots * 4)?,
            omma_tiles: [
                DeviceBuf::alloc(max_omma_tiles * omma_tile_sz)?,
                DeviceBuf::alloc(max_omma_tiles * omma_tile_sz)?,
            ],
            omma_src: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            omma_dst: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            omma_wts: [DeviceBuf::alloc(max_slots * 4)?, DeviceBuf::alloc(max_slots * 4)?],
            omma_meta_pin: [
                PinnedBuf::alloc(omma_pin_bytes)?,
                PinnedBuf::alloc(omma_pin_bytes)?,
            ],
            slot_rec_ptrs: [
                DeviceBuf::alloc(max_slots.max(max_decode_slots) * 8)?,
                DeviceBuf::alloc(max_slots.max(max_decode_slots) * 8)?,
            ],
            slot_gate_s2: [
                DeviceBuf::alloc(max_slots * 4)?,
                DeviceBuf::alloc(max_slots * 4)?,
            ],
            slot_up_s2: [
                DeviceBuf::alloc(max_slots * 4)?,
                DeviceBuf::alloc(max_slots * 4)?,
            ],
            slot_down_s2: [
                DeviceBuf::alloc(max_slots * 4)?,
                DeviceBuf::alloc(max_slots * 4)?,
            ],
            slot_weights: [
                DeviceBuf::alloc(max_slots * 4)?,
                DeviceBuf::alloc(max_slots * 4)?,
            ],
            slot_tok_ids: [
                DeviceBuf::alloc(max_slots * 4)?,
                DeviceBuf::alloc(max_slots * 4)?,
            ],
            slot_out_ids: [
                DeviceBuf::alloc(max_slots * 4)?,
                DeviceBuf::alloc(max_slots * 4)?,
            ],
            slot_meta_pin: [
                PinnedBuf::alloc((max_slots * 32).next_multiple_of(4096))?,
                PinnedBuf::alloc((max_slots * 32).next_multiple_of(4096))?,
            ],
            stage_experts: DeviceBuf::alloc(stage_bytes)?,
            disk_stage_pin: [PinnedBuf::alloc(disk_pin_sz)?, PinnedBuf::alloc(disk_pin_sz)?],
            mtp_last_streams: DeviceBuf::alloc(MAX_VERIFY_ROWS * hc * 2)?,
            mtp_exp_gu_stage: [DeviceBuf::alloc(mtp_gu_sz)?, DeviceBuf::alloc(mtp_gu_sz)?],
            mtp_exp_dn_stage: [DeviceBuf::alloc(mtp_dn_sz)?, DeviceBuf::alloc(mtp_dn_sz)?],
            mtp_exp_out_f32: DeviceBuf::alloc(h * 4)?,
            final_hidden: DeviceBuf::alloc(max_chunk * h * 2)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_ROWS * cfg.vocab_size * 4)?,
            exl3_lm_bf16: if is_exl3 {
                Some(DeviceBuf::alloc(MAX_VERIFY_ROWS * cfg.vocab_size * 2)?)
            } else {
                None
            },
            pups_s8_x: if is_pups {
                Some(DeviceBuf::alloc(max_chunk * hc)?)
            } else {
                None
            },
            pups_s8_sc: if is_pups {
                Some(DeviceBuf::alloc(max_chunk * (hc / 128) * 4)?)
            } else {
                None
            },
            pups_s8_sum: if is_pups {
                Some(DeviceBuf::alloc(max_chunk * (hc / 128) * 4)?)
            } else {
                None
            },
            pups_mid_s8: if is_pups {
                Some(DeviceBuf::alloc(max_wave_slots * i)?)
            } else {
                None
            },
            pups_mid_sc: if is_pups {
                Some(DeviceBuf::alloc(max_wave_slots * (i / 128) * 4)?)
            } else {
                None
            },
            pups_d_pos: if is_pups {
                Some(DeviceBuf::alloc(4)?)
            } else {
                None
            },
            pups_inj_part: if is_pups {
                Some(DeviceBuf::alloc(max_chunk * 4 * 16)?)
            } else {
                None
            },
            pups_x_rep4: if is_pups {
                Some(DeviceBuf::alloc(4 * hc * 2)?)
            } else {
                None
            },
            pups_wave_ptrs: if is_pups {
                Some([DeviceBuf::alloc(4096)?, DeviceBuf::alloc(4096)?])
            } else {
                None
            },
            pups_wave_ptrs_pin: if is_pups {
                Some([PinnedBuf::alloc(4096)?, PinnedBuf::alloc(4096)?])
            } else {
                None
            },
            pups_promo_pin: if is_pups {
                Some(PinnedBuf::alloc((40 * rec_bytes).next_multiple_of(4096))?)
            } else {
                None
            },
            exl3_sk2_partial: if is_exl3 {
                Some(DeviceBuf::alloc(max_decode_slots * 4 * 8 * 256 * 4)?) // 1 MiB supports sk2/sk4/sk8!
            } else {
                None
            },
            exl3_sk2_barriers: if is_exl3 {
                let bytes = max_decode_slots * 4 * 4;
                let buf = DeviceBuf::alloc(bytes)?;
                buf.copy_from_host(&vec![0u8; bytes])?;
                Some(buf)
            } else {
                None
            },
            exl3_promo_pin: if is_exl3 {
                Some(PinnedBuf::alloc((16 * rec_bytes).next_multiple_of(4096))?)
            } else {
                None
            },
            alias_pups,
            elastic: None,
        })
    }
}

struct Exl3SassPlan {
    desc_m8: DeviceBuf,
    desc_m16: Option<DeviceBuf>,
    xh_ptrs_m8: [u64; 3],
    yh_ptrs_m8: [u64; 3],
    xh_ptrs_m16: [u64; 3],
    yh_ptrs_m16: [u64; 3],
    num_groups: usize,
    bits_x2: usize,
    k_dim: usize,
    n_dims: [usize; 3],
    n_shards: usize,
    /// Empirically measured RTX 5070 crossover `M` vs `lowbit_sm120.cubin` `exl3_gemm_f16_tc`.
    default_max_m: usize,
}

impl Exl3SassPlan {
    #[allow(clippy::too_many_arguments)]
    fn build(
        lins: &[&Exl3Linear],
        xh_base: u64,
        xh_cap: usize,
        yh_base: u64,
        yh_cap: usize,
        allow_m16: bool,
        default_max_m: usize,
    ) -> EResult<Option<Self>> {
        let n_shards = lins.len();
        if n_shards == 0 || n_shards > 3 {
            return Ok(None);
        }
        let k_dim = lins[0].k_dim;
        let bits_x2 = lins[0].bits_x2;
        let cb = lins[0].codebook;
        if !k_dim.is_multiple_of(128) {
            return Ok(None);
        }
        let mut n_dims = [0usize; 3];
        for (idx, lin) in lins.iter().enumerate() {
            if lin.k_dim != k_dim
                || lin.bits_x2 != bits_x2
                || lin.codebook != cb
                || !lin.n_dim.is_multiple_of(128)
                || !Exl3SassKernels::supports(bits_x2, cb, k_dim, lin.n_dim)
            {
                return Ok(None);
            }
            n_dims[idx] = lin.n_dim;
        }
        struct SassTileBuilt {
            desc: DeviceBuf,
            xh_ptrs: [u64; 3],
            yh_ptrs: [u64; 3],
            num_groups: usize,
        }
        let build_tile = |m_tile: usize| -> EResult<Option<SassTileBuilt>> {
            let mut xh_ptrs = [0u64; 3];
            let mut yh_ptrs = [0u64; 3];
            let mut x_off = 0usize;
            let mut y_off = 0usize;
            let mut shards = Vec::with_capacity(n_shards);
            for (idx, lin) in lins.iter().enumerate() {
                let x_bytes = m_tile * k_dim * 2;
                let y_bytes = m_tile * lin.n_dim * 2;
                if x_off + x_bytes > xh_cap || y_off + y_bytes > yh_cap {
                    return Ok(None);
                }
                let xp = xh_base + x_off as u64;
                let yp = yh_base + y_off as u64;
                xh_ptrs[idx] = xp;
                yh_ptrs[idx] = yp;
                shards.push(Exl3SassShard {
                    trellis: lin.trellis.ptr(),
                    a_ptr: xp,
                    c_ptr: yp,
                    n_dim: lin.n_dim,
                });
                x_off += x_bytes;
                y_off += y_bytes;
            }
            let mut descs = Vec::new();
            build_dense_cta_descs(bits_x2, m_tile, &shards, &mut descs)?;
            let n_bytes = descs.len() * std::mem::size_of::<DenseCtaDesc>();
            let dev = DeviceBuf::alloc(n_bytes)?;
            let raw = unsafe { std::slice::from_raw_parts(descs.as_ptr() as *const u8, n_bytes) };
            dev.copy_from_host(raw)?;
            Ok(Some(SassTileBuilt {
                desc: dev,
                xh_ptrs,
                yh_ptrs,
                num_groups: descs.len(),
            }))
        };
        let Some(t8) = build_tile(8)? else {
            return Ok(None);
        };
        let (desc_m16, xh_ptrs_m16, yh_ptrs_m16) =
            if allow_m16 && Exl3SassKernels::has_m16(bits_x2, k_dim) {
                match build_tile(16)? {
                    Some(t16) => {
                        debug_assert_eq!(t16.num_groups, t8.num_groups);
                        (Some(t16.desc), t16.xh_ptrs, t16.yh_ptrs)
                    }
                    None => (None, [0; 3], [0; 3]),
                }
            } else {
                (None, [0; 3], [0; 3])
            };
        Ok(Some(Exl3SassPlan {
            desc_m8: t8.desc,
            desc_m16,
            xh_ptrs_m8: t8.xh_ptrs,
            yh_ptrs_m8: t8.yh_ptrs,
            xh_ptrs_m16,
            yh_ptrs_m16,
            num_groups: t8.num_groups,
            bits_x2,
            k_dim,
            n_dims,
            n_shards,
            default_max_m,
        }))
    }
}

struct Exl3SassLayerPlans {
    gdn_qkv_z: Option<Exl3SassPlan>,
    gdn_qkv: Option<Exl3SassPlan>,
    gdn_z: Option<Exl3SassPlan>,
    gdn_out: Option<Exl3SassPlan>,
    qsa_qkv: Option<Exl3SassPlan>,
    qsa_q: Option<Exl3SassPlan>,
    qsa_k: Option<Exl3SassPlan>,
    qsa_v: Option<Exl3SassPlan>,
    qsa_idx_qk: Option<Exl3SassPlan>,
    qsa_o: Option<Exl3SassPlan>,
    shared_gu: Option<Exl3SassPlan>,
    shared_gate: Option<Exl3SassPlan>,
    shared_up: Option<Exl3SassPlan>,
    shared_down: Option<Exl3SassPlan>,
}

struct Exl3SassState {
    kernels: Exl3SassKernels,
    _xh_buf: DeviceBuf,
    _yh_buf: DeviceBuf,
    layers: Vec<Exl3SassLayerPlans>,
    lm_head: Option<Exl3SassPlan>,
    /// Optional uniform override from `NEMOCHONK_EXL3_SASS_MAX_M`; `None` uses measured per-shape crossovers.
    max_m_override: Option<usize>,
    fused: bool,
    use_lm_head: bool,
}

impl Exl3SassState {
    fn maybe_init(
        ew: &Qwen4Exl3Weights,
        lm_head_yh_ptr: u64,
        lm_head_yh_bytes: usize,
    ) -> EResult<Option<Self>> {
        if std::env::var("NEMOCHONK_EXL3_SASS").as_deref() == Ok("0") {
            return Ok(None);
        }
        let max_m_override = std::env::var("NEMOCHONK_EXL3_SASS_MAX_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.min(2048));
        if max_m_override == Some(0) {
            return Ok(None);
        }
        let fused = std::env::var("NEMOCHONK_EXL3_SASS_FUSED").as_deref() != Ok("0");
        let use_lm_head = std::env::var("NEMOCHONK_EXL3_SASS_LM_HEAD").as_deref() != Ok("0");

        let kernels = Exl3SassKernels::load()?;
        // Fits up to 3 * [16, 2048] f16 (192 KiB) or [8, 4096] f16 (64 KiB)
        let xh_cap = 16 * 3 * 2048 * 2;
        // Fits up to [16, 8192 + 4096] f16 (384 KiB) for fused in_proj_qkv + in_proj_z
        let yh_cap = 16 * 12_288 * 2;
        let xh_buf = DeviceBuf::alloc(xh_cap)?;
        let yh_buf = DeviceBuf::alloc(yh_cap)?;
        let xb = xh_buf.ptr();
        let yb = yh_buf.ptr();

        // Measured RTX 5070 L2-flushed end-to-end crossovers vs `exl3_gemm_f16_tc`:
        // - fused gdn_qkv_z (2048x[8192,4096]): 1.34x @ M=512, 1.13x @ M=2048 -> 2048
        // - fused qsa_qkv (2048x[8192,512,512]): 1.31x @ M=512, 1.04x @ M=2048 -> 2048
        // - single qkv/q (2048x8192): 1.18x @ M=256, 0.98x @ M=512 -> 256
        // - shared_gu (2048x[512,512]): 1.88x @ M=128, 0.97x @ M=256 -> 128
        // - gdn_out/qsa_o (4096x2048): 1.23x @ M=128, 0.57x @ M=256 -> 128
        // - qsa_idx_qk (K=6, 2048x640): 2.55x @ M=128, 0.78x @ M=256 -> 128
        // - shared_down (512x2048): 1.69x @ M=32, 0.84x @ M=64 -> 32
        // - lm_head (K=6, 2048x248320): 1.01x @ M=1, 3.85x @ M=4 -> 8 (exact logits_f32 cap)
        let mut layers = Vec::with_capacity(ew.layers.len());
        for lw in &ew.layers {
            let (gdn_qkv_z, gdn_qkv, gdn_z, gdn_out, qsa_qkv, qsa_q, qsa_k, qsa_v, qsa_idx_qk, qsa_o) =
                match &lw.attn {
                    Qwen4Exl3AttnWeights::Gdn(g) => (
                        Exl3SassPlan::build(&[&g.in_proj_qkv, &g.in_proj_z], xb, xh_cap, yb, yh_cap, true, 2048)?,
                        Exl3SassPlan::build(&[&g.in_proj_qkv], xb, xh_cap, yb, yh_cap, true, 256)?,
                        Exl3SassPlan::build(&[&g.in_proj_z], xb, xh_cap, yb, yh_cap, true, 128)?,
                        Exl3SassPlan::build(&[&g.out_proj], xb, xh_cap, yb, yh_cap, true, 128)?,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ),
                    Qwen4Exl3AttnWeights::Qsa(q) => (
                        None,
                        None,
                        None,
                        None,
                        Exl3SassPlan::build(&[&q.q_proj, &q.k_proj, &q.v_proj], xb, xh_cap, yb, yh_cap, true, 2048)?,
                        Exl3SassPlan::build(&[&q.q_proj], xb, xh_cap, yb, yh_cap, true, 256)?,
                        Exl3SassPlan::build(&[&q.k_proj], xb, xh_cap, yb, yh_cap, true, 128)?,
                        Exl3SassPlan::build(&[&q.v_proj], xb, xh_cap, yb, yh_cap, true, 128)?,
                        Exl3SassPlan::build(&[&q.index_qk_proj], xb, xh_cap, yb, yh_cap, true, 128)?,
                        Exl3SassPlan::build(&[&q.o_proj], xb, xh_cap, yb, yh_cap, true, 128)?,
                    ),
                };
            let shared_gu = Exl3SassPlan::build(
                &[&lw.moe.shared_gate_proj, &lw.moe.shared_up_proj],
                xb,
                xh_cap,
                yb,
                yh_cap,
                true,
                128,
            )?;
            let shared_gate = Exl3SassPlan::build(&[&lw.moe.shared_gate_proj], xb, xh_cap, yb, yh_cap, true, 128)?;
            let shared_up = Exl3SassPlan::build(&[&lw.moe.shared_up_proj], xb, xh_cap, yb, yh_cap, true, 128)?;
            let shared_down = Exl3SassPlan::build(&[&lw.moe.shared_down_proj], xb, xh_cap, yb, yh_cap, true, 32)?;
            layers.push(Exl3SassLayerPlans {
                gdn_qkv_z,
                gdn_qkv,
                gdn_z,
                gdn_out,
                qsa_qkv,
                qsa_q,
                qsa_k,
                qsa_v,
                qsa_idx_qk,
                qsa_o,
                shared_gu,
                shared_gate,
                shared_up,
                shared_down,
            });
        }

        // Reuse `scratch.logits_f32` (`4 * 248320 * 4 == 8 * 248320 * 2`) as `[8, vocab]` FP16 staging!
        let lm_head = if use_lm_head {
            Exl3SassPlan::build(&[&ew.lm_head], xb, xh_cap, lm_head_yh_ptr, lm_head_yh_bytes, false, 8)?
        } else {
            None
        };

        Ok(Some(Exl3SassState {
            kernels,
            _xh_buf: xh_buf,
            _yh_buf: yh_buf,
            layers,
            lm_head,
            max_m_override,
            fused,
            use_lm_head,
        }))
    }
}

pub struct Qwen4Runner {
    pub cfg: Qwen4Config,
    pub runner_cfg: Qwen4RunnerConfig,
    pub tokenizer: Arc<HfBpe>,
    pub weights: Qwen4WeightsBackend,
    ple_reader: Option<AsyncPleReader>,
    state: Qwen4State,
    scratch: Scratch,
    /// Dynamic Zipfian LFU-LRU hit counter per `(layer * 256 + expert)`!
    expert_hits: Vec<u32>,
    qwen4_k: Qwen4Sm120Kernels,
    recurrent: RecurrentSm120Kernels,
    attn: AttnSm120Kernels,
    bf16: Bf16GemmKernels,
    lowbit: Option<LowbitSm120Kernels>,
    exl3_sass: Option<Exl3SassState>,
    _sample: SampleKernels,
    unpack_stream: nemochonk_cuda::Stream,
    unpack_done: [nemochonk_cuda::Event; 2],
    unpack_use_done: [nemochonk_cuda::Event; 2],
    cold_ring_done: [nemochonk_cuda::Event; 8],
    gpu: GpuContext,
    model_id: String,
    prefill_chunk: usize,
    pos: usize,
    mtp_last_row: usize,
    pups_graph_l0: Option<nemochonk_cuda::GraphExec>,
    pups_graph_l1_39: Option<nemochonk_cuda::GraphExec>,
    pups_unpack_overlap: bool,
    pups_r2: bool,
    pups_moe_omma: bool,
    pups_nvfp4_opt: bool,
    pups_omma_v3: bool,
    pups_gemv_r1: bool,
    pups_gemv_ld16: bool,
    pups_q8_r1: bool,
    pups_q8_bm64: bool,
    pups_q8_tma: bool,
    pups_wy_v2: bool,
    pups_wy_v3: bool,
    pups_qsa_v3: bool,
    pups_qsa_gqa4: bool,
    pups_moe_dec_r1: bool,
    pups_moe_dec_v3: bool,
    pups_hc_dec_fused: bool,
    pups_decode_promo: bool,
    pups_opt_v2: bool,
    pups_q8_tma_64: bool,
    pups_fused_silu_q: bool,
    pups_elastic_4k: bool,
    pups_lazy_refill: bool,
    pups_wave16_4k: bool,
    pups_dec_moe_v4: bool,
    pups_dec_splitk_v3: bool,
    pups_hc_m1_v2: bool,
    pups_rep4: bool,
    pups_gemv_nodep: bool,
    pups_dec_stack: bool,
    pups_idx_tc: bool,
    pups_qsa_bigchunk: bool,
    pups_hc_fused_md: bool,
    pups_sh_fused_gu: bool,
    pups_stream_off: std::cell::Cell<u64>,
    pups_promote_per_layer: usize,
    // Wall #4 EXL3 2-bpw MoE decode + cold-ring + hybrid CPU/GPU Pack-of-Pups knobs:
    exl3_moe_dec_v2: bool,
    exl3_moe_dec_sk: usize, // 0=off, 2=sk2, 4=sk4, 8=sk8
    exl3_dec_stack: bool,
    exl3_decode_promo: u8, // 0=off, 1=stride8 (default), 2=all (legacy unthrottled)
    exl3_promote_per_layer: usize,
    exl3_cold_ring: bool,
    pups_cold_ring: bool,
    pups_vram_meta_first: bool,
    pups_hybrid_cpu_experts: usize,
    pups_hybrid_cpu_min_cold: usize,
    pups_cpu_pool: Option<crate::pups_cpu::PupsCpuPool>,
    cold_ring_in_flight: [bool; 8],
    cold_ring_cursor: usize,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_lru_promotions: u64,
}

unsafe impl Send for Qwen4Runner {}

struct RecurrentSnapshot {
    /// None when using fast device-side `state.gdn_snap_dev` (`0.09 ms` D2D)!
    host_gdn: Option<Vec<(Vec<u8>, Vec<u8>)>>,
    host_ple_conv: Option<Vec<u8>>,
    ple_ngram: PleNgramState,
}

impl Qwen4Runner {
    pub fn new(runner_cfg: Qwen4RunnerConfig) -> EResult<Self> {
        let gpu = GpuContext::new()?;
        let cfg = Qwen4Config::load(&runner_cfg.model_dir)?;
        let tok = Arc::new(HfBpe::from_file(
            resolve_qwen4_tokenizer_path(&runner_cfg.model_dir),
            HfChatDialect::ChatMlThink,
            vec![qwen4_token_ids::IM_END, qwen4_token_ids::ENDOFTEXT],
        )?);

        let format = Qwen4WeightsFormat::detect(&runner_cfg.model_dir);
        let qwen4_k = Qwen4Sm120Kernels::load()?;
        let recurrent = RecurrentSm120Kernels::load()?;
        let attn = AttnSm120Kernels::load()?;
        let bf16 = Bf16GemmKernels::load()?;
        let sample = SampleKernels::new(cfg.vocab_size, MAX_VERIFY_ROWS)?;
        let lowbit = if format == Qwen4WeightsFormat::Exl3 {
            Some(LowbitSm120Kernels::load()?)
        } else {
            None
        };

        let (weights, ple_reader, rec_bytes, stage_override) = match format {
            Qwen4WeightsFormat::NativeNvfp4 => {
                let mut nw = Qwen4Weights::load(
                    &runner_cfg.model_dir,
                    &cfg,
                    runner_cfg.use_mtp,
                    runner_cfg.vram_hot_experts_override,
                )?;
                let mtp = nw.mtp.take();
                let rb = nw.expert_layout.total_bytes;
                let shard1 = runner_cfg.model_dir.join("model-00001-of-00004.safetensors");
                let ple = if shard1.exists() {
                    let params = cfg
                        .ple_layer_idx()
                        .and_then(|l| nw.layers.get(l))
                        .and_then(|lw| lw.ple.as_ref())
                        .map(|p| p.hash_params.clone())
                        .unwrap_or_default();
                    Some(AsyncPleReader::open(&shard1, params)?)
                } else {
                    None
                };
                (
                    Qwen4WeightsBackend {
                        mtp,
                        kind: Qwen4WeightsKind::Native(Box::new(nw)),
                    },
                    ple,
                    rb,
                    None,
                )
            }
            Qwen4WeightsFormat::Exl3 => {
                let ew = Qwen4Exl3Weights::load(
                    &runner_cfg.model_dir,
                    &cfg,
                    runner_cfg.vram_hot_experts_override,
                )?;
                let rb = ew.expert_layout.total_bytes;
                let ngram = runner_cfg.model_dir.join("ngram_embedding.safetensors");
                let ple = if ngram.exists() {
                    let params = cfg
                        .ple_layer_idx()
                        .and_then(|l| ew.layers.get(l))
                        .and_then(|lw| lw.ple.as_ref())
                        .map(|p| p.hash_params.clone())
                        .unwrap_or_default();
                    Some(AsyncPleReader::open_exl3(&ngram, params)?)
                } else {
                    None
                };
                (
                    Qwen4WeightsBackend {
                        mtp: None,
                        kind: Qwen4WeightsKind::Exl3(Box::new(ew)),
                    },
                    ple,
                    rb,
                    None,
                )
            }
            Qwen4WeightsFormat::PackOfPups => {
                let pw = Qwen4PupsWeights::load(
                    &runner_cfg.model_dir,
                    &cfg,
                    runner_cfg.vram_hot_experts_override,
                )?;
                let rb = pw.expert_layout.total_bytes;
                let stage_ov = if pw.ram_cold_count == 0 {
                    Some(0)
                } else {
                    Some(64)
                };
                let ple = if runner_cfg.model_dir.join("lookup").exists() {
                    let params = cfg
                        .ple_layer_idx()
                        .and_then(|l| pw.layers.get(l))
                        .and_then(|lw| lw.ple.as_ref())
                        .map(|p| p.hash_params.clone())
                        .unwrap_or_default();
                    Some(AsyncPleReader::open_pups(&runner_cfg.model_dir, params)?)
                } else {
                    None
                };
                (
                    Qwen4WeightsBackend {
                        mtp: None,
                        kind: Qwen4WeightsKind::PackOfPups(Box::new(pw)),
                    },
                    ple,
                    rb,
                    stage_ov,
                )
            }
        };

        let has_mtp = weights.mtp.is_some();
        let is_exl3 = format == Qwen4WeightsFormat::Exl3;
        let is_pups = format == Qwen4WeightsFormat::PackOfPups;
        let prefill_chunk = env_prefill_chunk();
        let pups_r2 = std::env::var("PUPS_R1_FALLBACK").as_deref() != Ok("1");
        let pups_moe_omma = std::env::var("PUPS_MOE_OMMA").as_deref() != Ok("0");
        let pups_alias_scratch = is_pups
            && pups_r2
            && pups_moe_omma
            && std::env::var("PUPS_ALIAS_SCRATCH").as_deref() != Ok("0");
        let has_elastic_slots = matches!(
            &weights.kind,
            Qwen4WeightsKind::PackOfPups(pw) if pw.elastic_lend_slots > 0
        );
        let mut state = Qwen4State::alloc(&cfg, runner_cfg.ctx, has_mtp)?;
        let scratch = Scratch::alloc(
            &cfg,
            prefill_chunk,
            runner_cfg.ctx,
            rec_bytes,
            has_mtp,
            is_exl3,
            is_pups,
            stage_override,
            pups_alias_scratch,
            has_elastic_slots,
        )?;
        if is_pups {
            // Opus 5.6 Law #1: pin up to 30 MiB (~62.5%) of 48 MiB RTX 5070 L2 for hot wave buffers!
            // Override with PUPS_PERSIST_L2_MIB=0..30 for single-factor A/B against non-persisting L2.
            let persist_mib: usize = std::env::var("PUPS_PERSIST_L2_MIB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0)
                .min(30);
            if persist_mib > 0 {
                let _ = nemochonk_cuda::set_persisting_l2_cache_size(persist_mib << 20);
            } else {
                let _ = nemochonk_cuda::reset_persisting_l2_cache();
                let _ = nemochonk_cuda::set_persisting_l2_cache_size(0);
            }
            qwen4_k.pups_zero_f32(&gpu.compute, scratch.p_routed_f32(prefill_chunk), prefill_chunk * cfg.hidden_size)?;
            for g in &state.gdn {
                qwen4_k.pups_zero_f32(&gpu.compute, g.conv_state.ptr(), g.conv_state.len() / 4)?;
                qwen4_k.pups_zero_f32(&gpu.compute, g.ssm_state.ptr(), g.ssm_state.len() / 4)?;
            }
            qwen4_k.pups_zero_f32(
                &gpu.compute,
                state.ple_conv_state.ptr(),
                state.ple_conv_state.len() / 4,
            )?;
            state.ple_ngram = PleNgramState::new(cfg.eos_token_id);
        } else {
            state.zero_all_gpu(&cfg, &gpu, scratch.zero_routed_dev.ptr())?;
        }
        gpu.compute.synchronize()?;
        let expert_hits = vec![0u32; cfg.num_layers * cfg.num_experts];
        let pups_nvfp4_opt = std::env::var("PUPS_NVFP4_OPT").as_deref() == Ok("1");
        let pups_omma_v3 = std::env::var("PUPS_OMMA_V3").as_deref() != Ok("0");
        let pups_gemv_r1 = std::env::var("PUPS_GEMV_R1").as_deref() == Ok("1");
        let pups_gemv_ld16 = std::env::var("PUPS_GEMV_LD16").as_deref() == Ok("1");
        let pups_q8_r1 = std::env::var("PUPS_Q8_R1").as_deref() != Ok("0");
        let pups_q8_bm64 = std::env::var("PUPS_Q8_BM64").as_deref() != Ok("0");
        let pups_q8_tma = std::env::var("PUPS_Q8_TMA").as_deref() != Ok("0");
        let pups_wy_v2 = std::env::var("PUPS_WY_V2").as_deref() == Ok("1");
        let pups_wy_v3 = std::env::var("PUPS_WY_V3").as_deref() != Ok("0");
        let pups_qsa_v3 = std::env::var("PUPS_QSA_V3").as_deref() == Ok("1");
        let pups_qsa_gqa4 = std::env::var("PUPS_QSA_GQA4").as_deref() != Ok("0");
        let pups_moe_dec_r1 = std::env::var("PUPS_MOE_DEC_R1").as_deref() == Ok("1");
        let pups_moe_dec_v3 = std::env::var("PUPS_MOE_DEC_V3").as_deref() != Ok("0");
        let pups_hc_dec_fused = std::env::var("PUPS_HC_DEC_FUSED").as_deref() != Ok("0");
        let pups_decode_promo = std::env::var("PUPS_DECODE_PROMO").as_deref() != Ok("0");
        let pups_opt_v2 = std::env::var("PUPS_OPT_V2").as_deref() == Ok("1");
        let pups_q8_tma_64 = std::env::var("PUPS_Q8_TMA_64").as_deref() != Ok("0");
        let pups_fused_silu_q = std::env::var("PUPS_FUSED_SILU_Q").as_deref() != Ok("0");
        let pups_elastic_4k = std::env::var("PUPS_ELASTIC_4K").as_deref() == Ok("1");
        let pups_lazy_refill = std::env::var("PUPS_LAZY_REFILL").as_deref() == Ok("1");
        let pups_wave16_4k = std::env::var("PUPS_WAVE16_4K").as_deref() != Ok("0");
        let pups_dec_moe_v4 = std::env::var("PUPS_DEC_MOE_V4").as_deref() == Ok("1");
        let pups_dec_splitk_v3 = std::env::var("PUPS_DEC_SPLITK_V3").as_deref() != Ok("0");
        let pups_hc_m1_v2 = std::env::var("PUPS_HC_M1_V2").as_deref() == Ok("1");
        let pups_rep4 = std::env::var("PUPS_REP4").as_deref() != Ok("0");
        let pups_gemv_nodep = std::env::var("PUPS_GEMV_NODEP").as_deref() == Ok("1");
        let pups_dec_stack = std::env::var("PUPS_DEC_STACK").as_deref() != Ok("0");
        let pups_idx_tc = std::env::var("PUPS_IDX_TC").as_deref() != Ok("0");
        let pups_qsa_bigchunk = std::env::var("PUPS_QSA_BIGCHUNK").as_deref() != Ok("0");
        let pups_hc_fused_md = std::env::var("PUPS_HC_FUSED_MD").as_deref() == Ok("1");
        let pups_sh_fused_gu = std::env::var("PUPS_SH_FUSED_GU").as_deref() != Ok("0");
        let pups_promote_per_layer: usize = std::env::var("PUPS_PROMOTE_PER_LAYER")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let exl3_moe_dec_v2 = std::env::var("EXL3_MOE_DEC_V2").as_deref() != Ok("0");
        let exl3_moe_dec_sk: usize = match std::env::var("EXL3_MOE_DEC_SK2").as_deref() {
            Ok("0") | Ok("off") => 0,
            Ok("2") => 2,
            Ok("4") => 4,
            Ok("8") => 8,
            Ok("auto") | Ok("9") => 9, // n<=3 -> sk8, n>=4 -> sk4
            Ok("1") => 2,
            _ => 9, // default auto (n<=3 -> sk8, n>=4 -> sk4: 100.58 raw, 105.05 mtp, 103.90 tg128!)
        };
        let exl3_dec_stack = std::env::var("EXL3_DEC_STACK").as_deref() != Ok("0");
        let exl3_decode_promo: u8 = match std::env::var("EXL3_DECODE_PROMO").as_deref() {
            Ok("0") | Ok("off") => 0,
            Ok("2") | Ok("all") => 2,
            _ => 1, // default stride8 matching Pack-of-Pups (fixes 40x/tok sync stall!)
        };
        let exl3_promote_per_layer: usize = std::env::var("EXL3_PROMOTE_PER_LAYER")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let exl3_cold_ring = std::env::var("EXL3_COLD_RING").as_deref() == Ok("1");
        let pups_cold_ring = std::env::var("PUPS_COLD_RING").as_deref() == Ok("1");
        let pups_vram_meta_first = std::env::var("PUPS_VRAM_META_FIRST").as_deref() == Ok("1");
        let pups_hybrid_cpu_experts: usize = std::env::var("PUPS_HYBRID_CPU_EXPERTS")
            .ok()
            .and_then(|s| s.parse().ok())
            .map(|v: usize| v.min(MAX_VERIFY_ROWS))
            .unwrap_or(0);
        let pups_hybrid_cpu_min_cold: usize = std::env::var("PUPS_HYBRID_CPU_MIN_COLD")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let pups_cpu_pool = if pups_hybrid_cpu_experts > 0 {
            if let Qwen4WeightsKind::PackOfPups(pw) = &weights.kind {
                if pw.ram_cold_count > 0 {
                    let step_lut = pw.meta.build_step_lut();
                    let s2048 = pw.meta.signs.get("2048").cloned().unwrap_or_default();
                    let s512 = pw.meta.signs.get("512").cloned().unwrap_or_default();
                    if s2048.len() == cfg.hidden_size && s512.len() == cfg.moe_intermediate_size {
                        Some(crate::pups_cpu::PupsCpuPool::new(
                            1,
                            MAX_VERIFY_ROWS,
                            step_lut,
                            s2048,
                            s512,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let cold_ring_done = [
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
            nemochonk_cuda::Event::new()?,
        ];

        let exl3_sass = match &weights.kind {
            Qwen4WeightsKind::Exl3(ew) => Exl3SassState::maybe_init(
                ew,
                scratch.logits_f32.ptr(),
                scratch.logits_f32.len(),
            )?,
            _ => None,
        };

        let model_id = runner_cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen4-35B-A3B")
            .to_string();

        Ok(Qwen4Runner {
            cfg,
            runner_cfg,
            tokenizer: tok,
            weights,
            ple_reader,
            state,
            scratch,
            expert_hits,
            qwen4_k,
            recurrent,
            attn,
            bf16,
            lowbit,
            exl3_sass,
            _sample: sample,
            gpu,
            model_id,
            prefill_chunk,
            pos: 0,
            mtp_last_row: 0,
            pups_graph_l0: None,
            pups_graph_l1_39: None,
            unpack_stream: nemochonk_cuda::Stream::new(1)?,
            unpack_done: [nemochonk_cuda::Event::new_sync()?, nemochonk_cuda::Event::new_sync()?],
            unpack_use_done: [nemochonk_cuda::Event::new_sync()?, nemochonk_cuda::Event::new_sync()?],
            pups_unpack_overlap: env_pups_unpack_overlap(),
            pups_r2,
            pups_moe_omma,
            pups_nvfp4_opt,
            pups_omma_v3,
            pups_gemv_r1,
            pups_gemv_ld16,
            pups_q8_r1,
            pups_q8_bm64,
            pups_q8_tma,
            pups_wy_v2,
            pups_wy_v3,
            pups_qsa_v3,
            pups_qsa_gqa4,
            pups_moe_dec_r1,
            pups_moe_dec_v3,
            pups_hc_dec_fused,
            pups_decode_promo,
            pups_opt_v2,
            pups_q8_tma_64,
            pups_fused_silu_q,
            pups_elastic_4k,
            pups_lazy_refill,
            pups_wave16_4k,
            pups_dec_moe_v4,
            pups_dec_splitk_v3,
            pups_hc_m1_v2,
            pups_rep4,
            pups_gemv_nodep,
            pups_dec_stack,
            pups_idx_tc,
            pups_qsa_bigchunk,
            pups_hc_fused_md,
            pups_sh_fused_gu,
            pups_stream_off: std::cell::Cell::new(0),
            pups_promote_per_layer,
            exl3_moe_dec_v2,
            exl3_moe_dec_sk,
            exl3_dec_stack,
            exl3_decode_promo,
            exl3_promote_per_layer,
            exl3_cold_ring,
            pups_cold_ring,
            pups_vram_meta_first,
            pups_hybrid_cpu_experts,
            pups_hybrid_cpu_min_cold,
            pups_cpu_pool,
            cold_ring_done,
            cold_ring_in_flight: [false; 8],
            cold_ring_cursor: 0,
            total_drafts: 0,
            total_accepted: 0,
            total_lru_promotions: 0,
        })
    }

    pub fn weights_format(&self) -> Qwen4WeightsFormat {
        self.weights.format()
    }

    pub fn vram_hot_experts(&self) -> usize {
        match &self.weights.kind {
            Qwen4WeightsKind::Native(w) => w.vram_hot_count,
            Qwen4WeightsKind::Exl3(w) => w.vram_hot_count,
            Qwen4WeightsKind::PackOfPups(w) => w.vram_hot_count,
        }
    }

    pub fn ram_cold_experts(&self) -> usize {
        match &self.weights.kind {
            Qwen4WeightsKind::Native(w) => w.ram_cold_count,
            Qwen4WeightsKind::Exl3(w) => w.ram_cold_count,
            Qwen4WeightsKind::PackOfPups(w) => w.ram_cold_count,
        }
    }

    pub fn ple_is_ram_resident(&self) -> bool {
        self.ple_reader.as_ref().is_some_and(AsyncPleReader::is_ram_resident)
    }

    pub fn ple_ram_bytes(&self) -> usize {
        self.ple_reader.as_ref().map_or(0, AsyncPleReader::ram_bytes)
    }

    pub fn disk_cold_experts(&self) -> usize {
        match &self.weights.kind {
            Qwen4WeightsKind::Native(w) => w.disk_cold_count,
            Qwen4WeightsKind::Exl3(_) | Qwen4WeightsKind::PackOfPups(_) => 0,
        }
    }

    pub fn pups_thp_arena(&self) -> bool {
        match &self.weights.kind {
            Qwen4WeightsKind::PackOfPups(pw) => pw.ram_pool_is_thp(),
            _ => false,
        }
    }

    pub fn pups_elastic_slots(&self) -> usize {
        match &self.weights.kind {
            Qwen4WeightsKind::PackOfPups(pw) => pw.elastic_lend_slots,
            _ => 0,
        }
    }

    pub fn reset_stats(&mut self) {
        self.total_drafts = 0;
        self.total_accepted = 0;
        self.total_lru_promotions = 0;
    }

    /// Reference token-by-token (`m=1`) prefill logits for `verify-prefill` comparison.
    pub fn prefill_logits_sequential(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        self.reset_sequence()?;
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            self.forward_target(&[tok], pos, false)?;
        }
        self.pos = prompt_ids.len();
        self.download_logits(1)
    }

    /// Compute MTP step-0 logits `[vocab_size]` conditioned on `next_tok` right after `prefill_tokens`.
    pub fn mtp_step0_logits(&self, next_tok: u32) -> EResult<Option<Vec<f32>>> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(None);
        };
        let Some(mtp_kv) = &self.state.mtp_qsa_kv else {
            return Ok(None);
        };
        self.run_mtp_forward_logits(mtp, mtp_kv, self.mtp_last_row, next_tok, self.pos - 1)
            .map(Some)
    }

    fn reset_sequence(&mut self) -> EResult<()> {
        if matches!(self.weights.kind, Qwen4WeightsKind::PackOfPups(_)) {
            let _ = nemochonk_cuda::reset_persisting_l2_cache();
            for g in &self.state.gdn {
                self.qwen4_k.pups_zero_f32(&self.gpu.compute, g.conv_state.ptr(), g.conv_state.len() / 4)?;
                self.qwen4_k.pups_zero_f32(&self.gpu.compute, g.ssm_state.ptr(), g.ssm_state.len() / 4)?;
            }
            self.qwen4_k.pups_zero_f32(
                &self.gpu.compute,
                self.state.ple_conv_state.ptr(),
                self.state.ple_conv_state.len() / 4,
            )?;
            self.state.ple_ngram = PleNgramState::new(self.cfg.eos_token_id);
        } else {
            self.state
                .zero_all_gpu(&self.cfg, &self.gpu, self.scratch.zero_routed_dev.ptr())?;
        }
        self.pos = 0;
        Ok(())
    }

    /// Execute a prebuilt pure-SASS `exl3_dense_k56` plan for 1..=3 shards sharing `x`.
    /// Returns `Ok(false)` (leaving outputs untouched) if `m` exceeds `max_m` or no plan applies.
    fn run_exl3_sass_plan(
        &self,
        sass: &Exl3SassState,
        plan: &Exl3SassPlan,
        x: u64,
        suhs: [u64; 3],
        svhs: [u64; 3],
        outs: [u64; 3],
        m: usize,
        allow_multi_tile: bool,
    ) -> EResult<bool> {
        let max_m = sass.max_m_override.unwrap_or(plan.default_max_m);
        if m == 0 || m > max_m {
            return Ok(false);
        }
        if !allow_multi_tile && m > 8 && plan.desc_m16.is_none() {
            return Ok(false);
        }
        let lb = self.lowbit.as_ref().expect("lowbit kernels loaded for EXL3");
        let k_dim = plan.k_dim;
        let mut off = 0usize;
        while off < m {
            let rem = m - off;
            let (m_tile, d_desc, xh_ptrs, yh_ptrs) = match plan.desc_m16.as_ref() {
                Some(d16) if rem > 8 => (16usize, d16.ptr(), plan.xh_ptrs_m16, plan.yh_ptrs_m16),
                _ => (8usize, plan.desc_m8.ptr(), plan.xh_ptrs_m8, plan.yh_ptrs_m8),
            };
            let rows = rem.min(m_tile);
            lb.exl3_had128_bf16_to_f16_multi3(
                &self.gpu.compute,
                x + (off * k_dim * 2) as u64,
                k_dim,
                rows,
                m_tile == 16,
                &[
                    (suhs[0], xh_ptrs[0]),
                    (suhs[1], xh_ptrs[1]),
                    (suhs[2], xh_ptrs[2]),
                ],
                plan.n_shards,
            )?;
            sass.kernels.launch_dense_k56(
                &self.gpu.compute,
                plan.bits_x2,
                m_tile,
                k_dim,
                d_desc,
                plan.num_groups,
            )?;
            lb.exl3_had128_f16_to_bf16_multi3(
                &self.gpu.compute,
                rows,
                &[
                    (yh_ptrs[0], svhs[0], outs[0] + (off * plan.n_dims[0] * 2) as u64, plan.n_dims[0]),
                    (yh_ptrs[1], svhs[1], outs[1] + (off * plan.n_dims[1] * 2) as u64, plan.n_dims[1]),
                    (yh_ptrs[2], svhs[2], outs[2] + (off * plan.n_dims[2] * 2) as u64, plan.n_dims[2]),
                ],
                plan.n_shards,
            )?;
            off += rows;
        }
        Ok(true)
    }

    #[inline]
    fn try_exl3_sass_single(
        &self,
        pick: impl FnOnce(&Exl3SassState) -> Option<&Exl3SassPlan>,
        lin: &Exl3Linear,
        x: u64,
        out: u64,
        m: usize,
        allow_multi_tile: bool,
    ) -> EResult<bool> {
        let Some(sass) = self.exl3_sass.as_ref() else {
            return Ok(false);
        };
        let Some(plan) = pick(sass) else {
            return Ok(false);
        };
        self.run_exl3_sass_plan(
            sass,
            plan,
            x,
            [lin.suh.ptr(), 0, 0],
            [lin.svh.ptr(), 0, 0],
            [out, 0, 0],
            m,
            allow_multi_tile,
        )
    }

    /// Execute one EXL3 linear projection: `y = H_128(H_128(x * suh) @ W_hat) * svh`.
    /// Uses `scratch.work_4096_c` for `xh` (`m * K <= 2048 * 4096`) and `yh_tmp` for `yh`!
    fn exl3_linear(&self, lin: &Exl3Linear, x: u64, yh_tmp: u64, out: u64, m: usize) -> EResult<()> {
        let lb = self.lowbit.as_ref().expect("lowbit kernels loaded for EXL3");
        let xh_buf = self.scratch.work_4096_c.ptr();
        lb.exl3_had128(&self.gpu.compute, x, lin.suh.ptr(), xh_buf, m, lin.k_dim, true)?;
        lb.exl3_gemv(
            &self.gpu.compute,
            xh_buf,
            lin.trellis.ptr(),
            yh_tmp,
            m,
            lin.k_dim,
            lin.n_dim,
            lin.bits_x2,
            lin.codebook,
        )?;
        lb.exl3_had128(&self.gpu.compute, yh_tmp, lin.svh.ptr(), out, m, lin.n_dim, false)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn bf16_linear_fast(
        &self,
        w: u64,
        x: u64,
        out: u64,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> EResult<()> {
        if m >= 128 && n >= 256 && k.is_multiple_of(32) && n.is_multiple_of(8) {
            let (ob, of) = if out_f32 { (0, out) } else { (out, 0) };
            self.qwen4_k
                .bf16_gemm_tc(&self.gpu.compute, w, x, ob, of, m, n, k)
        } else {
            self.bf16
                .linear(&self.gpu.compute, w, x, out, m, n, k, out_f32)
        }
    }

    fn run_hc_pre(&self, hc: &Qwen4HcWeights, m: usize, out_buf: u64) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;

        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            hc.hc_norm.ptr(),
            self.scratch.streams_norm.ptr(),
            m,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.bf16_linear_fast(
            hc.mix_down.ptr(),
            self.scratch.streams_norm.ptr(),
            self.scratch.hc_lowrank.ptr(),
            m,
            lr,
            hc_dim,
            false,
        )?;
        self.qwen4_k.silu_scaled_inplace(
            &self.gpu.compute,
            self.scratch.hc_lowrank.ptr(),
            m * lr,
            1.0 / (hc_cnt as f32),
        )?;
        self.bf16_linear_fast(
            hc.mix_up.ptr(),
            self.scratch.hc_lowrank.ptr(),
            self.scratch.work_8192_a.ptr(),
            m,
            hc_dim,
            lr,
            false,
        )?;
        let (inj_raw, inj_gates) = if let Some(inj_w) = &hc.block_inject {
            self.bf16.linear(
                &self.gpu.compute,
                inj_w.ptr(),
                self.scratch.streams_norm.ptr(),
                self.scratch.hc_inject_raw.ptr(),
                m,
                hc_cnt,
                hc_dim,
                false,
            )?;
            (self.scratch.hc_inject_raw.ptr(), self.scratch.hc_inject_gates.ptr())
        } else {
            (0, 0)
        };
        self.qwen4_k.hc_mix_split(
            &self.gpu.compute,
            self.scratch.work_8192_a.ptr(),
            self.scratch.streams_norm.ptr(),
            inj_raw,
            out_buf,
            inj_gates,
            m,
            h,
            hc_cnt,
        )
    }

    /// Run QSA attention core (shared by Native BF16 QSA, EXL3 QSA, and MTP QSA!)
    /// Assumes `qsa_q` (`work_4096_a`), `qsa_gate` (`work_4096_b`), `qsa_idx_qk`, and FP4 KV are populated.
    #[allow(clippy::too_many_arguments)]
    fn run_qsa_core(
        &self,
        idx_q_ln: u64,
        idx_k_ln: u64,
        kv: &QsaLayerKv,
        m: usize,
        start_pos: usize,
        reuse_existing_index: bool,
    ) -> EResult<()> {
        let end_pos = start_pos + m;
        let num_full_blocks = end_pos / self.cfg.indexer_compress_ratio;
        let top_k_blocks = self.cfg.indexer_top_blocks();
        let use_sparse = end_pos > self.cfg.indexer_budget && num_full_blocks > top_k_blocks;

        if !reuse_existing_index {
            self.qwen4_k.qsa_indexer_prep(
                &self.gpu.compute,
                self.scratch.qsa_idx_qk.ptr(),
                idx_q_ln,
                idx_k_ln,
                self.scratch.qsa_idx_q.ptr(),
                kv.idx_k_tail.ptr(),
                kv.idx_k_blocks.ptr(),
                m,
                start_pos,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta,
            )?;
        }

        // Fast Tensor-Core FP4-KV FlashAttention-2 Prefill for dense prefill (M >= 16, ZERO part_out scratch!)
        if m >= TC_ATTN_MIN_TOKENS && !use_sparse {
            return self.qwen4_k.qsa_fp4_prefill_tc(
                &self.gpu.compute,
                self.scratch.work_4096_a.ptr(),
                kv.k_codes.ptr(),
                kv.k_scales.ptr(),
                kv.v_codes.ptr(),
                kv.v_scales.ptr(),
                self.scratch.work_4096_b.ptr(),
                self.scratch.work_4096_c.ptr(),
                m,
                start_pos,
            );
        }

        // Decode (M <= 15) OR sparse attention (`end_pos > 2048`): run in sub-chunks <= QSA_SPARSE_CHUNK (128)
        let mut off = 0usize;
        while off < m {
            let sub_m = (m - off).min(QSA_SPARSE_CHUNK);
            let sub_start = start_pos + off;
            let (sel_blks, sel_cnts) = if use_sparse {
                if !reuse_existing_index {
                    self.qwen4_k.qsa_indexer_scores(
                        &self.gpu.compute,
                        self.scratch.qsa_idx_q.ptr() + (off * 512 * 2) as u64,
                        kv.idx_k_blocks.ptr(),
                        self.scratch.qsa_idx_scores.ptr(),
                        sub_m,
                        sub_start,
                        num_full_blocks,
                    )?;
                    self.qwen4_k.qsa_select_top_blocks(
                        &self.gpu.compute,
                        self.scratch.qsa_idx_scores.ptr(),
                        self.scratch.qsa_sel_blocks.ptr(),
                        self.scratch.qsa_sel_counts.ptr(),
                        sub_m,
                        num_full_blocks,
                        top_k_blocks,
                    )?;
                }
                (self.scratch.qsa_sel_blocks.ptr(), self.scratch.qsa_sel_counts.ptr())
            } else {
                (0, 0)
            };
            let sub_end = sub_start + sub_m;
            let splits = if sub_end <= 128 {
                1
            } else if sub_end <= 512 {
                4
            } else {
                QSA_DECODE_SPLITS
            };
            self.qwen4_k.qsa_fp4_decode_and_gate(
                &self.gpu.compute,
                self.scratch.work_4096_a.ptr() + (off * 4096 * 2) as u64,
                kv.k_codes.ptr(),
                kv.k_scales.ptr(),
                kv.v_codes.ptr(),
                kv.v_scales.ptr(),
                sel_blks,
                sel_cnts,
                self.scratch.work_4096_b.ptr() + (off * 4096 * 2) as u64,
                self.scratch.p_qsa_part_out(),
                self.scratch.qsa_part_m.ptr(),
                self.scratch.qsa_part_l.ptr(),
                self.scratch.work_4096_c.ptr() + (off * 4096 * 2) as u64,
                sub_m,
                sub_start,
                num_full_blocks,
                top_k_blocks,
                splits,
            )?;
            off += sub_m;
        }
        Ok(())
    }

    fn run_qsa(
        &self,
        qsa_w: &Qwen4QsaWeights,
        kv: &QsaLayerKv,
        m: usize,
        start_pos: usize,
        reuse_existing_index: bool,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let q_out_n = self.cfg.num_q_heads * self.cfg.head_dim * 2; // 8192
        let kv_n = self.cfg.num_kv_heads * self.cfg.head_dim; // 512

        self.bf16_linear_fast(
            qsa_w.q_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.work_8192_a.ptr(),
            m,
            q_out_n,
            h,
            false,
        )?;
        self.bf16_linear_fast(
            qsa_w.k_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.bf16_linear_fast(
            qsa_w.v_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.qwen4_k.qsa_qkv_prep_fp4_store(
            &self.gpu.compute,
            self.scratch.work_8192_a.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            qsa_w.q_norm.ptr(),
            qsa_w.k_norm.ptr(),
            self.scratch.work_4096_a.ptr(),
            self.scratch.work_4096_b.ptr(),
            kv.k_codes.ptr(),
            kv.k_scales.ptr(),
            kv.v_codes.ptr(),
            kv.v_scales.ptr(),
            m,
            start_pos,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta,
        )?;
        if !reuse_existing_index {
            let idx_n = (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim;
            self.bf16_linear_fast(
                qsa_w.index_qk_proj.ptr(),
                self.scratch.sub_in.ptr(),
                self.scratch.qsa_idx_qk.ptr(),
                m,
                idx_n,
                h,
                false,
            )?;
        }
        self.run_qsa_core(
            qsa_w.idx_q_ln.ptr(),
            qsa_w.idx_k_ln.ptr(),
            kv,
            m,
            start_pos,
            reuse_existing_index,
        )?;
        self.bf16_linear_fast(
            qsa_w.o_proj.ptr(),
            self.scratch.work_4096_c.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            self.cfg.num_q_heads * self.cfg.head_dim,
            false,
        )
    }

    /// Dynamic Zipfian LFU-LRU swap (max 1 promotion per layer per decode step, ZERO extra RAM!):
    /// Swaps `hot_global_e` (currently in `Ram(rslot)` and already staged in VRAM at `stage_ptr`)
    /// with the lowest-frequency VRAM expert in the SAME layer!
    fn maybe_promote_hot_expert_native(
        gpu: &GpuContext,
        w: &mut Qwen4Weights,
        expert_hits: &[u32],
        layer: usize,
        num_e: usize,
        cand_eid: usize,
        cand_rslot: u32,
        cand_stage_ptr: u64,
    ) -> EResult<bool> {
        let cand_g = layer * num_e + cand_eid;
        let cand_hits = expert_hits[cand_g];
        if cand_hits < 3 || w.vram_hot_count == 0 || w.ram_expert_pool.is_none() {
            return Ok(false);
        }
        // Find lowest-hit VRAM expert in this same layer
        let mut victim: Option<(usize, u32, u32)> = None;
        for e in 0..num_e {
            let g = layer * num_e + e;
            if let ExpertLoc::Vram(vslot) = w.expert_locs[g] {
                let h = expert_hits[g];
                if victim.is_none_or(|(_, _, vh)| h < vh) {
                    victim = Some((g, vslot, h));
                }
            }
        }
        let Some((victim_g, vslot, vhits)) = victim else {
            return Ok(false);
        };
        if cand_hits < vhits.saturating_add(2) {
            return Ok(false);
        }
        // Safe swap: wait for compute to finish reading victim VRAM & stage_ptr, then D2H victim -> ram[rslot], D2D stage -> vram[vslot]!
        gpu.compute.synchronize()?;
        let rb = w.expert_layout.total_bytes;
        let vram_ptr = w.vram_expert_ptr(vslot);
        let ram_pool = w.ram_expert_pool.as_mut().unwrap().as_mut_slice();
        let ram_dst = &mut ram_pool[(cand_rslot as usize) * rb..(cand_rslot as usize + 1) * rb];
        gpu.d2h(ram_dst, vram_ptr, &gpu.dma)?;
        gpu.d2d(vram_ptr, cand_stage_ptr, rb, &gpu.dma)?;
        gpu.dma.synchronize()?;
        w.expert_locs[victim_g] = ExpertLoc::Ram(cand_rslot);
        w.expert_locs[cand_g] = ExpertLoc::Vram(vslot);
        Ok(true)
    }

    fn maybe_promote_hot_expert_exl3(
        gpu: &GpuContext,
        w: &mut Qwen4Exl3Weights,
        expert_hits: &[u32],
        layer: usize,
        num_e: usize,
        cand_eid: usize,
        cand_rslot: u32,
        cand_stage_ptr: u64,
    ) -> EResult<bool> {
        let cand_g = layer * num_e + cand_eid;
        let cand_hits = expert_hits[cand_g];
        if cand_hits < 4 || w.vram_hot_count == 0 || w.ram_expert_pool.is_none() {
            return Ok(false);
        }
        let mut victim: Option<(usize, u32, u32)> = None;
        for e in 0..num_e {
            let g = layer * num_e + e;
            if let ExpertLoc::Vram(vslot) = w.expert_locs[g] {
                let h = expert_hits[g];
                if victim.is_none_or(|(_, _, vh)| h < vh) {
                    victim = Some((g, vslot, h));
                }
            }
        }
        let Some((victim_g, vslot, vhits)) = victim else {
            return Ok(false);
        };
        if cand_hits < vhits.saturating_add(2) {
            return Ok(false);
        }
        gpu.compute.synchronize()?;
        let rb = w.expert_layout.total_bytes;
        let vram_ptr = w.vram_expert_ptr(vslot);
        let ram_pool = w.ram_expert_pool.as_mut().unwrap().as_mut_slice();
        let ram_dst = &mut ram_pool[(cand_rslot as usize) * rb..(cand_rslot as usize + 1) * rb];
        gpu.d2h(ram_dst, vram_ptr, &gpu.dma)?;
        gpu.d2d(vram_ptr, cand_stage_ptr, rb, &gpu.dma)?;
        gpu.dma.synchronize()?;
        w.expert_locs[victim_g] = ExpertLoc::Ram(cand_rslot);
        w.expert_locs[cand_g] = ExpertLoc::Vram(vslot);
        Ok(true)
    }

    /// Execute 256E NVFP4 MoE:
    /// - Prefill (`m >= OMMA_MIN_TOKENS`): Grouped SM120 `OMMA.SF` (`m16n8k64`) + double-buffered PCIe waves!
    /// - Decode (`m < OMMA_MIN_TOKENS`): Dynamic Zipfian LFU-LRU VRAM + simultaneous 16-core VEX-AVX2 CPU + PCIe split!
    fn run_moe_native(&mut self, layer: usize, m: usize) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let i = self.cfg.moe_intermediate_size;
        let k_top = self.cfg.num_experts_per_tok;
        let num_e = self.cfg.num_experts;
        let total_slots = m * k_top;
        let sf = self.cfg.shared_expert_intermediate_size;

        let (router_ptr, sg_ptr, sgp_ptr, sup_ptr, sdp_ptr) = {
            let Qwen4WeightsKind::Native(nw) = &self.weights.kind else {
                unreachable!();
            };
            let mw = &nw.layers[layer].moe;
            (
                mw.router_gate.ptr(),
                mw.shared_gate.ptr(),
                mw.shared_gate_proj.ptr(),
                mw.shared_up_proj.ptr(),
                mw.shared_down_proj.ptr(),
            )
        };

        // 1. Router BF16 -> FP32 logits -> FP32 softmax -> top-8 -> renorm
        self.bf16_linear_fast(
            router_ptr,
            self.scratch.sub_in.ptr(),
            self.scratch.router_logits.ptr(),
            m,
            num_e,
            h,
            true,
        )?;
        self.qwen4_k.moe_router_topk8(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            self.scratch.top_ids.ptr(),
            self.scratch.top_weights.ptr(),
            m,
        )?;

        // 2. Async pinned D2H of top-8 routing decisions overlapped behind shared expert (+ sub_in D2H on decode!)
        let ids_bytes = total_slots * 4;
        let wts_bytes = total_slots * 4;
        {
            let pin = self.scratch.router_pin.as_mut_slice();
            self.gpu.d2h(&mut pin[0..ids_bytes], self.scratch.top_ids.ptr(), &self.gpu.compute)?;
            self.gpu.d2h(
                &mut pin[ids_bytes..ids_bytes + wts_bytes],
                self.scratch.top_weights.ptr(),
                &self.gpu.compute,
            )?;
        }
        let use_omma = m >= MOE_GROUPED_MIN_TOKENS;
        let prep_cpu_split = self.runner_cfg.use_cpu_f_split && m <= MAX_VERIFY_ROWS;
        // Deterministic rank-ordered slot stores (ZERO atomicAdd!) for ALL non-OMMA calls (m < 64,
        // fitting directly inside scratch.routed_f32 [PREFILL_CHUNK, H] with ZERO extra VRAM!).
        let use_det_slots = !use_omma && total_slots <= self.prefill_chunk && !prep_cpu_split;
        if prep_cpu_split {
            let sub_pin = self.scratch.cpu_sub_in_pin.as_mut_slice();
            self.gpu.d2h(&mut sub_pin[..m * h * 2], self.scratch.sub_in.ptr(), &self.gpu.compute)?;
        }
        self.scratch.router_done.record(&self.gpu.compute)?;

        // Async zero routed_f32 [M, H] (skipped when `use_det_slots`: all m*8 slots are overwritten!)
        if !use_det_slots {
            self.qwen4_k.pups_zero_f32(
                &self.gpu.compute,
                self.scratch.routed_f32.ptr(),
                m * h,
            )?;
        }

        // Quantize sub_in ONCE to row-major blk16 NVFP4 when using Grouped OMMA.SF prefill!
        if use_omma {
            self.qwen4_k.quant_bf16_to_nvfp4_rowmajor(
                &self.gpu.compute,
                self.scratch.sub_in.ptr(),
                self.scratch.x_q_codes.ptr(),
                self.scratch.x_q_scales.ptr(),
                self.scratch.x_q_s2.ptr(),
                m,
                h,
            )?;
        }

        // Shared expert (BF16 in VRAM) overlapped with router D2H!
        self.bf16.linear(
            &self.gpu.compute,
            sg_ptr,
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            m,
            1,
            h,
            false,
        )?;
        self.bf16_linear_fast(
            sgp_ptr,
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gu.ptr(),
            m,
            sf,
            h,
            false,
        )?;
        self.bf16_linear_fast(
            sup_ptr,
            self.scratch.sub_in.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            sf,
            h,
            false,
        )?;
        self.qwen4_k.swiglu_split_bf16(
            &self.gpu.compute,
            self.scratch.shared_gu.ptr(),
            self.scratch.sub_out.ptr(),
            self.scratch.shared_mid.ptr(),
            m * sf,
        )?;
        self.bf16_linear_fast(
            sdp_ptr,
            self.scratch.shared_mid.ptr(),
            self.scratch.shared_out.ptr(),
            m,
            h,
            sf,
            false,
        )?;

        self.scratch.router_done.synchronize()?;


        // Partition slots into hot-VRAM, cold-DDR5, and disk-overflow
        #[derive(Clone, Copy)]
        enum ColdSrc {
            Ram(u32),
            Disk(u32),
        }
        let mut vram_by_e: Vec<GroupedExpertRec> = Vec::new();
        let mut vram_idx_by_e = [u16::MAX; 256];
        let mut ram_slots: Vec<(usize, usize, f32, usize, u32)> = Vec::new();
        let mut disk_slots: Vec<(usize, usize, f32, usize, u32)> = Vec::new();

        {
            let Qwen4WeightsKind::Native(nw) = &self.weights.kind else {
                unreachable!();
            };
            let pin = self.scratch.router_pin.as_slice();
            let h_ids = unsafe { std::slice::from_raw_parts(pin.as_ptr() as *const i32, total_slots) };
            let h_wts =
                unsafe { std::slice::from_raw_parts(pin[ids_bytes..].as_ptr() as *const f32, total_slots) };
            for tok in 0..m {
                for r in 0..k_top {
                    let idx = tok * k_top + r;
                    let eid = h_ids[idx] as usize;
                    let wt = h_wts[idx];
                    let global_e = layer * num_e + eid;
                    if m <= MAX_VERIFY_ROWS {
                        self.expert_hits[global_e] = self.expert_hits[global_e].saturating_add(1);
                    }
                    match nw.expert_locs[global_e] {
                        ExpertLoc::Vram(slot) => {
                            let vi = vram_idx_by_e[eid];
                            if vi == u16::MAX {
                                vram_idx_by_e[eid] = vram_by_e.len() as u16;
                                vram_by_e.push((eid, slot, vec![(tok, wt, r)]));
                            } else {
                                vram_by_e[vi as usize].2.push((tok, wt, r));
                            }
                        }
                        ExpertLoc::Ram(slot) => ram_slots.push((tok, eid, wt, r, slot)),
                        ExpertLoc::Disk(slot) => disk_slots.push((tok, eid, wt, r, slot)),
                    }
                }
            }
        }

        // Simultaneous VEX-AVX2 CPU + PCIe Gen5 split on cold RAM experts during decode!
        let cpu_count = if prep_cpu_split && ram_slots.len() >= 2 {
            // ~40% of cold RAM experts on 16-core DDR5 (76 GB/s) simultaneously with PCIe Gen5 (53.8 GB/s)!
            (ram_slots.len() * 2 / 5).max(1)
        } else {
            0
        };
        let cpu_cold = &ram_slots[..cpu_count];

        type UniqueColdEntry = (usize, ColdSrc, ExpertHitList);
        let mut unique_cold: Vec<UniqueColdEntry> = Vec::new();
        let mut cold_idx_by_eid = [u16::MAX; 256];
        let mut push_cold = |tok: usize, eid: usize, wt: f32, r: usize, src: ColdSrc| {
            let ci = cold_idx_by_eid[eid];
            if ci == u16::MAX {
                cold_idx_by_eid[eid] = unique_cold.len() as u16;
                unique_cold.push((eid, src, vec![(tok, wt, r)]));
            } else {
                unique_cold[ci as usize].2.push((tok, wt, r));
            }
        };
        for &(tok, eid, wt, r, rslot) in &ram_slots[cpu_count..] {
            push_cold(tok, eid, wt, r, ColdSrc::Ram(rslot));
        }
        for &(tok, eid, wt, r, dslot) in &disk_slots {
            push_cold(tok, eid, wt, r, ColdSrc::Disk(dslot));
        }

        // Decode CPU input slice from pinned buffer (ZERO extra GPU sync!)
        let cpu_x_f32: Vec<f32> = if !cpu_cold.is_empty() {
            let sub_pin = self.scratch.cpu_sub_in_pin.as_slice();
            let u16s = unsafe { std::slice::from_raw_parts(sub_pin.as_ptr() as *const u16, m * h) };
            u16s.iter().map(|&b| bf16_to_f32(b)).collect()
        } else {
            Vec::new()
        };

        let mut bank_in_flight = [false, false];
        let mut promo_candidate: Option<(usize, u32, u64)> = None;

        // Helper: launch a batch of `(eid, rec_ptr, &[(tok, wt)])` via OMMA.SF (prefill) OR scalar GEMV (decode)
        let launch_grouped_batch = |bank: usize,
                                    bank_in_flight: &mut [bool; 2],
                                    scratch: &mut Scratch,
                                    gpu: &GpuContext,
                                    qwen4_k: &Qwen4Sm120Kernels,
                                    scales_ref: &[crate::weights::ExpertScales],
                                    entries: &[GroupedLaunchEntry<'_>]|
         -> EResult<()> {
            if entries.is_empty() {
                return Ok(());
            }
            if bank_in_flight[bank] {
                gpu.compute_done[bank].synchronize()?;
            }
            if use_omma {
                // Build compact Qwen4OmmaTiles (up to 64 tokens/tile) in pinned memory,
                // sliced into sub-waves of `<= MAX_WAVE_SLOTS` routes so `moe_mid`/`mid_q_*` stay compact!
                let mut tiles = Vec::with_capacity(entries.len() * 2);
                let mut src_toks = Vec::new();
                let mut compact_rows = Vec::new();
                let mut wts = Vec::new();
                let mut subwaves: Vec<(usize, usize, usize, usize)> = Vec::new();
                let mut w_t0 = 0usize;
                let mut w_r0 = 0usize;
                for &(eid, rec_ptr, hits) in entries {
                    let sc = scales_ref[layer * num_e + eid];
                    for chunk in hits.chunks(64) {
                        if src_toks.len() - w_r0 + chunk.len() > MAX_WAVE_SLOTS && src_toks.len() > w_r0 {
                            subwaves.push((w_t0, tiles.len() - w_t0, w_r0, src_toks.len() - w_r0));
                            w_t0 = tiles.len();
                            w_r0 = src_toks.len();
                        }
                        let start = (src_toks.len() - w_r0) as i32;
                        for &(tok, wt, _r) in chunk {
                            compact_rows.push((src_toks.len() - w_r0) as i32);
                            src_toks.push(tok as i32);
                            wts.push(wt);
                        }
                        tiles.push(Qwen4OmmaTile {
                            rec_ptr,
                            gate_s2: sc.gate_s2,
                            up_s2: sc.up_s2,
                            down_s2: sc.down_s2,
                            tile_start: start,
                            tile_len: chunk.len() as i32,
                        });
                    }
                }
                if tiles.len() > w_t0 {
                    subwaves.push((w_t0, tiles.len() - w_t0, w_r0, src_toks.len() - w_r0));
                }
                let t_sz = std::mem::size_of::<Qwen4OmmaTile>();
                let t_bytes = tiles.len() * t_sz;
                let s_bytes = src_toks.len() * 4;
                let pin = scratch.omma_meta_pin[bank].as_mut_slice();
                let o1 = t_bytes;
                let o2 = o1 + s_bytes;
                let o3 = o2 + s_bytes;
                pin[..o1].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(tiles.as_ptr() as *const u8, t_bytes)
                });
                pin[o1..o2].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(src_toks.as_ptr() as *const u8, s_bytes)
                });
                pin[o2..o3].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(compact_rows.as_ptr() as *const u8, s_bytes)
                });
                pin[o3..o3 + s_bytes].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(wts.as_ptr() as *const u8, s_bytes)
                });
                let pin_ro = scratch.omma_meta_pin[bank].as_slice();
                gpu.h2d(scratch.omma_tiles[bank].ptr(), &pin_ro[..o1], &gpu.compute)?;
                gpu.h2d(scratch.omma_src[bank].ptr(), &pin_ro[o1..o2], &gpu.compute)?;
                gpu.h2d(scratch.omma_dst[bank].ptr(), &pin_ro[o2..o3], &gpu.compute)?;
                gpu.h2d(scratch.omma_wts[bank].ptr(), &pin_ro[o3..o3 + s_bytes], &gpu.compute)?;

                for (t_off, n_tiles, r_off, n_routes) in subwaves {
                    let tp = scratch.omma_tiles[bank].ptr() + (t_off * t_sz) as u64;
                    let sp = scratch.omma_src[bank].ptr() + (r_off * 4) as u64;
                    let dp = scratch.omma_dst[bank].ptr() + (r_off * 4) as u64;
                    let wtp = scratch.omma_wts[bank].ptr() + (r_off * 4) as u64;
                    qwen4_k.moe_nvfp4_omma_gate_up_swiglu(
                        &gpu.compute,
                        scratch.x_q_codes.ptr(),
                        scratch.x_q_scales.ptr(),
                        scratch.x_q_s2.ptr(),
                        tp,
                        sp,
                        dp,
                        scratch.moe_mid.ptr(),
                        n_tiles,
                        h,
                        i,
                    )?;
                    qwen4_k.quant_bf16_to_nvfp4_rowmajor(
                        &gpu.compute,
                        scratch.moe_mid.ptr(),
                        scratch.mid_q_codes.ptr(),
                        scratch.mid_q_scales.ptr(),
                        scratch.mid_q_s2.ptr(),
                        n_routes,
                        i,
                    )?;
                    qwen4_k.moe_nvfp4_omma_down_accum(
                        &gpu.compute,
                        scratch.mid_q_codes.ptr(),
                        scratch.mid_q_scales.ptr(),
                        scratch.mid_q_s2.ptr(),
                        tp,
                        dp,
                        sp,
                        wtp,
                        scratch.routed_f32.ptr(),
                        n_tiles,
                        h,
                        i,
                    )?;
                }
            } else {
                // Fast decode path (M < 64): deterministic slot stores on M <= MAX_VERIFY_ROWS!
                let mut flat = Vec::new();
                for &(eid, rec_ptr, hits) in entries {
                    for &(tok, wt, r) in hits {
                        let out_id = if use_det_slots { tok * k_top + r } else { tok };
                        flat.push((tok, eid, wt, out_id, rec_ptr));
                    }
                }
                let n = flat.len();
                let pin = scratch.slot_meta_pin[bank].as_mut_slice();
                let off_gs2 = n * 8;
                let off_us2 = off_gs2 + n * 4;
                let off_ds2 = off_us2 + n * 4;
                let off_wts = off_ds2 + n * 4;
                let off_tids = off_wts + n * 4;
                let off_oids = off_tids + n * 4;
                for (idx, &(tok, eid, wt, oid, dev_ptr)) in flat.iter().enumerate() {
                    let sc = scales_ref[layer * num_e + eid];
                    pin[idx * 8..(idx + 1) * 8].copy_from_slice(&dev_ptr.to_le_bytes());
                    pin[off_gs2 + idx * 4..off_gs2 + (idx + 1) * 4]
                        .copy_from_slice(&sc.gate_s2.to_le_bytes());
                    pin[off_us2 + idx * 4..off_us2 + (idx + 1) * 4]
                        .copy_from_slice(&sc.up_s2.to_le_bytes());
                    pin[off_ds2 + idx * 4..off_ds2 + (idx + 1) * 4]
                        .copy_from_slice(&sc.down_s2.to_le_bytes());
                    pin[off_wts + idx * 4..off_wts + (idx + 1) * 4]
                        .copy_from_slice(&wt.to_le_bytes());
                    pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                        .copy_from_slice(&(tok as i32).to_le_bytes());
                    pin[off_oids + idx * 4..off_oids + (idx + 1) * 4]
                        .copy_from_slice(&(oid as i32).to_le_bytes());
                }
                let pin_ro = scratch.slot_meta_pin[bank].as_slice();
                gpu.h2d(scratch.slot_rec_ptrs[bank].ptr(), &pin_ro[0..off_gs2], &gpu.compute)?;
                gpu.h2d(scratch.slot_gate_s2[bank].ptr(), &pin_ro[off_gs2..off_us2], &gpu.compute)?;
                gpu.h2d(scratch.slot_up_s2[bank].ptr(), &pin_ro[off_us2..off_ds2], &gpu.compute)?;
                gpu.h2d(scratch.slot_down_s2[bank].ptr(), &pin_ro[off_ds2..off_wts], &gpu.compute)?;
                gpu.h2d(scratch.slot_weights[bank].ptr(), &pin_ro[off_wts..off_tids], &gpu.compute)?;
                gpu.h2d(scratch.slot_tok_ids[bank].ptr(), &pin_ro[off_tids..off_oids], &gpu.compute)?;
                gpu.h2d(
                    scratch.slot_out_ids[bank].ptr(),
                    &pin_ro[off_oids..off_oids + n * 4],
                    &gpu.compute,
                )?;
                qwen4_k.moe_nvfp4_gate_up_swiglu(
                    &gpu.compute,
                    scratch.sub_in.ptr(),
                    scratch.slot_rec_ptrs[bank].ptr(),
                    scratch.slot_gate_s2[bank].ptr(),
                    scratch.slot_up_s2[bank].ptr(),
                    scratch.slot_tok_ids[bank].ptr(),
                    scratch.moe_mid.ptr(),
                    n,
                    h,
                    i,
                )?;
                qwen4_k.moe_nvfp4_down_accum(
                    &gpu.compute,
                    scratch.moe_mid.ptr(),
                    scratch.slot_rec_ptrs[bank].ptr(),
                    scratch.slot_down_s2[bank].ptr(),
                    scratch.slot_weights[bank].ptr(),
                    scratch.slot_out_ids[bank].ptr(),
                    scratch.routed_f32.ptr(),
                    n,
                    h,
                    i,
                    use_det_slots,
                )?;
            }
            gpu.compute_done[bank].record(&gpu.compute)?;
            bank_in_flight[bank] = true;
            Ok(())
        };

        // Run VRAM hot experts + simultaneous CPU VEX-AVX2 + double-buffered PCIe cold waves!
        let half_stage = STAGE_EXPERT_SLOTS / 2;
        let mut cpu_accum = vec![0.0f32; if cpu_cold.is_empty() { 0 } else { m * h }];

        {
            let Qwen4WeightsKind::Native(nw) = &self.weights.kind else {
                unreachable!();
            };
            let rec_bytes = nw.expert_layout.total_bytes;
            let ram_slice_opt = nw.ram_expert_pool.as_ref().map(|p| p.as_slice());
            let scales_ref = &nw.expert_scales;
            let lay = nw.expert_layout;
            let cpu_threads = self.runner_cfg.cpu_f_split_threads;
            let scratch_ref = &mut self.scratch;
            let gpu_ref = &self.gpu;
            let qwen4_k_ref = &self.qwen4_k;
            let expert_hits_ref = &self.expert_hits;

            // Overlap wave-0 cold RAM PCIe DMA (bank 1) directly behind `vram_batch` (bank 0)!
            let mut wave0_ram_entries: Vec<GroupedLaunchEntry<'_>> = Vec::new();
            let wave0_is_ram_only = !unique_cold.is_empty()
                && ram_slice_opt.is_some()
                && unique_cold
                    .iter()
                    .take(half_stage)
                    .all(|x| matches!(x.1, ColdSrc::Ram(_)));
            if wave0_is_ram_only {
                let ram_pool = ram_slice_opt.expect("ram_expert_pool");
                let chunk0 = &unique_cold[..unique_cold.len().min(half_stage)];
                let bank_base =
                    scratch_ref.stage_experts.ptr() + (half_stage * rec_bytes) as u64;
                wave0_ram_entries.reserve(chunk0.len());
                for (j, (eid, src, hits)) in chunk0.iter().enumerate() {
                    let dst = bank_base + (j * rec_bytes) as u64;
                    if let ColdSrc::Ram(rslot) = *src {
                        let off = (rslot as usize) * rec_bytes;
                        gpu_ref.h2d(dst, &ram_pool[off..off + rec_bytes], &gpu_ref.dma)?;
                        if m <= MAX_VERIFY_ROWS && unique_cold.len() <= half_stage {
                            let gh = expert_hits_ref[layer * num_e + *eid];
                            if promo_candidate.is_none_or(|(pe, _, _)| {
                                gh > expert_hits_ref[layer * num_e + pe]
                            }) {
                                promo_candidate = Some((*eid, rslot, dst));
                            }
                        }
                    }
                    wave0_ram_entries.push((*eid, dst, hits.as_slice()));
                }
                gpu_ref.stage_done[1].record(&gpu_ref.dma)?;
            }

            // Launch VRAM hot experts immediately on bank 0!
            if !vram_by_e.is_empty() {
                let entries: Vec<_> = vram_by_e
                    .iter()
                    .map(|(eid, vslot, hits)| (*eid, nw.vram_expert_ptr(*vslot), hits.as_slice()))
                    .collect();
                launch_grouped_batch(
                    0,
                    &mut bank_in_flight,
                    scratch_ref,
                    gpu_ref,
                    qwen4_k_ref,
                    scales_ref,
                    &entries,
                )?;
            }

            std::thread::scope(|scope| -> EResult<()> {
                let mut cpu_handles = Vec::new();
                if !cpu_cold.is_empty() {
                    if let Some(ram_pool) = ram_slice_opt {
                        let x_ref = &cpu_x_f32;
                        let n_workers = cpu_threads.max(1).min(cpu_cold.len());
                        let chunk_sz = cpu_cold.len().div_ceil(n_workers);
                        for part in cpu_cold.chunks(chunk_sz) {
                            cpu_handles.push(scope.spawn(move || {
                                let mut local = vec![0.0f32; m * h];
                                for &(tok, eid, wt, _r, rslot) in part {
                                    let sc = scales_ref[layer * num_e + eid];
                                    let off = (rslot as usize) * lay.total_bytes;
                                    eval_cpu_nvfp4_expert_f32(
                                        &x_ref[tok * h..(tok + 1) * h],
                                        &ram_pool[off..off + lay.total_bytes],
                                        &lay,
                                        sc.gate_s2,
                                        sc.up_s2,
                                        sc.down_s2,
                                        wt,
                                        &mut local[tok * h..(tok + 1) * h],
                                    );
                                }
                                local
                            }));
                        }
                    }
                }

                for (wave_idx, chunk) in unique_cold.chunks(half_stage).enumerate() {
                    let bank = (wave_idx + 1) & 1;
                    if wave_idx == 0 && wave0_is_ram_only {
                        gpu_ref.compute.wait_event(&gpu_ref.stage_done[1])?;
                        launch_grouped_batch(
                            1,
                            &mut bank_in_flight,
                            scratch_ref,
                            gpu_ref,
                            qwen4_k_ref,
                            scales_ref,
                            &wave0_ram_entries,
                        )?;
                        continue;
                    }
                    let has_disk = chunk.iter().any(|x| matches!(x.1, ColdSrc::Disk(_)));
                    if bank_in_flight[bank] {
                        if has_disk {
                            gpu_ref.compute_done[bank].synchronize()?;
                        } else {
                            gpu_ref.dma.wait_event(&gpu_ref.compute_done[bank])?;
                        }
                    }
                    if has_disk {
                        let pin = scratch_ref.disk_stage_pin[bank].as_mut_slice();
                        let mut disk_tasks: Vec<(u32, &mut [u8])> = Vec::new();
                        let mut rest = pin;
                        for (_, src, _) in chunk.iter() {
                            let (slot_buf, tail) = rest.split_at_mut(rec_bytes);
                            rest = tail;
                            if let ColdSrc::Disk(dslot) = *src {
                                disk_tasks.push((dslot, slot_buf));
                            }
                        }
                        if disk_tasks.len() == 1 {
                            let (dslot, buf) = disk_tasks.pop().unwrap();
                            nw.read_disk_expert(dslot, buf)?;
                        } else {
                            let dfiles = &nw.disk_shard_files;
                            let drefs = &nw.disk_expert_refs;
                            let lay_ref = &nw.expert_layout;
                            std::thread::scope(|io_scope| -> EResult<()> {
                                let mut handles = Vec::with_capacity(disk_tasks.len());
                                for (dslot, buf) in disk_tasks {
                                    handles.push(io_scope.spawn(move || {
                                        Qwen4Weights::read_disk_expert_parts(
                                            lay_ref, dfiles, drefs, dslot, buf,
                                        )
                                    }));
                                }
                                for hnd in handles {
                                    hnd.join().expect("disk pread thread panicked")?;
                                }
                                Ok(())
                            })?;
                        }
                    }
                    let bank_base =
                        scratch_ref.stage_experts.ptr() + (bank * half_stage * rec_bytes) as u64;
                    let mut entries: Vec<GroupedLaunchEntry<'_>> = Vec::with_capacity(chunk.len());
                    for (j, (eid, src, hits)) in chunk.iter().enumerate() {
                        let dst = bank_base + (j * rec_bytes) as u64;
                        match *src {
                            ColdSrc::Ram(rslot) => {
                                let ram_pool = ram_slice_opt.expect("ram_expert_pool");
                                let off = (rslot as usize) * rec_bytes;
                                gpu_ref.h2d(dst, &ram_pool[off..off + rec_bytes], &gpu_ref.dma)?;
                                // Track hottest RAM expert in the LAST wave for zero-extra-PCIe LFU-LRU promotion!
                                if m <= MAX_VERIFY_ROWS && wave_idx + 1 == unique_cold.len().div_ceil(half_stage) {
                                    let gh = expert_hits_ref[layer * num_e + *eid];
                                    if promo_candidate.is_none_or(|(pe, _, _)| gh > expert_hits_ref[layer * num_e + pe]) {
                                        promo_candidate = Some((*eid, rslot, dst));
                                    }
                                }
                            }
                            ColdSrc::Disk(_) => {
                                let pin = scratch_ref.disk_stage_pin[bank].as_slice();
                                gpu_ref.h2d(dst, &pin[j * rec_bytes..(j + 1) * rec_bytes], &gpu_ref.dma)?;
                            }
                        }
                        entries.push((*eid, dst, hits.as_slice()));
                    }
                    gpu_ref.stage_done[bank].record(&gpu_ref.dma)?;
                    gpu_ref.compute.wait_event(&gpu_ref.stage_done[bank])?;
                    launch_grouped_batch(
                        bank,
                        &mut bank_in_flight,
                        scratch_ref,
                        gpu_ref,
                        qwen4_k_ref,
                        scales_ref,
                        &entries,
                    )?;
                }

                for handle in cpu_handles {
                    let part_acc = handle.join().expect("cpu F-split worker panicked");
                    for idx in 0..m * h {
                        cpu_accum[idx] += part_acc[idx];
                    }
                }
                Ok(())
            })?;
        }

        // Upload tiny 8 KiB CPU F-split accumulator -> cpu_routed_dev (ZERO GPU D2H stall!)
        let cpu_dev_ptr = if !cpu_cold.is_empty() {
            let pin = self.scratch.cpu_routed_pin.as_mut_slice();
            let src_b = unsafe {
                std::slice::from_raw_parts(cpu_accum.as_ptr() as *const u8, m * h * 4)
            };
            pin[..m * h * 4].copy_from_slice(src_b);
            self.gpu.h2d(
                self.scratch.cpu_routed_dev.ptr(),
                &self.scratch.cpu_routed_pin.as_slice()[..m * h * 4],
                &self.gpu.compute,
            )?;
            self.scratch.cpu_routed_dev.ptr()
        } else {
            0
        };

        // 3. Fused combine: routed_f32 + cpu_routed_f32 + sigmoid(shared_gate) * shared_out -> sub_out!
        self.qwen4_k.moe_combine_shared(
            &self.gpu.compute,
            self.scratch.routed_f32.ptr(),
            cpu_dev_ptr,
            self.scratch.shared_out.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            use_det_slots,
        )?;

        // 4. Optional Zipfian LFU-LRU promotion of hottest cold RAM expert into VRAM (max 1/layer/decode step)
        if let Some((cand_eid, cand_rslot, cand_stage_ptr)) = promo_candidate {
            if let Qwen4WeightsKind::Native(nw) = &mut self.weights.kind {
                if Self::maybe_promote_hot_expert_native(
                    &self.gpu,
                    nw,
                    &self.expert_hits,
                    layer,
                    num_e,
                    cand_eid,
                    cand_rslot,
                    cand_stage_ptr,
                )? {
                    self.total_lru_promotions += 1;
                }
            }
        }
        Ok(())
    }

    /// Execute 256E EXL3 (`Qwen4-35B-A3B-EXL3-v3-12GB`, 92–100% VRAM!) MoE + 5-bpw EXL3 shared expert!
    fn run_moe_exl3(&mut self, layer: usize, m: usize) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let i = self.cfg.moe_intermediate_size;
        let k_top = self.cfg.num_experts_per_tok;
        let num_e = self.cfg.num_experts;
        let total_slots = m * k_top;
        let sf = self.cfg.shared_expert_intermediate_size;

        let (router_ptr, sg_ptr) = {
            let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                unreachable!();
            };
            (ew.layers[layer].moe.router_gate.ptr(), ew.layers[layer].moe.shared_gate.ptr())
        };

        // 1. Router
        self.bf16.linear(
            &self.gpu.compute,
            router_ptr,
            self.scratch.sub_in.ptr(),
            self.scratch.router_logits.ptr(),
            m,
            num_e,
            h,
            true,
        )?;
        self.qwen4_k.moe_router_topk8(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            self.scratch.top_ids.ptr(),
            self.scratch.top_weights.ptr(),
            m,
        )?;

        let ids_bytes = total_slots * 4;
        let wts_bytes = total_slots * 4;
        {
            let pin = self.scratch.router_pin.as_mut_slice();
            self.gpu.d2h(&mut pin[0..ids_bytes], self.scratch.top_ids.ptr(), &self.gpu.compute)?;
            self.gpu.d2h(
                &mut pin[ids_bytes..ids_bytes + wts_bytes],
                self.scratch.top_weights.ptr(),
                &self.gpu.compute,
            )?;
        }
        self.scratch.router_done.record(&self.gpu.compute)?;

        let use_grouped_tc = m >= MOE_GROUPED_MIN_TOKENS;
        let use_det_slots_exl3 = self.exl3_moe_dec_v2 && !use_grouped_tc && m <= MAX_VERIFY_ROWS && total_slots <= 32;
        if !use_det_slots_exl3 {
            self.gpu.d2d(
                self.scratch.routed_f32.ptr(),
                self.scratch.zero_routed_dev.ptr(),
                m * h * 4,
                &self.gpu.compute,
            )?;
        }

        // EXL3 5-bpw Shared Expert (overlapped with router D2H!)
        self.bf16.linear(
            &self.gpu.compute,
            sg_ptr,
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            m,
            1,
            h,
            false,
        )?;
        {
            let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                unreachable!();
            };
            let smoe = &ew.layers[layer].moe;
            let yh_tmp = self.scratch.work_8192_a.ptr();
            let sub_in = self.scratch.sub_in.ptr();
            let sh_gu = self.scratch.shared_gu.ptr();
            let sub_out = self.scratch.sub_out.ptr();
            let did_fused_gu = match self.exl3_sass.as_ref() {
                Some(sass) if sass.fused => match sass.layers[layer].shared_gu.as_ref() {
                    Some(plan) => self.run_exl3_sass_plan(
                        sass,
                        plan,
                        sub_in,
                        [smoe.shared_gate_proj.suh.ptr(), smoe.shared_up_proj.suh.ptr(), 0],
                        [smoe.shared_gate_proj.svh.ptr(), smoe.shared_up_proj.svh.ptr(), 0],
                        [sh_gu, sub_out, 0],
                        m,
                        true,
                    )?,
                    None => false,
                },
                _ => false,
            };
            if !did_fused_gu {
                if !self.try_exl3_sass_single(
                    |s| s.layers[layer].shared_gate.as_ref(),
                    &smoe.shared_gate_proj,
                    sub_in,
                    sh_gu,
                    m,
                    true,
                )? {
                    self.exl3_linear(&smoe.shared_gate_proj, sub_in, yh_tmp, sh_gu, m)?;
                }
                if !self.try_exl3_sass_single(
                    |s| s.layers[layer].shared_up.as_ref(),
                    &smoe.shared_up_proj,
                    sub_in,
                    sub_out,
                    m,
                    true,
                )? {
                    self.exl3_linear(&smoe.shared_up_proj, sub_in, yh_tmp, sub_out, m)?;
                }
            }
            self.qwen4_k.swiglu_split_bf16(
                &self.gpu.compute,
                sh_gu,
                sub_out,
                self.scratch.shared_mid.ptr(),
                m * sf,
            )?;
            let sh_mid = self.scratch.shared_mid.ptr();
            let sh_out = self.scratch.shared_out.ptr();
            if !self.try_exl3_sass_single(
                |s| s.layers[layer].shared_down.as_ref(),
                &smoe.shared_down_proj,
                sh_mid,
                sh_out,
                m,
                true,
            )? {
                self.exl3_linear(&smoe.shared_down_proj, sh_mid, yh_tmp, sh_out, m)?;
            }
        }

        self.scratch.router_done.synchronize()?;

        // Zero-alloc stack fast-path for EXL3 decode / tiny verify (`m <= 4`, `total_slots <= 32`)!
        // Queues `vram_batch` metadata + kernels BEFORE cold expert PCIe DMA, supports v2/sk2/det_slots
        // and optional 4-bank cold ring inside `STAGE_EXPERT_SLOTS = 32`!
        if self.exl3_dec_stack && !use_grouped_tc && m <= MAX_VERIFY_ROWS && total_slots <= 32 {
            let mut v_flat = [(0usize, 0i32, 0.0f32, 0u64); 32];
            let mut v_len = 0usize;
            let mut c_flat = [(0usize, 0u32, 0usize, 0i32, 0.0f32); 32];
            let mut c_len = 0usize;
            let mut promo_candidate: Option<(usize, u32, u64)> = None;
            let use_v2 = self.exl3_moe_dec_v2 && h <= 2048 && i <= 512;
            let sk_mode = self.exl3_moe_dec_sk;
            let lb = self.lowbit.as_ref().expect("lowbit kernels loaded for EXL3");

            {
                let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                    unreachable!();
                };
                let pin = self.scratch.router_pin.as_slice();
                let h_ids = unsafe { std::slice::from_raw_parts(pin.as_ptr() as *const i32, total_slots) };
                let h_wts = unsafe {
                    std::slice::from_raw_parts(pin[ids_bytes..].as_ptr() as *const f32, total_slots)
                };
                for tok in 0..m {
                    for r in 0..k_top {
                        let idx = tok * k_top + r;
                        let eid = h_ids[idx] as usize;
                        let wt = h_wts[idx];
                        let g = layer * num_e + eid;
                        self.expert_hits[g] = self.expert_hits[g].saturating_add(1);
                        let oid = if use_det_slots_exl3 { idx as i32 } else { tok as i32 };
                        match ew.expert_locs[g] {
                            ExpertLoc::Vram(vslot) => {
                                v_flat[v_len] = (tok, oid, wt, ew.vram_expert_ptr(vslot));
                                v_len += 1;
                            }
                            ExpertLoc::Ram(rslot) => {
                                c_flat[c_len] = (eid, rslot, tok, oid, wt);
                                c_len += 1;
                            }
                            ExpertLoc::Disk(_) => unreachable!("EXL3 never overflows to disk"),
                        }
                    }
                }
            }

            let launch_exl3_stack = |bank: usize,
                                     n: usize,
                                     ptrs: &[u64],
                                     tids: &[i32],
                                     oids: &[i32],
                                     wts: &[f32],
                                     scratch: &mut Scratch,
                                     gpu: &GpuContext|
             -> EResult<()> {
                let off_wts = n * 8;
                let off_tids = off_wts + n * 4;
                let off_oids = off_tids + n * 4;
                let meta_bytes = off_oids + n * 4;
                {
                    let pin = scratch.slot_meta_pin[bank].as_mut_slice();
                    for idx in 0..n {
                        pin[idx * 8..(idx + 1) * 8].copy_from_slice(&ptrs[idx].to_le_bytes());
                        pin[off_wts + idx * 4..off_wts + (idx + 1) * 4]
                            .copy_from_slice(&wts[idx].to_le_bytes());
                        pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                            .copy_from_slice(&tids[idx].to_le_bytes());
                        pin[off_oids + idx * 4..off_oids + (idx + 1) * 4]
                            .copy_from_slice(&oids[idx].to_le_bytes());
                    }
                }
                let base_ptr = scratch.slot_rec_ptrs[bank].ptr();
                let pin_ro = scratch.slot_meta_pin[bank].as_slice();
                gpu.h2d(base_ptr, &pin_ro[..meta_bytes], &gpu.compute)?;
                let wts_dev = base_ptr + off_wts as u64;
                let tids_dev = base_ptr + off_tids as u64;
                let oids_dev = base_ptr + off_oids as u64;
                let sk = if use_v2 && sk_mode > 0 && i.is_multiple_of(128) {
                    let cand = if sk_mode == 9 {
                        if n <= 3 { 8 } else { 4 }
                    } else {
                        sk_mode
                    };
                    if h.is_multiple_of(128 * cand) { cand } else { 0 }
                } else {
                    0
                };
                if sk > 0 {
                    let p_gu = scratch.exl3_sk2_partial.as_ref().expect("exl3_sk2_partial").ptr();
                    let bar = scratch.exl3_sk2_barriers.as_ref().expect("exl3_sk2_barriers").ptr();
                    lb.exl3_moe_2bpw_gate_up_swiglu_sk(
                        &gpu.compute, scratch.sub_in.ptr(), base_ptr, tids_dev,
                        scratch.moe_mid.ptr(), p_gu, bar, n, h, i, sk,
                    )?;
                } else if use_v2 {
                    lb.exl3_moe_2bpw_gate_up_swiglu_v2(
                        &gpu.compute, scratch.sub_in.ptr(), base_ptr, tids_dev,
                        scratch.moe_mid.ptr(), n, h, i,
                    )?;
                } else {
                    lb.exl3_moe_2bpw_gate_up_swiglu(
                        &gpu.compute, scratch.sub_in.ptr(), base_ptr, tids_dev,
                        scratch.moe_mid.ptr(), n, h, i,
                    )?;
                }
                if use_v2 {
                    let id_ptr = if use_det_slots_exl3 { oids_dev } else { tids_dev };
                    lb.exl3_moe_2bpw_down_accum_v2(
                        &gpu.compute, scratch.moe_mid.ptr(), base_ptr, wts_dev, id_ptr,
                        scratch.routed_f32.ptr(), n, h, i, use_det_slots_exl3,
                    )?;
                } else {
                    lb.exl3_moe_2bpw_down_accum(
                        &gpu.compute, scratch.moe_mid.ptr(), base_ptr, wts_dev, tids_dev,
                        scratch.routed_f32.ptr(), n, h, i,
                    )?;
                }
                Ok(())
            };

            // 1. Launch VRAM batch FIRST so its tiny metadata H2D never waits behind cold expert DMA!
            if v_len > 0 {
                let (mut vp, mut vt, mut vo, mut vw) = ([0u64; 32], [0i32; 32], [0i32; 32], [0.0f32; 32]);
                for j in 0..v_len {
                    vp[j] = v_flat[j].3;
                    vt[j] = v_flat[j].0 as i32;
                    vo[j] = v_flat[j].1;
                    vw[j] = v_flat[j].2;
                }
                launch_exl3_stack(0, v_len, &vp[..v_len], &vt[..v_len], &vo[..v_len], &vw[..v_len],
                                  &mut self.scratch, &self.gpu)?;
                self.gpu.compute_done[0].record(&self.gpu.compute)?;
            }

            // 2. Stage & launch cold experts (split into <=16 waves; 4-bank ring for M=1!)
            if c_len > 0 {
                let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                    unreachable!();
                };
                let rec_bytes = ew.expert_layout.total_bytes;
                let mut uniq_e = [(0usize, 0u32); 32];
                let mut u_len = 0usize;
                for &(eid, rslot, _, _, _) in &c_flat[..c_len] {
                    if !uniq_e[..u_len].iter().any(|&(pe, _)| pe == eid) {
                        uniq_e[u_len] = (eid, rslot);
                        u_len += 1;
                    }
                }
                let use_ring = self.exl3_cold_ring && u_len <= 8;
                if use_ring {
                    let ring_idx = self.cold_ring_cursor & 3; // 4 banks * 8 experts = 32 = STAGE_EXPERT_SLOTS
                    self.cold_ring_cursor = (self.cold_ring_cursor + 1) & 3;
                    if self.cold_ring_in_flight[ring_idx] {
                        self.gpu.dma.wait_event(&self.cold_ring_done[ring_idx])?;
                    }
                    let bank_base = self.scratch.stage_experts.ptr() + (ring_idx * 8 * rec_bytes) as u64;
                    let mut u_ptrs = [(0usize, 0u64); 8];
                    for (j, &(eid, rslot)) in uniq_e[..u_len].iter().enumerate() {
                        let dst = bank_base + (j * rec_bytes) as u64;
                        self.gpu.h2d(dst, ew.ram_expert_slice(rslot), &self.gpu.dma)?;
                        let gh = self.expert_hits[layer * num_e + eid];
                        if promo_candidate.is_none_or(|(pe, _, _)| gh > self.expert_hits[layer * num_e + pe]) {
                            promo_candidate = Some((eid, rslot, dst));
                        }
                        u_ptrs[j] = (eid, dst);
                    }
                    self.gpu.stage_done[1].record(&self.gpu.dma)?;
                    let (mut cp, mut ct, mut co, mut cw) = ([0u64; 32], [0i32; 32], [0i32; 32], [0.0f32; 32]);
                    for j in 0..c_len {
                        let eid = c_flat[j].0;
                        cp[j] = u_ptrs[..u_len].iter().find(|&&(pe, _)| pe == eid).unwrap().1;
                        ct[j] = c_flat[j].2 as i32;
                        co[j] = c_flat[j].3;
                        cw[j] = c_flat[j].4;
                    }
                    self.gpu.compute.wait_event(&self.gpu.stage_done[1])?;
                    launch_exl3_stack(1, c_len, &cp[..c_len], &ct[..c_len], &co[..c_len], &cw[..c_len],
                                      &mut self.scratch, &self.gpu)?;
                    self.cold_ring_done[ring_idx].record(&self.gpu.compute)?;
                    self.cold_ring_in_flight[ring_idx] = true;
                } else {
                    // Drain any live ring banks that overlap STAGE_EXPERT_SLOTS before full half_stage wave.
                    for r in 0..4 {
                        if self.cold_ring_in_flight[r] {
                            self.gpu.dma.wait_event(&self.cold_ring_done[r])?;
                            self.cold_ring_in_flight[r] = false;
                        }
                    }
                    let half_stage = STAGE_EXPERT_SLOTS / 2;
                    let n_waves = u_len.div_ceil(half_stage);
                    let mut bank_in_flight = [v_len > 0, false];
                    for (wave_idx, u_chunk) in uniq_e[..u_len].chunks(half_stage).enumerate() {
                        let bank = (wave_idx + 1) & 1;
                        if bank_in_flight[bank] {
                            self.gpu.dma.wait_event(&self.gpu.compute_done[bank])?;
                        }
                        let bank_base =
                            self.scratch.stage_experts.ptr() + (bank * half_stage * rec_bytes) as u64;
                        let mut w_ptrs = [(0usize, 0u64); 16];
                        for (j, &(eid, rslot)) in u_chunk.iter().enumerate() {
                            let dst = bank_base + (j * rec_bytes) as u64;
                            self.gpu.h2d(dst, ew.ram_expert_slice(rslot), &self.gpu.dma)?;
                            if wave_idx + 1 == n_waves {
                                let gh = self.expert_hits[layer * num_e + eid];
                                if promo_candidate.is_none_or(|(pe, _, _)| gh > self.expert_hits[layer * num_e + pe]) {
                                    promo_candidate = Some((eid, rslot, dst));
                                }
                            }
                            w_ptrs[j] = (eid, dst);
                        }
                        self.gpu.stage_done[bank].record(&self.gpu.dma)?;
                        let (mut cp, mut ct, mut co, mut cw) = ([0u64; 32], [0i32; 32], [0i32; 32], [0.0f32; 32]);
                        let mut wn = 0usize;
                        for &(eid, _, tok, oid, wt) in &c_flat[..c_len] {
                            if let Some(&(_, ptr)) = w_ptrs[..u_chunk.len()].iter().find(|&&(pe, _)| pe == eid) {
                                cp[wn] = ptr;
                                ct[wn] = tok as i32;
                                co[wn] = oid;
                                cw[wn] = wt;
                                wn += 1;
                            }
                        }
                        self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
                        launch_exl3_stack(bank, wn, &cp[..wn], &ct[..wn], &co[..wn], &cw[..wn],
                                          &mut self.scratch, &self.gpu)?;
                        self.gpu.compute_done[bank].record(&self.gpu.compute)?;
                        bank_in_flight[bank] = true;
                    }
                }
            }

            self.qwen4_k.moe_combine_shared(
                &self.gpu.compute,
                self.scratch.routed_f32.ptr(),
                0,
                self.scratch.shared_out.ptr(),
                self.scratch.shared_gate_raw.ptr(),
                self.scratch.sub_out.ptr(),
                m,
                h,
                use_det_slots_exl3,
            )?;

            if let Some((cand_eid, cand_rslot, cand_stage_ptr)) = promo_candidate {
                let should_promote = match self.exl3_decode_promo {
                    0 => false,
                    2 => true,
                    _ => (layer & 7) == (self.pos & 7),
                };
                if should_promote {
                    if let Qwen4WeightsKind::Exl3(ew) = &mut self.weights.kind {
                        if Self::maybe_promote_hot_expert_exl3(
                            &self.gpu,
                            ew,
                            &self.expert_hits,
                            layer,
                            num_e,
                            cand_eid,
                            cand_rslot,
                            cand_stage_ptr,
                        )? {
                            self.total_lru_promotions += 1;
                        }
                    }
                }
            }
            return Ok(());
        }


        // Partition slots into VRAM-resident (grouped by eid!) and RAM-cold (grouped by eid!)
        let mut vram_by_e: Vec<GroupedExpertRec> = Vec::new();
        let mut vram_idx = [u16::MAX; 256];
        let mut unique_cold: Vec<GroupedExpertRec> = Vec::new();
        let mut cold_idx = [u16::MAX; 256];
        {
            let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                unreachable!();
            };
            let pin = self.scratch.router_pin.as_slice();
            let h_ids = unsafe { std::slice::from_raw_parts(pin.as_ptr() as *const i32, total_slots) };
            let h_wts =
                unsafe { std::slice::from_raw_parts(pin[ids_bytes..].as_ptr() as *const f32, total_slots) };
            for tok in 0..m {
                for r in 0..k_top {
                    let idx = tok * k_top + r;
                    let eid = h_ids[idx] as usize;
                    let wt = h_wts[idx];
                    let g = layer * num_e + eid;
                    if m <= MAX_VERIFY_ROWS {
                        self.expert_hits[g] = self.expert_hits[g].saturating_add(1);
                    }
                    match ew.expert_locs[g] {
                        ExpertLoc::Vram(vslot) => {
                            let vi = vram_idx[eid];
                            if vi == u16::MAX {
                                vram_idx[eid] = vram_by_e.len() as u16;
                                vram_by_e.push((eid, vslot, vec![(tok, wt, r)]));
                            } else {
                                vram_by_e[vi as usize].2.push((tok, wt, r));
                            }
                        }
                        ExpertLoc::Ram(rslot) => {
                            let ci = cold_idx[eid];
                            if ci == u16::MAX {
                                cold_idx[eid] = unique_cold.len() as u16;
                                unique_cold.push((eid, rslot, vec![(tok, wt, r)]));
                            } else {
                                unique_cold[ci as usize].2.push((tok, wt, r));
                            }
                        }
                        ExpertLoc::Disk(_) => unreachable!("EXL3 never overflows to disk"),
                    }
                }
            }
        }

        let lb = self.lowbit.as_ref().expect("lowbit kernels loaded for EXL3");
        let use_v2_grp = self.exl3_moe_dec_v2 && h <= 2048 && i <= 512;
        let mut bank_in_flight = [false, false];
        let launch_exl3_grouped = |bank: usize,
                                   bank_in_flight: &mut [bool; 2],
                                   scratch: &mut Scratch,
                                   gpu: &GpuContext,
                                   entries: &[GroupedLaunchEntry<'_>]|
         -> EResult<()> {
            if entries.is_empty() {
                return Ok(());
            }
            if bank_in_flight[bank] {
                gpu.compute_done[bank].synchronize()?;
            }
            if use_grouped_tc {
                // Build compact Exl3MoeTiles (up to 32 tokens/tile) -> ZERO-TRANSPOSE FP16 Tensor-Core MoE!
                let mut tiles = Vec::with_capacity(entries.len() * 2);
                let mut src_toks = Vec::new();
                let mut compact_rows = Vec::new();
                let mut wts = Vec::new();
                for &(_eid, rec_ptr, hits) in entries {
                    for chunk in hits.chunks(32) {
                        let start = src_toks.len() as i32;
                        for &(tok, wt, _r) in chunk {
                            compact_rows.push(src_toks.len() as i32);
                            src_toks.push(tok as i32);
                            wts.push(wt);
                        }
                        tiles.push(Exl3MoeTile {
                            rec_ptr,
                            tile_start: start,
                            tile_len: chunk.len() as i32,
                        });
                    }
                }
                let n_tiles = tiles.len();
                let n_routes = src_toks.len();
                let t_bytes = std::mem::size_of_val(tiles.as_slice());
                let s_bytes = n_routes * 4;
                let pin = scratch.omma_meta_pin[bank].as_mut_slice();
                let t_raw = unsafe {
                    std::slice::from_raw_parts(tiles.as_ptr() as *const u8, t_bytes)
                };
                let s_raw = unsafe {
                    std::slice::from_raw_parts(src_toks.as_ptr() as *const u8, s_bytes)
                };
                let c_raw = unsafe {
                    std::slice::from_raw_parts(compact_rows.as_ptr() as *const u8, s_bytes)
                };
                let w_raw = unsafe {
                    std::slice::from_raw_parts(wts.as_ptr() as *const u8, s_bytes)
                };
                let o1 = t_bytes;
                let o2 = o1 + s_bytes;
                let o3 = o2 + s_bytes;
                pin[..o1].copy_from_slice(t_raw);
                pin[o1..o2].copy_from_slice(s_raw);
                pin[o2..o3].copy_from_slice(c_raw);
                pin[o3..o3 + s_bytes].copy_from_slice(w_raw);
                let pin_ro = scratch.omma_meta_pin[bank].as_slice();
                gpu.h2d(scratch.omma_tiles[bank].ptr(), &pin_ro[..o1], &gpu.compute)?;
                gpu.h2d(scratch.omma_src[bank].ptr(), &pin_ro[o1..o2], &gpu.compute)?;
                gpu.h2d(scratch.omma_dst[bank].ptr(), &pin_ro[o2..o3], &gpu.compute)?;
                gpu.h2d(scratch.omma_wts[bank].ptr(), &pin_ro[o3..o3 + s_bytes], &gpu.compute)?;

                lb.exl3_moe_2bpw_grouped_tc_gate_up_swiglu(
                    &gpu.compute,
                    scratch.sub_in.ptr(),
                    scratch.omma_tiles[bank].ptr(),
                    scratch.omma_src[bank].ptr(),
                    scratch.omma_dst[bank].ptr(),
                    scratch.moe_mid.ptr(),
                    n_tiles,
                    h,
                    i,
                )?;
                lb.exl3_moe_2bpw_grouped_tc_down_accum(
                    &gpu.compute,
                    scratch.moe_mid.ptr(),
                    scratch.omma_tiles[bank].ptr(),
                    scratch.omma_dst[bank].ptr(),
                    scratch.omma_src[bank].ptr(),
                    scratch.omma_wts[bank].ptr(),
                    scratch.routed_f32.ptr(),
                    n_tiles,
                    h,
                    i,
                )?;
            } else {
                let mut flat = Vec::new();
                for &(_eid, dev_ptr, hits) in entries {
                    for &(tok, wt, _r) in hits {
                        flat.push((tok, wt, dev_ptr));
                    }
                }
                let n = flat.len();
                let pin = scratch.slot_meta_pin[bank].as_mut_slice();
                let off_wts = n * 8;
                let off_tids = off_wts + n * 4;
                for (idx, &(tok, wt, dev_ptr)) in flat.iter().enumerate() {
                    pin[idx * 8..(idx + 1) * 8].copy_from_slice(&dev_ptr.to_le_bytes());
                    pin[off_wts + idx * 4..off_wts + (idx + 1) * 4].copy_from_slice(&wt.to_le_bytes());
                    pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                        .copy_from_slice(&(tok as i32).to_le_bytes());
                }
                let pin_ro = scratch.slot_meta_pin[bank].as_slice();
                gpu.h2d(scratch.slot_rec_ptrs[bank].ptr(), &pin_ro[0..off_wts], &gpu.compute)?;
                gpu.h2d(scratch.slot_weights[bank].ptr(), &pin_ro[off_wts..off_tids], &gpu.compute)?;
                gpu.h2d(
                    scratch.slot_tok_ids[bank].ptr(),
                    &pin_ro[off_tids..off_tids + n * 4],
                    &gpu.compute,
                )?;
                if use_v2_grp {
                    lb.exl3_moe_2bpw_gate_up_swiglu_v2(
                        &gpu.compute,
                        scratch.sub_in.ptr(),
                        scratch.slot_rec_ptrs[bank].ptr(),
                        scratch.slot_tok_ids[bank].ptr(),
                        scratch.moe_mid.ptr(),
                        n,
                        h,
                        i,
                    )?;
                    lb.exl3_moe_2bpw_down_accum_v2(
                        &gpu.compute,
                        scratch.moe_mid.ptr(),
                        scratch.slot_rec_ptrs[bank].ptr(),
                        scratch.slot_weights[bank].ptr(),
                        scratch.slot_tok_ids[bank].ptr(),
                        scratch.routed_f32.ptr(),
                        n,
                        h,
                        i,
                        false,
                    )?;
                } else {
                    lb.exl3_moe_2bpw_gate_up_swiglu(
                        &gpu.compute,
                        scratch.sub_in.ptr(),
                        scratch.slot_rec_ptrs[bank].ptr(),
                        scratch.slot_tok_ids[bank].ptr(),
                        scratch.moe_mid.ptr(),
                        n,
                        h,
                        i,
                    )?;
                    lb.exl3_moe_2bpw_down_accum(
                        &gpu.compute,
                        scratch.moe_mid.ptr(),
                        scratch.slot_rec_ptrs[bank].ptr(),
                        scratch.slot_weights[bank].ptr(),
                        scratch.slot_tok_ids[bank].ptr(),
                        scratch.routed_f32.ptr(),
                        n,
                        h,
                        i,
                    )?;
                }
            }
            gpu.compute_done[bank].record(&gpu.compute)?;
            bank_in_flight[bank] = true;
            Ok(())
        };

        if !vram_by_e.is_empty() {
            let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                unreachable!();
            };
            let entries: Vec<GroupedLaunchEntry<'_>> = vram_by_e
                .iter()
                .map(|(eid, vslot, hits)| (*eid, ew.vram_expert_ptr(*vslot), hits.as_slice()))
                .collect();
            launch_exl3_grouped(0, &mut bank_in_flight, &mut self.scratch, &self.gpu, &entries)?;
        }

        let mut promo_candidate: Option<(usize, u32, u64)> = None;
        if !unique_cold.is_empty() {
            let half_stage = STAGE_EXPERT_SLOTS / 2;
            let Qwen4WeightsKind::Exl3(ew) = &self.weights.kind else {
                unreachable!();
            };
            let rec_bytes = ew.expert_layout.total_bytes;
            let n_waves = unique_cold.len().div_ceil(half_stage);
            for (wave_idx, chunk) in unique_cold.chunks(half_stage).enumerate() {
                let bank = (wave_idx + 1) & 1;
                if bank_in_flight[bank] {
                    self.gpu.dma.wait_event(&self.gpu.compute_done[bank])?;
                }
                let bank_base =
                    self.scratch.stage_experts.ptr() + (bank * half_stage * rec_bytes) as u64;
                let mut entries: Vec<GroupedLaunchEntry<'_>> = Vec::with_capacity(chunk.len());
                for (j, (eid, rslot, hits)) in chunk.iter().enumerate() {
                    let dst = bank_base + (j * rec_bytes) as u64;
                    self.gpu.h2d(dst, ew.ram_expert_slice(*rslot), &self.gpu.dma)?;
                    if m <= MAX_VERIFY_ROWS && wave_idx + 1 == n_waves {
                        let gh = self.expert_hits[layer * num_e + *eid];
                        if promo_candidate.is_none_or(|(pe, _, _)| gh > self.expert_hits[layer * num_e + pe]) {
                            promo_candidate = Some((*eid, *rslot, dst));
                        }
                    }
                    entries.push((*eid, dst, hits.as_slice()));
                }
                self.gpu.stage_done[bank].record(&self.gpu.dma)?;
                self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
                launch_exl3_grouped(bank, &mut bank_in_flight, &mut self.scratch, &self.gpu, &entries)?;
            }
        }

        self.qwen4_k.moe_combine_shared(
            &self.gpu.compute,
            self.scratch.routed_f32.ptr(),
            0,
            self.scratch.shared_out.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            false,
        )?;

        if let Some((cand_eid, cand_rslot, cand_stage_ptr)) = promo_candidate {
            let should_promote = match self.exl3_decode_promo {
                0 => false,
                2 => true,
                _ => (layer & 7) == (self.pos & 7),
            };
            if should_promote {
                if let Qwen4WeightsKind::Exl3(ew) = &mut self.weights.kind {
                    if Self::maybe_promote_hot_expert_exl3(
                        &self.gpu,
                        ew,
                        &self.expert_hits,
                        layer,
                        num_e,
                        cand_eid,
                        cand_rslot,
                        cand_stage_ptr,
                    )? {
                        self.total_lru_promotions += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Execute one Pack-of-Pups Q8 per-128 linear projection (`(q - 127) * f16_scale`):
    /// - `m <= 8`: 256-bit `LDG.E.EFL2.256` exact FP32 GEMV (`642.7 GB/s` MBU!)
    /// - `m == 1 && !pups_gemv_r1 && K >= 1024 && N >= 1024`: Opus 5.6 MSHR-paced `LDG.E.NA.EFL2.256` + 4x L2-slice x replication!
    /// - `m <= 8`: 256-bit `LDG.E.EFL2.256` Q8 decode GEMV (`K=256/512` 100%-active sub-warps; `N<=512` splitk)
    /// - `m > 8`: 284 TOPS Blackwell `IMMA` v2 (`BM=128 BN=128 BK=128` 3-stage dyn SMEM + `BM=64 BN=128 BK=128`)!
    fn pups_q8_linear_prequant(
        &self,
        lin: &PupsQ8Linear,
        x_raw: u64,
        out: u64,
        m: usize,
        out_f32: bool,
    ) -> EResult<()> {
        let (ob, of) = if out_f32 { (0, out) } else { (out, 0) };
        if m <= 8 {
            if m == 1
                && self.pups_r2
                && !self.pups_gemv_r1
                && lin.k_dim >= 1024
                && lin.n_dim >= 1024
                && lin.n_dim <= 8192
                && lin.k_dim <= 8192
            {
                let x_src = if self.pups_rep4 {
                    self.scratch.pups_x_rep4.as_ref().unwrap().ptr()
                } else {
                    x_raw
                };
                if self.pups_gemv_nodep {
                    return self.qwen4_k.pups_q8_gemv_stream_m1_nodep(
                        &self.gpu.compute,
                        lin.q.ptr(),
                        lin.s.ptr(),
                        x_src,
                        ob,
                        of,
                        lin.n_dim,
                        lin.k_dim,
                        self.cfg.hc_dim(),
                        self.pups_rep4,
                    );
                }
                return self.qwen4_k.pups_q8_gemv_stream_m1(
                    &self.gpu.compute,
                    lin.q.ptr(),
                    lin.s.ptr(),
                    x_src,
                    ob,
                    of,
                    lin.n_dim,
                    lin.k_dim,
                    if self.pups_rep4 { self.cfg.hc_dim() } else { 0 },
                    self.pups_gemv_ld16,
                );
            }
            if m == 1
                && self.pups_r2
                && !self.pups_gemv_r1
                && lin.n_dim <= 512
                && lin.k_dim >= 1024
            {
                if self.pups_dec_splitk_v3 {
                    return self.qwen4_k.pups_q8_gemv_splitk_v3(
                        &self.gpu.compute,
                        lin.q.ptr(),
                        lin.s.ptr(),
                        x_raw,
                        ob,
                        of,
                        lin.n_dim,
                        lin.k_dim,
                    );
                }
                return self.qwen4_k.pups_q8_gemv_splitk_v2(
                    &self.gpu.compute,
                    lin.q.ptr(),
                    lin.s.ptr(),
                    x_raw,
                    ob,
                    of,
                    lin.n_dim,
                    lin.k_dim,
                );
            }
            return self.qwen4_k.pups_q8_gemv(
                &self.gpu.compute,
                lin.q.ptr(),
                lin.s.ptr(),
                x_raw,
                ob,
                of,
                m,
                lin.n_dim,
                lin.k_dim,
            );
        }
        let s8_x = self.scratch.p_pups_s8_x();
        let s8_sc = self.scratch.p_pups_s8_sc();
        let s8_sum = self.scratch.p_pups_s8_sum();
        if self.pups_r2
            && self.pups_q8_tma
            && m >= 128
            && lin.n_dim >= 128
            && lin.n_dim.is_multiple_of(32)
            && lin.k_dim >= 128
            && lin.k_dim.is_multiple_of(128)
        {
            if let Some(ref b_map) = lin.tma_128 {
                let use_tma64 = (m <= 2048
                    && (lin.n_dim <= 512 || (lin.n_dim == 2048 && lin.k_dim == 2048)))
                    || (lin.n_dim <= 256 && lin.k_dim >= 4096 && m <= 4096);
                if self.pups_q8_tma_64 && !out_f32 && use_tma64 {
                    return self.qwen4_k.pups_q8_gemm_tma_64x128_4s(
                        &self.gpu.compute,
                        b_map,
                        lin.s.ptr(),
                        s8_x,
                        s8_sc,
                        s8_sum,
                        ob,
                        m,
                        lin.n_dim,
                        lin.k_dim,
                    );
                }
                return self.qwen4_k.pups_q8_gemm_tma_128_3s(
                    &self.gpu.compute,
                    b_map,
                    lin.s.ptr(),
                    s8_x,
                    s8_sc,
                    s8_sum,
                    ob,
                    of,
                    m,
                    lin.n_dim,
                    lin.k_dim,
                );
            }
        }
        if self.pups_r2 && self.pups_q8_bm64 {
            return self.qwen4_k.pups_q8_gemm_imma_bm64_128(
                &self.gpu.compute,
                lin.q.ptr(),
                lin.s.ptr(),
                s8_x,
                s8_sc,
                s8_sum,
                ob,
                of,
                m,
                lin.n_dim,
                lin.k_dim,
            );
        }
        if self.pups_r2 && !self.pups_q8_r1 {
            return self.qwen4_k.pups_q8_gemm_imma_v2(
                &self.gpu.compute,
                lin.q.ptr(),
                lin.s.ptr(),
                s8_x,
                s8_sc,
                s8_sum,
                ob,
                of,
                m,
                lin.n_dim,
                lin.k_dim,
            );
        }
        self.qwen4_k.pups_q8_gemm_imma(
            &self.gpu.compute,
            lin.q.ptr(),
            lin.s.ptr(),
            s8_x,
            s8_sc,
            s8_sum,
            ob,
            of,
            m,
            lin.n_dim,
            lin.k_dim,
        )
    }

    fn pups_q8_linear(
        &self,
        lin: &PupsQ8Linear,
        x: u64,
        out: u64,
        m: usize,
        out_f32: bool,
    ) -> EResult<()> {
        if m == 1
            && self.pups_r2
            && self.pups_rep4
            && !self.pups_gemv_r1
            && lin.k_dim >= 1024
            && lin.n_dim >= 1024
            && lin.n_dim <= 8192
            && lin.k_dim <= 8192
        {
            let x_rep4 = self.scratch.pups_x_rep4.as_ref().unwrap().ptr();
            self.qwen4_k.pups_replicate_x4_bf16(
                &self.gpu.compute,
                x,
                x_rep4,
                lin.k_dim,
                self.cfg.hc_dim(),
            )?;
        } else if m > 8 {
            let s8_x = self.scratch.p_pups_s8_x();
            let s8_sc = self.scratch.p_pups_s8_sc();
            let s8_sum = self.scratch.p_pups_s8_sum();
            self.qwen4_k.pups_quant_to_s8_k128(
                &self.gpu.compute,
                x,
                0,
                s8_x,
                s8_sc,
                s8_sum,
                m,
                lin.k_dim,
            )?;
        }
        self.pups_q8_linear_prequant(lin, x, out, m, out_f32)
    }

    #[inline]
    fn p_streams_cur(&self) -> u64 {
        self.scratch.p_streams() + self.pups_stream_off.get()
    }

    /// R2 Fused HC: (optional prev `hc_merge`) + `hc_grouped_norm` + `quant_to_s8_k128` + `block_inject`
    /// -> `mix_down` (IMMA v2) -> `silu_scaled` -> `quant` -> fused `mix_up_split` (NEVER touches `work_8192_a`!).
    fn run_hc_merge_and_pre_pups(
        &self,
        prev_merge: bool,
        hc: &Qwen4PupsHcWeights,
        m: usize,
        out_buf: u64,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let hc_cnt = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;
        let eps = self.cfg.rms_norm_eps;

        let norm_s8 = self.scratch.p_pups_s8_x();
        let norm_sc = self.scratch.p_pups_s8_sc();
        let norm_sum = self.scratch.p_pups_s8_sum();
        let inj_part = self.scratch.p_pups_inj_part();
        let (inj_w_ptr, inj_part_ptr, inj_gates_ptr) = if let Some(inj_w) = &hc.block_inject {
            (inj_w.ptr(), inj_part, self.scratch.p_hc_inject_gates())
        } else {
            (0, 0, 0)
        };

        if m == 1 {
            // R2.6 / Lock #27 Decode Fused HC: 9 launches -> 2 launches!
            let (so_ptr, pg_ptr) = if prev_merge {
                (self.scratch.p_sub_out(), self.scratch.p_hc_inject_gates())
            } else {
                (0, 0)
            };
            if self.pups_hc_fused_md && h == 2048 && hc_cnt == 4 && hc.mix_down.k_dim == 8192 {
                let cur_off = self.pups_stream_off.get();
                let next_off = if prev_merge { 16384 - cur_off } else { cur_off };
                let s_in = self.scratch.p_streams() + cur_off;
                let s_out = if prev_merge {
                    self.scratch.p_streams() + next_off
                } else {
                    0
                };
                self.qwen4_k.pups_hc_merge_norm_inject_mix_down_m1(
                    &self.gpu.compute,
                    hc.mix_down.q.ptr(),
                    hc.mix_down.s.ptr(),
                    s_in,
                    s_out,
                    so_ptr,
                    pg_ptr,
                    hc.hc_norm.ptr(),
                    inj_w_ptr,
                    self.scratch.p_streams_norm(),
                    inj_part_ptr,
                    self.scratch.p_hc_lowrank(),
                    hc.mix_down.n_dim,
                    h,
                    eps,
                )?;
                if prev_merge {
                    self.pups_stream_off.set(next_off);
                }
            } else {
                self.qwen4_k.pups_hc_merge_norm_inject_m1(
                    &self.gpu.compute,
                    self.p_streams_cur(),
                    so_ptr,
                    pg_ptr,
                    hc.hc_norm.ptr(),
                    inj_w_ptr,
                    self.scratch.p_streams_norm(),
                    inj_part_ptr,
                    h,
                    eps,
                )?;
                self.pups_q8_linear(
                    &hc.mix_down,
                    self.scratch.p_streams_norm(),
                    self.scratch.p_hc_lowrank(),
                    1,
                    false,
                )?;
            }
            if self.pups_hc_m1_v2 {
                return self.qwen4_k.pups_hc_silu_mix_up_split_m1_v2(
                    &self.gpu.compute,
                    hc.mix_up.q.ptr(),
                    hc.mix_up.s.ptr(),
                    self.scratch.p_hc_lowrank(),
                    self.scratch.p_streams_norm(),
                    inj_part_ptr,
                    out_buf,
                    inj_gates_ptr,
                    h,
                    lr,
                    1.0 / (hc_cnt as f32),
                );
            }
            return self.qwen4_k.pups_hc_silu_mix_up_split_m1(
                &self.gpu.compute,
                hc.mix_up.q.ptr(),
                hc.mix_up.s.ptr(),
                self.scratch.p_hc_lowrank(),
                self.scratch.p_streams_norm(),
                inj_part_ptr,
                out_buf,
                inj_gates_ptr,
                h,
                lr,
                1.0 / (hc_cnt as f32),
            );
        }

        if prev_merge {
            self.qwen4_k.pups_hc_merge_norm_quant_inject(
                &self.gpu.compute,
                self.scratch.p_streams(),
                self.scratch.p_sub_out(),
                self.scratch.p_hc_inject_gates(),
                hc.hc_norm.ptr(),
                inj_w_ptr,
                norm_s8,
                norm_sc,
                norm_sum,
                inj_part_ptr,
                m,
                h,
                eps,
            )?;
        } else {
            self.qwen4_k.pups_hc_norm_quant_inject(
                &self.gpu.compute,
                self.scratch.p_streams(),
                hc.hc_norm.ptr(),
                inj_w_ptr,
                norm_s8,
                norm_sc,
                norm_sum,
                inj_part_ptr,
                m,
                h,
                eps,
            )?;
        }

        // 1. mix_down [M, 8192] @ [8192, 256] (reads `norm_s8`, `norm_sc`, `norm_sum` directly!)
        let mut ran_tma = false;
        if self.pups_r2
            && self.pups_q8_tma
            && m >= 128
            && hc.mix_down.n_dim >= 128
            && hc.mix_down.n_dim.is_multiple_of(32)
            && hc.mix_down.k_dim >= 128
            && hc.mix_down.k_dim.is_multiple_of(128)
        {
            if let Some(ref b_map) = hc.mix_down.tma_128 {
                let use_tma64 = (m <= 2048 && hc.mix_down.n_dim <= 512)
                    || (hc.mix_down.n_dim <= 256 && hc.mix_down.k_dim >= 4096 && m <= 4096);
                if self.pups_q8_tma_64 && use_tma64 {
                    self.qwen4_k.pups_q8_gemm_tma_64x128_4s(
                        &self.gpu.compute,
                        b_map,
                        hc.mix_down.s.ptr(),
                        norm_s8,
                        norm_sc,
                        norm_sum,
                        self.scratch.p_hc_lowrank(),
                        m,
                        hc.mix_down.n_dim,
                        hc.mix_down.k_dim,
                    )?;
                } else {
                    self.qwen4_k.pups_q8_gemm_tma_128_3s(
                        &self.gpu.compute,
                        b_map,
                        hc.mix_down.s.ptr(),
                        norm_s8,
                        norm_sc,
                        norm_sum,
                        self.scratch.p_hc_lowrank(),
                        0,
                        m,
                        hc.mix_down.n_dim,
                        hc.mix_down.k_dim,
                    )?;
                }
                ran_tma = true;
            }
        }
        if !ran_tma {
            self.qwen4_k.pups_q8_gemm_imma_v2(
                &self.gpu.compute,
                hc.mix_down.q.ptr(),
                hc.mix_down.s.ptr(),
                norm_s8,
                norm_sc,
                norm_sum,
                self.scratch.p_hc_lowrank(),
                0,
                m,
                hc.mix_down.n_dim,
                hc.mix_down.k_dim,
            )?;
        }

        // 2. Fused `silu_scaled` + `quant_to_s8_k128` into `work_8192_b` (keeps `norm_s8` intact!)
        let lr_s8 = self.scratch.p_work_8192_b();
        let lr_sc = lr_s8 + (m * lr) as u64;
        let lr_sum = lr_sc + (m * (lr / 128) * 4) as u64;
        if self.pups_fused_silu_q {
            self.qwen4_k.pups_silu_scaled_quant_s8_k128(
                &self.gpu.compute,
                self.scratch.p_hc_lowrank(),
                lr_s8,
                lr_sc,
                lr_sum,
                m,
                lr,
                1.0 / (hc_cnt as f32),
            )?;
        } else {
            self.qwen4_k.silu_scaled_inplace(
                &self.gpu.compute,
                self.scratch.p_hc_lowrank(),
                m * lr,
                1.0 / (hc_cnt as f32),
            )?;
            self.qwen4_k.pups_quant_to_s8_k128(
                &self.gpu.compute,
                self.scratch.p_hc_lowrank(),
                0,
                lr_s8,
                lr_sc,
                lr_sum,
                m,
                lr,
            )?;
        }

        // 3. Fused `mix_up [M, 256] @ [256, 8192]` + `hc_mix_split` (0 write/read of 32 MiB work_8192_a!)
        self.qwen4_k.pups_hc_mix_up_split(
            &self.gpu.compute,
            hc.mix_up.q.ptr(),
            hc.mix_up.s.ptr(),
            lr_s8,
            lr_sc,
            lr_sum,
            norm_s8,
            norm_sc,
            inj_part_ptr,
            out_buf,
            inj_gates_ptr,
            m,
            h,
            lr,
        )
    }

    fn run_hc_pre_pups(&self, hc: &Qwen4PupsHcWeights, m: usize, out_buf: u64) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;

        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            hc.hc_norm.ptr(),
            self.scratch.streams_norm.ptr(),
            m,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.pups_q8_linear(
            &hc.mix_down,
            self.scratch.streams_norm.ptr(),
            self.scratch.hc_lowrank.ptr(),
            m,
            false,
        )?;
        self.qwen4_k.silu_scaled_inplace(
            &self.gpu.compute,
            self.scratch.hc_lowrank.ptr(),
            m * lr,
            1.0 / (hc_cnt as f32),
        )?;
        self.pups_q8_linear(
            &hc.mix_up,
            self.scratch.hc_lowrank.ptr(),
            self.scratch.work_8192_a.ptr(),
            m,
            false,
        )?;
        let (inj_raw, inj_gates) = if let Some(inj_w) = &hc.block_inject {
            self.qwen4_k.pups_hc_block_inject(
                &self.gpu.compute,
                self.scratch.streams_norm.ptr(),
                inj_w.ptr(),
                self.scratch.hc_inject_raw.ptr(),
                m,
                hc_dim,
            )?;
            (self.scratch.hc_inject_raw.ptr(), self.scratch.hc_inject_gates.ptr())
        } else {
            (0, 0)
        };
        self.qwen4_k.pups_hc_mix_split_v2(
            &self.gpu.compute,
            self.scratch.work_8192_a.ptr(),
            self.scratch.streams_norm.ptr(),
            inj_raw,
            out_buf,
            inj_gates,
            m,
            h,
        )
    }

    fn maybe_promote_hot_expert_pups(
        gpu: &GpuContext,
        w: &mut Qwen4PupsWeights,
        expert_hits: &[u32],
        layer: usize,
        num_e: usize,
        cand_eid: usize,
        cand_rslot: u32,
        cand_stage_ptr: u64,
    ) -> EResult<bool> {
        let cand_g = layer * num_e + cand_eid;
        let cand_hits = expert_hits[cand_g];
        if cand_hits < 4 || w.vram_hot_count == 0 || w.ram_expert_pool.is_none() {
            return Ok(false);
        }
        let mut victim: Option<(usize, u32, u32)> = None;
        for e in 0..num_e {
            let g = layer * num_e + e;
            // Protect top-75% static-prior core & elastic tail slots from mid-decode thrashing (#303)!
            if w.static_core.get(g).copied().unwrap_or(false) {
                continue;
            }
            if let ExpertLoc::Vram(vslot) = w.expert_locs[g] {
                if w.elastic_shadow_idx(vslot).is_some() {
                    continue;
                }
                let h = expert_hits[g];
                if victim.is_none_or(|(_, _, vh)| h < vh) {
                    victim = Some((g, vslot, h));
                }
            }
        }
        let Some((victim_g, vslot, vhits)) = victim else {
            return Ok(false);
        };
        if cand_hits < vhits.saturating_add(4) {
            return Ok(false);
        }
        gpu.compute.synchronize()?;
        let rb = w.expert_layout.total_bytes;
        let vram_ptr = w.vram_expert_ptr(vslot);
        let ram_pool = w.ram_expert_pool.as_mut().unwrap().as_mut_slice();
        let ram_dst = &mut ram_pool[(cand_rslot as usize) * rb..(cand_rslot as usize + 1) * rb];
        gpu.d2h(ram_dst, vram_ptr, &gpu.dma)?;
        gpu.d2d(vram_ptr, cand_stage_ptr, rb, &gpu.dma)?;
        gpu.dma.synchronize()?;
        w.expert_locs[victim_g] = ExpertLoc::Ram(cand_rslot);
        w.expert_locs[cand_g] = ExpertLoc::Vram(vslot);
        Ok(true)
    }

    /// Execute one Pack-of-Pups MoE layer (zero-unpack direct-ternary + FWHT-512!):
    /// - 100% VRAM & `m * 8 <= PREFILL_CHUNK`: zero-D2H indirect `expert_ptrs` table (CUDA-Graph ready!)
    /// - `m >= MOE_GROUPED_MIN_TOKENS` (64): 284 TOPS IMMA grouped direct-ternary prefill!
    /// - Desktop cold overflow (`ram_cold_count > 0`): Zipfian LFU-LRU VRAM + double-buffered DDR5 DMA!
    fn run_moe_pups(&mut self, layer: usize, m: usize, graph_mode: bool) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let i = self.cfg.moe_intermediate_size;
        let k_top = self.cfg.num_experts_per_tok;
        let num_e = self.cfg.num_experts;
        let total_slots = m * k_top;
        let sf = self.cfg.shared_expert_intermediate_size;

        let (router_ptr, sg_ptr, step_lut_ptr, s2048_ptr, s512_ptr, expert_table_base) = {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            let et = pw
                .expert_ptrs_dev
                .as_ref()
                .map(|b| b.ptr() + (layer * num_e * 8) as u64);
            (
                pw.layers[layer].moe.router_gate.ptr(),
                pw.layers[layer].moe.shared_gate.ptr(),
                pw.step_lut_dev.ptr(),
                pw.signs_2048_dev.ptr(),
                pw.signs_512_dev.ptr(),
                et,
            )
        };

        let prof_moe = (layer == 0 || layer == 3)
            && m >= 512
            && std::env::var("NEMOCHONK_PROFILE").as_deref() == Ok("1");
        let mut t_m = if prof_moe {
            self.gpu.compute.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        let mark_moe = |lbl: &str, tm: &mut Option<Instant>, gpu: &GpuContext| -> EResult<()> {
            if let Some(t0) = tm {
                gpu.compute.synchronize()?;
                eprintln!("    [L{layer} moe m={m}] {lbl}: {:.0} us", t0.elapsed().as_secs_f64() * 1e6);
                *t0 = Instant::now();
            }
            Ok(())
        };

        // 1. Router
        self.bf16.linear(
            &self.gpu.compute,
            router_ptr,
            self.scratch.p_sub_in(),
            self.scratch.p_router_logits(),
            m,
            num_e,
            h,
            true,
        )?;
        self.qwen4_k.moe_router_topk8(
            &self.gpu.compute,
            self.scratch.p_router_logits(),
            self.scratch.p_top_ids(),
            self.scratch.p_top_weights(),
            m,
        )?;

        let use_indirect = m < MOE_GROUPED_MIN_TOKENS
            && expert_table_base.is_some()
            && total_slots <= self.prefill_chunk;
        let use_grouped = m >= MOE_GROUPED_MIN_TOKENS;
        let use_det_slots = !use_grouped && total_slots <= self.prefill_chunk;

        // If NOT indirect, queue async pinned D2H of top-8 decisions overlapped with shared expert!
        let ids_bytes = total_slots * 4;
        let wts_bytes = total_slots * 4;
        if !use_indirect {
            let top_ids_ptr = self.scratch.p_top_ids();
            let top_wts_ptr = self.scratch.p_top_weights();
            {
                let pin = self.scratch.router_pin.as_mut_slice();
                self.gpu.d2h(&mut pin[0..ids_bytes], top_ids_ptr, &self.gpu.compute)?;
                self.gpu.d2h(
                    &mut pin[ids_bytes..ids_bytes + wts_bytes],
                    top_wts_ptr,
                    &self.gpu.compute,
                )?;
            }
            if self.pups_cpu_pool.is_some() && m == 1 && !use_grouped {
                let sub_in_ptr = self.scratch.p_sub_in();
                let x_pin = self.scratch.cpu_sub_in_pin.as_mut_slice();
                self.gpu.d2h(&mut x_pin[..m * h * 2], sub_in_ptr, &self.gpu.compute)?;
            }
            self.scratch.router_done.record(&self.gpu.compute)?;
        }
        if !use_det_slots {
            self.qwen4_k.pups_zero_f32(
                &self.gpu.compute,
                self.scratch.p_routed_f32(m),
                m * h,
            )?;
        }
        mark_moe("router+zero", &mut t_m, &self.gpu)?;

        // 2. Q8 Shared Expert (in VRAM!) overlapped with router D2H — quantize sub_in ONCE!
        let use_sh_fused = m == 1 && self.pups_sh_fused_gu && h == 2048;
        if !use_sh_fused {
            self.bf16.linear(
                &self.gpu.compute,
                sg_ptr,
                self.scratch.p_sub_in(),
                self.scratch.p_shared_gate_raw(),
                m,
                1,
                h,
                false,
            )?;
        }
        {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            let smoe = &pw.layers[layer].moe;
            if use_sh_fused
                && smoe.shared_gate_proj.n_dim == sf
                && smoe.shared_gate_proj.k_dim == 2048
            {
                self.qwen4_k.pups_q8_gate_up_swiglu_m1(
                    &self.gpu.compute,
                    smoe.shared_gate_proj.q.ptr(),
                    smoe.shared_gate_proj.s.ptr(),
                    smoe.shared_up_proj.q.ptr(),
                    smoe.shared_up_proj.s.ptr(),
                    sg_ptr,
                    self.scratch.p_sub_in(),
                    self.scratch.p_shared_mid(),
                    self.scratch.p_shared_gate_raw(),
                    sf,
                    h,
                )?;
            } else {
                self.pups_q8_linear(
                    &smoe.shared_gate_proj,
                    self.scratch.p_sub_in(),
                    self.scratch.p_shared_gu(),
                    m,
                    false,
                )?;
                self.pups_q8_linear_prequant(
                    &smoe.shared_up_proj,
                    self.scratch.p_sub_in(),
                    self.scratch.p_sub_out(),
                    m,
                    false,
                )?;
                self.qwen4_k.swiglu_split_bf16(
                    &self.gpu.compute,
                    self.scratch.p_shared_gu(),
                    self.scratch.p_sub_out(),
                    self.scratch.p_shared_mid(),
                    m * sf,
                )?;
            }
            self.pups_q8_linear(
                &smoe.shared_down_proj,
                self.scratch.p_shared_mid(),
                self.scratch.p_shared_out(),
                m,
                false,
            )?;
        }
        mark_moe("shared_expert", &mut t_m, &self.gpu)?;

        // 3. Apply FWHT-512 + signs[2048] ONCE to sub_in:
        //    - R2 grouped prefill: fused FWHT+quant (kills 16 MiB FP32 `work_8192_a` write+read!)
        //    - Decode / R1 fallback: FP32 `work_8192_a`
        let use_r2_grouped = use_grouped && self.pups_r2;
        let use_r2_omma = use_r2_grouped && self.pups_moe_omma;
        // On non-grouped decode (`m < MOE_GROUPED_MIN_TOKENS`), launch FWHT-512 BEFORE syncing
        // `router_done` so it overlaps behind router D2H (touches only `sub_in` -> `work_8192_a`).
        let mut fwht_done_early = false;
        if !use_grouped && !use_indirect && !graph_mode {
            self.qwen4_k.pups_fwht512_sign(
                &self.gpu.compute,
                self.scratch.p_sub_in(),
                s2048_ptr,
                0,
                self.scratch.p_work_8192_a(),
                m,
                h,
            )?;
            fwht_done_early = true;
        }
        if use_r2_omma {
            self.qwen4_k.pups_fwht512_sign_quant_nvfp4(
                &self.gpu.compute,
                self.scratch.p_sub_in(),
                s2048_ptr,
                self.scratch.p_x_q_codes(),
                self.scratch.p_x_q_scales(),
                self.scratch.p_x_q_s2(),
                m,
                h,
            )?;
        } else if use_r2_grouped {
            let s8_x = self.scratch.p_pups_s8_x();
            let s8_sc = self.scratch.p_pups_s8_sc();
            self.qwen4_k.pups_fwht512_sign_quant_s8(
                &self.gpu.compute,
                self.scratch.p_sub_in(),
                s2048_ptr,
                s8_x,
                s8_sc,
                m,
                h,
            )?;
        } else if !fwht_done_early {
            self.qwen4_k.pups_fwht512_sign(
                &self.gpu.compute,
                self.scratch.p_sub_in(),
                s2048_ptr,
                0,
                self.scratch.p_work_8192_a(),
                m,
                h,
            )?;
        }

        // Fast zero-D2H indirect 100%-VRAM path (captured directly into CUDA Graph!)
        if use_indirect || graph_mode {
            let et_ptr = expert_table_base.expect("100% VRAM expert table");
            if self.pups_r2 && self.pups_dec_moe_v4 && !self.pups_moe_dec_r1 {
                self.qwen4_k.pups_moe_decode_gate_up_swiglu_v4(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_a(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    step_lut_ptr,
                    self.scratch.moe_mid.ptr(),
                    total_slots,
                    h,
                    i,
                    true,
                )?;
            } else if self.pups_r2 && self.pups_moe_dec_v3 && !self.pups_moe_dec_r1 {
                self.qwen4_k.pups_moe_decode_gate_up_swiglu_v3(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_a(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    step_lut_ptr,
                    self.scratch.moe_mid.ptr(),
                    total_slots,
                    h,
                    i,
                    true,
                )?;
            } else if self.pups_r2 && !self.pups_moe_dec_r1 {
                self.qwen4_k.pups_moe_decode_gate_up_swiglu_v2(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_a(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    step_lut_ptr,
                    self.scratch.moe_mid.ptr(),
                    total_slots,
                    h,
                    i,
                    true,
                )?;
            } else {
                self.qwen4_k.pups_moe_decode_gate_up_swiglu(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_a(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    step_lut_ptr,
                    self.scratch.moe_mid.ptr(),
                    total_slots,
                    h,
                    i,
                    true,
                )?;
            }
            self.qwen4_k.pups_fwht512_sign(
                &self.gpu.compute,
                self.scratch.moe_mid.ptr(),
                s512_ptr,
                0,
                self.scratch.p_work_8192_b(),
                total_slots,
                i,
            )?;
            if self.pups_r2 && self.pups_dec_moe_v4 && !self.pups_moe_dec_r1 {
                self.qwen4_k.pups_moe_decode_down_accum_v4(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_b(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    self.scratch.p_top_weights(),
                    0,
                    step_lut_ptr,
                    self.scratch.p_routed_f32(m),
                    total_slots,
                    h,
                    i,
                    true,
                    true,
                )?;
            } else if self.pups_r2 && self.pups_moe_dec_v3 && !self.pups_moe_dec_r1 {
                self.qwen4_k.pups_moe_decode_down_accum_v3(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_b(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    self.scratch.p_top_weights(),
                    0,
                    step_lut_ptr,
                    self.scratch.p_routed_f32(m),
                    total_slots,
                    h,
                    i,
                    true,
                    true,
                )?;
            } else if self.pups_r2 && !self.pups_moe_dec_r1 {
                self.qwen4_k.pups_moe_decode_down_accum_v2(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_b(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    self.scratch.p_top_weights(),
                    0,
                    step_lut_ptr,
                    self.scratch.p_routed_f32(m),
                    total_slots,
                    h,
                    i,
                    true,
                    true,
                )?;
            } else {
                self.qwen4_k.pups_moe_decode_down_accum(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_b(),
                    et_ptr,
                    self.scratch.p_top_ids(),
                    self.scratch.p_top_weights(),
                    0,
                    step_lut_ptr,
                    self.scratch.p_routed_f32(m),
                    total_slots,
                    h,
                    i,
                    true,
                    true,
                )?;
            }
            return self.qwen4_k.moe_combine_shared(
                &self.gpu.compute,
                self.scratch.p_routed_f32(m),
                0,
                self.scratch.p_shared_out(),
                self.scratch.p_shared_gate_raw(),
                self.scratch.p_sub_out(),
                m,
                h,
                true,
            );
        }

        if use_grouped && !use_r2_grouped {
            let s8_x = self.scratch.p_pups_s8_x();
            let s8_sc = self.scratch.p_pups_s8_sc();
            self.qwen4_k.pups_quant_to_s8_k128(
                &self.gpu.compute,
                0,
                self.scratch.p_work_8192_a(),
                s8_x,
                s8_sc,
                0,
                m,
                h,
            )?;
        }

        self.scratch.router_done.synchronize()?;

        // Zero-alloc stack fast-path for decode / tiny verify (`m <= 4`, `total_slots <= 32`)!
        if self.pups_dec_stack && !use_grouped && total_slots <= 32 {
            let mut v_flat = [(0usize, 0i32, 0.0f32, 0u64); 32]; // (tok, oid, wt, dev_ptr)
            let mut v_len = 0usize;
            let mut c_flat = [(0usize, 0u32, 0usize, 0i32, 0.0f32); 32]; // (eid, rslot, tok, oid, wt)
            let mut c_len = 0usize;
            let mut promo_candidate: Option<(usize, u32, u64)> = None;
            {
                let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                    unreachable!();
                };
                let pin = self.scratch.router_pin.as_slice();
                let h_ids =
                    unsafe { std::slice::from_raw_parts(pin.as_ptr() as *const i32, total_slots) };
                let h_wts = unsafe {
                    std::slice::from_raw_parts(pin[ids_bytes..].as_ptr() as *const f32, total_slots)
                };
                for tok in 0..m {
                    for r in 0..k_top {
                        let idx = tok * k_top + r;
                        let eid = h_ids[idx] as usize;
                        let wt = h_wts[idx];
                        let g = layer * num_e + eid;
                        self.expert_hits[g] = self.expert_hits[g].saturating_add(1);
                        let oid = if use_det_slots { (tok * k_top + r) as i32 } else { tok as i32 };
                        match pw.expert_locs[g] {
                            ExpertLoc::Vram(vslot) => {
                                v_flat[v_len] = (tok, oid, wt, pw.vram_expert_ptr(vslot));
                                v_len += 1;
                            }
                            ExpertLoc::Ram(rslot) => {
                                c_flat[c_len] = (eid, rslot, tok, oid, wt);
                                c_len += 1;
                            }
                            ExpertLoc::Disk(_) => unreachable!("PackOfPups never overflows to disk"),
                        }
                    }
                }
                // Launch VRAM batch FIRST when enabled so tiny 160B metadata doesn't wait behind cold DMA,
                // optionally overlap cold experts on VEX-AVX2 CPU, and support 8-bank cold ring for M=1!
                if c_len > 0 {
                    let dec_v4 = self.pups_r2 && self.pups_dec_moe_v4 && !self.pups_moe_dec_r1;
                    let dec_v3 = self.pups_r2 && self.pups_moe_dec_v3 && !self.pups_moe_dec_r1 && !dec_v4;
                    let dec_v2 = self.pups_r2 && !self.pups_moe_dec_r1 && !dec_v3 && !dec_v4;
                    let launch_stack = |bank: usize,
                                        n: usize,
                                        ptrs: &[u64],
                                        tids: &[i32],
                                        oids: &[i32],
                                        wts: &[f32],
                                        scratch: &mut Scratch,
                                        gpu: &GpuContext,
                                        qwen4_k: &Qwen4Sm120Kernels|
                     -> EResult<()> {
                        let off_wts = n * 8;
                        let off_tids = off_wts + n * 4;
                        let off_oids = off_tids + n * 4;
                        let meta_bytes = off_oids + n * 4;
                        {
                            let pin = scratch.slot_meta_pin[bank].as_mut_slice();
                            for idx in 0..n {
                                pin[idx * 8..(idx + 1) * 8].copy_from_slice(&ptrs[idx].to_le_bytes());
                                pin[off_wts + idx * 4..off_wts + (idx + 1) * 4]
                                    .copy_from_slice(&wts[idx].to_le_bytes());
                                pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                                    .copy_from_slice(&tids[idx].to_le_bytes());
                                pin[off_oids + idx * 4..off_oids + (idx + 1) * 4]
                                    .copy_from_slice(&oids[idx].to_le_bytes());
                            }
                        }
                        let base_ptr = scratch.slot_rec_ptrs[bank].ptr();
                        let pin_ro = scratch.slot_meta_pin[bank].as_slice();
                        gpu.h2d(base_ptr, &pin_ro[..meta_bytes], &gpu.compute)?;
                        let wts_dev = base_ptr + off_wts as u64;
                        let tids_dev = base_ptr + off_tids as u64;
                        let oids_dev = base_ptr + off_oids as u64;
                        if dec_v4 {
                            qwen4_k.pups_moe_decode_gate_up_swiglu_v4(
                                &gpu.compute, scratch.p_work_8192_a(), base_ptr, tids_dev,
                                step_lut_ptr, scratch.moe_mid.ptr(), n, h, i, false,
                            )?;
                        } else if dec_v3 {
                            qwen4_k.pups_moe_decode_gate_up_swiglu_v3(
                                &gpu.compute, scratch.p_work_8192_a(), base_ptr, tids_dev,
                                step_lut_ptr, scratch.moe_mid.ptr(), n, h, i, false,
                            )?;
                        } else if dec_v2 {
                            qwen4_k.pups_moe_decode_gate_up_swiglu_v2(
                                &gpu.compute, scratch.p_work_8192_a(), base_ptr, tids_dev,
                                step_lut_ptr, scratch.moe_mid.ptr(), n, h, i, false,
                            )?;
                        } else {
                            qwen4_k.pups_moe_decode_gate_up_swiglu(
                                &gpu.compute, scratch.p_work_8192_a(), base_ptr, tids_dev,
                                step_lut_ptr, scratch.moe_mid.ptr(), n, h, i, false,
                            )?;
                        }
                        qwen4_k.pups_fwht512_sign(
                            &gpu.compute, scratch.moe_mid.ptr(), s512_ptr, 0,
                            scratch.p_work_8192_b(), n, i,
                        )?;
                        if dec_v4 {
                            qwen4_k.pups_moe_decode_down_accum_v4(
                                &gpu.compute, scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                                oids_dev, step_lut_ptr, scratch.p_routed_f32(m), n, h, i, use_det_slots, false,
                            )?;
                        } else if dec_v3 {
                            qwen4_k.pups_moe_decode_down_accum_v3(
                                &gpu.compute, scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                                oids_dev, step_lut_ptr, scratch.p_routed_f32(m), n, h, i, use_det_slots, false,
                            )?;
                        } else if dec_v2 {
                            qwen4_k.pups_moe_decode_down_accum_v2(
                                &gpu.compute, scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                                oids_dev, step_lut_ptr, scratch.p_routed_f32(m), n, h, i, use_det_slots, false,
                            )?;
                        } else {
                            qwen4_k.pups_moe_decode_down_accum(
                                &gpu.compute, scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                                oids_dev, step_lut_ptr, scratch.p_routed_f32(m), n, h, i, use_det_slots, false,
                            )?;
                        }
                        gpu.compute_done[bank].record(&gpu.compute)?;
                        Ok(())
                    };

                    // Optional hybrid CPU cold-expert split (`m == 1`, `use_det_slots`, `c_len >= min_cold`).
                    // On `m == 1`, all top-8 eids are distinct, so tail `k_cpu` slots are disjoint from GPU!
                    let k_cpu = if self.pups_cpu_pool.is_some()
                        && m == 1
                        && use_det_slots
                        && c_len >= self.pups_hybrid_cpu_min_cold.max(2)
                    {
                        self.pups_hybrid_cpu_experts.min(c_len - 1).min(MAX_VERIFY_ROWS)
                    } else {
                        0
                    };
                    let c_gpu_len = c_len - k_cpu;

                    if self.pups_vram_meta_first && v_len > 0 {
                        let (mut vp, mut vt, mut vo, mut vw) = ([0u64; 32], [0i32; 32], [0i32; 32], [0.0f32; 32]);
                        for j in 0..v_len {
                            vp[j] = v_flat[j].3;
                            vt[j] = v_flat[j].0 as i32;
                            vo[j] = v_flat[j].1;
                            vw[j] = v_flat[j].2;
                        }
                        launch_stack(0, v_len, &vp[..v_len], &vt[..v_len], &vo[..v_len], &vw[..v_len],
                                     &mut self.scratch, &self.gpu, &self.qwen4_k)?;
                    }

                    // Deduplicate GPU cold expert DMA transfers in O(c_gpu_len^2) on stack.
                    let rec_bytes = pw.expert_layout.total_bytes;
                    let mut uniq_e = [(0usize, 0u64); 32];
                    let mut u_len = 0usize;
                    let use_ring = self.pups_cold_ring && c_gpu_len <= 8;
                    let ring_idx = if use_ring {
                        let idx = self.cold_ring_cursor & 7;
                        self.cold_ring_cursor = (self.cold_ring_cursor + 1) & 7;
                        if self.cold_ring_in_flight[idx] {
                            self.gpu.dma.wait_event(&self.cold_ring_done[idx])?;
                        }
                        idx
                    } else {
                        for r in 4..8 {
                            if self.cold_ring_in_flight[r] {
                                self.gpu.dma.wait_event(&self.cold_ring_done[r])?;
                                self.cold_ring_in_flight[r] = false;
                            }
                        }
                        self.gpu.dma.wait_event(&self.gpu.compute_done[1])?;
                        0
                    };
                    let bank_base = if use_ring {
                        self.scratch.stage_experts.ptr() + (ring_idx * 8 * rec_bytes) as u64
                    } else {
                        self.scratch.stage_experts.ptr() + (32 * rec_bytes) as u64
                    };
                    for &(eid, rslot, _, _, _) in &c_flat[..c_gpu_len] {
                        if uniq_e[..u_len].iter().any(|&(pe, _)| pe == eid) {
                            continue;
                        }
                        let dst = bank_base + (u_len * rec_bytes) as u64;
                        self.gpu.h2d(dst, pw.ram_expert_slice(rslot), &self.gpu.dma)?;
                        let gh = self.expert_hits[layer * num_e + eid];
                        if promo_candidate
                            .is_none_or(|(pe, _, _)| gh > self.expert_hits[layer * num_e + pe])
                        {
                            promo_candidate = Some((eid, rslot, dst));
                        }
                        uniq_e[u_len] = (eid, dst);
                        u_len += 1;
                    }
                    self.gpu.stage_done[1].record(&self.gpu.dma)?;

                    if !self.pups_vram_meta_first && v_len > 0 {
                        let (mut vp, mut vt, mut vo, mut vw) = ([0u64; 32], [0i32; 32], [0i32; 32], [0.0f32; 32]);
                        for j in 0..v_len {
                            vp[j] = v_flat[j].3;
                            vt[j] = v_flat[j].0 as i32;
                            vo[j] = v_flat[j].1;
                            vw[j] = v_flat[j].2;
                        }
                        launch_stack(0, v_len, &vp[..v_len], &vt[..v_len], &vo[..v_len], &vw[..v_len],
                                     &mut self.scratch, &self.gpu, &self.qwen4_k)?;
                    }

                    // Run CPU subset CONCURRENTLY while GPU finishes `vram_batch` + PCIe DMA finishes `c_gpu_len`!
                    if k_cpu > 0 {
                        let pool = self.pups_cpu_pool.as_mut().expect("pups_cpu_pool");
                        let x_pin_bytes = self.scratch.cpu_sub_in_pin.as_slice();
                        let x_bf16 = unsafe {
                            std::slice::from_raw_parts(x_pin_bytes.as_ptr() as *const u16, m * h)
                        };
                        let mut cpu_slots = [crate::pups_cpu::PupsCpuSlotDesc {
                            rec_ptr: 0,
                            tok_idx: 0,
                            out_row_idx: 0,
                            weight: 0.0,
                        }; MAX_VERIFY_ROWS];
                        for (j, slot) in cpu_slots.iter_mut().enumerate().take(k_cpu) {
                            let (_eid, rslot, tok, _oid, wt) = c_flat[c_gpu_len + j];
                            slot.rec_ptr = pw.ram_expert_slice(rslot).as_ptr() as usize;
                            slot.tok_idx = tok;
                            slot.out_row_idx = j;
                            slot.weight = wt;
                        }
                        let out_pin_bytes = self.scratch.cpu_routed_pin.as_mut_slice();
                        let out_f32 = unsafe {
                            std::slice::from_raw_parts_mut(
                                out_pin_bytes.as_mut_ptr() as *mut f32,
                                k_cpu * h,
                            )
                        };
                        pool.eval_cold_experts_f32(
                            x_bf16,
                            m,
                            pw.expert_layout,
                            &cpu_slots[..k_cpu],
                            out_f32,
                        );
                    }

                    let mut c_ptrs = [0u64; 32];
                    let (mut ct, mut co, mut cw) = ([0i32; 32], [0i32; 32], [0.0f32; 32]);
                    for j in 0..c_gpu_len {
                        let eid = c_flat[j].0;
                        c_ptrs[j] = uniq_e[..u_len].iter().find(|&&(pe, _)| pe == eid).unwrap().1;
                        ct[j] = c_flat[j].2 as i32;
                        co[j] = c_flat[j].3;
                        cw[j] = c_flat[j].4;
                    }
                    self.gpu.compute.wait_event(&self.gpu.stage_done[1])?;
                    launch_stack(1, c_gpu_len, &c_ptrs[..c_gpu_len], &ct[..c_gpu_len], &co[..c_gpu_len], &cw[..c_gpu_len],
                                 &mut self.scratch, &self.gpu, &self.qwen4_k)?;
                    if use_ring {
                        self.cold_ring_done[ring_idx].record(&self.gpu.compute)?;
                        self.cold_ring_in_flight[ring_idx] = true;
                    }
                    if k_cpu > 0 {
                        let out_pin_ro = self.scratch.cpu_routed_pin.as_slice();
                        let routed_base = self.scratch.p_routed_f32(m);
                        for j in 0..k_cpu {
                            let oid = c_flat[c_gpu_len + j].3 as usize;
                            let dst = routed_base + (oid * h * 4) as u64;
                            self.gpu.h2d(
                                dst,
                                &out_pin_ro[j * h * 4..(j + 1) * h * 4],
                                &self.gpu.compute,
                            )?;
                        }
                    }
                } else if v_len > 0 {
                    let dec_v4 = self.pups_r2 && self.pups_dec_moe_v4 && !self.pups_moe_dec_r1;
                    let dec_v3 = self.pups_r2 && self.pups_moe_dec_v3 && !self.pups_moe_dec_r1 && !dec_v4;
                    let dec_v2 = self.pups_r2 && !self.pups_moe_dec_r1 && !dec_v3 && !dec_v4;
                    let off_wts = v_len * 8;
                    let off_tids = off_wts + v_len * 4;
                    let off_oids = off_tids + v_len * 4;
                    let meta_bytes = off_oids + v_len * 4;
                    {
                        let pin = self.scratch.slot_meta_pin[0].as_mut_slice();
                        for idx in 0..v_len {
                            let (tok, oid, wt, ptr) = v_flat[idx];
                            pin[idx * 8..(idx + 1) * 8].copy_from_slice(&ptr.to_le_bytes());
                            pin[off_wts + idx * 4..off_wts + (idx + 1) * 4]
                                .copy_from_slice(&wt.to_le_bytes());
                            pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                                .copy_from_slice(&(tok as i32).to_le_bytes());
                            pin[off_oids + idx * 4..off_oids + (idx + 1) * 4]
                                .copy_from_slice(&oid.to_le_bytes());
                        }
                    }
                    let base_ptr = self.scratch.slot_rec_ptrs[0].ptr();
                    let pin_ro = self.scratch.slot_meta_pin[0].as_slice();
                    self.gpu.h2d(base_ptr, &pin_ro[..meta_bytes], &self.gpu.compute)?;
                    let wts_dev = base_ptr + off_wts as u64;
                    let tids_dev = base_ptr + off_tids as u64;
                    let oids_dev = base_ptr + off_oids as u64;
                    if dec_v4 {
                        self.qwen4_k.pups_moe_decode_gate_up_swiglu_v4(
                            &self.gpu.compute, self.scratch.p_work_8192_a(), base_ptr, tids_dev,
                            step_lut_ptr, self.scratch.moe_mid.ptr(), v_len, h, i, false,
                        )?;
                    } else if dec_v3 {
                        self.qwen4_k.pups_moe_decode_gate_up_swiglu_v3(
                            &self.gpu.compute, self.scratch.p_work_8192_a(), base_ptr, tids_dev,
                            step_lut_ptr, self.scratch.moe_mid.ptr(), v_len, h, i, false,
                        )?;
                    } else if dec_v2 {
                        self.qwen4_k.pups_moe_decode_gate_up_swiglu_v2(
                            &self.gpu.compute, self.scratch.p_work_8192_a(), base_ptr, tids_dev,
                            step_lut_ptr, self.scratch.moe_mid.ptr(), v_len, h, i, false,
                        )?;
                    } else {
                        self.qwen4_k.pups_moe_decode_gate_up_swiglu(
                            &self.gpu.compute, self.scratch.p_work_8192_a(), base_ptr, tids_dev,
                            step_lut_ptr, self.scratch.moe_mid.ptr(), v_len, h, i, false,
                        )?;
                    }
                    self.qwen4_k.pups_fwht512_sign(
                        &self.gpu.compute, self.scratch.moe_mid.ptr(), s512_ptr, 0,
                        self.scratch.p_work_8192_b(), v_len, i,
                    )?;
                    if dec_v4 {
                        self.qwen4_k.pups_moe_decode_down_accum_v4(
                            &self.gpu.compute, self.scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                            oids_dev, step_lut_ptr, self.scratch.p_routed_f32(m), v_len, h, i, use_det_slots, false,
                        )?;
                    } else if dec_v3 {
                        self.qwen4_k.pups_moe_decode_down_accum_v3(
                            &self.gpu.compute, self.scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                            oids_dev, step_lut_ptr, self.scratch.p_routed_f32(m), v_len, h, i, use_det_slots, false,
                        )?;
                    } else if dec_v2 {
                        self.qwen4_k.pups_moe_decode_down_accum_v2(
                            &self.gpu.compute, self.scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                            oids_dev, step_lut_ptr, self.scratch.p_routed_f32(m), v_len, h, i, use_det_slots, false,
                        )?;
                    } else {
                        self.qwen4_k.pups_moe_decode_down_accum(
                            &self.gpu.compute, self.scratch.p_work_8192_b(), base_ptr, 0, wts_dev,
                            oids_dev, step_lut_ptr, self.scratch.p_routed_f32(m), v_len, h, i, use_det_slots, false,
                        )?;
                    }
                    self.gpu.compute_done[0].record(&self.gpu.compute)?;
                }
            }
            self.qwen4_k.moe_combine_shared(
                &self.gpu.compute,
                self.scratch.p_routed_f32(m),
                0,
                self.scratch.p_shared_out(),
                self.scratch.p_shared_gate_raw(),
                self.scratch.p_sub_out(),
                m,
                h,
                use_det_slots,
            )?;
            if let Some((cand_eid, cand_rslot, cand_stage_ptr)) = promo_candidate {
                let should_promote = if self.pups_r2 && !self.pups_decode_promo {
                    false
                } else {
                    (layer & 7) == (self.pos & 7)
                };
                if should_promote {
                    if let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind {
                        if Self::maybe_promote_hot_expert_pups(
                            &self.gpu,
                            pw,
                            &self.expert_hits,
                            layer,
                            num_e,
                            cand_eid,
                            cand_rslot,
                            cand_stage_ptr,
                        )? {
                            self.total_lru_promotions += 1;
                        }
                    }
                }
            }
            return Ok(());
        }

        let mut vram_by_e: Vec<GroupedExpertRec> = Vec::with_capacity(num_e);
        let mut vram_idx = [u16::MAX; 256];
        let mut unique_cold: Vec<GroupedExpertRec> = Vec::with_capacity(64);
        let mut cold_idx = [u16::MAX; 256];
        let hit_cap = if m >= 256 { 64 } else { 8 };
        {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            let pin = self.scratch.router_pin.as_slice();
            let h_ids = unsafe { std::slice::from_raw_parts(pin.as_ptr() as *const i32, total_slots) };
            let h_wts =
                unsafe { std::slice::from_raw_parts(pin[ids_bytes..].as_ptr() as *const f32, total_slots) };
            for tok in 0..m {
                for r in 0..k_top {
                    let idx = tok * k_top + r;
                    let eid = h_ids[idx] as usize;
                    let wt = h_wts[idx];
                    let g = layer * num_e + eid;
                    // Track Zipfian routing frequencies across BOTH prefill & decode (0 ns cost!)
                    self.expert_hits[g] = self.expert_hits[g].saturating_add(1);
                    match pw.expert_locs[g] {
                        ExpertLoc::Vram(vslot) => {
                            let vi = vram_idx[eid];
                            if vi == u16::MAX {
                                vram_idx[eid] = vram_by_e.len() as u16;
                                let mut hv = Vec::with_capacity(hit_cap);
                                hv.push((tok, wt, r));
                                vram_by_e.push((eid, vslot, hv));
                            } else {
                                vram_by_e[vi as usize].2.push((tok, wt, r));
                            }
                        }
                        ExpertLoc::Ram(rslot) => {
                            let ci = cold_idx[eid];
                            if ci == u16::MAX {
                                cold_idx[eid] = unique_cold.len() as u16;
                                let mut hv = Vec::with_capacity(hit_cap);
                                hv.push((tok, wt, r));
                                unique_cold.push((eid, rslot, hv));
                            } else {
                                unique_cold[ci as usize].2.push((tok, wt, r));
                            }
                        }
                        ExpertLoc::Disk(_) => unreachable!("PackOfPups never overflows to disk"),
                    }
                }
            }
        }

        let mut bank_in_flight = [false, false];
        let pups_dec_moe_v4 = self.pups_r2 && self.pups_dec_moe_v4 && !self.pups_moe_dec_r1;
        let pups_moe_dec_v3 = self.pups_r2 && self.pups_moe_dec_v3 && !self.pups_moe_dec_r1 && !pups_dec_moe_v4;
        let pups_moe_dec_v2 = self.pups_r2 && !self.pups_moe_dec_r1 && !self.pups_moe_dec_v3 && !pups_dec_moe_v4;
        let pups_unpack_overlap = self.pups_unpack_overlap;
        let pups_nvfp4_opt = self.pups_nvfp4_opt;
        let pups_opt_v2 = self.pups_opt_v2;
        let pups_wave16_4k = self.pups_wave16_4k;
        let pups_omma_v3 = self.pups_omma_v3;
        let unpack_stream = &self.unpack_stream;
        let unpack_done = &self.unpack_done;
        let unpack_use_done = &self.unpack_use_done;
        let launch_pups_batch = |bank: usize,
                                 bank_in_flight: &mut [bool; 2],
                                 scratch: &mut Scratch,
                                 gpu: &GpuContext,
                                 qwen4_k: &Qwen4Sm120Kernels,
                                 entries: &[GroupedLaunchEntry<'_>]|
         -> EResult<()> {
            if entries.is_empty() {
                return Ok(());
            }
            if bank_in_flight[bank] {
                gpu.compute_done[bank].synchronize()?;
            }
            if use_r2_grouped {
                // 2-Phase L2-Hot Waves inside `streams_norm`:
                //   elastic 4K (64 MiB): 2x 16 NVFP4 = 54.0 MiB (overlap=1) or 32 (overlap=0)!
                //   default 2K (32 MiB): 2x  8 NVFP4 = 27.0 MiB (overlap=1) or 16 (overlap=0)!
                let wave_buf = scratch.p_streams_norm();
                let is_4k_wave = scratch.elastic.is_some() && pups_wave16_4k && use_r2_omma;
                let wave_sz = if is_4k_wave {
                    if pups_unpack_overlap { 16usize } else { 32usize }
                } else if pups_unpack_overlap {
                    if use_r2_omma { 8usize } else { 4usize }
                } else if use_r2_omma {
                    16usize
                } else {
                    8usize
                };
                let unpacked_exp_bytes: usize = if use_r2_omma {
                    2 * (i * (h / 2) + i * (h / 16)) + h * (i / 2) + h * (i / 16)
                } else {
                    2 * (i * h + i * (h / 256) * 2) + h * i + h * (i / 256) * 2
                };
                let bank_stride_bytes = wave_sz * unpacked_exp_bytes;
                let total_hits: usize = entries.iter().map(|e| e.2.len()).sum();
                let est_tiles = entries.iter().map(|e| e.2.len().div_ceil(64)).sum::<usize>();
                let mut all_ptrs: Vec<u64> = Vec::with_capacity(entries.len());
                let mut s8_tiles: Vec<Qwen4PupsMoeTile> = if use_r2_omma { Vec::new() } else { Vec::with_capacity(est_tiles) };
                let mut om_tiles: Vec<Qwen4OmmaTile> = if use_r2_omma { Vec::with_capacity(est_tiles) } else { Vec::new() };
                let mut src_toks: Vec<i32> = Vec::with_capacity(total_hits);
                let mut compact_rows: Vec<i32> = Vec::with_capacity(total_hits);
                let mut wts: Vec<f32> = Vec::with_capacity(total_hits);
                // (ptr_off, ptr_cnt, tile_off, tile_cnt, route_off, route_cnt, ubank_ptr)
                let mut waves: Vec<(usize, usize, usize, usize, usize, usize, u64)> =
                    Vec::with_capacity(entries.len().div_ceil(wave_sz));

                let mut cur_ptrs = 0usize;
                let mut cur_r = 0usize;
                let mut p_off = 0usize;
                let mut t_off = 0usize;
                let mut r_off = 0usize;
                let mut w_idx = 0usize;
                let flush_wave = |waves: &mut Vec<(usize, usize, usize, usize, usize, usize, u64)>,
                                  all_ptrs: &[u64],
                                  om_tiles: &[Qwen4OmmaTile],
                                  s8_tiles: &[Qwen4PupsMoeTile],
                                  src_toks: &[i32],
                                  p_off: &mut usize,
                                  t_off: &mut usize,
                                  r_off: &mut usize,
                                  cur_ptrs: &mut usize,
                                  cur_r: &mut usize,
                                  w_idx: &mut usize| {
                    let t_now = if use_r2_omma { om_tiles.len() } else { s8_tiles.len() };
                    if t_now > *t_off {
                        let ub = if pups_unpack_overlap {
                            wave_buf + (((*w_idx) & 1) * bank_stride_bytes) as u64
                        } else {
                            wave_buf
                        };
                        waves.push((*p_off, all_ptrs.len() - *p_off, *t_off, t_now - *t_off, *r_off, src_toks.len() - *r_off, ub));
                        *w_idx += 1;
                    }
                    *p_off = all_ptrs.len();
                    *t_off = t_now;
                    *r_off = src_toks.len();
                    *cur_ptrs = 0;
                    *cur_r = 0;
                };

                for &(_eid, rec_ptr, hits) in entries {
                    let mut h_off = 0usize;
                    while h_off < hits.len() {
                        if cur_ptrs >= wave_sz || cur_r >= MAX_WAVE_SLOTS {
                            flush_wave(
                                &mut waves, &all_ptrs, &om_tiles, &s8_tiles, &src_toks,
                                &mut p_off, &mut t_off, &mut r_off, &mut cur_ptrs, &mut cur_r, &mut w_idx,
                            );
                        }
                        let take = (hits.len() - h_off).min(MAX_WAVE_SLOTS - cur_r);
                        let ub = if pups_unpack_overlap {
                            wave_buf + ((w_idx & 1) * bank_stride_bytes) as u64
                        } else {
                            wave_buf
                        };
                        let unpacked_ptr = ub + (cur_ptrs * unpacked_exp_bytes) as u64;
                        all_ptrs.push(rec_ptr);
                        for chunk in hits[h_off..h_off + take].chunks(64) {
                            let start_rel = (src_toks.len() - r_off) as i32;
                            for &(tok, wt, _r) in chunk {
                                compact_rows.push(start_rel + (src_toks.len() - r_off - start_rel as usize) as i32);
                                src_toks.push(tok as i32);
                                wts.push(wt);
                            }
                            if use_r2_omma {
                                om_tiles.push(Qwen4OmmaTile {
                                    rec_ptr: unpacked_ptr,
                                    gate_s2: 1.0 / 512.0,
                                    up_s2: 1.0 / 512.0,
                                    down_s2: 1.0 / 512.0,
                                    tile_start: start_rel,
                                    tile_len: chunk.len() as i32,
                                });
                            } else {
                                s8_tiles.push(Qwen4PupsMoeTile {
                                    rec_ptr: unpacked_ptr,
                                    tile_start: start_rel,
                                    tile_len: chunk.len() as i32,
                                });
                            }
                        }
                        cur_ptrs += 1;
                        cur_r += take;
                        h_off += take;
                    }
                }
                flush_wave(
                    &mut waves, &all_ptrs, &om_tiles, &s8_tiles, &src_toks,
                    &mut p_off, &mut t_off, &mut r_off, &mut cur_ptrs, &mut cur_r, &mut w_idx,
                );

                // Single H2D for wave pointers & tile metadata!
                let wp_bytes = all_ptrs.len() * 8;
                {
                    let wp_pin = scratch.pups_wave_ptrs_pin.as_mut().unwrap()[bank].as_mut_slice();
                    wp_pin[..wp_bytes].copy_from_slice(unsafe {
                        std::slice::from_raw_parts(all_ptrs.as_ptr() as *const u8, wp_bytes)
                    });
                }
                let wp_dev = scratch.pups_wave_ptrs.as_ref().unwrap()[bank].ptr();
                gpu.h2d(
                    wp_dev,
                    &scratch.pups_wave_ptrs_pin.as_ref().unwrap()[bank].as_slice()[..wp_bytes],
                    &gpu.compute,
                )?;

                let tile_sz = if use_r2_omma {
                    std::mem::size_of::<Qwen4OmmaTile>()
                } else {
                    std::mem::size_of::<Qwen4PupsMoeTile>()
                };
                let t_bytes = if use_r2_omma {
                    om_tiles.len() * tile_sz
                } else {
                    s8_tiles.len() * tile_sz
                };
                let s_bytes = src_toks.len() * 4;
                let o1 = t_bytes;
                let o2 = o1 + s_bytes;
                let o3 = o2 + s_bytes;
                let pin = scratch.omma_meta_pin[bank].as_mut_slice();
                if use_r2_omma {
                    pin[..o1].copy_from_slice(unsafe {
                        std::slice::from_raw_parts(om_tiles.as_ptr() as *const u8, t_bytes)
                    });
                } else {
                    pin[..o1].copy_from_slice(unsafe {
                        std::slice::from_raw_parts(s8_tiles.as_ptr() as *const u8, t_bytes)
                    });
                }
                pin[o1..o2].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(src_toks.as_ptr() as *const u8, s_bytes)
                });
                pin[o2..o3].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(compact_rows.as_ptr() as *const u8, s_bytes)
                });
                pin[o3..o3 + s_bytes].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(wts.as_ptr() as *const u8, s_bytes)
                });
                let pin_ro = scratch.omma_meta_pin[bank].as_slice();
                gpu.h2d(scratch.p_omma_tiles(bank), &pin_ro[..o1], &gpu.compute)?;
                gpu.h2d(scratch.p_omma_src(bank), &pin_ro[o1..o2], &gpu.compute)?;
                gpu.h2d(scratch.p_omma_dst(bank), &pin_ro[o2..o3], &gpu.compute)?;
                gpu.h2d(scratch.p_omma_wts(bank), &pin_ro[o3..o3 + s_bytes], &gpu.compute)?;

                if pups_unpack_overlap && !waves.is_empty() {
                    // Ensure `unpack_stream` sees `wp_dev` upload & prior `wave_buf` usage complete!
                    unpack_use_done[0].record(&gpu.compute)?;
                    unpack_stream.wait_event(&unpack_use_done[0])?;
                    let (p0, c0, _, _, _, _, ub0) = waves[0];
                    let wp0 = wp_dev + (p0 * 8) as u64;
                    if use_r2_omma {
                        if pups_nvfp4_opt && pups_opt_v2 {
                            qwen4_k.pups_unpack_experts_to_nvfp4_opt_v2(unpack_stream, wp0, ub0, step_lut_ptr, c0, h, i)?;
                        } else if pups_nvfp4_opt {
                            qwen4_k.pups_unpack_experts_to_nvfp4_opt(unpack_stream, wp0, ub0, step_lut_ptr, c0, h, i)?;
                        } else {
                            qwen4_k.pups_unpack_experts_to_nvfp4(unpack_stream, wp0, ub0, step_lut_ptr, c0, h, i)?;
                        }
                    } else {
                        qwen4_k.pups_unpack_experts_to_s8(unpack_stream, wp0, ub0, step_lut_ptr, c0, h, i)?;
                    }
                    unpack_done[0].record(unpack_stream)?;
                }

                let mut ub_busy = [false, false];
                let mut max_discard = 0usize;
                for (wi, &(p_off, p_cnt, t_off, t_cnt, r_off, r_cnt, ub)) in waves.iter().enumerate() {
                    let wp = wp_dev + (p_off * 8) as u64;
                    let tp = scratch.p_omma_tiles(bank) + (t_off * tile_sz) as u64;
                    let sp = scratch.p_omma_src(bank) + (r_off * 4) as u64;
                    let dp = scratch.p_omma_dst(bank) + (r_off * 4) as u64;
                    let wtp = scratch.p_omma_wts(bank) + (r_off * 4) as u64;
                    let ubank = wi & 1;
                    max_discard = max_discard.max(p_cnt * unpacked_exp_bytes);

                    if pups_unpack_overlap {
                        gpu.compute.wait_event(&unpack_done[ubank])?;
                        // Kick off wave `wi + 1` unpack on `unpack_stream` RIGHT NOW while `gpu.compute` runs wave `wi`!
                        if let Some(&(pn, cn, _, _, _, _, ubn)) = waves.get(wi + 1) {
                            let nb = (wi + 1) & 1;
                            if ub_busy[nb] {
                                unpack_stream.wait_event(&unpack_use_done[nb])?;
                            }
                            let wpn = wp_dev + (pn * 8) as u64;
                            if use_r2_omma {
                                if pups_nvfp4_opt && pups_opt_v2 {
                                    qwen4_k.pups_unpack_experts_to_nvfp4_opt_v2(unpack_stream, wpn, ubn, step_lut_ptr, cn, h, i)?;
                                } else if pups_nvfp4_opt {
                                    qwen4_k.pups_unpack_experts_to_nvfp4_opt(unpack_stream, wpn, ubn, step_lut_ptr, cn, h, i)?;
                                } else {
                                    qwen4_k.pups_unpack_experts_to_nvfp4(unpack_stream, wpn, ubn, step_lut_ptr, cn, h, i)?;
                                }
                            } else {
                                qwen4_k.pups_unpack_experts_to_s8(unpack_stream, wpn, ubn, step_lut_ptr, cn, h, i)?;
                            }
                            unpack_done[nb].record(unpack_stream)?;
                        }
                    } else if use_r2_omma {
                        if pups_nvfp4_opt && pups_opt_v2 {
                            qwen4_k.pups_unpack_experts_to_nvfp4_opt_v2(
                                &gpu.compute, wp, ub, step_lut_ptr, p_cnt, h, i,
                            )?;
                        } else if pups_nvfp4_opt {
                            qwen4_k.pups_unpack_experts_to_nvfp4_opt(
                                &gpu.compute, wp, ub, step_lut_ptr, p_cnt, h, i,
                            )?;
                        } else {
                            qwen4_k.pups_unpack_experts_to_nvfp4(
                                &gpu.compute, wp, ub, step_lut_ptr, p_cnt, h, i,
                            )?;
                        }
                    } else {
                        qwen4_k.pups_unpack_experts_to_s8(
                            &gpu.compute, wp, ub, step_lut_ptr, p_cnt, h, i,
                        )?;
                    }

                    if use_r2_omma {
                        if pups_omma_v3 {
                            qwen4_k.pups_moe_omma_gu_v3(
                                &gpu.compute,
                                scratch.p_x_q_codes(),
                                scratch.p_x_q_scales(),
                                scratch.p_x_q_s2(),
                                tp, sp, dp, scratch.moe_mid.ptr(), t_cnt, h, i,
                            )?;
                        } else {
                            qwen4_k.pups_moe_omma_gu_v2(
                                &gpu.compute,
                                scratch.p_x_q_codes(),
                                scratch.p_x_q_scales(),
                                scratch.p_x_q_s2(),
                                tp, sp, dp, scratch.moe_mid.ptr(), t_cnt, h, i,
                            )?;
                        }
                        qwen4_k.pups_fwht512_sign_quant_nvfp4(
                            &gpu.compute,
                            scratch.moe_mid.ptr(),
                            s512_ptr,
                            scratch.mid_q_codes.ptr(),
                            scratch.mid_q_scales.ptr(),
                            scratch.mid_q_s2.ptr(),
                            r_cnt, i,
                        )?;
                        if pups_omma_v3 {
                            qwen4_k.pups_moe_omma_dn_v3(
                                &gpu.compute,
                                scratch.mid_q_codes.ptr(),
                                scratch.mid_q_scales.ptr(),
                                scratch.mid_q_s2.ptr(),
                                tp, dp, sp, wtp, scratch.p_routed_f32(m), t_cnt, h, i,
                            )?;
                        } else {
                            qwen4_k.pups_moe_omma_dn_v2(
                                &gpu.compute,
                                scratch.mid_q_codes.ptr(),
                                scratch.mid_q_scales.ptr(),
                                scratch.mid_q_s2.ptr(),
                                tp, dp, sp, wtp, scratch.p_routed_f32(m), t_cnt, h, i,
                            )?;
                        }
                    } else {
                        qwen4_k.pups_moe_s8_grouped_gate_up_swiglu(
                            &gpu.compute,
                            scratch.p_pups_s8_x(),
                            scratch.p_pups_s8_sc(),
                            tp, sp, dp, scratch.moe_mid.ptr(), t_cnt, h, i,
                        )?;
                        let mid_s8 = scratch.pups_mid_s8.as_ref().unwrap().ptr();
                        let mid_sc = scratch.pups_mid_sc.as_ref().unwrap().ptr();
                        qwen4_k.pups_fwht512_sign_quant_s8(
                            &gpu.compute,
                            scratch.moe_mid.ptr(),
                            s512_ptr,
                            mid_s8, mid_sc, r_cnt, i,
                        )?;
                        qwen4_k.pups_moe_s8_grouped_down_accum(
                            &gpu.compute,
                            mid_s8, mid_sc, tp, dp, sp, wtp, scratch.p_routed_f32(m), t_cnt, h, i,
                        )?;
                    }
                    if pups_unpack_overlap {
                        qwen4_k.pups_discard_l2(&gpu.compute, ub, p_cnt * unpacked_exp_bytes)?;
                        unpack_use_done[ubank].record(&gpu.compute)?;
                        ub_busy[ubank] = true;
                    }
                }
                if !pups_unpack_overlap {
                    // Sonnet 5.6 `discard.global.L2`: 0 DRAM writebacks of dead dirty L2 wave weights!
                    qwen4_k.pups_discard_l2(&gpu.compute, wave_buf, max_discard)?;
                }
            } else if use_grouped {
                let mut tiles = Vec::with_capacity(entries.len() * 2);
                let mut src_toks = Vec::new();
                let mut compact_rows = Vec::new();
                let mut wts = Vec::new();
                for &(_eid, rec_ptr, hits) in entries {
                    for chunk in hits.chunks(64) {
                        let start = src_toks.len() as i32;
                        for &(tok, wt, _r) in chunk {
                            compact_rows.push(src_toks.len() as i32);
                            src_toks.push(tok as i32);
                            wts.push(wt);
                        }
                        tiles.push(Qwen4PupsMoeTile {
                            rec_ptr,
                            tile_start: start,
                            tile_len: chunk.len() as i32,
                        });
                    }
                }
                let n_tiles = tiles.len();
                let n_routes = src_toks.len();
                let t_bytes = std::mem::size_of_val(tiles.as_slice());
                let s_bytes = n_routes * 4;
                let pin = scratch.omma_meta_pin[bank].as_mut_slice();
                let o1 = t_bytes;
                let o2 = o1 + s_bytes;
                let o3 = o2 + s_bytes;
                pin[..o1].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(tiles.as_ptr() as *const u8, t_bytes)
                });
                pin[o1..o2].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(src_toks.as_ptr() as *const u8, s_bytes)
                });
                pin[o2..o3].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(compact_rows.as_ptr() as *const u8, s_bytes)
                });
                pin[o3..o3 + s_bytes].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(wts.as_ptr() as *const u8, s_bytes)
                });
                let pin_ro = scratch.omma_meta_pin[bank].as_slice();
                gpu.h2d(scratch.p_omma_tiles(bank), &pin_ro[..o1], &gpu.compute)?;
                gpu.h2d(scratch.p_omma_src(bank), &pin_ro[o1..o2], &gpu.compute)?;
                gpu.h2d(scratch.p_omma_dst(bank), &pin_ro[o2..o3], &gpu.compute)?;
                gpu.h2d(scratch.p_omma_wts(bank), &pin_ro[o3..o3 + s_bytes], &gpu.compute)?;

                let tg = if prof_moe && bank == 0 {
                    Some(Instant::now())
                } else {
                    None
                };
                qwen4_k.pups_moe_grouped_gate_up_swiglu(
                    &gpu.compute,
                    scratch.p_pups_s8_x(),
                    scratch.p_pups_s8_sc(),
                    scratch.p_omma_tiles(bank),
                    scratch.p_omma_src(bank),
                    scratch.p_omma_dst(bank),
                    step_lut_ptr,
                    scratch.moe_mid.ptr(),
                    n_tiles,
                    h,
                    i,
                )?;
                let tf0 = if let Some(t0) = tg {
                    gpu.compute.synchronize()?;
                    eprintln!("      [L{layer} vram_gu] {:.0} us", t0.elapsed().as_secs_f64() * 1e6);
                    Some(Instant::now())
                } else {
                    None
                };
                qwen4_k.pups_fwht512_sign(
                    &gpu.compute,
                    scratch.moe_mid.ptr(),
                    s512_ptr,
                    0,
                    scratch.p_work_8192_b(),
                    n_routes,
                    i,
                )?;
                let mid_s8 = scratch.pups_mid_s8.as_ref().unwrap().ptr();
                let mid_sc = scratch.pups_mid_sc.as_ref().unwrap().ptr();
                qwen4_k.pups_quant_to_s8_k128(
                    &gpu.compute,
                    0,
                    scratch.p_work_8192_b(),
                    mid_s8,
                    mid_sc,
                    0,
                    n_routes,
                    i,
                )?;
                let td0 = if let Some(t0) = tf0 {
                    gpu.compute.synchronize()?;
                    eprintln!("      [L{layer} vram_fwht+q] {:.0} us", t0.elapsed().as_secs_f64() * 1e6);
                    Some(Instant::now())
                } else {
                    None
                };
                qwen4_k.pups_moe_grouped_down_accum(
                    &gpu.compute,
                    mid_s8,
                    mid_sc,
                    scratch.p_omma_tiles(bank),
                    scratch.p_omma_dst(bank),
                    scratch.p_omma_src(bank),
                    scratch.p_omma_wts(bank),
                    step_lut_ptr,
                    scratch.p_routed_f32(m),
                    n_tiles,
                    h,
                    i,
                )?;
                if let Some(t0) = td0 {
                    gpu.compute.synchronize()?;
                    eprintln!("      [L{layer} vram_dn] {:.0} us", t0.elapsed().as_secs_f64() * 1e6);
                }
            } else {
                let mut flat = Vec::new();
                for &(_eid, dev_ptr, hits) in entries {
                    for &(tok, wt, r) in hits {
                        let out_id = if use_det_slots { tok * k_top + r } else { tok };
                        flat.push((tok, wt, out_id, dev_ptr));
                    }
                }
                let n = flat.len();
                let pin = scratch.slot_meta_pin[bank].as_mut_slice();
                let off_wts = n * 8;
                let off_tids = off_wts + n * 4;
                let off_oids = off_tids + n * 4;
                for (idx, &(tok, wt, oid, dev_ptr)) in flat.iter().enumerate() {
                    pin[idx * 8..(idx + 1) * 8].copy_from_slice(&dev_ptr.to_le_bytes());
                    pin[off_wts + idx * 4..off_wts + (idx + 1) * 4]
                        .copy_from_slice(&wt.to_le_bytes());
                    pin[off_tids + idx * 4..off_tids + (idx + 1) * 4]
                        .copy_from_slice(&(tok as i32).to_le_bytes());
                    pin[off_oids + idx * 4..off_oids + (idx + 1) * 4]
                        .copy_from_slice(&(oid as i32).to_le_bytes());
                }
                let pin_ro = scratch.slot_meta_pin[bank].as_slice();
                let meta_bytes = off_oids + n * 4;
                let base_ptr = scratch.slot_rec_ptrs[bank].ptr();
                let (ptrs_dev, wts_dev, tids_dev, oids_dev) =
                    if meta_bytes <= scratch.slot_rec_ptrs[bank].len() {
                        gpu.h2d(base_ptr, &pin_ro[..meta_bytes], &gpu.compute)?;
                        (
                            base_ptr,
                            base_ptr + off_wts as u64,
                            base_ptr + off_tids as u64,
                            base_ptr + off_oids as u64,
                        )
                    } else {
                        gpu.h2d(base_ptr, &pin_ro[0..off_wts], &gpu.compute)?;
                        gpu.h2d(scratch.slot_weights[bank].ptr(), &pin_ro[off_wts..off_tids], &gpu.compute)?;
                        gpu.h2d(scratch.slot_tok_ids[bank].ptr(), &pin_ro[off_tids..off_oids], &gpu.compute)?;
                        gpu.h2d(scratch.slot_out_ids[bank].ptr(), &pin_ro[off_oids..meta_bytes], &gpu.compute)?;
                        (
                            base_ptr,
                            scratch.slot_weights[bank].ptr(),
                            scratch.slot_tok_ids[bank].ptr(),
                            scratch.slot_out_ids[bank].ptr(),
                        )
                    };
                if pups_dec_moe_v4 {
                    qwen4_k.pups_moe_decode_gate_up_swiglu_v4(
                        &gpu.compute,
                        scratch.p_work_8192_a(),
                        ptrs_dev,
                        tids_dev,
                        step_lut_ptr,
                        scratch.moe_mid.ptr(),
                        n,
                        h,
                        i,
                        false,
                    )?;
                } else if pups_moe_dec_v3 {
                    qwen4_k.pups_moe_decode_gate_up_swiglu_v3(
                        &gpu.compute,
                        scratch.p_work_8192_a(),
                        ptrs_dev,
                        tids_dev,
                        step_lut_ptr,
                        scratch.moe_mid.ptr(),
                        n,
                        h,
                        i,
                        false,
                    )?;
                } else if pups_moe_dec_v2 {
                    qwen4_k.pups_moe_decode_gate_up_swiglu_v2(
                        &gpu.compute,
                        scratch.p_work_8192_a(),
                        ptrs_dev,
                        tids_dev,
                        step_lut_ptr,
                        scratch.moe_mid.ptr(),
                        n,
                        h,
                        i,
                        false,
                    )?;
                } else {
                    qwen4_k.pups_moe_decode_gate_up_swiglu(
                        &gpu.compute,
                        scratch.p_work_8192_a(),
                        ptrs_dev,
                        tids_dev,
                        step_lut_ptr,
                        scratch.moe_mid.ptr(),
                        n,
                        h,
                        i,
                        false,
                    )?;
                }
                qwen4_k.pups_fwht512_sign(
                    &gpu.compute,
                    scratch.moe_mid.ptr(),
                    s512_ptr,
                    0,
                    scratch.p_work_8192_b(),
                    n,
                    i,
                )?;
                if pups_dec_moe_v4 {
                    qwen4_k.pups_moe_decode_down_accum_v4(
                        &gpu.compute,
                        scratch.p_work_8192_b(),
                        ptrs_dev,
                        0,
                        wts_dev,
                        oids_dev,
                        step_lut_ptr,
                        scratch.p_routed_f32(m),
                        n,
                        h,
                        i,
                        use_det_slots,
                        false,
                    )?;
                } else if pups_moe_dec_v3 {
                    qwen4_k.pups_moe_decode_down_accum_v3(
                        &gpu.compute,
                        scratch.p_work_8192_b(),
                        ptrs_dev,
                        0,
                        wts_dev,
                        oids_dev,
                        step_lut_ptr,
                        scratch.p_routed_f32(m),
                        n,
                        h,
                        i,
                        use_det_slots,
                        false,
                    )?;
                } else if pups_moe_dec_v2 {
                    qwen4_k.pups_moe_decode_down_accum_v2(
                        &gpu.compute,
                        scratch.p_work_8192_b(),
                        ptrs_dev,
                        0,
                        wts_dev,
                        oids_dev,
                        step_lut_ptr,
                        scratch.p_routed_f32(m),
                        n,
                        h,
                        i,
                        use_det_slots,
                        false,
                    )?;
                } else {
                    qwen4_k.pups_moe_decode_down_accum(
                        &gpu.compute,
                        scratch.p_work_8192_b(),
                        ptrs_dev,
                        0,
                        wts_dev,
                        oids_dev,
                        step_lut_ptr,
                        scratch.p_routed_f32(m),
                        n,
                        h,
                        i,
                        use_det_slots,
                        false,
                    )?;
                }
            }
            gpu.compute_done[bank].record(&gpu.compute)?;
            bank_in_flight[bank] = true;
            Ok(())
        };

        let half_stage = 32usize; // matches stage_override = Some(64)
        let mut promo_candidate: Option<(usize, u32, u64)> = None;
        let mut wave0_entries: Vec<GroupedLaunchEntry<'_>> = Vec::new();
        // Overlap wave-0 cold PCIe DMA (up to 32 experts = 27.4 MB) directly behind `vram_batch` (~2.4 ms)!
        if !unique_cold.is_empty() {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            let rec_bytes = pw.expert_layout.total_bytes;
            let n_waves = unique_cold.len().div_ceil(half_stage);
            let chunk0 = &unique_cold[..unique_cold.len().min(half_stage)];
            self.gpu.dma.wait_event(&self.gpu.compute_done[1])?;
            let bank_base = self.scratch.stage_experts.ptr() + (half_stage * rec_bytes) as u64;
            wave0_entries.reserve(chunk0.len());
            for (j, (eid, rslot, hits)) in chunk0.iter().enumerate() {
                let dst = bank_base + (j * rec_bytes) as u64;
                self.gpu.h2d(dst, pw.ram_expert_slice(*rslot), &self.gpu.dma)?;
                if m <= MAX_VERIFY_ROWS && n_waves == 1 {
                    let gh = self.expert_hits[layer * num_e + *eid];
                    if promo_candidate
                        .is_none_or(|(pe, _, _)| gh > self.expert_hits[layer * num_e + pe])
                    {
                        promo_candidate = Some((*eid, *rslot, dst));
                    }
                }
                wave0_entries.push((*eid, dst, hits.as_slice()));
            }
            self.gpu.stage_done[1].record(&self.gpu.dma)?;
        }

        if !vram_by_e.is_empty() {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            let entries: Vec<GroupedLaunchEntry<'_>> = vram_by_e
                .iter()
                .map(|(eid, vslot, hits)| (*eid, pw.vram_expert_ptr(*vslot), hits.as_slice()))
                .collect();
            launch_pups_batch(
                0,
                &mut bank_in_flight,
                &mut self.scratch,
                &self.gpu,
                &self.qwen4_k,
                &entries,
            )?;
        }
        if prof_moe {
            let vt: usize = vram_by_e.iter().map(|(_, _, h)| h.len().div_ceil(64)).sum();
            let vr: usize = vram_by_e.iter().map(|(_, _, h)| h.len()).sum();
            mark_moe(&format!("vram_batch(e={},t={vt},r={vr})", vram_by_e.len()), &mut t_m, &self.gpu)?;
        }

        if !unique_cold.is_empty() {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            let rec_bytes = pw.expert_layout.total_bytes;
            let n_waves = unique_cold.len().div_ceil(half_stage);
            for (wave_idx, chunk) in unique_cold.chunks(half_stage).enumerate() {
                let bank = (wave_idx + 1) & 1;
                if wave_idx == 0 {
                    self.gpu.compute.wait_event(&self.gpu.stage_done[1])?;
                    launch_pups_batch(
                        1,
                        &mut bank_in_flight,
                        &mut self.scratch,
                        &self.gpu,
                        &self.qwen4_k,
                        &wave0_entries,
                    )?;
                } else {
                    if bank_in_flight[bank] {
                        self.gpu.dma.wait_event(&self.gpu.compute_done[bank])?;
                    }
                    let bank_base =
                        self.scratch.stage_experts.ptr() + (bank * half_stage * rec_bytes) as u64;
                    let mut entries: Vec<GroupedLaunchEntry<'_>> = Vec::with_capacity(chunk.len());
                    for (j, (eid, rslot, hits)) in chunk.iter().enumerate() {
                        let dst = bank_base + (j * rec_bytes) as u64;
                        self.gpu.h2d(dst, pw.ram_expert_slice(*rslot), &self.gpu.dma)?;
                        if m <= MAX_VERIFY_ROWS && wave_idx + 1 == n_waves {
                            let gh = self.expert_hits[layer * num_e + *eid];
                            if promo_candidate
                                .is_none_or(|(pe, _, _)| gh > self.expert_hits[layer * num_e + pe])
                            {
                                promo_candidate = Some((*eid, *rslot, dst));
                            }
                        }
                        entries.push((*eid, dst, hits.as_slice()));
                    }
                    self.gpu.stage_done[bank].record(&self.gpu.dma)?;
                    self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
                    launch_pups_batch(
                        bank,
                        &mut bank_in_flight,
                        &mut self.scratch,
                        &self.gpu,
                        &self.qwen4_k,
                        &entries,
                    )?;
                }
            }
        }
        if prof_moe {
            let ct: usize = unique_cold.iter().map(|(_, _, h)| h.len().div_ceil(64)).sum();
            let cr: usize = unique_cold.iter().map(|(_, _, h)| h.len()).sum();
            mark_moe(&format!("cold_waves(e={},t={ct},r={cr})", unique_cold.len()), &mut t_m, &self.gpu)?;
        }

        self.qwen4_k.moe_combine_shared(
            &self.gpu.compute,
            self.scratch.p_routed_f32(m),
            0,
            self.scratch.p_shared_out(),
            self.scratch.p_shared_gate_raw(),
            self.scratch.p_sub_out(),
            m,
            h,
            use_det_slots,
        )?;

        // Throttle LRU promotions cleanly (enabled by default in R2.5 unless PUPS_DECODE_PROMO=0).
        if let Some((cand_eid, cand_rslot, cand_stage_ptr)) = promo_candidate {
            let should_promote = if self.pups_r2 && !self.pups_decode_promo {
                false
            } else {
                (layer & 7) == (self.pos & 7)
            };
            if should_promote {
                if let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind {
                    if Self::maybe_promote_hot_expert_pups(
                        &self.gpu,
                        pw,
                        &self.expert_hits,
                        layer,
                        num_e,
                        cand_eid,
                        cand_rslot,
                        cand_stage_ptr,
                    )? {
                        self.total_lru_promotions += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Frequency-ranked post-prefill Zipfian VRAM promotion (ZERO stalls during `tg64` token generation!).
    /// R2.10: Batched via pinned `pups_promo_pin` (2 DMA syncs per 40-expert batch instead of 320 pageable syncs!).
    fn promote_hot_experts_after_prefill_pups(&mut self, max_per_layer: usize) -> EResult<()> {
        let has_cold = matches!(
            &self.weights.kind,
            Qwen4WeightsKind::PackOfPups(pw) if pw.ram_cold_count > 0 && pw.vram_hot_count > 0
        );
        if !has_cold {
            return Ok(());
        }
        self.gpu.compute.synchronize()?;
        let num_layers = self.cfg.num_layers;
        let num_e = self.cfg.num_experts;
        let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind else {
            return Ok(());
        };
        let rb = pw.expert_layout.total_bytes;
        let pool_ptr = pw.vram_expert_pool.as_ref().unwrap().ptr();
        let mut swaps: Vec<(usize, usize, u32, usize, u32)> = Vec::with_capacity(num_layers * max_per_layer);
        let mut hot_ram: Vec<(usize, u32, u32)> = Vec::with_capacity(num_e);
        let mut cold_vram: Vec<(usize, u32, u32)> = Vec::with_capacity(num_e);

        for l in 0..num_layers {
            hot_ram.clear();
            cold_vram.clear();
            for e in 0..num_e {
                let g = l * num_e + e;
                let hits = self.expert_hits[g];
                match pw.expert_locs[g] {
                    ExpertLoc::Ram(rs) => {
                        if hits >= 4 {
                            hot_ram.push((e, rs, hits));
                        }
                    }
                    ExpertLoc::Vram(vs) => {
                        // Protect top-75% static-prior core from dynamic churn (#303).
                        // If no slack slots exist for O(1) shadow rotation, also skip elastic tail slots.
                        let skip_tail = pw.ram_free_slots.is_empty() && pw.elastic_shadow_idx(vs).is_some();
                        if !skip_tail && !pw.static_core.get(g).copied().unwrap_or(false) {
                            cold_vram.push((e, vs, hits));
                        }
                    }
                    ExpertLoc::Disk(_) => {}
                }
            }
            hot_ram.sort_unstable_by_key(|b| std::cmp::Reverse(b.2));
            cold_vram.sort_unstable_by_key(|a| a.2);
            let n_sw = max_per_layer.min(hot_ram.len()).min(cold_vram.len());
            for k in 0..n_sw {
                let (reid, rslot, rhits) = hot_ram[k];
                let (veid, vslot, vhits) = cold_vram[k];
                if rhits < vhits.saturating_add(4) {
                    break;
                }
                swaps.push((l, veid, vslot, reid, rslot));
            }
        }
        if swaps.is_empty() {
            return Ok(());
        }
        // R2.13: Zero-copy pinned slack-slot swap over FULL-DUPLEX PCIe (`dma` D2H overlapped with `compute` H2D!).
        if !pw.ram_free_slots.is_empty() {
            let cap = pw.ram_free_slots.len();
            let t_prom = if std::env::var("NEMOCHONK_PROFILE").as_deref() == Ok("1") {
                Some(Instant::now())
            } else {
                None
            };
            for chunk in swaps.chunks(cap) {
                let mut evs: Vec<nemochonk_cuda::Event> = Vec::with_capacity(chunk.len().div_ceil(20));
                {
                    let ram_pool = pw.ram_expert_pool.as_mut().unwrap().as_mut_slice();
                    for (sub_idx, sub) in chunk.chunks(20).enumerate() {
                        let base_idx = sub_idx * 20;
                        for (j, &(_l, _veid, vslot, _reid, _rslot)) in sub.iter().enumerate() {
                            let fslot = pw.ram_free_slots[base_idx + j] as usize;
                            let vram_ptr = pool_ptr + (vslot as usize * rb) as u64;
                            let foff = fslot * rb;
                            self.gpu.d2h(&mut ram_pool[foff..foff + rb], vram_ptr, &self.gpu.dma)?;
                        }
                        let ev = nemochonk_cuda::Event::new_sync()?;
                        ev.record(&self.gpu.dma)?;
                        self.gpu.compute.wait_event(&ev)?;
                        evs.push(ev);
                        for &(_l, _veid, vslot, _reid, rslot) in sub {
                            let vram_ptr = pool_ptr + (vslot as usize * rb) as u64;
                            let roff = rslot as usize * rb;
                            self.gpu.h2d(vram_ptr, &ram_pool[roff..roff + rb], &self.gpu.compute)?;
                        }
                    }
                    self.gpu.dma.synchronize()?;
                    self.gpu.compute.synchronize()?;
                }
                drop(evs);
                for (idx, &(l, veid, vslot, reid, rslot)) in chunk.iter().enumerate() {
                    let fslot = pw.ram_free_slots[idx];
                    let g_new = l * num_e + reid;
                    pw.expert_locs[l * num_e + veid] = ExpertLoc::Ram(fslot);
                    pw.expert_locs[g_new] = ExpertLoc::Vram(vslot);
                    // O(1) zero-copy shadow rotation keeps elastic 4K tail backups 100% bit-exact!
                    let recycle = pw.rotate_shadow_slot(vslot, g_new, rslot).unwrap_or(rslot);
                    pw.ram_free_slots[idx] = recycle;
                    self.total_lru_promotions += 1;
                }
            }
            if let Some(tp0) = t_prom {
                eprintln!(
                    "[pups_prof promote swaps={}] {:.2}ms",
                    swaps.len(),
                    tp0.elapsed().as_secs_f64() * 1000.0
                );
            }
            return Ok(());
        }
        let ram_pool = pw.ram_expert_pool.as_mut().unwrap().as_mut_slice();
        let Some(pin_buf) = self.scratch.pups_promo_pin.as_mut() else {
            return Ok(());
        };
        let vpin = pin_buf.as_mut_slice();
        let cap = (vpin.len() / rb).max(1);
        for chunk in swaps.chunks(cap) {
            for (idx, &(_l, _veid, vslot, _reid, _rslot)) in chunk.iter().enumerate() {
                let vram_ptr = pool_ptr + (vslot as usize * rb) as u64;
                self.gpu.d2h(&mut vpin[idx * rb..(idx + 1) * rb], vram_ptr, &self.gpu.dma)?;
            }
            self.gpu.dma.synchronize()?;
            for &(_l, _veid, vslot, _reid, rslot) in chunk {
                let vram_ptr = pool_ptr + (vslot as usize * rb) as u64;
                let roff = rslot as usize * rb;
                self.gpu.h2d(vram_ptr, &ram_pool[roff..roff + rb], &self.gpu.dma)?;
            }
            self.gpu.dma.synchronize()?;
            for (idx, &(l, veid, vslot, reid, rslot)) in chunk.iter().enumerate() {
                let roff = rslot as usize * rb;
                ram_pool[roff..roff + rb].copy_from_slice(&vpin[idx * rb..(idx + 1) * rb]);
                pw.expert_locs[l * num_e + veid] = ExpertLoc::Ram(rslot);
                pw.expert_locs[l * num_e + reid] = ExpertLoc::Vram(vslot);
                self.total_lru_promotions += 1;
            }
        }
        Ok(())
    }

    /// Frequency-ranked post-prefill Zipfian VRAM promotion for EXL3 (ZERO stalls during `tg64`!).
    fn promote_hot_experts_after_prefill_exl3(&mut self, max_per_layer: usize) -> EResult<()> {
        let has_cold = matches!(
            &self.weights.kind,
            Qwen4WeightsKind::Exl3(ew) if ew.ram_cold_count > 0 && ew.vram_hot_count > 0
        );
        if !has_cold || max_per_layer == 0 {
            return Ok(());
        }
        self.gpu.compute.synchronize()?;
        let num_layers = self.cfg.num_layers;
        let num_e = self.cfg.num_experts;
        let Qwen4WeightsKind::Exl3(ew) = &mut self.weights.kind else {
            return Ok(());
        };
        let rb = ew.expert_layout.total_bytes;
        let pool_ptr = ew.vram_expert_pool.as_ref().unwrap().ptr();
        let mut swaps: Vec<(usize, usize, u32, usize, u32)> = Vec::with_capacity(num_layers * max_per_layer);
        let mut hot_ram: Vec<(usize, u32, u32)> = Vec::with_capacity(num_e);
        let mut cold_vram: Vec<(usize, u32, u32)> = Vec::with_capacity(num_e);
        for l in 0..num_layers {
            hot_ram.clear();
            cold_vram.clear();
            for e in 0..num_e {
                let g = l * num_e + e;
                let hits = self.expert_hits[g];
                match ew.expert_locs[g] {
                    ExpertLoc::Ram(rs) if hits >= 4 => hot_ram.push((e, rs, hits)),
                    ExpertLoc::Vram(vs) => cold_vram.push((e, vs, hits)),
                    _ => {}
                }
            }
            hot_ram.sort_unstable_by_key(|b| std::cmp::Reverse(b.2));
            cold_vram.sort_unstable_by_key(|a| a.2);
            let n_sw = max_per_layer.min(hot_ram.len()).min(cold_vram.len());
            for k in 0..n_sw {
                let (reid, rslot, rhits) = hot_ram[k];
                let (veid, vslot, vhits) = cold_vram[k];
                if rhits < vhits.saturating_add(4) {
                    break;
                }
                swaps.push((l, veid, vslot, reid, rslot));
            }
        }
        if swaps.is_empty() {
            return Ok(());
        }
        let Some(pin_buf) = self.scratch.exl3_promo_pin.as_mut() else {
            return Ok(());
        };
        let ram_pool = ew.ram_expert_pool.as_mut().unwrap().as_mut_slice();
        let vpin = pin_buf.as_mut_slice();
        let cap = (vpin.len() / rb).max(1);
        for chunk in swaps.chunks(cap) {
            for (idx, &(_l, _veid, vslot, _reid, _rslot)) in chunk.iter().enumerate() {
                let vram_ptr = pool_ptr + (vslot as usize * rb) as u64;
                self.gpu.d2h(&mut vpin[idx * rb..(idx + 1) * rb], vram_ptr, &self.gpu.dma)?;
            }
            self.gpu.dma.synchronize()?;
            for &(_l, _veid, vslot, _reid, rslot) in chunk {
                let vram_ptr = pool_ptr + (vslot as usize * rb) as u64;
                let roff = rslot as usize * rb;
                self.gpu.h2d(vram_ptr, &ram_pool[roff..roff + rb], &self.gpu.dma)?;
            }
            self.gpu.dma.synchronize()?;
            for (idx, &(l, veid, vslot, reid, rslot)) in chunk.iter().enumerate() {
                let roff = rslot as usize * rb;
                ram_pool[roff..roff + rb].copy_from_slice(&vpin[idx * rb..(idx + 1) * rb]);
                ew.expert_locs[l * num_e + veid] = ExpertLoc::Ram(rslot);
                ew.expert_locs[l * num_e + reid] = ExpertLoc::Vram(vslot);
                self.total_lru_promotions += 1;
            }
        }
        Ok(())
    }

    fn run_pups_layer(
        &mut self,
        l: usize,
        m: usize,
        start_pos: usize,
        graph_mode: bool,
        ple_dev_ptr: u64,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;

        // Layer-1 PLE (Q8 projections + ternary lookup row)
        if ple_dev_ptr != 0 {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            if let Some(ple_w) = &pw.layers[l].ple {
                self.qwen4_k.hc_grouped_norm(
                    &self.gpu.compute,
                    self.p_streams_cur(),
                    ple_w.norm_query.ptr(),
                    self.scratch.p_work_8192_a(),
                    m,
                    h,
                    hc_cnt,
                    eps,
                )?;
                self.pups_q8_linear(&ple_w.key_proj, ple_dev_ptr, self.scratch.p_work_8192_b(), m, false)?;
                self.qwen4_k.hc_grouped_norm(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_b(),
                    ple_w.norm_key.ptr(),
                    self.scratch.p_work_8192_b(),
                    m,
                    h,
                    hc_cnt,
                    eps,
                )?;
                self.pups_q8_linear(&ple_w.value_proj, ple_dev_ptr, self.scratch.p_sub_in(), m, false)?;
                self.qwen4_k.ple_gate_expand(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_a(),
                    self.scratch.p_work_8192_b(),
                    self.scratch.p_sub_in(),
                    self.scratch.p_streams_norm(),
                    m,
                    h,
                )?;
                self.qwen4_k.hc_grouped_norm(
                    &self.gpu.compute,
                    self.scratch.p_streams_norm(),
                    ple_w.norm_conv.ptr(),
                    self.scratch.p_work_8192_a(),
                    m,
                    h,
                    hc_cnt,
                    eps,
                )?;
                self.qwen4_k.ple_conv1d(
                    &self.gpu.compute,
                    self.scratch.p_work_8192_a(),
                    ple_w.conv1d.ptr(),
                    self.state.ple_conv_state.ptr(),
                    self.scratch.p_work_8192_b(),
                    m,
                    hc_dim,
                )?;
                self.qwen4_k.ple_residual_add(
                    &self.gpu.compute,
                    self.p_streams_cur(),
                    self.scratch.p_streams_norm(),
                    self.scratch.p_work_8192_b(),
                    m * hc_dim,
                )?;
            }
        }

        // Attn / GDN HC pre (R2 fuses prev layer's moe `hc_merge` on l>=2 into this norm+quant+inject!)
        let use_hc_r2 = self.pups_r2 && (m >= 64 || (m == 1 && self.pups_hc_dec_fused));
        {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            if use_hc_r2 {
                let prev_merge = l >= 2;
                self.run_hc_merge_and_pre_pups(
                    prev_merge,
                    &pw.layers[l].attn_hc,
                    m,
                    self.scratch.p_sub_in(),
                )?;
            } else {
                self.run_hc_pre_pups(&pw.layers[l].attn_hc, m, self.scratch.p_sub_in())?;
            }
        }

        // Attn / GDN core
        let s_idx = self.state.slot_idx[l];
        {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            match &pw.layers[l].attn {
                Qwen4PupsAttnWeights::Gdn(gdn_w) => {
                    let gst = &self.state.gdn[s_idx];
                    self.pups_q8_linear(&gdn_w.in_proj_qkv, self.scratch.p_sub_in(), self.scratch.p_work_8192_a(), m, false)?;
                    self.pups_q8_linear_prequant(&gdn_w.in_proj_z, self.scratch.p_sub_in(), self.scratch.p_work_4096_a(), m, false)?;
                    if m == 1 && self.pups_sh_fused_gu && (h & 7) == 0 {
                        self.qwen4_k.pups_bf16_gemv_pair_m1(
                            &self.gpu.compute,
                            gdn_w.in_proj_a.ptr(),
                            gdn_w.in_proj_b.ptr(),
                            self.scratch.p_sub_in(),
                            self.scratch.p_gdn_a(),
                            self.scratch.p_gdn_b(),
                            32,
                            h,
                        )?;
                    } else {
                        self.bf16.linear(&self.gpu.compute, gdn_w.in_proj_a.ptr(), self.scratch.p_sub_in(), self.scratch.p_gdn_a(), m, 32, h, false)?;
                        self.bf16.linear(&self.gpu.compute, gdn_w.in_proj_b.ptr(), self.scratch.p_sub_in(), self.scratch.p_gdn_b(), m, 32, h, false)?;
                    }
                    self.qwen4_k.pups_gdn_conv1d_silu_tiled(
                        &self.gpu.compute,
                        self.scratch.p_work_8192_a(),
                        gdn_w.conv1d.ptr(),
                        gst.conv_state.ptr(),
                        self.scratch.p_work_8192_b(),
                        m,
                        8192,
                    )?;
                    if m >= TC_ATTN_MIN_TOKENS {
                        if self.pups_r2 && self.pups_wy_v3 {
                            self.qwen4_k.pups_gdn_wy_prefill_v3(
                                &self.gpu.compute,
                                self.scratch.p_work_8192_b(),
                                self.scratch.p_gdn_a(),
                                self.scratch.p_gdn_b(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.p_work_4096_b(),
                                m,
                            )?;
                            self.qwen4_k.pups_gdn_sigmoid_norm(
                                &self.gpu.compute,
                                self.scratch.p_work_4096_b(),
                                self.scratch.p_work_4096_a(),
                                gdn_w.norm.ptr(),
                                self.scratch.p_work_4096_b(),
                                m,
                                eps,
                            )?;
                        } else if self.pups_r2 && self.pups_wy_v2 {
                            self.qwen4_k.pups_gdn_wy_prefill_v2(
                                &self.gpu.compute,
                                self.scratch.p_work_8192_b(),
                                self.scratch.p_gdn_a(),
                                self.scratch.p_gdn_b(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.p_work_4096_b(),
                                m,
                            )?;
                            self.qwen4_k.pups_gdn_sigmoid_norm(
                                &self.gpu.compute,
                                self.scratch.p_work_4096_b(),
                                self.scratch.p_work_4096_a(),
                                gdn_w.norm.ptr(),
                                self.scratch.p_work_4096_b(),
                                m,
                                eps,
                            )?;
                        } else {
                            self.qwen4_k.pups_gdn_wy_prefill(
                                &self.gpu.compute,
                                self.scratch.p_work_8192_b(),
                                self.scratch.p_gdn_a(),
                                self.scratch.p_gdn_b(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.p_work_4096_b(),
                                m,
                            )?;
                            self.recurrent.qwen4_gdn_sigmoid_norm(
                                &self.gpu.compute,
                                self.scratch.p_work_4096_b(),
                                self.scratch.p_work_4096_a(),
                                gdn_w.norm.ptr(),
                                self.scratch.p_work_4096_b(),
                                m,
                                eps,
                            )?;
                        }
                    } else if self.pups_r2 {
                        self.qwen4_k.pups_gdn_decode_fused(
                            &self.gpu.compute,
                            self.scratch.p_work_8192_b(),
                            self.scratch.p_work_4096_a(),
                            gdn_w.norm.ptr(),
                            self.scratch.p_gdn_a(),
                            self.scratch.p_gdn_b(),
                            gdn_w.a_log.ptr(),
                            gdn_w.dt_bias.ptr(),
                            gst.ssm_state.ptr(),
                            self.scratch.p_work_4096_b(),
                            m,
                            eps,
                        )?;
                    } else {
                        self.qwen4_k.gdn_decode_fused(
                            &self.gpu.compute,
                            self.scratch.p_work_8192_b(),
                            self.scratch.p_work_4096_a(),
                            gdn_w.norm.ptr(),
                            self.scratch.p_gdn_a(),
                            self.scratch.p_gdn_b(),
                            gdn_w.a_log.ptr(),
                            gdn_w.dt_bias.ptr(),
                            gst.ssm_state.ptr(),
                            self.scratch.p_work_4096_b(),
                            m,
                            eps,
                        )?;
                    }
                    self.pups_q8_linear(&gdn_w.out_proj, self.scratch.p_work_4096_b(), self.scratch.p_sub_out(), m, false)?;
                }
                Qwen4PupsAttnWeights::Qsa(qsa_w) => {
                    let kv = &self.state.qsa[s_idx];
                    self.pups_q8_linear(&qsa_w.q_proj, self.scratch.p_sub_in(), self.scratch.p_work_8192_a(), m, false)?;
                    self.pups_q8_linear_prequant(&qsa_w.k_proj, self.scratch.p_sub_in(), self.scratch.p_qsa_k_raw(), m, false)?;
                    self.pups_q8_linear_prequant(&qsa_w.v_proj, self.scratch.p_sub_in(), self.scratch.p_qsa_v_raw(), m, false)?;
                    if graph_mode {
                        let d_pos = self.scratch.pups_d_pos.as_ref().unwrap().ptr();
                        self.qwen4_k.pups_qsa_qkv_prep_fp4_store_pos(
                            &self.gpu.compute,
                            self.scratch.p_work_8192_a(),
                            self.scratch.p_qsa_k_raw(),
                            self.scratch.p_qsa_v_raw(),
                            qsa_w.q_norm.ptr(),
                            qsa_w.k_norm.ptr(),
                            self.scratch.p_work_4096_a(),
                            self.scratch.p_work_4096_b(),
                            kv.k_codes.ptr(),
                            kv.k_scales.ptr(),
                            kv.v_codes.ptr(),
                            kv.v_scales.ptr(),
                            d_pos,
                            eps,
                            rope_theta,
                        )?;
                        self.qwen4_k.pups_qsa_fp4_decode_and_gate_pos(
                            &self.gpu.compute,
                            self.scratch.p_work_4096_a(),
                            kv.k_codes.ptr(),
                            kv.k_scales.ptr(),
                            kv.v_codes.ptr(),
                            kv.v_scales.ptr(),
                            self.scratch.p_work_4096_b(),
                            self.scratch.p_qsa_part_out(),
                            self.scratch.qsa_part_m.ptr(),
                            self.scratch.qsa_part_l.ptr(),
                            d_pos,
                            self.scratch.p_work_4096_c(),
                            QSA_DECODE_SPLITS,
                        )?;
                    } else {
                        self.pups_q8_linear_prequant(&qsa_w.index_qk_proj, self.scratch.p_sub_in(), self.scratch.p_qsa_idx_qk(), m, false)?;
                        self.qwen4_k.qsa_qkv_prep_fp4_store(
                            &self.gpu.compute,
                            self.scratch.p_work_8192_a(),
                            self.scratch.p_qsa_k_raw(),
                            self.scratch.p_qsa_v_raw(),
                            qsa_w.q_norm.ptr(),
                            qsa_w.k_norm.ptr(),
                            self.scratch.p_work_4096_a(),
                            self.scratch.p_work_4096_b(),
                            kv.k_codes.ptr(),
                            kv.k_scales.ptr(),
                            kv.v_codes.ptr(),
                            kv.v_scales.ptr(),
                            m,
                            start_pos,
                            eps,
                            rope_theta,
                        )?;
                        let end_pos = start_pos + m;
                        let num_full_blocks = end_pos / self.cfg.indexer_compress_ratio;
                        let top_k_blocks = self.cfg.indexer_top_blocks();
                        let use_sparse = end_pos > self.cfg.indexer_budget
                            && num_full_blocks > top_k_blocks;
                        if m >= TC_ATTN_MIN_TOKENS {
                            self.qwen4_k.pups_qsa_indexer_prep(
                                &self.gpu.compute,
                                self.scratch.p_qsa_idx_qk(),
                                qsa_w.idx_q_ln.ptr(),
                                qsa_w.idx_k_ln.ptr(),
                                self.scratch.p_qsa_idx_q(),
                                kv.idx_k_tail.ptr(),
                                kv.idx_k_blocks.ptr(),
                                m,
                                start_pos,
                                eps,
                                rope_theta,
                            )?;
                            if !use_sparse {
                                if self.pups_r2 && self.pups_qsa_gqa4 {
                                    self.qwen4_k.pups_qsa_fp4_prefill_gqa4_dense(
                                        &self.gpu.compute,
                                        self.scratch.p_work_4096_a(),
                                        kv.k_codes.ptr(),
                                        kv.k_scales.ptr(),
                                        kv.v_codes.ptr(),
                                        kv.v_scales.ptr(),
                                        self.scratch.p_work_4096_b(),
                                        self.scratch.p_work_4096_c(),
                                        m,
                                        start_pos,
                                    )?;
                                } else if self.pups_r2 && self.pups_qsa_v3 {
                                    self.qwen4_k.pups_qsa_fp4_prefill_tc_v3(
                                        &self.gpu.compute,
                                        self.scratch.p_work_4096_a(),
                                        kv.k_codes.ptr(),
                                        kv.k_scales.ptr(),
                                        kv.v_codes.ptr(),
                                        kv.v_scales.ptr(),
                                        self.scratch.p_work_4096_b(),
                                        self.scratch.p_work_4096_c(),
                                        m,
                                        start_pos,
                                    )?;
                                } else {
                                    self.qwen4_k.pups_qsa_fp4_prefill_tc_v2(
                                        &self.gpu.compute,
                                        self.scratch.p_work_4096_a(),
                                        kv.k_codes.ptr(),
                                        kv.k_scales.ptr(),
                                        kv.v_codes.ptr(),
                                        kv.v_scales.ptr(),
                                        self.scratch.p_work_4096_b(),
                                        self.scratch.p_work_4096_c(),
                                        m,
                                        start_pos,
                                    )?;
                                }
                            } else if num_full_blocks <= 1024 {
                                let dense_prefix = if start_pos == 0 && m > self.cfg.indexer_budget {
                                    self.cfg.indexer_budget
                                } else {
                                    0
                                };
                                if dense_prefix > 0 {
                                    if self.pups_r2 && self.pups_qsa_gqa4 {
                                        self.qwen4_k.pups_qsa_fp4_prefill_gqa4_dense(
                                            &self.gpu.compute,
                                            self.scratch.p_work_4096_a(),
                                            kv.k_codes.ptr(),
                                            kv.k_scales.ptr(),
                                            kv.v_codes.ptr(),
                                            kv.v_scales.ptr(),
                                            self.scratch.p_work_4096_b(),
                                            self.scratch.p_work_4096_c(),
                                            dense_prefix,
                                            0,
                                        )?;
                                    } else if self.pups_r2 && self.pups_qsa_v3 {
                                        self.qwen4_k.pups_qsa_fp4_prefill_tc_v3(
                                            &self.gpu.compute,
                                            self.scratch.p_work_4096_a(),
                                            kv.k_codes.ptr(),
                                            kv.k_scales.ptr(),
                                            kv.v_codes.ptr(),
                                            kv.v_scales.ptr(),
                                            self.scratch.p_work_4096_b(),
                                            self.scratch.p_work_4096_c(),
                                            dense_prefix,
                                            0,
                                        )?;
                                    } else {
                                        self.qwen4_k.pups_qsa_fp4_prefill_tc_v2(
                                            &self.gpu.compute,
                                            self.scratch.p_work_4096_a(),
                                            kv.k_codes.ptr(),
                                            kv.k_scales.ptr(),
                                            kv.v_codes.ptr(),
                                            kv.v_scales.ptr(),
                                            self.scratch.p_work_4096_b(),
                                            self.scratch.p_work_4096_c(),
                                            dense_prefix,
                                            0,
                                        )?;
                                    }
                                }
                                let use_big = self.pups_qsa_bigchunk && m >= 2048 && top_k_blocks <= 512;
                                let chunk_cap = if use_big { 2048 } else { QSA_SPARSE_CHUNK };
                                let (sc_ptr, sb_ptr, cnt_ptr) = if use_big {
                                    // `p_work_8192_a` (`>= 32 MiB`) is 100% dead after `qsa_qkv_prep_fp4_store`;
                                    // `scores=8 MiB`, `sel_blocks=4 MiB`, `sel_counts=8 KiB` (`12.01 MiB` total).
                                    let base = self.scratch.p_work_8192_a();
                                    (base, base + (8 << 20), base + (12 << 20))
                                } else {
                                    (
                                        self.scratch.qsa_idx_scores.ptr(),
                                        self.scratch.qsa_sel_blocks.ptr(),
                                        self.scratch.qsa_sel_counts.ptr(),
                                    )
                                };
                                let mut off = dense_prefix;
                                while off < m {
                                    let sub_m = (m - off).min(chunk_cap);
                                    let sub_start = start_pos + off;
                                    if self.pups_idx_tc {
                                        self.qwen4_k.qsa_indexer_scores_tc(
                                            &self.gpu.compute,
                                            self.scratch.p_qsa_idx_q() + (off * 512 * 2) as u64,
                                            kv.idx_k_blocks.ptr(),
                                            sc_ptr,
                                            sub_m,
                                            sub_start,
                                            num_full_blocks,
                                        )?;
                                    } else {
                                        self.qwen4_k.qsa_indexer_scores(
                                            &self.gpu.compute,
                                            self.scratch.p_qsa_idx_q() + (off * 512 * 2) as u64,
                                            kv.idx_k_blocks.ptr(),
                                            sc_ptr,
                                            sub_m,
                                            sub_start,
                                            num_full_blocks,
                                        )?;
                                    }
                                    self.qwen4_k.qsa_select_top_blocks(
                                        &self.gpu.compute,
                                        sc_ptr,
                                        sb_ptr,
                                        cnt_ptr,
                                        sub_m,
                                        num_full_blocks,
                                        top_k_blocks,
                                    )?;
                                    if self.pups_r2 && self.pups_qsa_gqa4 {
                                        self.qwen4_k.pups_qsa_fp4_prefill_gqa4_sparse(
                                            &self.gpu.compute,
                                            self.scratch.p_work_4096_a() + (off * 4096 * 2) as u64,
                                            kv.k_codes.ptr(),
                                            kv.k_scales.ptr(),
                                            kv.v_codes.ptr(),
                                            kv.v_scales.ptr(),
                                            sb_ptr,
                                            cnt_ptr,
                                            self.scratch.p_work_4096_b() + (off * 4096 * 2) as u64,
                                            self.scratch.p_work_4096_c() + (off * 4096 * 2) as u64,
                                            sub_m,
                                            sub_start,
                                            num_full_blocks,
                                            top_k_blocks,
                                        )?;
                                    } else if self.pups_r2 && self.pups_qsa_v3 {
                                        self.qwen4_k.pups_qsa_fp4_prefill_tc_sparse_v2(
                                            &self.gpu.compute,
                                            self.scratch.p_work_4096_a() + (off * 4096 * 2) as u64,
                                            kv.k_codes.ptr(),
                                            kv.k_scales.ptr(),
                                            kv.v_codes.ptr(),
                                            kv.v_scales.ptr(),
                                            sb_ptr,
                                            cnt_ptr,
                                            self.scratch.p_work_4096_b() + (off * 4096 * 2) as u64,
                                            self.scratch.p_work_4096_c() + (off * 4096 * 2) as u64,
                                            sub_m,
                                            sub_start,
                                            num_full_blocks,
                                            top_k_blocks,
                                        )?;
                                    } else {
                                        self.qwen4_k.pups_qsa_fp4_prefill_tc_sparse(
                                            &self.gpu.compute,
                                            self.scratch.p_work_4096_a() + (off * 4096 * 2) as u64,
                                            kv.k_codes.ptr(),
                                            kv.k_scales.ptr(),
                                            kv.v_codes.ptr(),
                                            kv.v_scales.ptr(),
                                            sb_ptr,
                                            cnt_ptr,
                                            self.scratch.p_work_4096_b() + (off * 4096 * 2) as u64,
                                            self.scratch.p_work_4096_c() + (off * 4096 * 2) as u64,
                                            sub_m,
                                            sub_start,
                                            num_full_blocks,
                                            top_k_blocks,
                                        )?;
                                    }
                                    off += sub_m;
                                }
                            } else {
                                self.run_qsa_core(qsa_w.idx_q_ln.ptr(), qsa_w.idx_k_ln.ptr(), kv, m, start_pos, false)?;
                            }
                        } else {
                            self.run_qsa_core(qsa_w.idx_q_ln.ptr(), qsa_w.idx_k_ln.ptr(), kv, m, start_pos, false)?;
                        }
                    }
                    self.pups_q8_linear(&qsa_w.o_proj, self.scratch.p_work_4096_c(), self.scratch.p_sub_out(), m, false)?;
                }
            }
        }

        // Attn / GDN HC merge + MoE HC pre (fused in R2 -> eliminates 32 MiB roundtrip!)
        if use_hc_r2 {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            self.run_hc_merge_and_pre_pups(
                true,
                &pw.layers[l].mlp_hc,
                m,
                self.scratch.p_sub_in(),
            )?;
        } else {
            self.qwen4_k.pups_hc_merge_v2(
                &self.gpu.compute,
                self.p_streams_cur(),
                self.scratch.p_sub_out(),
                self.scratch.p_hc_inject_gates(),
                m,
                h,
            )?;
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            self.run_hc_pre_pups(&pw.layers[l].mlp_hc, m, self.scratch.p_sub_in())?;
        }

        // Direct-ternary 256E MoE
        self.run_moe_pups(l, m, graph_mode)?;

        // MoE HC merge: in R2, only flush explicitly on l==0 (PLE runs before l==1 attn_hc!).
        // On l==1..38, fused into next layer's `attn_hc`; on l==39, fused into `final_hc`!
        if !use_hc_r2 || l == 0 {
            self.qwen4_k.pups_hc_merge_v2(
                &self.gpu.compute,
                self.p_streams_cur(),
                self.scratch.p_sub_out(),
                self.scratch.p_hc_inject_gates(),
                m,
                h,
            )?;
        }
        Ok(())
    }

    fn forward_target_pups(
        &mut self,
        m: usize,
        start_pos: usize,
        capture_all_logits: bool,
        mut ple_handle: Option<PlePrefetchHandle>,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let can_graph = m == 1
            && !capture_all_logits
            && self.runner_cfg.ctx <= 2048
            && start_pos < 2048
            && std::env::var("NEMOCHONK_NO_CUDA_GRAPH").as_deref() != Ok("1")
            && matches!(&self.weights.kind, Qwen4WeightsKind::PackOfPups(pw) if pw.expert_ptrs_dev.is_some());

        if can_graph {
            let d_pos = self.scratch.pups_d_pos.as_ref().unwrap().ptr();
            let ple_ptr = self.scratch.p_emb_bf16() + 4096;
            let pos_bytes = (start_pos as i32).to_le_bytes();
            self.gpu.h2d(d_pos, &pos_bytes, &self.gpu.compute)?;

            if self.pups_graph_l0.is_none() || self.pups_graph_l1_39.is_none() {
                self.pups_stream_off.set(0);
                // Capture 2-segment CUDA Graph (L0 overlaps async 464 B PLE read; L1..39 + final HC + lm_head!)
                self.gpu.compute.synchronize()?;
                self.gpu.compute.begin_capture(nemochonk_cuda::CaptureMode::ThreadLocal)?;
                let cap0 = (|| -> EResult<()> {
                    self.qwen4_k.hc_broadcast_embed(
                        &self.gpu.compute,
                        self.scratch.p_emb_bf16(),
                        self.scratch.p_streams(),
                        1,
                        h,
                    )?;
                    self.run_pups_layer(0, 1, 0, true, 0)
                })();
                let g0 = self.gpu.compute.end_capture()?;
                cap0?;
                let exec0 = g0.instantiate()?;
                exec0.upload(&self.gpu.compute)?;

                self.gpu.compute.begin_capture(nemochonk_cuda::CaptureMode::ThreadLocal)?;
                let cap1 = (|| -> EResult<()> {
                    for l in 1..self.cfg.num_layers {
                        let p_in = if l == 1 { ple_ptr } else { 0 };
                        self.run_pups_layer(l, 1, 0, true, p_in)?;
                    }
                    let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                        unreachable!();
                    };
                    if self.pups_r2 && self.pups_hc_dec_fused {
                        self.run_hc_merge_and_pre_pups(true, &pw.final_hc, 1, self.scratch.p_final_hidden())?;
                    } else {
                        self.run_hc_pre_pups(&pw.final_hc, 1, self.scratch.p_final_hidden())?;
                    }
                    self.pups_q8_linear(
                        &pw.lm_head,
                        self.scratch.p_final_hidden(),
                        self.scratch.logits_f32.ptr(),
                        1,
                        true,
                    )
                })();
                let g1 = self.gpu.compute.end_capture()?;
                cap1?;
                let exec1 = g1.instantiate()?;
                exec1.upload(&self.gpu.compute)?;
                self.pups_graph_l0 = Some(exec0);
                self.pups_graph_l1_39 = Some(exec1);
            }

            // Launch L0 graph IMMEDIATELY while Layer-1 async PLE read completes on SSD/cache!
            self.pups_graph_l0.as_ref().unwrap().launch(&self.gpu.compute)?;
            if let Some(handle) = ple_handle.take() {
                let ple_bf16 = handle.wait()?;
                let nbytes = ple_bf16.len() * 2;
                let ple_bytes = unsafe {
                    std::slice::from_raw_parts(ple_bf16.as_ptr() as *const u8, nbytes)
                };
                let pin = self.scratch.emb_pin.as_mut_slice();
                pin[4096..4096 + nbytes].copy_from_slice(ple_bytes);
                self.gpu.h2d(
                    ple_ptr,
                    &self.scratch.emb_pin.as_slice()[4096..4096 + nbytes],
                    &self.gpu.dma,
                )?;
                self.gpu.stage_done[0].record(&self.gpu.dma)?;
                self.gpu.compute.wait_event(&self.gpu.stage_done[0])?;
            }
            self.pups_graph_l1_39.as_ref().unwrap().launch(&self.gpu.compute)?;
            return Ok(());
        }

        // Track timing when NEMOCHONK_PROFILE=1
        let prof = std::env::var("NEMOCHONK_PROFILE").as_deref() == Ok("1");
        let t_all = if prof {
            self.gpu.compute.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        let mut t_hc = 0.0f64;
        let mut t_gdn_qsa = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_ple = 0.0f64;
        let t_head: f64;

        // Eager path (prefill chunks, cold-RAM LRU fallback, or ctx > 2048)
        self.pups_stream_off.set(0);
        self.qwen4_k.hc_broadcast_embed(
            &self.gpu.compute,
            self.scratch.p_emb_bf16(),
            self.scratch.p_streams(),
            m,
            h,
        )?;
        let ple_layer = self.cfg.ple_layer_idx();
        for l in 0..self.cfg.num_layers {
            let ple_ptr = if ple_layer == Some(l) {
                if let Some(handle) = ple_handle.take() {
                    let tp = if prof { Some(Instant::now()) } else { None };
                    let ple_bf16 = handle.wait()?;
                    if let Some(t0) = tp {
                        t_ple += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    let ple_bytes = unsafe {
                        std::slice::from_raw_parts(ple_bf16.as_ptr() as *const u8, ple_bf16.len() * 2)
                    };
                    self.gpu
                        .h2d(self.scratch.p_emb_bf16(), ple_bytes, &self.gpu.compute)?;
                    self.scratch.p_emb_bf16()
                } else {
                    0
                }
            } else {
                0
            };
            if prof {
                let (dh, da, dm) = self.run_pups_layer_prof(l, m, start_pos, ple_ptr)?;
                t_hc += dh;
                t_gdn_qsa += da;
                t_moe += dm;
            } else {
                self.run_pups_layer(l, m, start_pos, false, ple_ptr)?;
            }
        }

        let th = if prof {
            self.gpu.compute.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
            unreachable!();
        };
        if self.pups_r2 && (m >= 64 || (m == 1 && self.pups_hc_dec_fused)) {
            self.run_hc_merge_and_pre_pups(true, &pw.final_hc, m, self.scratch.p_final_hidden())?;
        } else {
            self.run_hc_pre_pups(&pw.final_hc, m, self.scratch.p_final_hidden())?;
        }
        let (rows, x_ptr) = if capture_all_logits {
            (m.min(MAX_VERIFY_ROWS), self.scratch.p_final_hidden())
        } else {
            (1, self.scratch.p_final_hidden() + ((m - 1) * h * 2) as u64)
        };
        self.pups_q8_linear(&pw.lm_head, x_ptr, self.scratch.logits_f32.ptr(), rows, true)?;
        if let Some(t0) = th {
            self.gpu.compute.synchronize()?;
            t_head = t0.elapsed().as_secs_f64() * 1000.0;
            if m >= 64 || start_pos == 18 || start_pos == 30 || start_pos == 60 {
                eprintln!(
                    "[pups_prof m={m} pos={start_pos}] ple={t_ple:.2}ms hc={t_hc:.2}ms attn_gdn={t_gdn_qsa:.2}ms moe={t_moe:.2}ms head={t_head:.2}ms wall={:.2}ms (lru_tot={})",
                    t_all.unwrap().elapsed().as_secs_f64() * 1000.0,
                    self.total_lru_promotions
                );
            }
        }
        Ok(())
    }

    fn run_pups_layer_prof(
        &mut self,
        l: usize,
        m: usize,
        start_pos: usize,
        ple_dev_ptr: u64,
    ) -> EResult<(f64, f64, f64)> {
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let mut t_hc = 0.0f64;
        if ple_dev_ptr != 0 {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else {
                unreachable!();
            };
            if let Some(ple_w) = &pw.layers[l].ple {
                self.qwen4_k.hc_grouped_norm(&self.gpu.compute, self.p_streams_cur(), ple_w.norm_query.ptr(), self.scratch.p_work_8192_a(), m, h, hc_cnt, eps)?;
                self.pups_q8_linear(&ple_w.key_proj, ple_dev_ptr, self.scratch.p_work_8192_b(), m, false)?;
                self.qwen4_k.hc_grouped_norm(&self.gpu.compute, self.scratch.p_work_8192_b(), ple_w.norm_key.ptr(), self.scratch.p_work_8192_b(), m, h, hc_cnt, eps)?;
                self.pups_q8_linear(&ple_w.value_proj, ple_dev_ptr, self.scratch.p_sub_in(), m, false)?;
                self.qwen4_k.ple_gate_expand(&self.gpu.compute, self.scratch.p_work_8192_a(), self.scratch.p_work_8192_b(), self.scratch.p_sub_in(), self.scratch.p_streams_norm(), m, h)?;
                self.qwen4_k.hc_grouped_norm(&self.gpu.compute, self.scratch.p_streams_norm(), ple_w.norm_conv.ptr(), self.scratch.p_work_8192_a(), m, h, hc_cnt, eps)?;
                self.qwen4_k.ple_conv1d(&self.gpu.compute, self.scratch.p_work_8192_a(), ple_w.conv1d.ptr(), self.state.ple_conv_state.ptr(), self.scratch.p_work_8192_b(), m, hc_dim)?;
                self.qwen4_k.ple_residual_add(&self.gpu.compute, self.p_streams_cur(), self.scratch.p_streams_norm(), self.scratch.p_work_8192_b(), m * hc_dim)?;
            }
        }
        let t0 = Instant::now();
        let detail = l == 0 || l == 3;
        let mark = |label: &str, t: &mut Instant, gpu: &GpuContext| -> EResult<()> {
            if detail && m >= 512 {
                gpu.compute.synchronize()?;
                let us = t.elapsed().as_secs_f64() * 1e6;
                eprintln!("  [L{l} m={m}] {label}: {us:.0} us");
                *t = Instant::now();
            }
            Ok(())
        };
        let use_hc_r2 = self.pups_r2 && (m >= 64 || (m == 1 && self.pups_hc_dec_fused));
        let mut td = t0;
        {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else { unreachable!(); };
            let hc = &pw.layers[l].attn_hc;
            if use_hc_r2 {
                self.run_hc_merge_and_pre_pups(l >= 2, hc, m, self.scratch.p_sub_in())?;
                mark("hc_fused_pre", &mut td, &self.gpu)?;
            } else {
                self.qwen4_k.hc_grouped_norm(&self.gpu.compute, self.scratch.p_streams(), hc.hc_norm.ptr(), self.scratch.p_streams_norm(), m, h, hc_cnt, eps)?;
                mark("hc_norm", &mut td, &self.gpu)?;
                self.pups_q8_linear(&hc.mix_down, self.scratch.p_streams_norm(), self.scratch.p_hc_lowrank(), m, false)?;
                mark("hc_mix_down", &mut td, &self.gpu)?;
                self.qwen4_k.silu_scaled_inplace(&self.gpu.compute, self.scratch.p_hc_lowrank(), m * hc.mix_down.n_dim, 1.0 / (hc_cnt as f32))?;
                self.pups_q8_linear(&hc.mix_up, self.scratch.p_hc_lowrank(), self.scratch.p_work_8192_a(), m, false)?;
                mark("hc_mix_up", &mut td, &self.gpu)?;
                if let Some(inj_w) = &hc.block_inject {
                    self.qwen4_k.pups_hc_block_inject(&self.gpu.compute, self.scratch.p_streams_norm(), inj_w.ptr(), self.scratch.p_hc_inject_raw(), m, hc_dim)?;
                    mark("hc_block_inject", &mut td, &self.gpu)?;
                    self.qwen4_k.pups_hc_mix_split_v2(&self.gpu.compute, self.scratch.p_work_8192_a(), self.scratch.p_streams_norm(), self.scratch.p_hc_inject_raw(), self.scratch.p_sub_in(), self.scratch.p_hc_inject_gates(), m, h)?;
                } else {
                    self.qwen4_k.pups_hc_mix_split_v2(&self.gpu.compute, self.scratch.p_work_8192_a(), self.scratch.p_streams_norm(), 0, self.scratch.p_sub_in(), 0, m, h)?;
                }
                mark("hc_mix_split", &mut td, &self.gpu)?;
            }
        }
        self.gpu.compute.synchronize()?;
        t_hc += t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        td = t1;
        let s_idx = self.state.slot_idx[l];
        {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else { unreachable!(); };
            match &pw.layers[l].attn {
                Qwen4PupsAttnWeights::Gdn(gdn_w) => {
                    let gst = &self.state.gdn[s_idx];
                    self.pups_q8_linear(&gdn_w.in_proj_qkv, self.scratch.p_sub_in(), self.scratch.p_work_8192_a(), m, false)?;
                    mark("gdn_qkv", &mut td, &self.gpu)?;
                    self.pups_q8_linear_prequant(&gdn_w.in_proj_z, self.scratch.p_sub_in(), self.scratch.p_work_4096_a(), m, false)?;
                    mark("gdn_z", &mut td, &self.gpu)?;
                    if m == 1 && self.pups_sh_fused_gu && (h & 7) == 0 {
                        self.qwen4_k.pups_bf16_gemv_pair_m1(
                            &self.gpu.compute,
                            gdn_w.in_proj_a.ptr(),
                            gdn_w.in_proj_b.ptr(),
                            self.scratch.p_sub_in(),
                            self.scratch.p_gdn_a(),
                            self.scratch.p_gdn_b(),
                            32,
                            h,
                        )?;
                    } else {
                        self.bf16.linear(&self.gpu.compute, gdn_w.in_proj_a.ptr(), self.scratch.p_sub_in(), self.scratch.p_gdn_a(), m, 32, h, false)?;
                        self.bf16.linear(&self.gpu.compute, gdn_w.in_proj_b.ptr(), self.scratch.p_sub_in(), self.scratch.p_gdn_b(), m, 32, h, false)?;
                    }
                    mark("gdn_ab", &mut td, &self.gpu)?;
                    self.qwen4_k.pups_gdn_conv1d_silu_tiled(&self.gpu.compute, self.scratch.p_work_8192_a(), gdn_w.conv1d.ptr(), gst.conv_state.ptr(), self.scratch.p_work_8192_b(), m, 8192)?;
                    mark("gdn_conv", &mut td, &self.gpu)?;
                    if m >= TC_ATTN_MIN_TOKENS {
                        if self.pups_r2 && self.pups_wy_v3 {
                            self.qwen4_k.pups_gdn_wy_prefill_v3(&self.gpu.compute, self.scratch.p_work_8192_b(), self.scratch.p_gdn_a(), self.scratch.p_gdn_b(), gdn_w.a_log.ptr(), gdn_w.dt_bias.ptr(), gst.ssm_state.ptr(), self.scratch.p_work_4096_b(), m)?;
                            mark("gdn_wy_v3", &mut td, &self.gpu)?;
                            self.qwen4_k.pups_gdn_sigmoid_norm(&self.gpu.compute, self.scratch.p_work_4096_b(), self.scratch.p_work_4096_a(), gdn_w.norm.ptr(), self.scratch.p_work_4096_b(), m, eps)?;
                            mark("gdn_norm", &mut td, &self.gpu)?;
                        } else if self.pups_r2 && self.pups_wy_v2 {
                            self.qwen4_k.pups_gdn_wy_prefill_v2(&self.gpu.compute, self.scratch.p_work_8192_b(), self.scratch.p_gdn_a(), self.scratch.p_gdn_b(), gdn_w.a_log.ptr(), gdn_w.dt_bias.ptr(), gst.ssm_state.ptr(), self.scratch.p_work_4096_b(), m)?;
                            mark("gdn_wy_v2", &mut td, &self.gpu)?;
                            self.qwen4_k.pups_gdn_sigmoid_norm(&self.gpu.compute, self.scratch.p_work_4096_b(), self.scratch.p_work_4096_a(), gdn_w.norm.ptr(), self.scratch.p_work_4096_b(), m, eps)?;
                            mark("gdn_norm", &mut td, &self.gpu)?;
                        } else {
                            self.qwen4_k.pups_gdn_wy_prefill(&self.gpu.compute, self.scratch.p_work_8192_b(), self.scratch.p_gdn_a(), self.scratch.p_gdn_b(), gdn_w.a_log.ptr(), gdn_w.dt_bias.ptr(), gst.ssm_state.ptr(), self.scratch.p_work_4096_b(), m)?;
                            mark("gdn_wy", &mut td, &self.gpu)?;
                            self.recurrent.qwen4_gdn_sigmoid_norm(&self.gpu.compute, self.scratch.p_work_4096_b(), self.scratch.p_work_4096_a(), gdn_w.norm.ptr(), self.scratch.p_work_4096_b(), m, eps)?;
                            mark("gdn_norm", &mut td, &self.gpu)?;
                        }
                    } else if self.pups_r2 {
                        self.qwen4_k.pups_gdn_decode_fused(&self.gpu.compute, self.scratch.p_work_8192_b(), self.scratch.p_work_4096_a(), gdn_w.norm.ptr(), self.scratch.p_gdn_a(), self.scratch.p_gdn_b(), gdn_w.a_log.ptr(), gdn_w.dt_bias.ptr(), gst.ssm_state.ptr(), self.scratch.p_work_4096_b(), m, eps)?;
                    } else {
                        self.qwen4_k.gdn_decode_fused(&self.gpu.compute, self.scratch.p_work_8192_b(), self.scratch.p_work_4096_a(), gdn_w.norm.ptr(), self.scratch.p_gdn_a(), self.scratch.p_gdn_b(), gdn_w.a_log.ptr(), gdn_w.dt_bias.ptr(), gst.ssm_state.ptr(), self.scratch.p_work_4096_b(), m, eps)?;
                    }
                    self.pups_q8_linear(&gdn_w.out_proj, self.scratch.p_work_4096_b(), self.scratch.p_sub_out(), m, false)?;
                    mark("gdn_out", &mut td, &self.gpu)?;
                }
                Qwen4PupsAttnWeights::Qsa(qsa_w) => {
                    let kv = &self.state.qsa[s_idx];
                    self.pups_q8_linear(&qsa_w.q_proj, self.scratch.p_sub_in(), self.scratch.p_work_8192_a(), m, false)?;
                    self.pups_q8_linear_prequant(&qsa_w.k_proj, self.scratch.p_sub_in(), self.scratch.p_qsa_k_raw(), m, false)?;
                    self.pups_q8_linear_prequant(&qsa_w.v_proj, self.scratch.p_sub_in(), self.scratch.p_qsa_v_raw(), m, false)?;
                    self.pups_q8_linear_prequant(&qsa_w.index_qk_proj, self.scratch.p_sub_in(), self.scratch.p_qsa_idx_qk(), m, false)?;
                    mark("qsa_qkv+idx_proj", &mut td, &self.gpu)?;
                    self.qwen4_k.qsa_qkv_prep_fp4_store(&self.gpu.compute, self.scratch.p_work_8192_a(), self.scratch.p_qsa_k_raw(), self.scratch.p_qsa_v_raw(), qsa_w.q_norm.ptr(), qsa_w.k_norm.ptr(), self.scratch.p_work_4096_a(), self.scratch.p_work_4096_b(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), m, start_pos, eps, rope_theta)?;
                    let end_pos = start_pos + m;
                    let num_full_blocks = end_pos / self.cfg.indexer_compress_ratio;
                    let top_k_blocks = self.cfg.indexer_top_blocks();
                    let use_sparse = end_pos > self.cfg.indexer_budget
                        && num_full_blocks > top_k_blocks;
                    if m >= TC_ATTN_MIN_TOKENS {
                        self.qwen4_k.pups_qsa_indexer_prep(&self.gpu.compute, self.scratch.p_qsa_idx_qk(), qsa_w.idx_q_ln.ptr(), qsa_w.idx_k_ln.ptr(), self.scratch.p_qsa_idx_q(), kv.idx_k_tail.ptr(), kv.idx_k_blocks.ptr(), m, start_pos, eps, rope_theta)?;
                        mark("qsa_prep", &mut td, &self.gpu)?;
                        if !use_sparse {
                            if self.pups_r2 && self.pups_qsa_gqa4 {
                                self.qwen4_k.pups_qsa_fp4_prefill_gqa4_dense(&self.gpu.compute, self.scratch.p_work_4096_a(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), self.scratch.p_work_4096_b(), self.scratch.p_work_4096_c(), m, start_pos)?;
                            } else if self.pups_r2 && self.pups_qsa_v3 {
                                self.qwen4_k.pups_qsa_fp4_prefill_tc_v3(&self.gpu.compute, self.scratch.p_work_4096_a(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), self.scratch.p_work_4096_b(), self.scratch.p_work_4096_c(), m, start_pos)?;
                            } else {
                                self.qwen4_k.pups_qsa_fp4_prefill_tc_v2(&self.gpu.compute, self.scratch.p_work_4096_a(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), self.scratch.p_work_4096_b(), self.scratch.p_work_4096_c(), m, start_pos)?;
                            }
                        } else if num_full_blocks <= 1024 {
                            let dense_prefix = if start_pos == 0 && m > self.cfg.indexer_budget {
                                self.cfg.indexer_budget
                            } else {
                                0
                            };
                            if dense_prefix > 0 {
                                if self.pups_r2 && self.pups_qsa_gqa4 {
                                    self.qwen4_k.pups_qsa_fp4_prefill_gqa4_dense(&self.gpu.compute, self.scratch.p_work_4096_a(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), self.scratch.p_work_4096_b(), self.scratch.p_work_4096_c(), dense_prefix, 0)?;
                                } else if self.pups_r2 && self.pups_qsa_v3 {
                                    self.qwen4_k.pups_qsa_fp4_prefill_tc_v3(&self.gpu.compute, self.scratch.p_work_4096_a(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), self.scratch.p_work_4096_b(), self.scratch.p_work_4096_c(), dense_prefix, 0)?;
                                } else {
                                    self.qwen4_k.pups_qsa_fp4_prefill_tc_v2(&self.gpu.compute, self.scratch.p_work_4096_a(), kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), self.scratch.p_work_4096_b(), self.scratch.p_work_4096_c(), dense_prefix, 0)?;
                                }
                            }
                            let use_big = self.pups_qsa_bigchunk && m >= 2048 && top_k_blocks <= 512;
                            let chunk_cap = if use_big { 2048 } else { QSA_SPARSE_CHUNK };
                            let (sc_ptr, sb_ptr, cnt_ptr) = if use_big {
                                let base = self.scratch.p_work_8192_a();
                                (base, base + (8 << 20), base + (12 << 20))
                            } else {
                                (
                                    self.scratch.qsa_idx_scores.ptr(),
                                    self.scratch.qsa_sel_blocks.ptr(),
                                    self.scratch.qsa_sel_counts.ptr(),
                                )
                            };
                            let mut off = dense_prefix;
                            while off < m {
                                let sub_m = (m - off).min(chunk_cap);
                                let sub_start = start_pos + off;
                                if self.pups_idx_tc {
                                    self.qwen4_k.qsa_indexer_scores_tc(&self.gpu.compute, self.scratch.p_qsa_idx_q() + (off * 512 * 2) as u64, kv.idx_k_blocks.ptr(), sc_ptr, sub_m, sub_start, num_full_blocks)?;
                                } else {
                                    self.qwen4_k.qsa_indexer_scores(&self.gpu.compute, self.scratch.p_qsa_idx_q() + (off * 512 * 2) as u64, kv.idx_k_blocks.ptr(), sc_ptr, sub_m, sub_start, num_full_blocks)?;
                                }
                                self.qwen4_k.qsa_select_top_blocks(&self.gpu.compute, sc_ptr, sb_ptr, cnt_ptr, sub_m, num_full_blocks, top_k_blocks)?;
                                if self.pups_r2 && self.pups_qsa_gqa4 {
                                    self.qwen4_k.pups_qsa_fp4_prefill_gqa4_sparse(&self.gpu.compute, self.scratch.p_work_4096_a() + (off * 4096 * 2) as u64, kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), sb_ptr, cnt_ptr, self.scratch.p_work_4096_b() + (off * 4096 * 2) as u64, self.scratch.p_work_4096_c() + (off * 4096 * 2) as u64, sub_m, sub_start, num_full_blocks, top_k_blocks)?;
                                } else if self.pups_r2 && self.pups_qsa_v3 {
                                    self.qwen4_k.pups_qsa_fp4_prefill_tc_sparse_v2(&self.gpu.compute, self.scratch.p_work_4096_a() + (off * 4096 * 2) as u64, kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), sb_ptr, cnt_ptr, self.scratch.p_work_4096_b() + (off * 4096 * 2) as u64, self.scratch.p_work_4096_c() + (off * 4096 * 2) as u64, sub_m, sub_start, num_full_blocks, top_k_blocks)?;
                                } else {
                                    self.qwen4_k.pups_qsa_fp4_prefill_tc_sparse(&self.gpu.compute, self.scratch.p_work_4096_a() + (off * 4096 * 2) as u64, kv.k_codes.ptr(), kv.k_scales.ptr(), kv.v_codes.ptr(), kv.v_scales.ptr(), sb_ptr, cnt_ptr, self.scratch.p_work_4096_b() + (off * 4096 * 2) as u64, self.scratch.p_work_4096_c() + (off * 4096 * 2) as u64, sub_m, sub_start, num_full_blocks, top_k_blocks)?;
                                }
                                off += sub_m;
                            }
                        } else {
                            self.run_qsa_core(qsa_w.idx_q_ln.ptr(), qsa_w.idx_k_ln.ptr(), kv, m, start_pos, false)?;
                        }
                    } else {
                        mark("qsa_prep", &mut td, &self.gpu)?;
                        self.run_qsa_core(qsa_w.idx_q_ln.ptr(), qsa_w.idx_k_ln.ptr(), kv, m, start_pos, false)?;
                    }
                    mark("qsa_attn_tc", &mut td, &self.gpu)?;
                    self.pups_q8_linear(&qsa_w.o_proj, self.scratch.p_work_4096_c(), self.scratch.p_sub_out(), m, false)?;
                    mark("qsa_o_proj", &mut td, &self.gpu)?;
                }
            }
        }
        self.gpu.compute.synchronize()?;
        let t_attn = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        if use_hc_r2 {
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else { unreachable!(); };
            self.run_hc_merge_and_pre_pups(true, &pw.layers[l].mlp_hc, m, self.scratch.p_sub_in())?;
        } else {
            self.qwen4_k.pups_hc_merge_v2(&self.gpu.compute, self.p_streams_cur(), self.scratch.p_sub_out(), self.scratch.p_hc_inject_gates(), m, h)?;
            let Qwen4WeightsKind::PackOfPups(pw) = &self.weights.kind else { unreachable!(); };
            self.run_hc_pre_pups(&pw.layers[l].mlp_hc, m, self.scratch.p_sub_in())?;
        }
        self.gpu.compute.synchronize()?;
        t_hc += t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        self.run_moe_pups(l, m, false)?;
        self.gpu.compute.synchronize()?;
        let t_moe = t3.elapsed().as_secs_f64() * 1000.0;

        let t4 = Instant::now();
        if !use_hc_r2 || l == 0 {
            self.qwen4_k.pups_hc_merge_v2(&self.gpu.compute, self.p_streams_cur(), self.scratch.p_sub_out(), self.scratch.p_hc_inject_gates(), m, h)?;
        }
        self.gpu.compute.synchronize()?;
        t_hc += t4.elapsed().as_secs_f64() * 1000.0;
        Ok((t_hc, t_attn, t_moe))
    }

    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_all_logits: bool,
    ) -> EResult<()> {
        let m = tokens.len();
        let max_allowed = if self.scratch.elastic.is_some() {
            4096
        } else {
            self.prefill_chunk
        };
        assert!((1..=max_allowed).contains(&m));
        let h = self.cfg.hidden_size;
        let hc_dim = self.cfg.hc_dim();
        let hc_cnt = self.cfg.hc_count;

        // 0. Launch Layer-1 async NVMe PLE prefetch IMMEDIATELY (overlapped behind Layer 0!)
        let mut ple_handle: Option<PlePrefetchHandle> = if let Some(reader) = &self.ple_reader {
            Some(reader.prefetch_async(tokens, &mut self.state.ple_ngram)?)
        } else {
            None
        };

        // 1. CPU embed_tokens lookup -> pinned H2D -> broadcast to 4-stream HC [M, 4, 2048]
        {
            let emb_ptr = self.scratch.p_emb_bf16();
            let pin = self.scratch.emb_pin.as_mut_slice();
            let dst_u16 = unsafe {
                std::slice::from_raw_parts_mut(pin.as_mut_ptr() as *mut u16, m * h)
            };
            self.weights.fill_embed_bf16(tokens, dst_u16, h);
            self.gpu.h2d(
                emb_ptr,
                &pin[..m * h * 2],
                &self.gpu.compute,
            )?;
        }
        if matches!(self.weights.kind, Qwen4WeightsKind::PackOfPups(_)) {
            return self.forward_target_pups(m, start_pos, capture_all_logits, ple_handle);
        }
        self.qwen4_k.hc_broadcast_embed(
            &self.gpu.compute,
            self.scratch.emb_bf16.ptr(),
            self.scratch.streams.ptr(),
            m,
            h,
        )?;

        let prof = std::env::var("NEMOCHONK_PROFILE").as_deref() == Ok("1");
        let mut t_ple = 0.0f64;
        let mut t_attn = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_head = 0.0f64;

        // 2. 40 Layers (30 GDN + 10 QSA, with Layer-1 PLE injection)
        for l in 0..self.cfg.num_layers {
            if let Some(ple_w) = self.weights.layer_ple(l) {
                if let Some(handle) = ple_handle.take() {
                    let tp0 = if prof { Some(Instant::now()) } else { None };
                    let ple_bf16 = handle.wait()?;
                    if let Some(t0) = tp0 {
                        t_ple += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    let ple_bytes = unsafe {
                        std::slice::from_raw_parts(ple_bf16.as_ptr() as *const u8, ple_bf16.len() * 2)
                    };
                    self.gpu
                        .h2d(self.scratch.emb_bf16.ptr(), ple_bytes, &self.gpu.compute)?;
                    // Reuse work_8192_a (q_norm / conv_in), work_8192_b (k_raw / k_norm / conv_out), streams_norm (gated_v)
                    self.qwen4_k.hc_grouped_norm(
                        &self.gpu.compute,
                        self.scratch.streams.ptr(),
                        ple_w.norm_query.ptr(),
                        self.scratch.work_8192_a.ptr(),
                        m,
                        h,
                        hc_cnt,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.bf16_linear_fast(
                        ple_w.key_proj.ptr(),
                        self.scratch.emb_bf16.ptr(),
                        self.scratch.work_8192_b.ptr(),
                        m,
                        hc_dim,
                        h,
                        false,
                    )?;
                    self.qwen4_k.hc_grouped_norm(
                        &self.gpu.compute,
                        self.scratch.work_8192_b.ptr(),
                        ple_w.norm_key.ptr(),
                        self.scratch.work_8192_b.ptr(),
                        m,
                        h,
                        hc_cnt,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.bf16_linear_fast(
                        ple_w.value_proj.ptr(),
                        self.scratch.emb_bf16.ptr(),
                        self.scratch.sub_in.ptr(),
                        m,
                        h,
                        h,
                        false,
                    )?;
                    self.qwen4_k.ple_gate_expand(
                        &self.gpu.compute,
                        self.scratch.work_8192_a.ptr(),
                        self.scratch.work_8192_b.ptr(),
                        self.scratch.sub_in.ptr(),
                        self.scratch.streams_norm.ptr(),
                        m,
                        h,
                    )?;
                    self.qwen4_k.hc_grouped_norm(
                        &self.gpu.compute,
                        self.scratch.streams_norm.ptr(),
                        ple_w.norm_conv.ptr(),
                        self.scratch.work_8192_a.ptr(),
                        m,
                        h,
                        hc_cnt,
                        self.cfg.rms_norm_eps,
                    )?;
                    self.qwen4_k.ple_conv1d(
                        &self.gpu.compute,
                        self.scratch.work_8192_a.ptr(),
                        ple_w.conv1d.ptr(),
                        self.state.ple_conv_state.ptr(),
                        self.scratch.work_8192_b.ptr(),
                        m,
                        hc_dim,
                    )?;
                    self.qwen4_k.ple_residual_add(
                        &self.gpu.compute,
                        self.scratch.streams.ptr(),
                        self.scratch.streams_norm.ptr(),
                        self.scratch.work_8192_b.ptr(),
                        m * hc_dim,
                    )?;
                }
            }

            // 2a. Attn / GDN Hyper-Connection pre-mix & split
            let ta0 = if prof {
                self.gpu.compute.synchronize()?;
                Some(Instant::now())
            } else {
                None
            };
            self.run_hc_pre(self.weights.layer_attn_hc(l), m, self.scratch.sub_in.ptr())?;

            // 2b. GDN (Chunkwise Parallel WY Tensor Core on M >= 16!) or QSA (Tensor Core FP4-KV Prefill!)
            let s_idx = self.state.slot_idx[l];
            match &self.weights.kind {
                Qwen4WeightsKind::Native(nw) => match &nw.layers[l].attn {
                    Qwen4AttnWeights::Gdn(gdn_w) => {
                        let gst = &self.state.gdn[s_idx];
                        self.bf16_linear_fast(
                            gdn_w.in_proj_qkv.ptr(),
                            self.scratch.sub_in.ptr(),
                            self.scratch.work_8192_a.ptr(),
                            m,
                            8192,
                            h,
                            false,
                        )?;
                        self.bf16_linear_fast(
                            gdn_w.in_proj_z.ptr(),
                            self.scratch.sub_in.ptr(),
                            self.scratch.work_4096_a.ptr(),
                            m,
                            4096,
                            h,
                            false,
                        )?;
                        self.bf16_linear_fast(
                            gdn_w.in_proj_a.ptr(),
                            self.scratch.sub_in.ptr(),
                            self.scratch.gdn_a.ptr(),
                            m,
                            32,
                            h,
                            false,
                        )?;
                        self.bf16_linear_fast(
                            gdn_w.in_proj_b.ptr(),
                            self.scratch.sub_in.ptr(),
                            self.scratch.gdn_b.ptr(),
                            m,
                            32,
                            h,
                            false,
                        )?;
                        self.recurrent.qwen4_gdn_conv1d_silu(
                            &self.gpu.compute,
                            self.scratch.work_8192_a.ptr(),
                            gdn_w.conv1d.ptr(),
                            gst.conv_state.ptr(),
                            self.scratch.work_8192_b.ptr(),
                            m,
                            8192,
                        )?;
                        if m >= TC_ATTN_MIN_TOKENS {
                            self.qwen4_k.gdn_wy_prefill(
                                &self.gpu.compute,
                                self.scratch.work_8192_b.ptr(),
                                self.scratch.gdn_a.ptr(),
                                self.scratch.gdn_b.ptr(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.work_4096_b.ptr(),
                                m,
                            )?;
                            self.recurrent.qwen4_gdn_sigmoid_norm(
                                &self.gpu.compute,
                                self.scratch.work_4096_b.ptr(),
                                self.scratch.work_4096_a.ptr(),
                                gdn_w.norm.ptr(),
                                self.scratch.work_4096_b.ptr(),
                                m,
                                self.cfg.rms_norm_eps,
                            )?;
                        } else {
                            // 1-CTA-per-head fused GDN decode + sigmoid_norm (256-bit evict_first + single-pass uo+cc*delta!)
                            self.qwen4_k.gdn_decode_fused(
                                &self.gpu.compute,
                                self.scratch.work_8192_b.ptr(),
                                self.scratch.work_4096_a.ptr(),
                                gdn_w.norm.ptr(),
                                self.scratch.gdn_a.ptr(),
                                self.scratch.gdn_b.ptr(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.work_4096_b.ptr(),
                                m,
                                self.cfg.rms_norm_eps,
                            )?;
                        }
                        self.bf16_linear_fast(
                            gdn_w.out_proj.ptr(),
                            self.scratch.work_4096_b.ptr(),
                            self.scratch.sub_out.ptr(),
                            m,
                            h,
                            4096,
                            false,
                        )?;
                    }
                    Qwen4AttnWeights::Qsa(qsa_w) => {
                        self.run_qsa(qsa_w, &self.state.qsa[s_idx], m, start_pos, false)?;
                    }
                },
                Qwen4WeightsKind::PackOfPups(_) => unreachable!("handled in forward_target_pups"),
                Qwen4WeightsKind::Exl3(ew) => match &ew.layers[l].attn {
                    Qwen4Exl3AttnWeights::Gdn(gdn_w) => {
                        let gst = &self.state.gdn[s_idx];
                        let sub_in = self.scratch.sub_in.ptr();
                        let w8a = self.scratch.work_8192_a.ptr();
                        let w8b = self.scratch.work_8192_b.ptr();
                        let w4a = self.scratch.work_4096_a.ptr();
                        let did_fused = match self.exl3_sass.as_ref() {
                            Some(sass) if sass.fused => match sass.layers[l].gdn_qkv_z.as_ref() {
                                Some(plan) => self.run_exl3_sass_plan(
                                    sass,
                                    plan,
                                    sub_in,
                                    [gdn_w.in_proj_qkv.suh.ptr(), gdn_w.in_proj_z.suh.ptr(), 0],
                                    [gdn_w.in_proj_qkv.svh.ptr(), gdn_w.in_proj_z.svh.ptr(), 0],
                                    [w8a, w4a, 0],
                                    m,
                                    true,
                                )?,
                                None => false,
                            },
                            _ => false,
                        };
                        if !did_fused {
                            if !self.try_exl3_sass_single(
                                |s| s.layers[l].gdn_qkv.as_ref(),
                                &gdn_w.in_proj_qkv,
                                sub_in,
                                w8a,
                                m,
                                true,
                            )? {
                                self.exl3_linear(&gdn_w.in_proj_qkv, sub_in, w8b, w8a, m)?;
                            }
                            if !self.try_exl3_sass_single(
                                |s| s.layers[l].gdn_z.as_ref(),
                                &gdn_w.in_proj_z,
                                sub_in,
                                w4a,
                                m,
                                true,
                            )? {
                                self.exl3_linear(&gdn_w.in_proj_z, sub_in, w8b, w4a, m)?;
                            }
                        }
                        self.bf16.linear(
                            &self.gpu.compute,
                            gdn_w.in_proj_a.ptr(),
                            self.scratch.sub_in.ptr(),
                            self.scratch.gdn_a.ptr(),
                            m,
                            32,
                            h,
                            false,
                        )?;
                        self.bf16.linear(
                            &self.gpu.compute,
                            gdn_w.in_proj_b.ptr(),
                            self.scratch.sub_in.ptr(),
                            self.scratch.gdn_b.ptr(),
                            m,
                            32,
                            h,
                            false,
                        )?;
                        self.recurrent.qwen4_gdn_conv1d_silu(
                            &self.gpu.compute,
                            self.scratch.work_8192_a.ptr(),
                            gdn_w.conv1d.ptr(),
                            gst.conv_state.ptr(),
                            self.scratch.work_8192_b.ptr(),
                            m,
                            8192,
                        )?;
                        if m >= TC_ATTN_MIN_TOKENS {
                            self.qwen4_k.gdn_wy_prefill(
                                &self.gpu.compute,
                                self.scratch.work_8192_b.ptr(),
                                self.scratch.gdn_a.ptr(),
                                self.scratch.gdn_b.ptr(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.work_4096_b.ptr(),
                                m,
                            )?;
                            self.recurrent.qwen4_gdn_sigmoid_norm(
                                &self.gpu.compute,
                                self.scratch.work_4096_b.ptr(),
                                self.scratch.work_4096_a.ptr(),
                                gdn_w.norm.ptr(),
                                self.scratch.work_4096_b.ptr(),
                                m,
                                self.cfg.rms_norm_eps,
                            )?;
                        } else {
                            self.qwen4_k.gdn_decode_fused(
                                &self.gpu.compute,
                                self.scratch.work_8192_b.ptr(),
                                self.scratch.work_4096_a.ptr(),
                                gdn_w.norm.ptr(),
                                self.scratch.gdn_a.ptr(),
                                self.scratch.gdn_b.ptr(),
                                gdn_w.a_log.ptr(),
                                gdn_w.dt_bias.ptr(),
                                gst.ssm_state.ptr(),
                                self.scratch.work_4096_b.ptr(),
                                m,
                                self.cfg.rms_norm_eps,
                            )?;
                        }
                        let w4b = self.scratch.work_4096_b.ptr();
                        let sub_out = self.scratch.sub_out.ptr();
                        if !self.try_exl3_sass_single(
                            |s| s.layers[l].gdn_out.as_ref(),
                            &gdn_w.out_proj,
                            w4b,
                            sub_out,
                            m,
                            true,
                        )? {
                            self.exl3_linear(
                                &gdn_w.out_proj,
                                w4b,
                                self.scratch.work_8192_a.ptr(),
                                sub_out,
                                m,
                            )?;
                        }
                    }
                    Qwen4Exl3AttnWeights::Qsa(qsa_w) => {
                        let kv = &self.state.qsa[s_idx];
                        let sub_in = self.scratch.sub_in.ptr();
                        let w8a = self.scratch.work_8192_a.ptr();
                        let w8b = self.scratch.work_8192_b.ptr();
                        let k_raw = self.scratch.qsa_k_raw.ptr();
                        let v_raw = self.scratch.qsa_v_raw.ptr();
                        let did_fused = match self.exl3_sass.as_ref() {
                            Some(sass) if sass.fused => match sass.layers[l].qsa_qkv.as_ref() {
                                Some(plan) => self.run_exl3_sass_plan(
                                    sass,
                                    plan,
                                    sub_in,
                                    [qsa_w.q_proj.suh.ptr(), qsa_w.k_proj.suh.ptr(), qsa_w.v_proj.suh.ptr()],
                                    [qsa_w.q_proj.svh.ptr(), qsa_w.k_proj.svh.ptr(), qsa_w.v_proj.svh.ptr()],
                                    [w8a, k_raw, v_raw],
                                    m,
                                    true,
                                )?,
                                None => false,
                            },
                            _ => false,
                        };
                        if !did_fused {
                            if !self.try_exl3_sass_single(
                                |s| s.layers[l].qsa_q.as_ref(),
                                &qsa_w.q_proj,
                                sub_in,
                                w8a,
                                m,
                                true,
                            )? {
                                self.exl3_linear(&qsa_w.q_proj, sub_in, w8b, w8a, m)?;
                            }
                            if !self.try_exl3_sass_single(
                                |s| s.layers[l].qsa_k.as_ref(),
                                &qsa_w.k_proj,
                                sub_in,
                                k_raw,
                                m,
                                true,
                            )? {
                                self.exl3_linear(&qsa_w.k_proj, sub_in, w8b, k_raw, m)?;
                            }
                            if !self.try_exl3_sass_single(
                                |s| s.layers[l].qsa_v.as_ref(),
                                &qsa_w.v_proj,
                                sub_in,
                                v_raw,
                                m,
                                true,
                            )? {
                                self.exl3_linear(&qsa_w.v_proj, sub_in, w8b, v_raw, m)?;
                            }
                        }
                        self.qwen4_k.qsa_qkv_prep_fp4_store(
                            &self.gpu.compute,
                            w8a,
                            k_raw,
                            v_raw,
                            qsa_w.q_norm.ptr(),
                            qsa_w.k_norm.ptr(),
                            self.scratch.work_4096_a.ptr(),
                            self.scratch.work_4096_b.ptr(),
                            kv.k_codes.ptr(),
                            kv.k_scales.ptr(),
                            kv.v_codes.ptr(),
                            kv.v_scales.ptr(),
                            m,
                            start_pos,
                            self.cfg.rms_norm_eps,
                            self.cfg.rope_theta,
                        )?;
                        let idx_qk = self.scratch.qsa_idx_qk.ptr();
                        if !self.try_exl3_sass_single(
                            |s| s.layers[l].qsa_idx_qk.as_ref(),
                            &qsa_w.index_qk_proj,
                            sub_in,
                            idx_qk,
                            m,
                            true,
                        )? {
                            self.exl3_linear(&qsa_w.index_qk_proj, sub_in, w8b, idx_qk, m)?;
                        }
                        self.run_qsa_core(
                            qsa_w.idx_q_ln.ptr(),
                            qsa_w.idx_k_ln.ptr(),
                            kv,
                            m,
                            start_pos,
                            false,
                        )?;
                        // SASS reads `work_4096_c` via dedicated `xh_buf`, avoiding the fallback D2D copy!
                        let w4c = self.scratch.work_4096_c.ptr();
                        let sub_out = self.scratch.sub_out.ptr();
                        if !self.try_exl3_sass_single(
                            |s| s.layers[l].qsa_o.as_ref(),
                            &qsa_w.o_proj,
                            w4c,
                            sub_out,
                            m,
                            true,
                        )? {
                            self.gpu.d2d(
                                self.scratch.work_4096_a.ptr(),
                                w4c,
                                m * 4096 * 2,
                                &self.gpu.compute,
                            )?;
                            self.exl3_linear(
                                &qsa_w.o_proj,
                                self.scratch.work_4096_a.ptr(),
                                w8a,
                                sub_out,
                                m,
                            )?;
                        }
                    }
                },
            }

            // 2c. Attn / GDN Hyper-Connection merge
            self.qwen4_k.hc_merge(
                &self.gpu.compute,
                self.scratch.streams.ptr(),
                self.scratch.sub_out.ptr(),
                self.scratch.hc_inject_gates.ptr(),
                m,
                h,
                hc_cnt,
            )?;

            // 2d. MoE Hyper-Connection pre-mix & split
            if let Some(t0) = ta0 {
                self.gpu.compute.synchronize()?;
                t_attn += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let tm0 = if prof { Some(Instant::now()) } else { None };
            self.run_hc_pre(self.weights.layer_mlp_hc(l), m, self.scratch.sub_in.ptr())?;

            // 2e. 256E MoE (Native NVFP4 OMMA.SF/LRU/AVX2 OR EXL3 2-bpw 92-100% VRAM!)
            match self.weights.format() {
                Qwen4WeightsFormat::NativeNvfp4 => self.run_moe_native(l, m)?,
                Qwen4WeightsFormat::Exl3 => self.run_moe_exl3(l, m)?,
                Qwen4WeightsFormat::PackOfPups => unreachable!("handled in forward_target_pups"),
            }

            // 2f. MoE Hyper-Connection merge
            self.qwen4_k.hc_merge(
                &self.gpu.compute,
                self.scratch.streams.ptr(),
                self.scratch.sub_out.ptr(),
                self.scratch.hc_inject_gates.ptr(),
                m,
                h,
                hc_cnt,
            )?;
            if let Some(t0) = tm0 {
                self.gpu.compute.synchronize()?;
                t_moe += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        if self.weights.mtp.is_some() {
            let take = m.min(MAX_VERIFY_ROWS);
            let src_off = ((m - take) * hc_dim * 2) as u64;
            self.gpu.d2d(
                self.scratch.mtp_last_streams.ptr(),
                self.scratch.streams.ptr() + src_off,
                take * hc_dim * 2,
                &self.gpu.compute,
            )?;
            self.mtp_last_row = take - 1;
        }

        // 3. Final hyper_connection_mixer -> lm_head
        let th0 = if prof {
            self.gpu.compute.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        self.run_hc_pre(self.weights.final_hc(), m, self.scratch.final_hidden.ptr())?;

        let (rows, x_ptr) = if capture_all_logits {
            (m.min(MAX_VERIFY_ROWS), self.scratch.final_hidden.ptr())
        } else {
            (1, self.scratch.final_hidden.ptr() + ((m - 1) * h * 2) as u64)
        };

        match &self.weights.kind {
            Qwen4WeightsKind::Native(nw) => {
                self.bf16.linear(
                    &self.gpu.compute,
                    nw.lm_head.ptr(),
                    x_ptr,
                    self.scratch.logits_f32.ptr(),
                    rows,
                    self.cfg.vocab_size,
                    h,
                    true,
                )?;
            }
            Qwen4WeightsKind::Exl3(ew) => {
                // EXL3 6-bpw lm_head -> `logits_f32` (used as `[8, vocab]` FP16 / BF16 yh_tmp, output into `exl3_lm_bf16`)
                let out_bf16 = self.scratch.exl3_lm_bf16.as_ref().unwrap().ptr();
                let did_sass = match self.exl3_sass.as_ref() {
                    Some(sass) if sass.use_lm_head => match sass.lm_head.as_ref() {
                        Some(plan) => self.run_exl3_sass_plan(
                            sass,
                            plan,
                            x_ptr,
                            [ew.lm_head.suh.ptr(), 0, 0],
                            [ew.lm_head.svh.ptr(), 0, 0],
                            [out_bf16, 0, 0],
                            rows,
                            false,
                        )?,
                        None => false,
                    },
                    _ => false,
                };
                if !did_sass {
                    self.exl3_linear(
                        &ew.lm_head,
                        x_ptr,
                        self.scratch.logits_f32.ptr(),
                        out_bf16,
                        rows,
                    )?;
                }
            }
            Qwen4WeightsKind::PackOfPups(_) => unreachable!("handled in forward_target_pups"),
        }
        if let Some(t0) = th0 {
            self.gpu.compute.synchronize()?;
            t_head += t0.elapsed().as_secs_f64() * 1000.0;
            if m >= 64 || start_pos == 20 || start_pos == 30 || start_pos == 100 {
                eprintln!(
                    "[qwen4_prof m={m} pos={start_pos}] ple_wait={t_ple:.2}ms attn={t_attn:.2}ms moe={t_moe:.2}ms head={t_head:.2}ms tot={:.2}ms",
                    t_ple + t_attn + t_moe + t_head
                );
            }
        }
        Ok(())
    }

    fn mtp_populate_kv(&mut self, streams_ptr: u64, next_toks: &[u32], start_pos: usize) -> EResult<()> {
        let m = next_toks.len();
        if m == 0 {
            return Ok(());
        }
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let Some(mtp_kv) = &self.state.mtp_qsa_kv else {
            return Ok(());
        };
        let h = self.cfg.hidden_size;
        let hc_cnt = self.cfg.hc_count;
        let emb_cpu = self.weights.embed_tokens_cpu();

        {
            let pin = self.scratch.emb_pin.as_mut_slice();
            let dst_u16 = unsafe {
                std::slice::from_raw_parts_mut(pin.as_mut_ptr() as *mut u16, m * h)
            };
            for (row, &tid) in next_toks.iter().enumerate() {
                let src = &emb_cpu[(tid as usize) * h..(tid as usize + 1) * h];
                dst_u16[row * h..(row + 1) * h].copy_from_slice(src);
            }
            self.gpu.h2d(
                self.scratch.emb_bf16.ptr(),
                &pin[..m * h * 2],
                &self.gpu.compute,
            )?;
        }
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.emb_bf16.ptr(),
            mtp.pre_fc_norm_emb.ptr(),
            self.scratch.sub_in.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_emb.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.sub_out.ptr(),
            m,
            h,
            h,
            false,
        )?;
        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            streams_ptr,
            mtp.pre_fc_norm_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            m,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            self.scratch.work_8192_a.ptr(),
            m * hc_cnt,
            h,
            h,
            false,
        )?;
        self.qwen4_k.mtp_fuse_streams(
            &self.gpu.compute,
            self.scratch.sub_out.ptr(),
            self.scratch.work_8192_a.ptr(),
            self.scratch.streams.ptr(),
            m,
            h,
        )?;

        self.run_hc_pre(&mtp.attn_hc, m, self.scratch.sub_in.ptr())?;
        let q_out_n = self.cfg.num_q_heads * self.cfg.head_dim * 2;
        let kv_n = self.cfg.num_kv_heads * self.cfg.head_dim;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.q_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.work_8192_a.ptr(),
            m,
            q_out_n,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.k_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.v_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            m,
            kv_n,
            h,
            false,
        )?;
        self.qwen4_k.qsa_qkv_prep_fp4_store(
            &self.gpu.compute,
            self.scratch.work_8192_a.ptr(),
            self.scratch.qsa_k_raw.ptr(),
            self.scratch.qsa_v_raw.ptr(),
            mtp.qsa.q_norm.ptr(),
            mtp.qsa.k_norm.ptr(),
            self.scratch.work_4096_a.ptr(),
            self.scratch.work_4096_b.ptr(),
            mtp_kv.k_codes.ptr(),
            mtp_kv.k_scales.ptr(),
            mtp_kv.v_codes.ptr(),
            mtp_kv.v_scales.ptr(),
            m,
            start_pos,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta,
        )?;
        let idx_n = (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.qsa.index_qk_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.qsa_idx_qk.ptr(),
            m,
            idx_n,
            h,
            false,
        )?;
        self.qwen4_k.qsa_indexer_prep(
            &self.gpu.compute,
            self.scratch.qsa_idx_qk.ptr(),
            mtp.qsa.idx_q_ln.ptr(),
            mtp.qsa.idx_k_ln.ptr(),
            self.scratch.qsa_idx_q.ptr(),
            mtp_kv.idx_k_tail.ptr(),
            mtp_kv.idx_k_blocks.ptr(),
            m,
            start_pos,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta,
        )
    }

    fn draft_mtp_token(
        &self,
        stream_row: usize,
        next_tok: u32,
        kv_pos: usize,
        sample_step: u64,
        scfg: SampleConfig,
    ) -> EResult<Option<u32>> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(None);
        };
        let Some(mtp_kv) = &self.state.mtp_qsa_kv else {
            return Ok(None);
        };
        let logits = self.run_mtp_forward_logits(mtp, mtp_kv, stream_row, next_tok, kv_pos)?;
        Ok(Some(sample_shared_gumbel(&logits, sample_step, scfg)))
    }

    fn run_mtp_forward_logits(
        &self,
        mtp: &Qwen4MtpWeights,
        mtp_kv: &QsaLayerKv,
        stream_row: usize,
        next_tok: u32,
        kv_pos: usize,
    ) -> EResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let hc_cnt = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_dim();
        let i = self.cfg.moe_intermediate_size;
        let emb_cpu = self.weights.embed_tokens_cpu();

        let src_emb = &emb_cpu[(next_tok as usize) * h..(next_tok as usize + 1) * h];
        let emb_bytes = unsafe { std::slice::from_raw_parts(src_emb.as_ptr() as *const u8, h * 2) };
        self.gpu.h2d(self.scratch.emb_bf16.ptr(), emb_bytes, &self.gpu.compute)?;
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.emb_bf16.ptr(),
            mtp.pre_fc_norm_emb.ptr(),
            self.scratch.sub_in.ptr(),
            1,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_emb.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.sub_out.ptr(),
            1,
            h,
            h,
            false,
        )?;
        let hid_ptr = self.scratch.mtp_last_streams.ptr() + (stream_row * hc_dim * 2) as u64;
        self.qwen4_k.hc_grouped_norm(
            &self.gpu.compute,
            hid_ptr,
            mtp.pre_fc_norm_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            1,
            h,
            hc_cnt,
            self.cfg.rms_norm_eps,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.fc_hid.ptr(),
            self.scratch.streams_norm.ptr(),
            self.scratch.work_8192_a.ptr(),
            hc_cnt,
            h,
            h,
            false,
        )?;
        self.qwen4_k.mtp_fuse_streams(
            &self.gpu.compute,
            self.scratch.sub_out.ptr(),
            self.scratch.work_8192_a.ptr(),
            self.scratch.streams.ptr(),
            1,
            h,
        )?;

        self.run_hc_pre(&mtp.attn_hc, 1, self.scratch.sub_in.ptr())?;
        self.run_qsa(&mtp.qsa, mtp_kv, 1, kv_pos, false)?;
        self.qwen4_k.hc_merge(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            self.scratch.sub_out.ptr(),
            self.scratch.hc_inject_gates.ptr(),
            1,
            h,
            hc_cnt,
        )?;

        // MTP BF16 MoE: double-buffered async DMA + GPU FP32 accumulate (ZERO 8x syncs / D2H!)
        self.run_hc_pre(&mtp.mlp_hc, 1, self.scratch.sub_in.ptr())?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.router_gate.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.router_logits.ptr(),
            1,
            self.cfg.num_experts,
            h,
            true,
        )?;
        self.qwen4_k.moe_router_topk8(
            &self.gpu.compute,
            self.scratch.router_logits.ptr(),
            self.scratch.top_ids.ptr(),
            self.scratch.top_weights.ptr(),
            1,
        )?;
        let mut h_ids = [0i32; 8];
        let mut h_wts = [0.0f32; 8];
        unsafe {
            self.gpu.d2h(
                std::slice::from_raw_parts_mut(h_ids.as_mut_ptr() as *mut u8, 32),
                self.scratch.top_ids.ptr(),
                &self.gpu.compute,
            )?;
            self.gpu.d2h(
                std::slice::from_raw_parts_mut(h_wts.as_mut_ptr() as *mut u8, 32),
                self.scratch.top_weights.ptr(),
                &self.gpu.compute,
            )?;
        }
        self.gpu.d2d(
            self.scratch.routed_f32.ptr(),
            self.scratch.zero_routed_dev.ptr(),
            h * 4,
            &self.gpu.compute,
        )?;

        let sf = self.cfg.shared_expert_intermediate_size;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_gate.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            1,
            1,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_gate_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gu.ptr(),
            1,
            sf,
            h,
            false,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_up_proj.ptr(),
            self.scratch.sub_in.ptr(),
            self.scratch.shared_gu.ptr() + (sf * 2) as u64,
            1,
            sf,
            h,
            false,
        )?;
        self.attn.swiglu_bf16(
            &self.gpu.compute,
            self.scratch.shared_gu.ptr(),
            self.scratch.shared_mid.ptr(),
            1,
            sf,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            mtp.moe.shared_down_proj.ptr(),
            self.scratch.shared_mid.ptr(),
            self.scratch.shared_out.ptr(),
            1,
            h,
            sf,
            false,
        )?;
        self.gpu.compute.synchronize()?;

        let gu_bytes_per_exp = 2 * i * h * 2;
        let dn_bytes_per_exp = h * i * 2;
        let gu_slice = mtp.experts_gate_up_ram.as_slice();
        let dn_slice = mtp.experts_down_ram.as_slice();
        let mut bank_busy = [false, false];

        // Queue expert 0 DMA immediately on bank 0
        let stage_mtp = |bank: usize, eid: usize| -> EResult<()> {
            self.gpu.h2d(
                self.scratch.mtp_exp_gu_stage[bank].ptr(),
                &gu_slice[eid * gu_bytes_per_exp..(eid + 1) * gu_bytes_per_exp],
                &self.gpu.dma,
            )?;
            self.gpu.h2d(
                self.scratch.mtp_exp_dn_stage[bank].ptr(),
                &dn_slice[eid * dn_bytes_per_exp..(eid + 1) * dn_bytes_per_exp],
                &self.gpu.dma,
            )?;
            self.gpu.stage_done[bank].record(&self.gpu.dma)?;
            Ok(())
        };
        stage_mtp(0, h_ids[0] as usize)?;

        for r in 0..8 {
            let bank = r & 1;
            self.gpu.compute.wait_event(&self.gpu.stage_done[bank])?;
            if r + 1 < 8 {
                let nb = (r + 1) & 1;
                if bank_busy[nb] {
                    self.gpu.dma.wait_event(&self.gpu.compute_done[nb])?;
                }
                stage_mtp(nb, h_ids[r + 1] as usize)?;
            }
            self.bf16.linear(
                &self.gpu.compute,
                self.scratch.mtp_exp_gu_stage[bank].ptr(),
                self.scratch.sub_in.ptr(),
                self.scratch.shared_gu.ptr(),
                1,
                2 * i,
                h,
                false,
            )?;
            self.attn.swiglu_bf16(
                &self.gpu.compute,
                self.scratch.shared_gu.ptr(),
                self.scratch.shared_mid.ptr(),
                1,
                i,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                self.scratch.mtp_exp_dn_stage[bank].ptr(),
                self.scratch.shared_mid.ptr(),
                self.scratch.mtp_exp_out_f32.ptr(),
                1,
                h,
                i,
                true,
            )?;
            self.qwen4_k.f32_weighted_accum(
                &self.gpu.compute,
                self.scratch.mtp_exp_out_f32.ptr(),
                self.scratch.routed_f32.ptr(),
                h_wts[r],
                h,
            )?;
            self.gpu.compute_done[bank].record(&self.gpu.compute)?;
            bank_busy[bank] = true;
        }

        self.qwen4_k.moe_combine_shared(
            &self.gpu.compute,
            self.scratch.routed_f32.ptr(),
            0,
            self.scratch.shared_out.ptr(),
            self.scratch.shared_gate_raw.ptr(),
            self.scratch.sub_out.ptr(),
            1,
            h,
            false,
        )?;
        self.qwen4_k.hc_merge(
            &self.gpu.compute,
            self.scratch.streams.ptr(),
            self.scratch.sub_out.ptr(),
            self.scratch.hc_inject_gates.ptr(),
            1,
            h,
            hc_cnt,
        )?;

        self.run_hc_pre(&mtp.final_hc, 1, self.scratch.final_hidden.ptr())?;
        let Qwen4WeightsKind::Native(nw) = &self.weights.kind else {
            return Err("MTP currently supported on NativeNvfp4 backend".into());
        };
        self.bf16.linear(
            &self.gpu.compute,
            nw.lm_head.ptr(),
            self.scratch.final_hidden.ptr(),
            self.scratch.logits_f32.ptr(),
            1,
            self.cfg.vocab_size,
            h,
            true,
        )?;
        self.download_logits(1)
    }

    fn download_logits(&self, rows: usize) -> EResult<Vec<f32>> {
        let n = rows * self.cfg.vocab_size;
        if let Some(exl_bf16) = &self.scratch.exl3_lm_bf16 {
            let mut raw = vec![0u16; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, n * 2) };
            self.gpu.d2h(dst, exl_bf16.ptr(), &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            return Ok(raw.into_iter().map(bf16_to_f32).collect());
        }
        let mut out = vec![0.0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.gpu.d2h(dst, self.scratch.logits_f32.ptr(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }

    /// Snapshot GDN + PLE recurrent state before speculative 2-token verify:
    /// uses `0.09 ms` device-side D2D copy when `gdn_snap_dev` is available!
    fn snapshot_recurrent_state(&self) -> EResult<RecurrentSnapshot> {
        if let Some(snap_dev) = &self.state.gdn_snap_dev {
            let mut off = 0u64;
            for g in &self.state.gdn {
                self.gpu.d2d(
                    snap_dev.ptr() + off,
                    g.conv_state.ptr(),
                    g.conv_state.len(),
                    &self.gpu.compute,
                )?;
                off += g.conv_state.len() as u64;
                self.gpu.d2d(
                    snap_dev.ptr() + off,
                    g.ssm_state.ptr(),
                    g.ssm_state.len(),
                    &self.gpu.compute,
                )?;
                off += g.ssm_state.len() as u64;
            }
            self.gpu.d2d(
                snap_dev.ptr() + off,
                self.state.ple_conv_state.ptr(),
                self.state.ple_conv_state.len(),
                &self.gpu.compute,
            )?;
            return Ok(RecurrentSnapshot {
                host_gdn: None,
                host_ple_conv: None,
                ple_ngram: self.state.ple_ngram,
            });
        }
        self.gpu.compute.synchronize()?;
        let mut gdn_snaps = Vec::with_capacity(self.state.gdn.len());
        for g in &self.state.gdn {
            let mut cs = vec![0u8; g.conv_state.len()];
            let mut ss = vec![0u8; g.ssm_state.len()];
            g.conv_state.copy_to_host(&mut cs)?;
            g.ssm_state.copy_to_host(&mut ss)?;
            gdn_snaps.push((cs, ss));
        }
        let mut ple_c = vec![0u8; self.state.ple_conv_state.len()];
        self.state.ple_conv_state.copy_to_host(&mut ple_c)?;
        Ok(RecurrentSnapshot {
            host_gdn: Some(gdn_snaps),
            host_ple_conv: Some(ple_c),
            ple_ngram: self.state.ple_ngram,
        })
    }

    fn restore_recurrent_state(&mut self, snap: &RecurrentSnapshot) -> EResult<()> {
        if let Some(snap_dev) = &self.state.gdn_snap_dev {
            let mut off = 0u64;
            for g in &self.state.gdn {
                self.gpu.d2d(
                    g.conv_state.ptr(),
                    snap_dev.ptr() + off,
                    g.conv_state.len(),
                    &self.gpu.compute,
                )?;
                off += g.conv_state.len() as u64;
                self.gpu.d2d(
                    g.ssm_state.ptr(),
                    snap_dev.ptr() + off,
                    g.ssm_state.len(),
                    &self.gpu.compute,
                )?;
                off += g.ssm_state.len() as u64;
            }
            self.gpu.d2d(
                self.state.ple_conv_state.ptr(),
                snap_dev.ptr() + off,
                self.state.ple_conv_state.len(),
                &self.gpu.compute,
            )?;
            self.state.ple_ngram = snap.ple_ngram;
            return Ok(());
        }
        if let Some(gdn_snaps) = &snap.host_gdn {
            for (g, (cs, ss)) in self.state.gdn.iter().zip(gdn_snaps.iter()) {
                g.conv_state.copy_from_host(cs)?;
                g.ssm_state.copy_from_host(ss)?;
            }
        }
        if let Some(ple_c) = &snap.host_ple_conv {
            self.state.ple_conv_state.copy_from_host(ple_c)?;
        }
        self.state.ple_ngram = snap.ple_ngram;
        Ok(())
    }
}

impl ModelRunner for Qwen4Runner {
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
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() > self.runner_cfg.ctx {
            return Err(format!(
                "prompt len {} exceeds ctx {}",
                prompt_ids.len(),
                self.runner_cfg.ctx
            )
            .into());
        }
        self.reset_sequence()?;
        let is_pups_elastic = self.pups_elastic_4k
            && self.prefill_chunk < 4096
            && prompt_ids.len() > self.prefill_chunk
            && matches!(
                &self.weights.kind,
                Qwen4WeightsKind::PackOfPups(pw) if pw.elastic_lend_slots > 0 && pw.elastic_pending_refill.is_empty()
            );
        let mut pos = 0usize;
        if is_pups_elastic {
            while pos < prompt_ids.len() {
                let rem = prompt_ids.len() - pos;
                let use_4k = rem > self.prefill_chunk;
                if use_4k {
                    let end = (pos + 4096).min(prompt_ids.len());
                    let lent_base = {
                        let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind else {
                            unreachable!();
                        };
                        pw.lend_tail_for_4k()
                    };
                    if let Some(base) = lent_base {
                        self.gpu.compute.synchronize()?;
                        self.scratch.elastic = Some(Elastic4kView::from_base(base));
                        let res = self.forward_target(&prompt_ids[pos..end], pos, false);
                        self.gpu.compute.synchronize()?;
                        self.scratch.elastic = None;
                        let imm = if self.pups_lazy_refill { 128usize } else { usize::MAX };
                        {
                            let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind else {
                                unreachable!();
                            };
                            pw.restore_tail_after_4k(&self.gpu.dma, imm)?;
                        }
                        res?;
                        pos = end;
                        continue;
                    }
                }
                let end = (pos + self.prefill_chunk).min(prompt_ids.len());
                self.forward_target(&prompt_ids[pos..end], pos, false)?;
                pos = end;
            }
        } else {
            while pos < prompt_ids.len() {
                let end = (pos + self.prefill_chunk).min(prompt_ids.len());
                self.forward_target(&prompt_ids[pos..end], pos, false)?;
                if self.weights.mtp.is_some() && pos + 1 < prompt_ids.len() {
                    let next_end = (end + 1).min(prompt_ids.len());
                    let next_slice = &prompt_ids[pos + 1..next_end];
                    if !next_slice.is_empty() {
                        let prof = std::env::var("NEMOCHONK_PROFILE").as_deref() == Ok("1");
                        let t_mtp = if prof {
                            self.gpu.compute.synchronize()?;
                            Some(Instant::now())
                        } else {
                            None
                        };
                        self.mtp_populate_kv(self.scratch.streams.ptr(), next_slice, pos)?;
                        if let Some(t0) = t_mtp {
                            self.gpu.compute.synchronize()?;
                            eprintln!(
                                "[qwen4_prof mtp_pop m={}] {:.2}ms",
                                next_slice.len(),
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                    }
                }
                pos = end;
            }
        }
        self.gpu.compute.synchronize()?;
        if self.pups_r2 && prompt_ids.len() >= 64 && self.pups_promote_per_layer > 0 {
            self.promote_hot_experts_after_prefill_pups(self.pups_promote_per_layer)?;
        }
        if prompt_ids.len() >= 64 && self.exl3_promote_per_layer > 0 {
            self.promote_hot_experts_after_prefill_exl3(self.exl3_promote_per_layer)?;
        }
        self.pos = pos;
        Ok(pos)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>> {
        self.prefill_tokens(prompt_ids)?;
        self.download_logits(1)
    }

    fn generate_stream_summary(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary> {
        let _affinity = InferenceAffinity::enter();
        let t_prefill = Instant::now();
        self.prefill_tokens(prompt_ids)?;
        let prefill_logits = self.download_logits(1)?;
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        let scfg = SampleConfig {
            temperature: opts.temperature,
            top_k: 0,
            top_p: opts.top_p,
            min_p: 0.0,
            seed: opts.seed,
        };
        let eos_ids = self.tokenizer.eos_token_ids().to_vec();
        let use_mtp = opts.use_mtp.unwrap_or(self.runner_cfg.use_mtp) && self.weights.mtp.is_some();

        let mut emitted: Vec<u32> = Vec::with_capacity(opts.max_tokens);
        let mut out_text = String::new();
        let mut finish = GenFinish::Length;

        let t_decode = Instant::now();
        let mut next_tok = sample_shared_gumbel(&prefill_logits, self.pos as u64, scfg);

        let tok_ref = Arc::clone(&self.tokenizer);
        let push_token = |tok: u32,
                          emitted: &mut Vec<u32>,
                          out_text: &mut String,
                          finish: &mut GenFinish,
                          on_token: &mut dyn FnMut(&GeneratedToken) -> bool|
         -> EResult<bool> {
            emitted.push(tok);
            let piece = tok_ref.decode(&[tok], true)?;
            out_text.push_str(&piece);
            if eos_ids.contains(&tok) {
                *finish = GenFinish::Stop;
                return Ok(false);
            }
            let keep = on_token(&GeneratedToken { id: tok, text: piece });
            if !keep {
                *finish = GenFinish::Cancelled;
                return Ok(false);
            }
            Ok(emitted.len() < opts.max_tokens)
        };

        if opts.max_tokens > 0
            && !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)?
        {
            return Ok(GenerationSummary {
                tokens: emitted,
                text: out_text,
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                decode_tokens: 1,
                prefill_secs,
                decode_secs: t_decode.elapsed().as_secs_f64(),
                used_spec: use_mtp,
                finish,
            });
        }

        while emitted.len() < opts.max_tokens && self.pos + 2 <= self.runner_cfg.ctx {
            if use_mtp {
                if let Some(draft_tok) = self.draft_mtp_token(
                    self.mtp_last_row,
                    next_tok,
                    self.pos - 1,
                    (self.pos + 1) as u64,
                    scfg,
                )? {
                    self.total_drafts += 1;
                    let snap = self.snapshot_recurrent_state()?;
                    self.forward_target(&[next_tok, draft_tok], self.pos, true)?;
                    let logits2 = self.download_logits(2)?;
                    let v = self.cfg.vocab_size;
                    let t1 = sample_shared_gumbel(&logits2[0..v], (self.pos + 1) as u64, scfg);
                    if t1 == draft_tok {
                        self.total_accepted += 1;
                        self.mtp_populate_kv(
                            self.scratch.mtp_last_streams.ptr(),
                            &[draft_tok],
                            self.pos,
                        )?;
                        self.pos += 2;
                        if !push_token(draft_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                            break;
                        }
                        let t2 = sample_shared_gumbel(&logits2[v..2 * v], self.pos as u64, scfg);
                        next_tok = t2;
                        if !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                            break;
                        }
                        continue;
                    } else {
                        self.restore_recurrent_state(&snap)?;
                        if let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind {
                if !pw.elastic_pending_refill.is_empty() {
                    pw.flush_pending_refill(&self.gpu.dma, 32)?;
                }
            }
            self.forward_target(&[next_tok], self.pos, false)?;
                        self.pos += 1;
                        next_tok = t1;
                        if !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                            break;
                        }
                        continue;
                    }
                }
            }

            if let Qwen4WeightsKind::PackOfPups(pw) = &mut self.weights.kind {
                if !pw.elastic_pending_refill.is_empty() {
                    pw.flush_pending_refill(&self.gpu.dma, 32)?;
                }
            }
            self.forward_target(&[next_tok], self.pos, false)?;
            self.pos += 1;
            let logits = self.download_logits(1)?;
            next_tok = sample_shared_gumbel(&logits, self.pos as u64, scfg);
            if !push_token(next_tok, &mut emitted, &mut out_text, &mut finish, on_token)? {
                break;
            }
        }

        let decode_secs = t_decode.elapsed().as_secs_f64();
        let decode_tokens = emitted.len();
        Ok(GenerationSummary {
            tokens: emitted,
            text: out_text,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: 0,
            decode_tokens,
            prefill_secs,
            decode_secs,
            used_spec: use_mtp,
            finish,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32_scalar;

    #[test]
    fn cpu_nvfp4_routed_expert_swiglu_matches_scalar_reference() {
        let lay = Qwen4ExpertLayout {
            gate_codes: 0,
            gate_scales: 32 * 32,
            up_codes: 32 * 32 + 32 * 4,
            up_scales: 2 * (32 * 32) + 32 * 4,
            down_codes: 2 * (32 * 32 + 32 * 4),
            down_scales: 2 * (32 * 32 + 32 * 4) + 64 * 16,
            total_bytes: 2 * (32 * 32 + 32 * 4) + 64 * 16 + 64 * 2,
            h_dim: 64,
            i_dim: 32,
        };
        let mut rec = vec![0u8; lay.total_bytes];
        for (idx, b) in rec.iter_mut().enumerate() {
            *b = ((idx * 37 + 13) % 0x60 + 0x10) as u8;
        }
        let x: Vec<f32> = (0..64i32).map(|k| ((k % 11) - 5) as f32 * 0.25).collect();
        let mut fast = vec![0.0f32; 64];
        eval_cpu_nvfp4_expert_f32(&x, &rec, &lay, 0.125, 0.25, 0.5, 0.35, &mut fast);

        let mut g = vec![0.0f32; 32];
        let mut u = vec![0.0f32; 32];
        nvfp4_matmul_f32_scalar(
            &x,
            &rec[lay.gate_codes..lay.gate_scales],
            &rec[lay.gate_scales..lay.up_codes],
            0.125,
            1,
            32,
            64,
            &mut g,
        );
        nvfp4_matmul_f32_scalar(
            &x,
            &rec[lay.up_codes..lay.up_scales],
            &rec[lay.up_scales..lay.down_codes],
            0.25,
            1,
            32,
            64,
            &mut u,
        );
        for idx in 0..32 {
            g[idx] = silu_f32(g[idx]) * u[idx];
        }
        let mut d = vec![0.0f32; 64];
        nvfp4_matmul_f32_scalar(
            &g,
            &rec[lay.down_codes..lay.down_scales],
            &rec[lay.down_scales..lay.total_bytes],
            0.5,
            1,
            64,
            32,
            &mut d,
        );
        for idx in 0..64 {
            let expected = 0.35 * d[idx];
            assert!((fast[idx] - expected).abs() <= 1e-4 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn qwen4_router_softmax_topk8_renorm_reference() {
        let mut logits = vec![0.0f32; 256];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin();
        }
        logits[5] = 4.0;
        logits[9] = 4.0;

        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut probs: Vec<(usize, f32)> = exps.iter().enumerate().map(|(i, &e)| (i, e / sum)).collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        probs.truncate(8);
        assert_eq!(probs[0].0, 5);
        assert_eq!(probs[1].0, 9);
        let wsum: f32 = probs.iter().map(|p| p.1).sum();
        let renorm: Vec<f32> = probs.iter().map(|p| p.1 / wsum).collect();
        assert!((renorm.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn real_qwen4_config_and_tokenizer_compat_load() {
        let model_dir = Path::new("/home/ilyaas/models/Qwen4-35B-A3B-NVFP4");
        if !model_dir.join("config.json").exists() {
            return;
        }
        let cfg = Qwen4Config::load(model_dir).unwrap();
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.ple_layer_idx(), Some(1));
        assert_eq!(cfg.vocab_size, 248_320);

        let tok_path = resolve_qwen4_tokenizer_path(model_dir);
        assert!(tok_path.exists(), "missing resolved tokenizer at {tok_path:?}");
        let tok = HfBpe::from_file(
            &tok_path,
            HfChatDialect::ChatMlThink,
            vec![qwen4_token_ids::IM_END, qwen4_token_ids::ENDOFTEXT],
        )
        .unwrap();
        let ids = tok.encode("What is 17 * 29?");
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids, true).unwrap();
        assert_eq!(decoded, "What is 17 * 29?");
    }
}
