//! Muse-Glimmer-1.5-30B-NVFP4 + DFlash2 RTX 5070 (`sm_120a`) 100%-MFU inference runner.
//!
//! Features:
//! - Automatic 2-tier VRAM + Pinned DDR5 placement respecting 1 GiB VRAM / 4 GiB RAM floors
//! - Double-buffered single-DMA PCIe Gen5 x16 layer streaming overlapped with GPU compute
//! - Full-layer 4-matrix simultaneous PCIe + 22-core VEX-AVX2 CPU split (`qkvg` gate, `o_proj`, `gate_up`, `down`)
//! - 5-stage 472-540+ TF Blackwell `OMMA.SF` W4A4 2D-TMA prefill (`qkvg` + `o_proj` + `FFN`) with dynamic per-row scales
//! - Full-rate 254-286 TF GeForce SM120 `QMMA.SF` FP8 FlashAttention-2 prefill (and W4A8 fallback)
//! - Bit-exact `0 ULP` column-stable PTX 9.2 W4A16 decode & verify (`M <= 32`)
//! - Native VRAM-resident CUDA-graphed DFlash2 drafter + Adaptive Confidence-Gated 2-Step Chaining + Zero-Cost PLD Suffix Extension

use crate::config::{DFlash2Config, MuseConfig};
use crate::cpu_fsplit::CpuFSplitPool;
use crate::mfu_kernels::MuseMfuKernels;
use crate::pld::PldIndex;
use crate::puli::{embed_rows_puli_cpu_bf16, is_loyal_puli_dir, PuliState, PuliWeights, DEFAULT_PULI_DFLASH2_NAME};
use crate::puli_runner::PULI_PREFILL_CHUNK;
use crate::weights::{CpuFSplitLayout, DFlash2Weights, LayerSlabLayout, MuseWeights};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{CaptureMode, CUtensorMap, DeviceBuf, Event, GraphExec, PinnedBuf};
use nemochonk_kernels::{AttnSm120Kernels, Bf16GemmKernels, GpuContext, Nvfp4Sm120Kernels};
use nemochonk_runtime::{
    gumbel::{sample_shared_gumbel, SampleConfig},
    EResult, GenFinish, GenOptions, GeneratedToken, GenerationSummary, InferenceAffinity,
    ModelRunner,
};
use nemochonk_tokenizer::{muse_token_ids, HfBpe, HfChatDialect, Tokenizer};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct DFlash2GraphParams {
    frontier: i32,
    ctx_end: i32,
    anchor_id: u32,
    temperature: f32,
    seed: u64,
}

pub(crate) const SWA_RING_CAP: usize = 2079; // sliding_window (2048) + max_verify (32) - 1 => zero rollback!
const DFLASH_RING_CAP: usize = 2048;
const DFLASH_MAX_W: usize = 16; // 1 anchor + up to 15 draft columns per DFlash2 call
const MAX_CPU_SPLIT_COLS: usize = 18; // M <= 18 uses zero-copy CPU+PCIe split; M > 18 streams full GPU Tensor Cores (~165ms vs 270ms!)
pub(crate) const MAX_VERIFY_COLS: usize = 32; // supports 1-step (16) and 2-step chained/PLD burst verify (up to 32)
const PREFILL_CHUNK_EXACT: usize = 512;
const PREFILL_CHUNK_W4A4: usize = 2048; // 16 tile rows = 2x fewer launches, 2x less W DRAM, 2x less tail wave!
const PREFILL_SUPER_CHUNK: usize = 4096;
pub(crate) const GQA_DECODE_SPLITS: usize = 32;
const MID_SCALES_OFFSET: u64 = 24 * 1024 * 1024; // inside scratch.gate_up (39 MiB): [0..24MiB)=mid_codes (20.4MiB @ 2048), [24MiB..)=mid_scales (2.56MiB)

#[derive(Debug, Clone)]
pub struct MuseRunnerConfig {
    pub model_dir: PathBuf,
    pub draft_dir: Option<PathBuf>,
    pub ctx: usize,
    pub use_dflash2: bool,
    pub draft_k: usize,
    /// Explicit 2nd-step chained DFlash2 draft count (`0` = auto/adaptive; `8..=15` -> always chain `M <= 32`).
    pub draft_chain_k2: usize,
    pub vram_layers_override: Option<usize>,
    pub use_w4a4_prefill: bool,
    pub use_w4a4_attn_prefill: bool,
    /// Separate toggle for `o_proj` W4A4 TMA vs W4A8/W4A16 (defaults to `use_w4a4_attn_prefill`).
    pub use_w4a4_o_prefill: bool,
    /// Optional 254 TF `QMMA.SF` W4A8 FP8 fallback for `qkvg` / `o_proj` prefill.
    pub use_w4a8_attn_prefill: bool,
    /// Full-rate 254 TF `QMMA.SF` FP8 FlashAttention-2 prefill (gated on `use_w4a4_prefill`).
    pub use_fp8_attn_prefill: bool,
    /// Number of `self_attn.gate_proj` rows (`<= 4096`, multiple of 128) split to host DDR5 CPU on RAM layers.
    pub cpu_gate_split: usize,
    /// Number of `self_attn.o_proj` rows (`< 6656`, multiple of 128) split to host DDR5 CPU on RAM layers.
    pub cpu_o_split: usize,
    /// Number of intermediate MLP channels (`F_cpu`, multiple of 128) kept in host DDR5
    /// and executed on 22-core VEX-AVX2 CPU in parallel with PCIe H2D during decode/verify.
    pub cpu_f_split: usize,
    /// Adaptive confidence-gated 2-step DFlash2 chaining (`M = 16 -> 31` when step 1 is confident).
    pub adaptive_chain: bool,
    /// Zero-cost 4-gram/3-gram PLD suffix extension of DFlash2 drafts up to `M = 31`.
    pub use_pld_suffix: bool,
    /// Maximum `M` (inclusive) that uses simultaneous CPU+PCIe split instead of streaming the CPU slab to GPU.
    /// Override via `MUSE_CPU_SPLIT_MAX_M` (default `18`).
    pub max_cpu_split_cols: usize,
}

impl MuseRunnerConfig {
    pub fn from_dir(model_dir: impl AsRef<Path>, ctx: usize, use_dflash2: bool) -> Self {
        let model_dir = model_dir.as_ref().to_path_buf();
        let auto_draft = {
            let mut s = model_dir.as_os_str().to_os_string();
            s.push("-assistant");
            let p = PathBuf::from(s);
            if p.join("config.json").exists() {
                Some(p)
            } else if is_loyal_puli_dir(&model_dir) {
                std::env::var_os("NEMOCHONK_PULI_DFLASH2_DIR")
                    .map(PathBuf::from)
                    .filter(|cand| cand.join("config.json").exists())
                    .or_else(|| {
                        model_dir
                            .parent()
                            .map(|parent| parent.join(DEFAULT_PULI_DFLASH2_NAME))
                            .filter(|cand| cand.join("config.json").exists())
                    })
            } else {
                None
            }
        };
        let env_bool = |name: &str, default: bool| -> bool {
            std::env::var(name)
                .ok()
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(default)
        };
        let use_w4a4_attn_prefill = env_bool("MUSE_W4A4_ATTN", true);
        let use_w4a4_o_prefill = env_bool("MUSE_W4A4_O", use_w4a4_attn_prefill);
        let use_w4a8_attn_prefill = env_bool("MUSE_W4A8_ATTN", true);
        let use_fp8_attn_prefill = env_bool("MUSE_FP8_ATTN", true);
        let vram_layers_override = std::env::var("MUSE_VRAM_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        // Optimal swept split: 0 qkvg/o split overhead on prefill & decode, 1 barrier/layer,
        // 69.0 MB CPU / 203.2 MB PCIe matched to Arrow Lake VEX-AVX2 + RTX 5070 Gen5 x16!
        let (mut cpu_gate_split, mut cpu_o_split, mut cpu_f_split) = (0usize, 0usize, 6144usize);
        if let Ok(spec) = std::env::var("MUSE_CPU_SPLIT") {
            let parts: Vec<usize> = spec.split(',').filter_map(|p| p.trim().parse().ok()).collect();
            if parts.len() == 3 {
                cpu_gate_split = parts[0];
                cpu_o_split = parts[1];
                cpu_f_split = parts[2];
            }
        }
        let max_cpu_split_cols = std::env::var("MUSE_CPU_SPLIT_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(0, MAX_VERIFY_COLS))
            .unwrap_or(MAX_CPU_SPLIT_COLS);
        MuseRunnerConfig {
            model_dir,
            draft_dir: auto_draft,
            ctx,
            use_dflash2,
            draft_k: 15,
            draft_chain_k2: 0,
            vram_layers_override,
            use_w4a4_prefill: true,
            use_w4a4_attn_prefill,
            use_w4a4_o_prefill,
            use_w4a8_attn_prefill,
            use_fp8_attn_prefill,
            cpu_gate_split,
            cpu_o_split,
            cpu_f_split,
            adaptive_chain: true,
            use_pld_suffix: true,
            max_cpu_split_cols,
        }
    }
}

/// CPU lookup of `ids` from host-resident NVFP4 `embed_tokens`, decoding to BF16
/// with optional unweighted FP32 RMSNorm (`eps = 1e-5` for target, `normalize = false` for DFlash2).
fn embed_rows_cpu_bf16(
    ids: &[u32],
    codes: &[u8],
    scales: &[u8],
    scale2: f32,
    dim: usize,
    normalize: bool,
    eps: f32,
    out_bf16: &mut [u16],
) {
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let e4m3 = &*E4M3_LUT;
    let row_c = dim / 2;
    let row_s = dim / 16;

    let decode_slice = |slice_ids: &[u32], out_slice: &mut [u16]| {
        let mut tmp = vec![0.0f32; dim];
        for (r_idx, &tok_id) in slice_ids.iter().enumerate() {
            let tid = tok_id as usize;
            let rc = &codes[tid * row_c..(tid + 1) * row_c];
            let rs = &scales[tid * row_s..(tid + 1) * row_s];
            let mut sq = 0.0f64;
            for g in 0..row_s {
                let sc = e4m3[rs[g] as usize] * scale2;
                let cb = &rc[g * 8..(g + 1) * 8];
                let base = g * 16;
                for j in 0..8 {
                    let b = cb[j];
                    let v0 = E2M1[(b & 0x0F) as usize] * sc;
                    let v1 = E2M1[(b >> 4) as usize] * sc;
                    tmp[base + 2 * j] = v0;
                    tmp[base + 2 * j + 1] = v1;
                    if normalize {
                        sq += (v0 as f64) * (v0 as f64) + (v1 as f64) * (v1 as f64);
                    }
                }
            }
            let inv = if normalize {
                (1.0 / ((sq / dim as f64) + eps as f64).sqrt()) as f32
            } else {
                1.0f32
            };
            let dst = &mut out_slice[r_idx * dim..(r_idx + 1) * dim];
            for (o, &v) in dst.iter_mut().zip(tmp.iter()) {
                *o = f32_to_bf16_rn(v * inv);
            }
        }
    };

    // Parallelize across up to 16 threads for prefill (> 128 tokens) -> cuts 8K embed 45ms -> 3ms!
    if ids.len() >= 128 {
        let n_threads = 16usize.min(ids.len() / 64).max(2);
        let chunk = ids.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem_out = out_bf16;
            for id_chunk in ids.chunks(chunk) {
                let (dst, rest) = rem_out.split_at_mut(id_chunk.len() * dim);
                rem_out = rest;
                s.spawn(move || decode_slice(id_chunk, dst));
            }
        });
    } else {
        decode_slice(ids, out_bf16);
    }
}

static E4M3_LUT: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for code in 0u16..256 {
        let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        let val = if exp == 15 && mant == 7 {
            0.0f32
        } else if exp == 0 {
            (mant as f32) * 2.0f32.powi(-9)
        } else {
            (1.0f32 + (mant as f32) * 0.125f32) * 2.0f32.powi((exp as i32) - 7)
        };
        lut[code as usize] = sign * val;
    }
    lut
});

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(crate) struct KvCache {
    /// 39 sliding layers: each `[2079, 2, 128]` BF16 for K and V.
    pub(crate) swa_k: Vec<DeviceBuf>,
    pub(crate) swa_v: Vec<DeviceBuf>,
    /// 13 full layers: each `[max_ctx, 2, 128]` BF16 for K and V.
    pub(crate) full_k: Vec<DeviceBuf>,
    pub(crate) full_v: Vec<DeviceBuf>,
    /// Map layer index `0..52` -> index into `swa_*` or `full_*`.
    pub(crate) slot_idx: Vec<usize>,
}

impl KvCache {
    fn empty() -> Self {
        KvCache {
            swa_k: Vec::new(),
            swa_v: Vec::new(),
            full_k: Vec::new(),
            full_v: Vec::new(),
            slot_idx: Vec::new(),
        }
    }

    fn alloc(cfg: &MuseConfig, max_ctx: usize) -> EResult<Self> {
        let kv_width = cfg.num_kv_heads * cfg.head_dim * 2;
        let mut swa_k = Vec::new();
        let mut swa_v = Vec::new();
        let mut full_k = Vec::new();
        let mut full_v = Vec::new();
        let mut slot_idx = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            if cfg.is_sliding[l] {
                slot_idx.push(swa_k.len());
                swa_k.push(DeviceBuf::alloc(SWA_RING_CAP * kv_width)?);
                swa_v.push(DeviceBuf::alloc(SWA_RING_CAP * kv_width)?);
            } else {
                slot_idx.push(full_k.len());
                full_k.push(DeviceBuf::alloc(max_ctx * kv_width)?);
                full_v.push(DeviceBuf::alloc(max_ctx * kv_width)?);
            }
        }
        Ok(KvCache {
            swa_k,
            swa_v,
            full_k,
            full_v,
            slot_idx,
        })
    }
}

pub(crate) struct DFlash2State {
    weights: DFlash2Weights,
    pub(crate) ctx_k: Vec<DeviceBuf>,
    pub(crate) ctx_v: Vec<DeviceBuf>,
    pub(crate) pending_taps: DeviceBuf,
    pub(crate) prefill_taps: DeviceBuf,
    pub(crate) ctx_fused: DeviceBuf,
    ctx_kv_tmp: DeviceBuf,
    pub(crate) blk_x: DeviceBuf,
    blk_x_mask: DeviceBuf,
    pub(crate) blk_norm: DeviceBuf,
    blk_conv_d: DeviceBuf,
    blk_conv_y: DeviceBuf,
    blk_qkv: DeviceBuf,
    blk_q: DeviceBuf,
    blk_k: DeviceBuf,
    blk_v: DeviceBuf,
    blk_attn: DeviceBuf,
    blk_sub: DeviceBuf,
    blk_gu: DeviceBuf,
    blk_mid: DeviceBuf,
    pub(crate) raw_logits: DeviceBuf,
    pub(crate) cand_ids: DeviceBuf,
    cand_vals: DeviceBuf,
    sel_g: DeviceBuf,
    out_drafts: DeviceBuf,
    out_conf: DeviceBuf,
    graph_params: DeviceBuf,
    anchor_emb_pin: PinnedBuf,
    params_pin: PinnedBuf,
    out_drafts_pin: PinnedBuf,
    out_conf_pin: PinnedBuf,
    mask_uploaded: bool,
    graphs: HashMap<usize, GraphExec>,
}

impl DFlash2State {
    fn new(weights: DFlash2Weights, vocab_padded: usize) -> EResult<Self> {
        let c = &weights.cfg;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let kv_w = c.num_kv_heads * c.head_dim * 2;
        let mut ctx_k = Vec::with_capacity(c.num_layers);
        let mut ctx_v = Vec::with_capacity(c.num_layers);
        for _ in 0..c.num_layers {
            ctx_k.push(DeviceBuf::alloc(DFLASH_RING_CAP * kv_w)?);
            ctx_v.push(DeviceBuf::alloc(DFLASH_RING_CAP * kv_w)?);
        }
        let w = MAX_VERIFY_COLS;
        let dw = DFLASH_MAX_W;
        Ok(DFlash2State {
            pending_taps: DeviceBuf::alloc(w * c.target_layer_ids.len() * h * 2)?,
            prefill_taps: DeviceBuf::alloc(c.target_layer_ids.len() * DFLASH_RING_CAP * h * 2)?,
            ctx_fused: DeviceBuf::alloc(w * h * 2)?,
            ctx_kv_tmp: DeviceBuf::alloc(w * 2 * c.num_kv_heads * c.head_dim * 2)?,
            blk_x: DeviceBuf::alloc(dw * h * 2)?,
            blk_x_mask: DeviceBuf::alloc(dw * h * 2)?,
            blk_norm: DeviceBuf::alloc(dw * h * 2)?,
            blk_conv_d: DeviceBuf::alloc(dw * 4 * (h / c.conv_group_size) * 2)?,
            blk_conv_y: DeviceBuf::alloc(dw * h * 2)?,
            blk_qkv: DeviceBuf::alloc(dw * (c.num_q_heads + 2 * c.num_kv_heads) * c.head_dim * 2)?,
            blk_q: DeviceBuf::alloc(dw * c.num_q_heads * c.head_dim * 2)?,
            blk_k: DeviceBuf::alloc(dw * c.num_kv_heads * c.head_dim * 2)?,
            blk_v: DeviceBuf::alloc(dw * c.num_kv_heads * c.head_dim * 2)?,
            blk_attn: DeviceBuf::alloc(dw * c.num_q_heads * c.head_dim * 2)?,
            blk_sub: DeviceBuf::alloc(w * h * 2)?,
            blk_gu: DeviceBuf::alloc(dw * 2 * f * 2)?,
            blk_mid: DeviceBuf::alloc(dw * f * 2)?,
            raw_logits: DeviceBuf::alloc(dw * vocab_padded * 2)?,
            cand_ids: DeviceBuf::alloc(dw * 16 * 4)?,
            cand_vals: DeviceBuf::alloc(dw * 16 * 4)?,
            sel_g: DeviceBuf::alloc(dw * c.selector_rank * 2)?,
            out_drafts: DeviceBuf::alloc(dw * 4)?,
            out_conf: DeviceBuf::alloc(64)?,
            graph_params: DeviceBuf::alloc(64)?,
            anchor_emb_pin: PinnedBuf::alloc(h * 2)?,
            params_pin: PinnedBuf::alloc(64)?,
            out_drafts_pin: PinnedBuf::alloc(dw * 4)?,
            out_conf_pin: PinnedBuf::alloc(64)?,
            mask_uploaded: false,
            graphs: HashMap::new(),
            weights,
            ctx_k,
            ctx_v,
        })
    }
}

struct Scratch {
    x_resid: DeviceBuf,
    x_group: DeviceBuf,
    x_norm: DeviceBuf,
    qkvg: DeviceBuf,
    q_prep: DeviceBuf,
    attn_out: DeviceBuf,
    sub_out: DeviceBuf,
    gate_up: DeviceBuf,
    ffn_mid: DeviceBuf,
    a_codes: DeviceBuf,
    a_scales: DeviceBuf,
    row_scales: DeviceBuf,
    part_out: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    k_fp8_ws: DeviceBuf,
    v_fp8_ws: DeviceBuf,
    k_scale_ws: DeviceBuf,
    v_scale_ws: DeviceBuf,
    logits_f32: DeviceBuf,
    argmax_ids: DeviceBuf,
    stage_layers: [DeviceBuf; 2],
    stage_cpu_gpu: Option<[DeviceBuf; 2]>,
    cpu_z_dev: DeviceBuf,
    h2_pin: PinnedBuf,
    z_gate_pin: [PinnedBuf; 2],
    z_o_pin: [PinnedBuf; 2],
    z_mlp_pin: [PinnedBuf; 2],
    h2_ready: Event,
    h2_d2h_done: Event,
    a_map_h: CUtensorMap,
    a_map_o: CUtensorMap,
    mid_map_f: CUtensorMap,
    mid_map_f_gpu: CUtensorMap,
    mid_map_f_cpu: Option<CUtensorMap>,
    stage_qkvg_maps: [CUtensorMap; 2],
    stage_o_maps: [CUtensorMap; 2],
    stage_gu_maps: [CUtensorMap; 2],
    stage_dn_maps: [CUtensorMap; 2],
    stage_cpu_gate_map: Option<[CUtensorMap; 2]>,
    stage_cpu_o_map: Option<[CUtensorMap; 2]>,
    stage_cpu_gu_map: Option<[CUtensorMap; 2]>,
    stage_cpu_dn_map: Option<[CUtensorMap; 2]>,
    vram_qkvg_maps: Vec<CUtensorMap>,
    vram_o_maps: Vec<CUtensorMap>,
    vram_gu_maps: Vec<CUtensorMap>,
    vram_dn_maps: Vec<CUtensorMap>,
}

impl Scratch {
    fn alloc(
        weights: &MuseWeights,
        max_w4a4_chunk: usize,
        super_chunk: usize,
        max_ctx: usize,
    ) -> EResult<Self> {
        let c = &weights.cfg;
        let l = &weights.layout;
        let rl = &weights.ram_layout;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_dim = c.num_q_heads * c.head_dim;
        let fp8_cap = max_ctx.max(SWA_RING_CAP);
        let m_pad = max_w4a4_chunk.next_multiple_of(128);

        let gate_up = DeviceBuf::alloc(PREFILL_CHUNK_EXACT * l.gu_n * 2)?;
        // a_codes only holds H-dim activations (fused SwiGLU writes F-dim into gate_up!)
        let a_codes = DeviceBuf::alloc(m_pad * (h / 2))?;
        let a_scales = DeviceBuf::alloc(m_pad * (h / 16))?;
        let row_scales = DeviceBuf::alloc(m_pad * 4)?;
        let a_map_h = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, h)?;
        let a_map_o = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, l.o_k)?;
        let mid_map_f = Nvfp4Sm120Kernels::encode_tma_map(gate_up.ptr(), m_pad, f)?;
        let mid_map_f_gpu = Nvfp4Sm120Kernels::encode_tma_map(gate_up.ptr(), m_pad, rl.f_dim)?;

        let stage0 = DeviceBuf::alloc(rl.total_bytes)?;
        let stage1 = DeviceBuf::alloc(rl.total_bytes)?;
        let stage_qkvg_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.qkvg_codes as u64, rl.qkvg_n, h)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.qkvg_codes as u64, rl.qkvg_n, h)?,
        ];
        let stage_o_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.o_codes as u64, rl.o_n, rl.o_k)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.o_codes as u64, rl.o_n, rl.o_k)?,
        ];
        let stage_gu_maps = [
            MuseMfuKernels::encode_tma_map_64(stage0.ptr() + rl.gu_codes as u64, rl.gu_n, h)?,
            MuseMfuKernels::encode_tma_map_64(stage1.ptr() + rl.gu_codes as u64, rl.gu_n, h)?,
        ];
        let stage_dn_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.down_codes as u64, h, rl.f_dim)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.down_codes as u64, h, rl.f_dim)?,
        ];

        let (
            stage_cpu_gpu,
            stage_cpu_gate_map,
            stage_cpu_o_map,
            stage_cpu_gu_map,
            stage_cpu_dn_map,
            mid_map_f_cpu,
        ) = if let Some(cl) = &weights.cpu_layout {
            let b0 = DeviceBuf::alloc(cl.total_bytes)?;
            let b1 = DeviceBuf::alloc(cl.total_bytes)?;
            let gate_m = if cl.gate_cpu > 0 {
                Some([
                    Nvfp4Sm120Kernels::encode_tma_map(
                        b0.ptr() + cl.gate_codes as u64,
                        cl.gate_cpu,
                        h,
                    )?,
                    Nvfp4Sm120Kernels::encode_tma_map(
                        b1.ptr() + cl.gate_codes as u64,
                        cl.gate_cpu,
                        h,
                    )?,
                ])
            } else {
                None
            };
            let o_m = if cl.o_cpu > 0 {
                Some([
                    Nvfp4Sm120Kernels::encode_tma_map(
                        b0.ptr() + cl.o_codes as u64,
                        cl.o_cpu,
                        rl.o_k,
                    )?,
                    Nvfp4Sm120Kernels::encode_tma_map(
                        b1.ptr() + cl.o_codes as u64,
                        cl.o_cpu,
                        rl.o_k,
                    )?,
                ])
            } else {
                None
            };
            let (gu_m, dn_m, af_m) = if cl.f_cpu > 0 {
                let gu = [
                    MuseMfuKernels::encode_tma_map_64(b0.ptr() + cl.gu_codes as u64, cl.gu_n, h)?,
                    MuseMfuKernels::encode_tma_map_64(b1.ptr() + cl.gu_codes as u64, cl.gu_n, h)?,
                ];
                let dn = [
                    Nvfp4Sm120Kernels::encode_tma_map(
                        b0.ptr() + cl.down_codes as u64,
                        h,
                        cl.f_cpu,
                    )?,
                    Nvfp4Sm120Kernels::encode_tma_map(
                        b1.ptr() + cl.down_codes as u64,
                        h,
                        cl.f_cpu,
                    )?,
                ];
                let af = Nvfp4Sm120Kernels::encode_tma_map(gate_up.ptr(), m_pad, cl.f_cpu)?;
                (Some(gu), Some(dn), Some(af))
            } else {
                (None, None, None)
            };
            (Some([b0, b1]), gate_m, o_m, gu_m, dn_m, af_m)
        } else {
            (None, None, None, None, None, None)
        };

        let mut vram_qkvg_maps = Vec::with_capacity(weights.vram_layers);
        let mut vram_o_maps = Vec::with_capacity(weights.vram_layers);
        let mut vram_gu_maps = Vec::with_capacity(weights.vram_layers);
        let mut vram_dn_maps = Vec::with_capacity(weights.vram_layers);
        for buf in &weights.vram_layer_bufs {
            vram_qkvg_maps.push(Nvfp4Sm120Kernels::encode_tma_map(
                buf.ptr() + l.qkvg_codes as u64,
                l.qkvg_n,
                h,
            )?);
            vram_o_maps.push(Nvfp4Sm120Kernels::encode_tma_map(
                buf.ptr() + l.o_codes as u64,
                h,
                l.o_k,
            )?);
            vram_gu_maps.push(MuseMfuKernels::encode_tma_map_64(
                buf.ptr() + l.gu_codes as u64,
                l.gu_n,
                h,
            )?);
            vram_dn_maps.push(Nvfp4Sm120Kernels::encode_tma_map(
                buf.ptr() + l.down_codes as u64,
                h,
                f,
            )?);
        }

        Ok(Scratch {
            x_resid: DeviceBuf::alloc(PREFILL_CHUNK_EXACT * h * 2)?,
            x_group: DeviceBuf::alloc(super_chunk * h * 2)?,
            x_norm: DeviceBuf::alloc(PREFILL_CHUNK_EXACT * h * 2)?,
            qkvg: DeviceBuf::alloc(max_w4a4_chunk * l.qkvg_n * 2)?,
            q_prep: DeviceBuf::alloc(max_w4a4_chunk * l.o_k * 2)?,
            attn_out: DeviceBuf::alloc(max_w4a4_chunk * l.o_k * 2)?,
            sub_out: DeviceBuf::alloc(max_w4a4_chunk * h * 2)?,
            gate_up,
            ffn_mid: DeviceBuf::alloc(PREFILL_CHUNK_EXACT * f * 2)?,
            a_codes,
            a_scales,
            row_scales,
            part_out: DeviceBuf::alloc(
                MAX_VERIFY_COLS * c.num_q_heads * GQA_DECODE_SPLITS * c.head_dim * 4,
            )?,
            part_m: DeviceBuf::alloc(MAX_VERIFY_COLS * c.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            part_l: DeviceBuf::alloc(MAX_VERIFY_COLS * c.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            k_fp8_ws: DeviceBuf::alloc(fp8_cap * c.num_kv_heads * c.head_dim)?,
            v_fp8_ws: DeviceBuf::alloc(fp8_cap * c.num_kv_heads * c.head_dim)?,
            k_scale_ws: DeviceBuf::alloc(fp8_cap * c.num_kv_heads * 4)?,
            v_scale_ws: DeviceBuf::alloc(fp8_cap * c.num_kv_heads * 4)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_COLS * c.vocab_size * 4)?,
            argmax_ids: DeviceBuf::alloc(MAX_VERIFY_COLS * 4)?,
            stage_layers: [stage0, stage1],
            stage_cpu_gpu,
            cpu_z_dev: DeviceBuf::alloc(PREFILL_CHUNK_EXACT * h * 2)?,
            h2_pin: PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            z_gate_pin: [
                PinnedBuf::alloc(MAX_VERIFY_COLS * q_dim * 2)?,
                PinnedBuf::alloc(MAX_VERIFY_COLS * q_dim * 2)?,
            ],
            z_o_pin: [
                PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
                PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            ],
            z_mlp_pin: [
                PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
                PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            ],
            h2_ready: Event::new()?,
            h2_d2h_done: Event::new()?,
            a_map_h,
            a_map_o,
            mid_map_f,
            mid_map_f_gpu,
            mid_map_f_cpu,
            stage_qkvg_maps,
            stage_o_maps,
            stage_gu_maps,
            stage_dn_maps,
            stage_cpu_gate_map,
            stage_cpu_o_map,
            stage_cpu_gu_map,
            stage_cpu_dn_map,
            vram_qkvg_maps,
            vram_o_maps,
            vram_gu_maps,
            vram_dn_maps,
        })
    }
}

/// Per-stage wall/GPU breakdown for Muse-Glimmer hillclimbing.
#[derive(Debug, Clone, Default)]
pub struct MuseStageProfile {
    pub enabled: bool,
    pub qkvg_o_ms: f64,
    pub attn_ms: f64,
    pub ffn_ms: f64,
    pub norm_other_ms: f64,
    pub dma_wait_ms: f64,
    pub lm_head_ms: f64,
    pub draft_ms: f64,
    pub materialize_ms: f64,
    pub verify_ms: f64,
    pub cpu_fsplit_ms: f64,
    pub draft_calls: u64,
    pub chain2_triggers: u64,
    pub pld_ext_tokens: u64,
}

impl MuseStageProfile {
    pub fn reset(&mut self) {
        let en = self.enabled;
        *self = Self::default();
        self.enabled = en;
    }
}

pub struct MuseRunner {
    pub cfg: MuseConfig,
    pub runner_cfg: MuseRunnerConfig,
    pub tokenizer: Arc<HfBpe>,
    pub weights: Option<MuseWeights>,
    pub puli: Option<PuliState>,
    pub(crate) kv: KvCache,
    scratch: Option<Scratch>,
    pub(crate) dflash: Option<DFlash2State>,
    cpu_pool: Option<CpuFSplitPool>,
    nvfp4: Nvfp4Sm120Kernels,
    pub(crate) attn: AttnSm120Kernels,
    pub(crate) bf16: Bf16GemmKernels,
    pub(crate) mfu: MuseMfuKernels,
    pub(crate) gpu: GpuContext,
    model_id: String,
    pub(crate) pos: usize,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_rounds: u64,
    pub stage_profile: MuseStageProfile,
}

unsafe impl Send for MuseRunner {}

impl MuseRunner {
    pub fn new(runner_cfg: MuseRunnerConfig) -> EResult<Self> {
        let gpu = GpuContext::new()?;
        let cfg = MuseConfig::load(&runner_cfg.model_dir)?;
        let tok = Arc::new(HfBpe::from_file(
            runner_cfg.model_dir.join("tokenizer.json"),
            HfChatDialect::MuseGlimmer,
            vec![muse_token_ids::END_OF_TEXT, muse_token_ids::EOT],
        )?);

        let nvfp4 = Nvfp4Sm120Kernels::load()?;
        let attn = AttnSm120Kernels::load()?;
        let bf16 = Bf16GemmKernels::load()?;
        let mfu = MuseMfuKernels::load()?;

        let dflash = if runner_cfg.use_dflash2 {
            if let Some(ddir) = &runner_cfg.draft_dir {
                let dcfg = DFlash2Config::load(ddir)?;
                let dw = DFlash2Weights::load(ddir, &dcfg)?;
                Some(DFlash2State::new(dw, cfg.vocab_padded)?)
            } else {
                None
            }
        } else {
            None
        };

        let is_puli = is_loyal_puli_dir(&runner_cfg.model_dir);
        let kv = if is_puli {
            KvCache::empty()
        } else {
            KvCache::alloc(&cfg, runner_cfg.ctx)?
        };
        let model_id = runner_cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Muse-Glimmer-1.5-30B-NVFP4")
            .to_string();

        if is_puli {
            let pw = PuliWeights::load(&runner_cfg.model_dir, &cfg)?;
            let puli = PuliState::alloc(
                pw,
                &cfg,
                PULI_PREFILL_CHUNK,
                runner_cfg.ctx,
                MAX_VERIFY_COLS,
                GQA_DECODE_SPLITS,
                SWA_RING_CAP,
            )?;
            return Ok(MuseRunner {
                cfg,
                runner_cfg,
                tokenizer: tok,
                weights: None,
                puli: Some(puli),
                kv,
                scratch: None,
                dflash,
                cpu_pool: None,
                nvfp4,
                attn,
                bf16,
                mfu,
                gpu,
                model_id,
                pos: 0,
                total_drafts: 0,
                total_accepted: 0,
                total_rounds: 0,
                stage_profile: MuseStageProfile::default(),
            });
        }

        let layout = LayerSlabLayout::for_config(&cfg);
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let gate_cpu = ((runner_cfg.cpu_gate_split / 128) * 128).min(q_dim);
        let o_cpu = ((runner_cfg.cpu_o_split / 128) * 128).min(cfg.hidden_size - 128);
        let f_cpu = ((runner_cfg.cpu_f_split / 128) * 128).min(cfg.intermediate_size - 128);
        let ram_layout = LayerSlabLayout::for_config_split(&cfg, gate_cpu, o_cpu, f_cpu);
        let cpu_stage_bytes = if gate_cpu > 0 || o_cpu > 0 || f_cpu > 0 {
            2 * CpuFSplitLayout::for_config_split(&cfg, gate_cpu, o_cpu, f_cpu).total_bytes
        } else {
            0
        };

        let super_chunk = PREFILL_SUPER_CHUNK.min(runner_cfg.ctx.max(PREFILL_CHUNK_W4A4));
        let fp8_cap = runner_cfg.ctx.max(SWA_RING_CAP);
        let fp8_ws_bytes = fp8_cap * cfg.num_kv_heads * (2 * cfg.head_dim + 8);
        let lm_head_bytes =
            cfg.vocab_padded * (cfg.hidden_size / 2) + cfg.vocab_padded * (cfg.hidden_size / 16);
        let vram_layers = if let Some(ov) = runner_cfg.vram_layers_override {
            ov.min(cfg.num_layers)
        } else {
            let (free, _) = cuda::mem_get_info()?;
            let floor = 1usize << 30; // 1 GiB hard safety floor
            let fixed_overhead =
                lm_head_bytes                            // lm_head (exact ~468 MiB)
                + 2 * ram_layout.total_bytes             // double-buffered PCIe staging
                + cpu_stage_bytes                        // prefill CPU-split staging
                + super_chunk * cfg.hidden_size * 2      // x_group for grouped layer-major prefill
                + 205 * (1 << 20)                        // 2048-tok prefill scratch + logits + part_out
                + fp8_ws_bytes                           // 1-layer FP8 KV prefill workspace
                + 112 * (1 << 20);                       // safety headroom above 1 GiB floor
            let avail = free.saturating_sub(floor + fixed_overhead);
            (avail / layout.total_bytes).min(cfg.num_layers)
        };

        let weights = MuseWeights::load_split(
            &runner_cfg.model_dir,
            &cfg,
            vram_layers,
            gate_cpu,
            o_cpu,
            f_cpu,
        )?;
        let scratch = Scratch::alloc(&weights, PREFILL_CHUNK_W4A4, super_chunk, runner_cfg.ctx)?;
        let cpu_pool = weights
            .cpu_layout
            .as_ref()
            .map(|cl| CpuFSplitPool::new(MAX_VERIFY_COLS, cfg.hidden_size, cl.f_cpu));

        Ok(MuseRunner {
            cfg,
            runner_cfg,
            tokenizer: tok,
            weights: Some(weights),
            puli: None,
            kv,
            scratch: Some(scratch),
            dflash,
            cpu_pool,
            nvfp4,
            attn,
            bf16,
            mfu,
            gpu,
            model_id,
            pos: 0,
            total_drafts: 0,
            total_accepted: 0,
            total_rounds: 0,
            stage_profile: MuseStageProfile::default(),
        })
    }

    #[inline]
    fn w(&self) -> &MuseWeights {
        self.weights.as_ref().expect("NVFP4 weights active")
    }

    #[inline]
    fn sc(&self) -> &Scratch {
        self.scratch.as_ref().expect("NVFP4 scratch active")
    }

    pub fn vram_layers(&self) -> usize {
        if self.puli.is_some() {
            self.cfg.num_layers
        } else {
            self.w().vram_layers
        }
    }

    pub fn ram_layers(&self) -> usize {
        if self.puli.is_some() {
            0
        } else {
            self.w().ram_layer_bufs.len()
        }
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn set_use_w4a4_prefill(&mut self, enable: bool) {
        self.runner_cfg.use_w4a4_prefill = enable;
    }

    pub fn reset_stats(&mut self) {
        self.total_drafts = 0;
        self.total_accepted = 0;
        self.total_rounds = 0;
        self.stage_profile.reset();
    }

    /// Run a forward pass over `tokens` (<= PREFILL_CHUNK_EXACT) and return `(embed_last, layer0_last, full_logits_last)`
    /// in FP32 for independent numerical parity verification against `glref.py`.
    pub fn debug_parity_forward(
        &mut self,
        tokens: &[u32],
    ) -> EResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.gpu.make_current()?;
        if self.puli.is_some() {
            return self.debug_parity_forward_puli(tokens);
        }
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        assert!((1..=PREFILL_CHUNK_EXACT).contains(&m));

        let mut emb_bf16 = vec![0u16; m * h];
        embed_rows_cpu_bf16(
            tokens,
            &self.w().embed_codes,
            &self.w().embed_scales,
            self.w().embed_s2,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let embed_last: Vec<f32> = emb_bf16[(m - 1) * h..m * h]
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(self.sc().x_resid.ptr(), emb_bytes, &self.gpu.compute)?;
        let lay = self.w().layout;
        let base0 = if self.w().vram_layers > 0 {
            self.w().vram_layer_bufs[0].ptr()
        } else {
            self.gpu.h2d(
                self.sc().stage_layers[0].ptr(),
                self.w().ram_layer_bufs[0].as_slice(),
                &self.gpu.compute,
            )?;
            self.sc().stage_layers[0].ptr()
        };
        self.attn.rms_norm(
            &self.gpu.compute,
            self.sc().x_resid.ptr(),
            base0 + lay.in_norm as u64,
            self.sc().x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        let sc0 = self.w().layer_scales[0];
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.sc().x_norm.ptr(),
            base0 + lay.qkvg_codes as u64,
            base0 + lay.qkvg_scales as u64,
            self.sc().qkvg.ptr(),
            m,
            lay.qkvg_n,
            h,
            sc0.qkvg_s2,
            false,
        )?;
        let k_idx = self.kv.slot_idx[0];
        let kc_ptr = self.kv.swa_k[k_idx].ptr();
        let vc_ptr = self.kv.swa_v[k_idx].ptr();
        self.attn.qk_prep_kv_store(
            &self.gpu.compute,
            self.sc().qkvg.ptr(),
            0,
            0,
            self.sc().q_prep.ptr(),
            kc_ptr,
            vc_ptr,
            m,
            0,
            self.cfg.num_q_heads,
            self.cfg.num_kv_heads,
            lay.qkvg_n,
            self.cfg.qk_scale_factor,
            self.cfg.rms_norm_eps,
            self.cfg.rope_theta[0],
            SWA_RING_CAP as i32,
            false,
        )?;
        let gate_col_off = (self.cfg.num_q_heads + 2 * self.cfg.num_kv_heads) * self.cfg.head_dim;
        self.attn.gqa_prefill(
            &self.gpu.compute,
            self.sc().q_prep.ptr(),
            kc_ptr,
            vc_ptr,
            self.sc().qkvg.ptr(),
            self.sc().attn_out.ptr(),
            m,
            0,
            self.cfg.num_q_heads,
            self.cfg.num_kv_heads,
            self.cfg.sliding_window,
            SWA_RING_CAP,
            lay.qkvg_n,
            gate_col_off,
        )?;
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.sc().attn_out.ptr(),
            base0 + lay.o_codes as u64,
            base0 + lay.o_scales as u64,
            self.sc().sub_out.ptr(),
            m,
            h,
            lay.o_k,
            sc0.o_s2,
            false,
        )?;
        self.attn.norm_resid_norm(
            &self.gpu.compute,
            self.sc().x_resid.ptr(),
            self.sc().sub_out.ptr(),
            base0 + lay.post_attn_norm as u64,
            base0 + lay.pre_ffn_norm as u64,
            self.sc().x_norm.ptr(),
            0,
            m,
            h,
            self.cfg.post_norm_eps,
            self.cfg.rms_norm_eps,
            true,
        )?;
        let f = self.cfg.intermediate_size;
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.sc().x_norm.ptr(),
            base0 + lay.gu_codes as u64,
            base0 + lay.gu_scales as u64,
            self.sc().gate_up.ptr(),
            m,
            lay.gu_n,
            h,
            sc0.gu_s2,
            false,
        )?;
        self.attn.swiglu_bf16(
            &self.gpu.compute,
            self.sc().gate_up.ptr(),
            self.sc().ffn_mid.ptr(),
            m,
            f,
        )?;
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.sc().ffn_mid.ptr(),
            base0 + lay.down_codes as u64,
            base0 + lay.down_scales as u64,
            self.sc().sub_out.ptr(),
            m,
            h,
            f,
            sc0.down_s2,
            false,
        )?;
        self.attn.norm_resid_norm(
            &self.gpu.compute,
            self.sc().x_resid.ptr(),
            self.sc().sub_out.ptr(),
            base0 + lay.post_ffn_norm as u64,
            self.w().final_norm.ptr(),
            self.sc().x_norm.ptr(),
            0,
            m,
            h,
            self.cfg.post_norm_eps,
            self.cfg.rms_norm_eps,
            false,
        )?;
        let mut l0_bf16 = vec![0u16; h];
        let l0_bytes = unsafe {
            std::slice::from_raw_parts_mut(l0_bf16.as_mut_ptr() as *mut u8, h * 2)
        };
        self.gpu.d2h(
            l0_bytes,
            self.sc().x_resid.ptr() + ((m - 1) * h * 2) as u64,
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let layer0_last: Vec<f32> = l0_bf16
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        let logits = self.prefill_logits(tokens)?;
        Ok((embed_last, layer0_last, logits))
    }

    /// Helper: execute `qkvg` prefill projection (`m > MAX_VERIFY_COLS`) supporting W4A4 TMA (row-dynamic),
    /// W4A8 FP8 QMMA.SF, and exact W4A16 — handling both full VRAM layers and split RAM layers!
    #[allow(clippy::too_many_arguments)]
    fn launch_qkvg_prefill(
        &self,
        l: usize,
        is_ram: bool,
        base: u64,
        lay: LayerSlabLayout,
        cpu_lay: Option<CpuFSplitLayout>,
        sc: crate::weights::LayerScales,
        x_in: u64,
        use_fused_norm_quant: bool,
        m: usize,
        use_w4a4_attn: bool,
        use_w4a8_attn: bool,
    ) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let vram_n = self.w().vram_layers;
        let has_cpu_gate = is_ram && cpu_lay.is_some_and(|cl| cl.gate_cpu > 0);
        let qkvg_gpu_dst = if has_cpu_gate {
            self.sc().gate_up.ptr()
        } else {
            self.sc().qkvg.ptr()
        };

        if use_w4a4_attn {
            let qkvg_map = if l < vram_n {
                &self.sc().vram_qkvg_maps[l]
            } else {
                &self.sc().stage_qkvg_maps[l & 1]
            };
            if use_fused_norm_quant {
                self.mfu.rms_norm_quant_a4(
                    &self.gpu.compute,
                    x_in,
                    base + lay.in_norm as u64,
                    self.sc().a_codes.ptr(),
                    self.sc().a_scales.ptr(),
                    self.sc().row_scales.ptr(),
                    m,
                    h,
                    self.cfg.rms_norm_eps,
                    true,
                    0.0, // dynamic per-row amax -> zero clipping, zero underflow!
                )?;
            } else {
                self.mfu.quantize_bf16_to_a4_rowdyn(
                    &self.gpu.compute,
                    self.sc().x_norm.ptr(),
                    self.sc().a_codes.ptr(),
                    self.sc().a_scales.ptr(),
                    self.sc().row_scales.ptr(),
                    m,
                    h,
                    0.0,
                )?;
            }
            self.mfu.w4a4_gemm_tma_5s(
                &self.gpu.compute,
                &self.sc().a_map_h,
                qkvg_map,
                self.sc().a_scales.ptr(),
                base + lay.qkvg_scales as u64,
                qkvg_gpu_dst,
                self.sc().row_scales.ptr(),
                m,
                lay.qkvg_n,
                h,
                sc.qkvg_s2,
                false,
            )?;
            if has_cpu_gate {
                let cl = cpu_lay.unwrap();
                let s = l & 1;
                let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                let gate_cpu_dst = qkvg_gpu_dst + (m * lay.qkvg_n * 2) as u64;
                self.mfu.w4a4_gemm_tma_5s(
                    &self.gpu.compute,
                    &self.sc().a_map_h,
                    &self.sc().stage_cpu_gate_map.as_ref().unwrap()[s],
                    self.sc().a_scales.ptr(),
                    cbase + cl.gate_scales as u64,
                    gate_cpu_dst,
                    self.sc().row_scales.ptr(),
                    m,
                    cl.gate_cpu,
                    h,
                    sc.qkvg_s2,
                    false,
                )?;
                self.mfu.concat_cols_bf16(
                    &self.gpu.compute,
                    qkvg_gpu_dst,
                    gate_cpu_dst,
                    self.sc().qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    cl.gate_cpu,
                )?;
            }
        } else if use_w4a8_attn {
            if use_fused_norm_quant {
                self.attn.rms_norm(
                    &self.gpu.compute,
                    x_in,
                    base + lay.in_norm as u64,
                    self.sc().x_norm.ptr(),
                    m,
                    h,
                    self.cfg.rms_norm_eps,
                    true,
                )?;
            }
            self.mfu.quantize_bf16_to_fp8_row(
                &self.gpu.compute,
                self.sc().x_norm.ptr(),
                self.sc().a_codes.ptr(),
                self.sc().row_scales.ptr(),
                m,
                h,
            )?;
            self.mfu.w4a8_fp8_gemm(
                &self.gpu.compute,
                self.sc().a_codes.ptr(),
                self.sc().row_scales.ptr(),
                base + lay.qkvg_codes as u64,
                base + lay.qkvg_scales as u64,
                qkvg_gpu_dst,
                m,
                lay.qkvg_n,
                h,
                sc.qkvg_s2,
                false,
            )?;
            if has_cpu_gate {
                let cl = cpu_lay.unwrap();
                let s = l & 1;
                let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                let gate_cpu_dst = qkvg_gpu_dst + (m * lay.qkvg_n * 2) as u64;
                self.mfu.w4a8_fp8_gemm(
                    &self.gpu.compute,
                    self.sc().a_codes.ptr(),
                    self.sc().row_scales.ptr(),
                    cbase + cl.gate_codes as u64,
                    cbase + cl.gate_scales as u64,
                    gate_cpu_dst,
                    m,
                    cl.gate_cpu,
                    h,
                    sc.qkvg_s2,
                    false,
                )?;
                self.mfu.concat_cols_bf16(
                    &self.gpu.compute,
                    qkvg_gpu_dst,
                    gate_cpu_dst,
                    self.sc().qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    cl.gate_cpu,
                )?;
            }
        } else {
            if use_fused_norm_quant {
                self.attn.rms_norm(
                    &self.gpu.compute,
                    x_in,
                    base + lay.in_norm as u64,
                    self.sc().x_norm.ptr(),
                    m,
                    h,
                    self.cfg.rms_norm_eps,
                    true,
                )?;
            }
            if m >= 64 {
                self.nvfp4.w4a16_prefill_gemm(
                    &self.gpu.compute,
                    self.sc().x_norm.ptr(),
                    base + lay.qkvg_codes as u64,
                    base + lay.qkvg_scales as u64,
                    qkvg_gpu_dst,
                    m,
                    lay.qkvg_n,
                    h,
                    sc.qkvg_s2,
                )?;
            } else {
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.sc().x_norm.ptr(),
                    base + lay.qkvg_codes as u64,
                    base + lay.qkvg_scales as u64,
                    qkvg_gpu_dst,
                    m,
                    lay.qkvg_n,
                    h,
                    sc.qkvg_s2,
                    false,
                )?;
            }
            if has_cpu_gate {
                let cl = cpu_lay.unwrap();
                let s = l & 1;
                let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                let gate_cpu_dst = qkvg_gpu_dst + (m * lay.qkvg_n * 2) as u64;
                if m >= 64 {
                    self.nvfp4.w4a16_prefill_gemm(
                        &self.gpu.compute,
                        self.sc().x_norm.ptr(),
                        cbase + cl.gate_codes as u64,
                        cbase + cl.gate_scales as u64,
                        gate_cpu_dst,
                        m,
                        cl.gate_cpu,
                        h,
                        sc.qkvg_s2,
                    )?;
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().x_norm.ptr(),
                        cbase + cl.gate_codes as u64,
                        cbase + cl.gate_scales as u64,
                        gate_cpu_dst,
                        m,
                        cl.gate_cpu,
                        h,
                        sc.qkvg_s2,
                        false,
                    )?;
                }
                self.mfu.concat_cols_bf16(
                    &self.gpu.compute,
                    qkvg_gpu_dst,
                    gate_cpu_dst,
                    self.sc().qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    cl.gate_cpu,
                )?;
            }
        }
        Ok(())
    }

    /// Helper: execute `o_proj` prefill projection (`m > MAX_VERIFY_COLS`) supporting W4A4 TMA,
    /// W4A8 FP8 QMMA.SF, and exact W4A16 — handling both full VRAM layers and split RAM layers!
    #[allow(clippy::too_many_arguments)]
    fn launch_o_prefill(
        &self,
        l: usize,
        is_ram: bool,
        base: u64,
        lay: LayerSlabLayout,
        cpu_lay: Option<CpuFSplitLayout>,
        sc: crate::weights::LayerScales,
        m: usize,
        use_w4a4_attn: bool,
        use_w4a8_attn: bool,
    ) -> EResult<()> {
        let vram_n = self.w().vram_layers;
        let has_cpu_o = is_ram && cpu_lay.is_some_and(|cl| cl.o_cpu > 0);
        let o_gpu_dst = if has_cpu_o {
            self.sc().gate_up.ptr()
        } else {
            self.sc().sub_out.ptr()
        };

        if use_w4a4_attn {
            let o_map = if l < vram_n {
                &self.sc().vram_o_maps[l]
            } else {
                &self.sc().stage_o_maps[l & 1]
            };
            self.mfu.quantize_bf16_to_a4_rowdyn(
                &self.gpu.compute,
                self.sc().attn_out.ptr(),
                self.sc().a_codes.ptr(),
                self.sc().a_scales.ptr(),
                self.sc().row_scales.ptr(),
                m,
                lay.o_k,
                0.0,
            )?;
            self.mfu.w4a4_gemm_tma_5s(
                &self.gpu.compute,
                &self.sc().a_map_o,
                o_map,
                self.sc().a_scales.ptr(),
                base + lay.o_scales as u64,
                o_gpu_dst,
                self.sc().row_scales.ptr(),
                m,
                lay.o_n,
                lay.o_k,
                sc.o_s2,
                false,
            )?;
            if has_cpu_o {
                let cl = cpu_lay.unwrap();
                let s = l & 1;
                let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                let o_cpu_dst = o_gpu_dst + (m * lay.o_n * 2) as u64;
                self.mfu.w4a4_gemm_tma_5s(
                    &self.gpu.compute,
                    &self.sc().a_map_o,
                    &self.sc().stage_cpu_o_map.as_ref().unwrap()[s],
                    self.sc().a_scales.ptr(),
                    cbase + cl.o_scales as u64,
                    o_cpu_dst,
                    self.sc().row_scales.ptr(),
                    m,
                    cl.o_cpu,
                    lay.o_k,
                    sc.o_s2,
                    false,
                )?;
                self.mfu.concat_cols_bf16(
                    &self.gpu.compute,
                    o_gpu_dst,
                    o_cpu_dst,
                    self.sc().sub_out.ptr(),
                    m,
                    lay.o_n,
                    cl.o_cpu,
                )?;
            }
        } else if use_w4a8_attn {
            self.mfu.quantize_bf16_to_fp8_row(
                &self.gpu.compute,
                self.sc().attn_out.ptr(),
                self.sc().a_codes.ptr(),
                self.sc().row_scales.ptr(),
                m,
                lay.o_k,
            )?;
            self.mfu.w4a8_fp8_gemm(
                &self.gpu.compute,
                self.sc().a_codes.ptr(),
                self.sc().row_scales.ptr(),
                base + lay.o_codes as u64,
                base + lay.o_scales as u64,
                o_gpu_dst,
                m,
                lay.o_n,
                lay.o_k,
                sc.o_s2,
                false,
            )?;
            if has_cpu_o {
                let cl = cpu_lay.unwrap();
                let s = l & 1;
                let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                let o_cpu_dst = o_gpu_dst + (m * lay.o_n * 2) as u64;
                self.mfu.w4a8_fp8_gemm(
                    &self.gpu.compute,
                    self.sc().a_codes.ptr(),
                    self.sc().row_scales.ptr(),
                    cbase + cl.o_codes as u64,
                    cbase + cl.o_scales as u64,
                    o_cpu_dst,
                    m,
                    cl.o_cpu,
                    lay.o_k,
                    sc.o_s2,
                    false,
                )?;
                self.mfu.concat_cols_bf16(
                    &self.gpu.compute,
                    o_gpu_dst,
                    o_cpu_dst,
                    self.sc().sub_out.ptr(),
                    m,
                    lay.o_n,
                    cl.o_cpu,
                )?;
            }
        } else {
            if m >= 64 {
                self.nvfp4.w4a16_prefill_gemm(
                    &self.gpu.compute,
                    self.sc().attn_out.ptr(),
                    base + lay.o_codes as u64,
                    base + lay.o_scales as u64,
                    o_gpu_dst,
                    m,
                    lay.o_n,
                    lay.o_k,
                    sc.o_s2,
                )?;
            } else {
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.sc().attn_out.ptr(),
                    base + lay.o_codes as u64,
                    base + lay.o_scales as u64,
                    o_gpu_dst,
                    m,
                    lay.o_n,
                    lay.o_k,
                    sc.o_s2,
                    false,
                )?;
            }
            if has_cpu_o {
                let cl = cpu_lay.unwrap();
                let s = l & 1;
                let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                let o_cpu_dst = o_gpu_dst + (m * lay.o_n * 2) as u64;
                if m >= 64 {
                    self.nvfp4.w4a16_prefill_gemm(
                        &self.gpu.compute,
                        self.sc().attn_out.ptr(),
                        cbase + cl.o_codes as u64,
                        cbase + cl.o_scales as u64,
                        o_cpu_dst,
                        m,
                        cl.o_cpu,
                        lay.o_k,
                        sc.o_s2,
                    )?;
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().attn_out.ptr(),
                        cbase + cl.o_codes as u64,
                        cbase + cl.o_scales as u64,
                        o_cpu_dst,
                        m,
                        cl.o_cpu,
                        lay.o_k,
                        sc.o_s2,
                        false,
                    )?;
                }
                self.mfu.concat_cols_bf16(
                    &self.gpu.compute,
                    o_gpu_dst,
                    o_cpu_dst,
                    self.sc().sub_out.ptr(),
                    m,
                    lay.o_n,
                    cl.o_cpu,
                )?;
            }
        }
        Ok(())
    }

    /// Run one target forward over `tokens` (`1 <= tokens.len() <= PREFILL_CHUNK_EXACT`) starting at `start_pos`.
    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_all_logits: bool,
        capture_taps: bool,
    ) -> EResult<()> {
        if self.puli.is_some() {
            return self.forward_puli_decode_or_verify(tokens, start_pos, capture_all_logits, capture_taps);
        }
        let m = tokens.len();
        assert!((1..=PREFILL_CHUNK_EXACT).contains(&m));
        let h = self.cfg.hidden_size;
        let vram_lay = self.w().layout;
        let ram_lay = self.w().ram_layout;
        let cpu_lay = self.w().cpu_layout;
        let full_qkvg_n = vram_lay.qkvg_n;

        // 0. Host NVFP4 embed lookup + unweighted RMSNorm (eps=1e-5) -> H2D x_resid
        let mut emb_bf16 = vec![0u16; m * h];
        embed_rows_cpu_bf16(
            tokens,
            &self.w().embed_codes,
            &self.w().embed_scales,
            self.w().embed_s2,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(self.sc().x_resid.ptr(), emb_bytes, &self.gpu.compute)?;

        let vram_n = self.w().vram_layers;
        let ram_n = self.w().ram_layer_bufs.len();
        let is_prefill = m > MAX_VERIFY_COLS;
        // Hybrid CPU/GPU split: M <= max_cpu_split_cols overlaps VEX-AVX2 CPU with PCIe; higher M streams CPU slab to GPU Tensor Cores!
        let stream_cpu_to_gpu = is_prefill || m > self.runner_cfg.max_cpu_split_cols;

        // Prime first RAM layer DMA immediately!
        if ram_n > 0 {
            let first_slot = vram_n & 1;
            self.gpu.h2d(
                self.sc().stage_layers[first_slot].ptr(),
                self.w().ram_layer_bufs[0].as_slice(),
                &self.gpu.dma,
            )?;
            if stream_cpu_to_gpu {
                if let Some(cbufs) = &self.sc().stage_cpu_gpu {
                    self.gpu.h2d(
                        cbufs[first_slot].ptr(),
                        self.w().ram_cpu_bufs[0].as_slice(),
                        &self.gpu.dma,
                    )?;
                }
            }
            self.gpu.stage_done[first_slot].record(&self.gpu.dma)?;
        }

        // Initial layer 0 input_layernorm
        let l0_lay = if vram_n > 0 { vram_lay } else { ram_lay };
        let l0_base = if vram_n > 0 {
            self.w().vram_layer_bufs[0].ptr()
        } else {
            self.gpu.compute.wait_event(&self.gpu.stage_done[0])?;
            self.sc().stage_layers[0].ptr()
        };
        self.attn.rms_norm(
            &self.gpu.compute,
            self.sc().x_resid.ptr(),
            l0_base + l0_lay.in_norm as u64,
            self.sc().x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;

        const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
        let compute_done = [Event::new()?, Event::new()?];
        let mut stage_in_use = [false, false];

        let use_w4a4_ffn = self.runner_cfg.use_w4a4_prefill && is_prefill;
        let use_w4a4_attn = self.runner_cfg.use_w4a4_prefill
            && self.runner_cfg.use_w4a4_attn_prefill
            && m >= 256;
        let use_w4a4_o = self.runner_cfg.use_w4a4_prefill
            && self.runner_cfg.use_w4a4_o_prefill
            && m >= 256;
        let use_w4a8_attn = self.runner_cfg.use_w4a4_prefill
            && !use_w4a4_attn
            && self.runner_cfg.use_w4a8_attn_prefill
            && m >= 128;
        let use_w4a8_o = self.runner_cfg.use_w4a4_prefill
            && !use_w4a4_o
            && self.runner_cfg.use_w4a8_attn_prefill
            && m >= 128;
        let use_fp8_attn = self.runner_cfg.use_w4a4_prefill
            && self.runner_cfg.use_fp8_attn_prefill
            && m >= 256;
        let use_pdl = !is_prefill;
        let prof = self.stage_profile.enabled;
        let gate_col_off = (self.cfg.num_q_heads + 2 * self.cfg.num_kv_heads) * self.cfg.head_dim;

        let timed = |stream: &nemochonk_cuda::Stream| -> EResult<Instant> {
            stream.synchronize()?;
            Ok(Instant::now())
        };

        for l in 0..self.cfg.num_layers {
            let is_ram = l >= vram_n;
            let lay = if is_ram { ram_lay } else { vram_lay };
            let f_layer = lay.f_dim;
            let base = if !is_ram {
                self.w().vram_layer_bufs[l].ptr()
            } else {
                let slot = l & 1;
                if l > 0 {
                    let t0 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                    self.gpu.compute.wait_event(&self.gpu.stage_done[slot])?;
                    if let Some(t) = t0 {
                        self.gpu.compute.synchronize()?;
                        self.stage_profile.dma_wait_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
                if l + 1 < self.cfg.num_layers {
                    let next_ram = (l + 1) - vram_n;
                    let next_slot = (l + 1) & 1;
                    if stage_in_use[next_slot] {
                        self.gpu.dma.wait_event(&compute_done[next_slot])?;
                    }
                    self.gpu.h2d(
                        self.sc().stage_layers[next_slot].ptr(),
                        self.w().ram_layer_bufs[next_ram].as_slice(),
                        &self.gpu.dma,
                    )?;
                    if stream_cpu_to_gpu {
                        if let Some(cbufs) = &self.sc().stage_cpu_gpu {
                            self.gpu.h2d(
                                cbufs[next_slot].ptr(),
                                self.w().ram_cpu_bufs[next_ram].as_slice(),
                                &self.gpu.dma,
                            )?;
                        }
                    }
                    self.gpu.stage_done[next_slot].record(&self.gpu.dma)?;
                }
                self.sc().stage_layers[slot].ptr()
            };

            let sc = self.w().layer_scales[l];
            let is_swa = self.cfg.is_sliding[l];
            let k_idx = self.kv.slot_idx[l];
            let (kc_ptr, vc_ptr, win, rcap) = if is_swa {
                (
                    self.kv.swa_k[k_idx].ptr(),
                    self.kv.swa_v[k_idx].ptr(),
                    self.cfg.sliding_window,
                    SWA_RING_CAP,
                )
            } else {
                (
                    self.kv.full_k[k_idx].ptr(),
                    self.kv.full_v[k_idx].ptr(),
                    0usize,
                    0usize,
                )
            };

            // 1-3. Attention input projection [q, k, v, gate] + QK-prep + Attention + Gate!
            if is_prefill {
                let t_qkv = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.launch_qkvg_prefill(
                    l,
                    is_ram,
                    base,
                    lay,
                    cpu_lay,
                    sc,
                    0,
                    false,
                    m,
                    use_w4a4_attn,
                    use_w4a8_attn,
                )?;
                if let Some(t) = t_qkv {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                let t_attn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.qk_prep_kv_store(
                    &self.gpu.compute,
                    self.sc().qkvg.ptr(),
                    0,
                    0,
                    self.sc().q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    m,
                    start_pos,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    full_qkvg_n,
                    self.cfg.qk_scale_factor,
                    self.cfg.rms_norm_eps,
                    self.cfg.rope_theta[l],
                    rcap as i32,
                    false,
                )?;
                if use_fp8_attn {
                    let k_begin = if win > 0 {
                        start_pos.saturating_sub(win - 1)
                    } else {
                        0
                    };
                    let k_count = (start_pos + m) - k_begin;
                    self.mfu.kv_bf16_to_fp8(
                        &self.gpu.compute,
                        kc_ptr,
                        vc_ptr,
                        self.sc().k_fp8_ws.ptr(),
                        self.sc().v_fp8_ws.ptr(),
                        self.sc().k_scale_ws.ptr(),
                        self.sc().v_scale_ws.ptr(),
                        k_begin,
                        k_count,
                        self.cfg.num_kv_heads,
                        rcap,
                    )?;
                    self.mfu.gqa_prefill_fp8_qmma(
                        &self.gpu.compute,
                        self.sc().q_prep.ptr(),
                        self.sc().k_fp8_ws.ptr(),
                        self.sc().v_fp8_ws.ptr(),
                        self.sc().k_scale_ws.ptr(),
                        self.sc().v_scale_ws.ptr(),
                        self.sc().qkvg.ptr(),
                        self.sc().attn_out.ptr(),
                        m,
                        start_pos,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        win,
                        rcap,
                        full_qkvg_n,
                        gate_col_off,
                    )?;
                } else {
                    self.attn.gqa_prefill(
                        &self.gpu.compute,
                        self.sc().q_prep.ptr(),
                        kc_ptr,
                        vc_ptr,
                        self.sc().qkvg.ptr(),
                        self.sc().attn_out.ptr(),
                        m,
                        start_pos,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        win,
                        rcap,
                        full_qkvg_n,
                        gate_col_off,
                    )?;
                }
                if let Some(t) = t_attn {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.attn_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 4. o_proj + 5. Post-Attn Norm + Resid + Pre-FFN Norm
                let t_o = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.launch_o_prefill(
                    l,
                    is_ram,
                    base,
                    lay,
                    cpu_lay,
                    sc,
                    m,
                    use_w4a4_o,
                    use_w4a8_o,
                )?;
                if let Some(t) = t_o {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                let t_norm = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                if use_w4a4_ffn {
                    self.mfu.norm_resid_norm_quant_a4(
                        &self.gpu.compute,
                        self.sc().x_resid.ptr(),
                        self.sc().sub_out.ptr(),
                        base + lay.post_attn_norm as u64,
                        base + lay.pre_ffn_norm as u64,
                        self.sc().a_codes.ptr(),
                        self.sc().a_scales.ptr(),
                        m,
                        h,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_norm_eps,
                        1.0 / sc.gu_in_scale,
                    )?;
                } else {
                    self.attn.norm_resid_norm(
                        &self.gpu.compute,
                        self.sc().x_resid.ptr(),
                        self.sc().sub_out.ptr(),
                        base + lay.post_attn_norm as u64,
                        base + lay.pre_ffn_norm as u64,
                        self.sc().x_norm.ptr(),
                        0,
                        m,
                        h,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_norm_eps,
                        true,
                    )?;
                }
                if let Some(t) = t_norm {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.norm_other_ms += t.elapsed().as_secs_f64() * 1e3;
                }
            } else {
                // DECODE / VERIFY PATH (`m <= MAX_VERIFY_COLS`):
                // Simultaneous CPU+PCIe split for M <= 18; full GPU Tensor-Core streamed verify for M = 19..32!
                let do_cpu_gate = !stream_cpu_to_gpu && is_ram && cpu_lay.is_some_and(|cl| cl.gate_cpu > 0);
                let do_cpu_o = !stream_cpu_to_gpu && is_ram && cpu_lay.is_some_and(|cl| cl.o_cpu > 0);

                if do_cpu_gate {
                    self.sc().h2_ready.record(&self.gpu.compute)?;
                    self.gpu.stage_stream.wait_event(&self.sc().h2_ready)?;
                    let x_norm_ptr = self.sc().x_norm.ptr();
                    self.gpu.d2h(
                        &mut self.scratch.as_mut().unwrap().h2_pin.as_mut_slice()[..m * h * 2],
                        x_norm_ptr,
                        &self.gpu.stage_stream,
                    )?;
                    self.sc().h2_d2h_done.record(&self.gpu.stage_stream)?;
                }

                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.sc().x_norm.ptr(),
                    base + lay.qkvg_codes as u64,
                    base + lay.qkvg_scales as u64,
                    self.sc().qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    h,
                    sc.qkvg_s2,
                    use_pdl,
                )?;
                self.attn.qk_prep_kv_store(
                    &self.gpu.compute,
                    self.sc().qkvg.ptr(),
                    0,
                    0,
                    self.sc().q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    m,
                    start_pos,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    lay.qkvg_n,
                    self.cfg.qk_scale_factor,
                    self.cfg.rms_norm_eps,
                    self.cfg.rope_theta[l],
                    rcap as i32,
                    false,
                )?;

                let (split_len, splits) = if is_swa {
                    let sl = 256usize;
                    let k_start = start_pos.saturating_sub(self.cfg.sliding_window - 1);
                    let base_blk = k_start / sl;
                    let k_end = start_pos + m;
                    let s = k_end
                        .saturating_sub(base_blk * sl)
                        .div_ceil(sl)
                        .clamp(1, GQA_DECODE_SPLITS);
                    (sl, s)
                } else {
                    let sl = (self.runner_cfg.ctx / GQA_DECODE_SPLITS)
                        .next_power_of_two()
                        .max(256);
                    let s = (start_pos + m).div_ceil(sl).clamp(1, GQA_DECODE_SPLITS);
                    (sl, s)
                };

                if do_cpu_gate {
                    let cl = cpu_lay.unwrap();
                    let ram_idx = l - vram_n;
                    // Launch split-KV attention FIRST so GPU runs qkvg_gpu + qk_prep + gqa_split while CPU computes Gate_cpu!
                    self.mfu.gqa_split_bf16(
                        &self.gpu.compute,
                        self.sc().q_prep.ptr(),
                        kc_ptr,
                        vc_ptr,
                        self.sc().part_out.ptr(),
                        self.sc().part_m.ptr(),
                        self.sc().part_l.ptr(),
                        m,
                        start_pos,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        win,
                        rcap,
                        splits,
                        split_len,
                    )?;

                    self.sc().h2_d2h_done.synchronize()?;
                    let t_cpu = Instant::now();
                    let pslot = l & 1;
                    let h1_u16 = unsafe {
                        std::slice::from_raw_parts(
                            self.sc().h2_pin.as_slice().as_ptr() as *const u16,
                            m * h,
                        )
                    };
                    let g_u16 = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.as_mut().unwrap().z_gate_pin[pslot].as_mut_slice().as_mut_ptr() as *mut u16,
                            m * cl.gate_cpu,
                        )
                    };
                    let cslab = self.weights.as_ref().unwrap().ram_cpu_bufs[ram_idx].as_slice();
                    let g_c = &cslab[cl.gate_codes..cl.gate_codes + cl.gate_cpu * (h / 2)];
                    let g_s = &cslab[cl.gate_scales..cl.gate_scales + cl.gate_cpu * (h / 16)];
                    self.cpu_pool.as_mut().unwrap().run_linear_bf16(
                        h1_u16,
                        g_c,
                        g_s,
                        sc.qkvg_s2,
                        m,
                        cl.gate_cpu,
                        h,
                        g_u16,
                    );
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    self.stage_profile.cpu_fsplit_ms += t_cpu.elapsed().as_secs_f64() * 1e3;

                    // Zero-copy PCIe LDG directly from mapped pinned host memory -> ZERO H2D stall on single-DMA RTX 5070!
                    let gate_cpu_dev = self.sc().z_gate_pin[pslot]
                        .device_mapped_ptr()
                        .expect("mapped pinned buf")
                        .ptr;
                    self.mfu.gqa_merge_split_gate(
                        &self.gpu.compute,
                        self.sc().part_out.ptr(),
                        self.sc().part_m.ptr(),
                        self.sc().part_l.ptr(),
                        self.sc().qkvg.ptr(),
                        gate_cpu_dev,
                        self.sc().attn_out.ptr(),
                        m,
                        self.cfg.num_q_heads,
                        splits,
                        lay.qkvg_n,
                        gate_col_off,
                        lay.gate_gpu_n,
                        cl.gate_cpu,
                    )?;
                } else {
                    // Use native 256-bit LDG.E.NA.EFL2.256 split-KV attention on ALL 52 decode layers!
                    self.mfu.gqa_split_bf16(
                        &self.gpu.compute,
                        self.sc().q_prep.ptr(),
                        kc_ptr,
                        vc_ptr,
                        self.sc().part_out.ptr(),
                        self.sc().part_m.ptr(),
                        self.sc().part_l.ptr(),
                        m,
                        start_pos,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        win,
                        rcap,
                        splits,
                        split_len,
                    )?;
                    self.mfu.gqa_merge_split_gate(
                        &self.gpu.compute,
                        self.sc().part_out.ptr(),
                        self.sc().part_m.ptr(),
                        self.sc().part_l.ptr(),
                        self.sc().qkvg.ptr(),
                        0,
                        self.sc().attn_out.ptr(),
                        m,
                        self.cfg.num_q_heads,
                        splits,
                        lay.qkvg_n,
                        gate_col_off,
                        lay.gate_gpu_n,
                        0,
                    )?;
                }

                // 4. o_proj + 5. Post-Attn Norm + Resid + Pre-FFN Norm
                if do_cpu_o {
                    let cl = cpu_lay.unwrap();
                    let ram_idx = l - vram_n;
                    self.sc().h2_ready.record(&self.gpu.compute)?;
                    self.gpu.stage_stream.wait_event(&self.sc().h2_ready)?;
                    let attn_out_ptr = self.sc().attn_out.ptr();
                    self.gpu.d2h(
                        &mut self.scratch.as_mut().unwrap().h2_pin.as_mut_slice()[..m * lay.o_k * 2],
                        attn_out_ptr,
                        &self.gpu.stage_stream,
                    )?;
                    self.sc().h2_d2h_done.record(&self.gpu.stage_stream)?;

                    // GPU runs o_proj_gpu into scratch.gate_up[0..m*o_n] while CPU computes o_proj_cpu!
                    let o_gpu_dev = self.sc().gate_up.ptr();
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().attn_out.ptr(),
                        base + lay.o_codes as u64,
                        base + lay.o_scales as u64,
                        o_gpu_dev,
                        m,
                        lay.o_n,
                        lay.o_k,
                        sc.o_s2,
                        use_pdl,
                    )?;

                    self.sc().h2_d2h_done.synchronize()?;
                    let t_cpu = Instant::now();
                    let pslot = l & 1;
                    let a_u16 = unsafe {
                        std::slice::from_raw_parts(
                            self.sc().h2_pin.as_slice().as_ptr() as *const u16,
                            m * lay.o_k,
                        )
                    };
                    let o_u16 = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.as_mut().unwrap().z_o_pin[pslot].as_mut_slice().as_mut_ptr() as *mut u16,
                            m * cl.o_cpu,
                        )
                    };
                    let cslab = self.weights.as_ref().unwrap().ram_cpu_bufs[ram_idx].as_slice();
                    let o_c = &cslab[cl.o_codes..cl.o_codes + cl.o_cpu * (lay.o_k / 2)];
                    let o_s = &cslab[cl.o_scales..cl.o_scales + cl.o_cpu * (lay.o_k / 16)];
                    self.cpu_pool.as_mut().unwrap().run_linear_bf16(
                        a_u16,
                        o_c,
                        o_s,
                        sc.o_s2,
                        m,
                        cl.o_cpu,
                        lay.o_k,
                        o_u16,
                    );
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    self.stage_profile.cpu_fsplit_ms += t_cpu.elapsed().as_secs_f64() * 1e3;

                    // Zero-copy PCIe LDG from mapped pinned host memory (ZERO H2D on compute stream!)
                    let o_cpu_dev = self.sc().z_o_pin[pslot]
                        .device_mapped_ptr()
                        .expect("mapped pinned buf")
                        .ptr;
                    self.mfu.norm_resid_norm_split(
                        &self.gpu.compute,
                        self.sc().x_resid.ptr(),
                        o_gpu_dev,
                        o_cpu_dev,
                        base + lay.post_attn_norm as u64,
                        base + lay.pre_ffn_norm as u64,
                        self.sc().x_norm.ptr(),
                        m,
                        h,
                        lay.o_n,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_norm_eps,
                        true,
                    )?;
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().attn_out.ptr(),
                        base + lay.o_codes as u64,
                        base + lay.o_scales as u64,
                        self.sc().sub_out.ptr(),
                        m,
                        h,
                        lay.o_k,
                        sc.o_s2,
                        use_pdl,
                    )?;
                    self.attn.norm_resid_norm(
                        &self.gpu.compute,
                        self.sc().x_resid.ptr(),
                        self.sc().sub_out.ptr(),
                        base + lay.post_attn_norm as u64,
                        base + lay.pre_ffn_norm as u64,
                        self.sc().x_norm.ptr(),
                        0,
                        m,
                        h,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_norm_eps,
                        true,
                    )?;
                }
            }

            // 6. SwiGLU FFN
            let t_ffn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
            let do_cpu_fsplit =
                is_ram && !stream_cpu_to_gpu && cpu_lay.is_some_and(|cl| cl.f_cpu > 0);
            if do_cpu_fsplit {
                self.sc().h2_ready.record(&self.gpu.compute)?;
                self.gpu.stage_stream.wait_event(&self.sc().h2_ready)?;
                let x_norm_ptr = self.sc().x_norm.ptr();
                self.gpu.d2h(
                    &mut self.scratch.as_mut().unwrap().h2_pin.as_mut_slice()[..m * h * 2],
                    x_norm_ptr,
                    &self.gpu.stage_stream,
                )?;
                self.sc().h2_d2h_done.record(&self.gpu.stage_stream)?;
            }

            if use_w4a4_ffn {
                let (gu_map, dn_map, mid_map_dn) = if !is_ram {
                    (
                        &self.sc().vram_gu_maps[l],
                        &self.sc().vram_dn_maps[l],
                        &self.sc().mid_map_f,
                    )
                } else {
                    let s = l & 1;
                    (
                        &self.sc().stage_gu_maps[s],
                        &self.sc().stage_dn_maps[s],
                        &self.sc().mid_map_f_gpu,
                    )
                };
                let mid_codes = self.sc().gate_up.ptr();
                let mid_scales = mid_codes + MID_SCALES_OFFSET;
                // a_codes/a_scales ALREADY quantized directly by fused norm_resid_norm_quant_a4!
                // ZERO-DRAM-ROUND-TRIP Fused gate_up + SwiGLU + NVFP4 A4 Quant TMA OMMA.SF!
                self.mfu.w4a4_gemm_tma_swiglu_quant(
                    &self.gpu.compute,
                    &self.sc().a_map_h,
                    gu_map,
                    self.sc().a_scales.ptr(),
                    base + lay.gu_scales as u64,
                    mid_codes,
                    mid_scales,
                    m,
                    f_layer,
                    h,
                    sc.gu_in_scale * sc.gu_s2,
                    1.0 / sc.down_in_scale,
                )?;
                self.mfu.w4a4_gemm_tma_5s(
                    &self.gpu.compute,
                    mid_map_dn,
                    dn_map,
                    mid_scales,
                    base + lay.down_scales as u64,
                    self.sc().sub_out.ptr(),
                    0,
                    m,
                    h,
                    f_layer,
                    sc.down_in_scale * sc.down_s2,
                    false,
                )?;
                let has_cpu_f = is_ram && cpu_lay.is_some_and(|cl| cl.f_cpu > 0);
                if has_cpu_f {
                    let cl = cpu_lay.unwrap();
                    let s = l & 1;
                    let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                    self.mfu.w4a4_gemm_tma_swiglu_quant(
                        &self.gpu.compute,
                        &self.sc().a_map_h,
                        &self.sc().stage_cpu_gu_map.as_ref().unwrap()[s],
                        self.sc().a_scales.ptr(),
                        cbase + cl.gu_scales as u64,
                        mid_codes,
                        mid_scales,
                        m,
                        cl.f_cpu,
                        h,
                        sc.gu_in_scale * sc.gu_s2,
                        1.0 / sc.down_in_scale,
                    )?;
                    // In-place accumulate directly into sub_out (0 extra add_inplace launch!)
                    self.mfu.w4a4_gemm_tma_5s(
                        &self.gpu.compute,
                        self.sc().mid_map_f_cpu.as_ref().unwrap(),
                        &self.sc().stage_cpu_dn_map.as_ref().unwrap()[s],
                        mid_scales,
                        cbase + cl.down_scales as u64,
                        self.sc().sub_out.ptr(),
                        0,
                        m,
                        h,
                        cl.f_cpu,
                        sc.down_in_scale * sc.down_s2,
                        true,
                    )?;
                }
            } else {
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.sc().x_norm.ptr(),
                    base + lay.gu_codes as u64,
                    base + lay.gu_scales as u64,
                    self.sc().gate_up.ptr(),
                    m,
                    lay.gu_n,
                    h,
                    sc.gu_s2,
                    use_pdl,
                )?;
                self.attn.swiglu_bf16(
                    &self.gpu.compute,
                    self.sc().gate_up.ptr(),
                    self.sc().ffn_mid.ptr(),
                    m,
                    f_layer,
                )?;
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.sc().ffn_mid.ptr(),
                    base + lay.down_codes as u64,
                    base + lay.down_scales as u64,
                    self.sc().sub_out.ptr(),
                    m,
                    h,
                    f_layer,
                    sc.down_s2,
                    use_pdl,
                )?;

                if do_cpu_fsplit {
                    let cl = cpu_lay.unwrap();
                    let ram_idx = l - vram_n;
                    self.sc().h2_d2h_done.synchronize()?;
                    let t_cpu = Instant::now();
                    let pslot = l & 1;
                    let h2_u16 = unsafe {
                        std::slice::from_raw_parts(
                            self.sc().h2_pin.as_slice().as_ptr() as *const u16,
                            m * h,
                        )
                    };
                    let z_u16 = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.as_mut().unwrap().z_mlp_pin[pslot].as_mut_slice().as_mut_ptr() as *mut u16,
                            m * h,
                        )
                    };
                    let cslab = self.weights.as_ref().unwrap().ram_cpu_bufs[ram_idx].as_slice();
                    let gu_c = &cslab[cl.gu_codes..cl.gu_codes + cl.gu_n * (h / 2)];
                    let gu_s = &cslab[cl.gu_scales..cl.gu_scales + cl.gu_n * (h / 16)];
                    let dn_c = &cslab[cl.down_codes..cl.down_codes + h * (cl.f_cpu / 2)];
                    let dn_s = &cslab[cl.down_scales..cl.down_scales + h * (cl.f_cpu / 16)];
                    self.cpu_pool.as_mut().unwrap().run_mlp_fsplit_bf16(
                        h2_u16,
                        gu_c,
                        gu_s,
                        sc.gu_s2,
                        dn_c,
                        dn_s,
                        sc.down_s2,
                        m,
                        h,
                        cl.f_cpu,
                        z_u16,
                    );
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    self.stage_profile.cpu_fsplit_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                    // Zero-copy PCIe LDG directly from mapped pinned host memory -> ZERO H2D stall on compute!
                    let z_mlp_dev = self.sc().z_mlp_pin[pslot]
                        .device_mapped_ptr()
                        .expect("mapped pinned buf")
                        .ptr;
                    self.attn.add_inplace_bf16(
                        &self.gpu.compute,
                        self.sc().sub_out.ptr(),
                        z_mlp_dev,
                        m * h,
                    )?;
                } else if is_ram && cpu_lay.is_some_and(|cl| cl.f_cpu > 0) {
                    let cl = cpu_lay.unwrap();
                    let s = l & 1;
                    let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().x_norm.ptr(),
                        cbase + cl.gu_codes as u64,
                        cbase + cl.gu_scales as u64,
                        self.sc().gate_up.ptr(),
                        m,
                        cl.gu_n,
                        h,
                        sc.gu_s2,
                        false,
                    )?;
                    self.attn.swiglu_bf16(
                        &self.gpu.compute,
                        self.sc().gate_up.ptr(),
                        self.sc().ffn_mid.ptr(),
                        m,
                        cl.f_cpu,
                    )?;
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().ffn_mid.ptr(),
                        cbase + cl.down_codes as u64,
                        cbase + cl.down_scales as u64,
                        self.sc().cpu_z_dev.ptr(),
                        m,
                        h,
                        cl.f_cpu,
                        sc.down_s2,
                        false,
                    )?;
                    self.attn.add_inplace_bf16(
                        &self.gpu.compute,
                        self.sc().sub_out.ptr(),
                        self.sc().cpu_z_dev.ptr(),
                        m * h,
                    )?;
                }
            }
            if let Some(t) = t_ffn {
                self.gpu.compute.synchronize()?;
                self.stage_profile.ffn_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 7. Fused Post-FFN Norm + Residual Add + Next Pre-Attn Norm
            let tap_ptr = if capture_taps {
                if let Some(ti) = TAP_LAYERS.iter().position(|&id| id == l) {
                    if let Some(df) = &self.dflash {
                        if !is_prefill {
                            df.pending_taps.ptr() + (ti * m * h * 2) as u64
                        } else {
                            df.prefill_taps.ptr() + (ti * m * h * 2) as u64
                        }
                    } else {
                        0
                    }
                } else {
                    0
                }
            } else {
                0
            };

            let next_is_last = l + 1 == self.cfg.num_layers;
            let next_in_vram = next_is_last || (l + 1 < vram_n);
            if next_in_vram {
                let next_w = if next_is_last {
                    self.w().final_norm.ptr()
                } else {
                    self.w().vram_layer_bufs[l + 1].ptr() + vram_lay.in_norm as u64
                };
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    self.sc().x_resid.ptr(),
                    self.sc().sub_out.ptr(),
                    base + lay.post_ffn_norm as u64,
                    next_w,
                    self.sc().x_norm.ptr(),
                    tap_ptr,
                    m,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    !next_is_last,
                )?;
                if is_ram {
                    let s = l & 1;
                    compute_done[s].record(&self.gpu.compute)?;
                    stage_in_use[s] = true;
                }
            } else {
                let next_slot = (l + 1) & 1;
                self.gpu.compute.wait_event(&self.gpu.stage_done[next_slot])?;
                let next_w = self.sc().stage_layers[next_slot].ptr() + ram_lay.in_norm as u64;
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    self.sc().x_resid.ptr(),
                    self.sc().sub_out.ptr(),
                    base + lay.post_ffn_norm as u64,
                    next_w,
                    self.sc().x_norm.ptr(),
                    tap_ptr,
                    m,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    true,
                )?;
                if is_ram {
                    let s = l & 1;
                    compute_done[s].record(&self.gpu.compute)?;
                    stage_in_use[s] = true;
                }
            }
        }

        // 8. lm_head
        if capture_all_logits {
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                self.sc().x_norm.ptr(),
                self.w().lm_head_codes.ptr(),
                self.w().lm_head_scales.ptr(),
                self.sc().logits_f32.ptr(),
                m,
                self.cfg.vocab_size,
                h,
                self.w().lm_head_s2,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                false,
            )?;
        } else {
            let last_x = self.sc().x_norm.ptr() + ((m - 1) * h * 2) as u64;
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                last_x,
                self.w().lm_head_codes.ptr(),
                self.w().lm_head_scales.ptr(),
                self.sc().logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                self.w().lm_head_s2,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                false,
            )?;
        }

        Ok(())
    }

    /// Grouped Layer-Major Prefill: streams each RAM layer ONCE per 4096-token super-chunk,
    /// processing 1024-token W4A4 TMA sub-chunks (or 512-token exact W4A16 sub-chunks) in-place!
    fn forward_group_prefill(
        &mut self,
        tokens: &[u32],
        group_start: usize,
        run_lm_head: bool,
        tap_global_start: Option<usize>,
    ) -> EResult<()> {
        let g_len = tokens.len();
        assert!(g_len > 0 && g_len <= PREFILL_SUPER_CHUNK);
        let h = self.cfg.hidden_size;
        let vram_lay = self.w().layout;
        let ram_lay = self.w().ram_layout;
        let cpu_lay = self.w().cpu_layout;
        let full_qkvg_n = vram_lay.qkvg_n;

        let mut emb_bf16 = vec![0u16; g_len * h];
        embed_rows_cpu_bf16(
            tokens,
            &self.w().embed_codes,
            &self.w().embed_scales,
            self.w().embed_s2,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(self.sc().x_group.ptr(), emb_bytes, &self.gpu.compute)?;

        let vram_n = self.w().vram_layers;
        let ram_n = self.w().ram_layer_bufs.len();
        if ram_n > 0 {
            let first_slot = vram_n & 1;
            self.gpu.h2d(
                self.sc().stage_layers[first_slot].ptr(),
                self.w().ram_layer_bufs[0].as_slice(),
                &self.gpu.dma,
            )?;
            if let Some(cbufs) = &self.sc().stage_cpu_gpu {
                self.gpu.h2d(
                    cbufs[first_slot].ptr(),
                    self.w().ram_cpu_bufs[0].as_slice(),
                    &self.gpu.dma,
                )?;
            }
            self.gpu.stage_done[first_slot].record(&self.gpu.dma)?;
        }

        const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
        let compute_done = [Event::new()?, Event::new()?];
        let mut stage_in_use = [false, false];
        let prof = self.stage_profile.enabled;
        let timed = |stream: &nemochonk_cuda::Stream| -> EResult<Instant> {
            stream.synchronize()?;
            Ok(Instant::now())
        };

        let tap_local_lo = tap_global_start.and_then(|t_glob| {
            let g_end = group_start + g_len;
            if g_end > t_glob {
                Some(t_glob.saturating_sub(group_start))
            } else {
                None
            }
        });
        let tap_stride = tap_local_lo.map(|lo| g_len - lo).unwrap_or(0);
        let chunk_cap = if self.runner_cfg.use_w4a4_prefill && self.runner_cfg.use_w4a4_attn_prefill
        {
            PREFILL_CHUNK_W4A4
        } else {
            PREFILL_CHUNK_EXACT
        };

        for l in 0..self.cfg.num_layers {
            let is_ram = l >= vram_n;
            let lay = if is_ram { ram_lay } else { vram_lay };
            let f_layer = lay.f_dim;
            let base = if !is_ram {
                self.w().vram_layer_bufs[l].ptr()
            } else {
                let slot = l & 1;
                let t0 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.gpu.compute.wait_event(&self.gpu.stage_done[slot])?;
                if let Some(t) = t0 {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.dma_wait_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                if l + 1 < self.cfg.num_layers {
                    let next_ram = (l + 1) - vram_n;
                    let next_slot = (l + 1) & 1;
                    if stage_in_use[next_slot] {
                        self.gpu.dma.wait_event(&compute_done[next_slot])?;
                    }
                    self.gpu.h2d(
                        self.sc().stage_layers[next_slot].ptr(),
                        self.w().ram_layer_bufs[next_ram].as_slice(),
                        &self.gpu.dma,
                    )?;
                    if let Some(cbufs) = &self.sc().stage_cpu_gpu {
                        self.gpu.h2d(
                            cbufs[next_slot].ptr(),
                            self.w().ram_cpu_bufs[next_ram].as_slice(),
                            &self.gpu.dma,
                        )?;
                    }
                    self.gpu.stage_done[next_slot].record(&self.gpu.dma)?;
                }
                self.sc().stage_layers[slot].ptr()
            };

            let sc = self.w().layer_scales[l];
            let is_swa = self.cfg.is_sliding[l];
            let k_idx = self.kv.slot_idx[l];
            let (kc_ptr, vc_ptr, win, rcap) = if is_swa {
                (
                    self.kv.swa_k[k_idx].ptr(),
                    self.kv.swa_v[k_idx].ptr(),
                    self.cfg.sliding_window,
                    SWA_RING_CAP,
                )
            } else {
                (
                    self.kv.full_k[k_idx].ptr(),
                    self.kv.full_v[k_idx].ptr(),
                    0usize,
                    0usize,
                )
            };
            let gate_col_off =
                (self.cfg.num_q_heads + 2 * self.cfg.num_kv_heads) * self.cfg.head_dim;
            let tap_idx = TAP_LAYERS.iter().position(|&id| id == l);

            // If continuing a multi-super-chunk prefill with FP8 FA2, pre-quantize prior KV history ONCE per layer!
            if self.runner_cfg.use_w4a4_prefill
                && self.runner_cfg.use_fp8_attn_prefill
                && g_len >= 128
                && group_start > 0
            {
                let k_hist_begin = if win > 0 {
                    group_start.saturating_sub(win - 1)
                } else {
                    0
                };
                let k_hist_count = group_start - k_hist_begin;
                if k_hist_count > 0 {
                    let t_kvq = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                    self.mfu.kv_bf16_to_fp8(
                        &self.gpu.compute,
                        kc_ptr,
                        vc_ptr,
                        self.sc().k_fp8_ws.ptr(),
                        self.sc().v_fp8_ws.ptr(),
                        self.sc().k_scale_ws.ptr(),
                        self.sc().v_scale_ws.ptr(),
                        k_hist_begin,
                        k_hist_count,
                        self.cfg.num_kv_heads,
                        rcap,
                    )?;
                    if let Some(t) = t_kvq {
                        self.gpu.compute.synchronize()?;
                        self.stage_profile.attn_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }

            let mut sub_off = 0usize;
            while sub_off < g_len {
                let m = (g_len - sub_off).min(chunk_cap);
                let x_sub = self.sc().x_group.ptr() + (sub_off * h * 2) as u64;
                let use_w4a4_ffn = self.runner_cfg.use_w4a4_prefill && m > MAX_VERIFY_COLS;
                let use_w4a4_attn = self.runner_cfg.use_w4a4_prefill
                    && self.runner_cfg.use_w4a4_attn_prefill
                    && m >= 256;
                let use_w4a4_o = self.runner_cfg.use_w4a4_prefill
                    && self.runner_cfg.use_w4a4_o_prefill
                    && m >= 256;
                let use_w4a8_attn = self.runner_cfg.use_w4a4_prefill
                    && !use_w4a4_attn
                    && self.runner_cfg.use_w4a8_attn_prefill
                    && m >= 128;
                let use_w4a8_o = self.runner_cfg.use_w4a4_prefill
                    && !use_w4a4_o
                    && self.runner_cfg.use_w4a8_attn_prefill
                    && m >= 128;
                let use_fp8_attn = self.runner_cfg.use_w4a4_prefill
                    && self.runner_cfg.use_fp8_attn_prefill
                    && m >= 256;

                // 1 + 2. Fused Pre-Attention Norm + qkvg!
                let t_qkv = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.launch_qkvg_prefill(
                    l,
                    is_ram,
                    base,
                    lay,
                    cpu_lay,
                    sc,
                    x_sub,
                    true,
                    m,
                    use_w4a4_attn,
                    use_w4a8_attn,
                )?;
                if let Some(t) = t_qkv {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 3. QK-prep + KV store + 254 TF FP8 QMMA.SF (or BF16 MMA) FlashAttention-2
                let t_attn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.qk_prep_kv_store(
                    &self.gpu.compute,
                    self.sc().qkvg.ptr(),
                    0,
                    0,
                    self.sc().q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    m,
                    group_start + sub_off,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    full_qkvg_n,
                    self.cfg.qk_scale_factor,
                    self.cfg.rms_norm_eps,
                    self.cfg.rope_theta[l],
                    rcap as i32,
                    false,
                )?;
                if use_fp8_attn {
                    self.mfu.kv_bf16_to_fp8(
                        &self.gpu.compute,
                        kc_ptr,
                        vc_ptr,
                        self.sc().k_fp8_ws.ptr(),
                        self.sc().v_fp8_ws.ptr(),
                        self.sc().k_scale_ws.ptr(),
                        self.sc().v_scale_ws.ptr(),
                        group_start + sub_off,
                        m,
                        self.cfg.num_kv_heads,
                        rcap,
                    )?;
                    self.mfu.gqa_prefill_fp8_qmma(
                        &self.gpu.compute,
                        self.sc().q_prep.ptr(),
                        self.sc().k_fp8_ws.ptr(),
                        self.sc().v_fp8_ws.ptr(),
                        self.sc().k_scale_ws.ptr(),
                        self.sc().v_scale_ws.ptr(),
                        self.sc().qkvg.ptr(),
                        self.sc().attn_out.ptr(),
                        m,
                        group_start + sub_off,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        win,
                        rcap,
                        full_qkvg_n,
                        gate_col_off,
                    )?;
                } else {
                    self.attn.gqa_prefill(
                        &self.gpu.compute,
                        self.sc().q_prep.ptr(),
                        kc_ptr,
                        vc_ptr,
                        self.sc().qkvg.ptr(),
                        self.sc().attn_out.ptr(),
                        m,
                        group_start + sub_off,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        win,
                        rcap,
                        full_qkvg_n,
                        gate_col_off,
                    )?;
                }
                if let Some(t) = t_attn {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.attn_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 4. o_proj
                let t_o = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.launch_o_prefill(
                    l,
                    is_ram,
                    base,
                    lay,
                    cpu_lay,
                    sc,
                    m,
                    use_w4a4_o,
                    use_w4a8_o,
                )?;
                if let Some(t) = t_o {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 5. Fused Post-Attn Norm + Resid + Pre-FFN Norm (+ NVFP4 A4 Quant for W4A4 FFN!)
                let t_n1 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                if use_w4a4_ffn {
                    self.mfu.norm_resid_norm_quant_a4(
                        &self.gpu.compute,
                        x_sub,
                        self.sc().sub_out.ptr(),
                        base + lay.post_attn_norm as u64,
                        base + lay.pre_ffn_norm as u64,
                        self.sc().a_codes.ptr(),
                        self.sc().a_scales.ptr(),
                        m,
                        h,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_norm_eps,
                        1.0 / sc.gu_in_scale,
                    )?;
                } else {
                    self.attn.norm_resid_norm(
                        &self.gpu.compute,
                        x_sub,
                        self.sc().sub_out.ptr(),
                        base + lay.post_attn_norm as u64,
                        base + lay.pre_ffn_norm as u64,
                        self.sc().x_norm.ptr(),
                        0,
                        m,
                        h,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_norm_eps,
                        true,
                    )?;
                }
                if let Some(t) = t_n1 {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.norm_other_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 6. SwiGLU FFN (ZERO-DRAM-ROUND-TRIP Fused gate_up + SwiGLU + NVFP4 A4 Quant TMA OMMA.SF!)
                let t_ffn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                let has_cpu_f = is_ram && cpu_lay.is_some_and(|cl| cl.f_cpu > 0);
                if use_w4a4_ffn {
                    let (gu_map, dn_map, mid_map_dn) = if !is_ram {
                        (
                            &self.sc().vram_gu_maps[l],
                            &self.sc().vram_dn_maps[l],
                            &self.sc().mid_map_f,
                        )
                    } else {
                        let s = l & 1;
                        (
                            &self.sc().stage_gu_maps[s],
                            &self.sc().stage_dn_maps[s],
                            &self.sc().mid_map_f_gpu,
                        )
                    };
                    let mid_codes = self.sc().gate_up.ptr();
                    let mid_scales = mid_codes + MID_SCALES_OFFSET;
                    self.mfu.w4a4_gemm_tma_swiglu_quant(
                        &self.gpu.compute,
                        &self.sc().a_map_h,
                        gu_map,
                        self.sc().a_scales.ptr(),
                        base + lay.gu_scales as u64,
                        mid_codes,
                        mid_scales,
                        m,
                        f_layer,
                        h,
                        sc.gu_in_scale * sc.gu_s2,
                        1.0 / sc.down_in_scale,
                    )?;
                    self.mfu.w4a4_gemm_tma_5s(
                        &self.gpu.compute,
                        mid_map_dn,
                        dn_map,
                        mid_scales,
                        base + lay.down_scales as u64,
                        self.sc().sub_out.ptr(),
                        0,
                        m,
                        h,
                        f_layer,
                        sc.down_in_scale * sc.down_s2,
                        false,
                    )?;
                    if has_cpu_f {
                        let cl = cpu_lay.unwrap();
                        let s = l & 1;
                        let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                        self.mfu.w4a4_gemm_tma_swiglu_quant(
                            &self.gpu.compute,
                            &self.sc().a_map_h,
                            &self.sc().stage_cpu_gu_map.as_ref().unwrap()[s],
                            self.sc().a_scales.ptr(),
                            cbase + cl.gu_scales as u64,
                            mid_codes,
                            mid_scales,
                            m,
                            cl.f_cpu,
                            h,
                            sc.gu_in_scale * sc.gu_s2,
                            1.0 / sc.down_in_scale,
                        )?;
                        self.mfu.w4a4_gemm_tma_5s(
                            &self.gpu.compute,
                            self.sc().mid_map_f_cpu.as_ref().unwrap(),
                            &self.sc().stage_cpu_dn_map.as_ref().unwrap()[s],
                            mid_scales,
                            cbase + cl.down_scales as u64,
                            self.sc().sub_out.ptr(),
                            0,
                            m,
                            h,
                            cl.f_cpu,
                            sc.down_in_scale * sc.down_s2,
                            true,
                        )?;
                    }
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().x_norm.ptr(),
                        base + lay.gu_codes as u64,
                        base + lay.gu_scales as u64,
                        self.sc().gate_up.ptr(),
                        m,
                        lay.gu_n,
                        h,
                        sc.gu_s2,
                        false,
                    )?;
                    self.attn.swiglu_bf16(
                        &self.gpu.compute,
                        self.sc().gate_up.ptr(),
                        self.sc().ffn_mid.ptr(),
                        m,
                        f_layer,
                    )?;
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.sc().ffn_mid.ptr(),
                        base + lay.down_codes as u64,
                        base + lay.down_scales as u64,
                        self.sc().sub_out.ptr(),
                        m,
                        h,
                        f_layer,
                        sc.down_s2,
                        false,
                    )?;
                    if has_cpu_f {
                        let cl = cpu_lay.unwrap();
                        let s = l & 1;
                        let cbase = self.sc().stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                        self.nvfp4.w4a16_slicedk_gemm(
                            &self.gpu.compute,
                            self.sc().x_norm.ptr(),
                            cbase + cl.gu_codes as u64,
                            cbase + cl.gu_scales as u64,
                            self.sc().gate_up.ptr(),
                            m,
                            cl.gu_n,
                            h,
                            sc.gu_s2,
                            false,
                        )?;
                        self.attn.swiglu_bf16(
                            &self.gpu.compute,
                            self.sc().gate_up.ptr(),
                            self.sc().ffn_mid.ptr(),
                            m,
                            cl.f_cpu,
                        )?;
                        self.nvfp4.w4a16_slicedk_gemm(
                            &self.gpu.compute,
                            self.sc().ffn_mid.ptr(),
                            cbase + cl.down_codes as u64,
                            cbase + cl.down_scales as u64,
                            self.sc().cpu_z_dev.ptr(),
                            m,
                            h,
                            cl.f_cpu,
                            sc.down_s2,
                            false,
                        )?;
                        self.attn.add_inplace_bf16(
                            &self.gpu.compute,
                            self.sc().sub_out.ptr(),
                            self.sc().cpu_z_dev.ptr(),
                            m * h,
                        )?;
                    }
                }
                if let Some(t) = t_ffn {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.ffn_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 7. Post-FFN norm + resid in-place on `x_sub`
                let t_n2 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    x_sub,
                    self.sc().sub_out.ptr(),
                    base + lay.post_ffn_norm as u64,
                    0,
                    0,
                    0,
                    m,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    false,
                )?;
                if let (Some(ti), Some(lo), Some(df)) = (tap_idx, tap_local_lo, &self.dflash) {
                    let sub_end = sub_off + m;
                    if sub_end > lo {
                        let copy_lo = lo.max(sub_off);
                        let copy_n = sub_end - copy_lo;
                        let src = x_sub + ((copy_lo - sub_off) * h * 2) as u64;
                        let dst = df.prefill_taps.ptr()
                            + ((ti * tap_stride + (copy_lo - lo)) * h * 2) as u64;
                        self.gpu.d2d(dst, src, copy_n * h * 2, &self.gpu.compute)?;
                    }
                }
                if let Some(t) = t_n2 {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.norm_other_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                sub_off += m;
            }

            if l >= vram_n {
                let s = l & 1;
                compute_done[s].record(&self.gpu.compute)?;
                stage_in_use[s] = true;
            }
        }

        if let Some(lo) = tap_local_lo {
            if tap_stride > 0 {
                if let Some(df) = &self.dflash {
                    let tap_ptr = df.prefill_taps.ptr();
                    self.materialize_dflash2_context(
                        tap_ptr,
                        tap_stride,
                        tap_stride,
                        group_start + lo,
                    )?;
                }
            }
        }

        if run_lm_head {
            let last_x = self.sc().x_group.ptr() + ((g_len - 1) * h * 2) as u64;
            self.attn.rms_norm(
                &self.gpu.compute,
                last_x,
                self.w().final_norm.ptr(),
                self.sc().x_norm.ptr(),
                1,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                self.sc().x_norm.ptr(),
                self.w().lm_head_codes.ptr(),
                self.w().lm_head_scales.ptr(),
                self.sc().logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                self.w().lm_head_s2,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                false,
            )?;
        }

        Ok(())
    }

    /// Zero-d2d-loop context materialization: 1-launch tap repack + strided KV ring store!
    pub(crate) fn materialize_dflash2_context(
        &mut self,
        tap_buf_ptr: u64,
        stride_m: usize,
        count: usize,
        start_pos: usize,
    ) -> EResult<()> {
        let Some(df) = &mut self.dflash else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        let h = df.weights.cfg.hidden_size;
        let n_taps = df.weights.cfg.target_layer_ids.len();
        let n_kv = df.weights.cfg.num_kv_heads;
        let head_dim = df.weights.cfg.head_dim;
        let kv_dim = n_kv * head_dim;

        let mut off = 0usize;
        while off < count {
            let b = (count - off).min(MAX_VERIFY_COLS);
            let packed_ptr = if let Some(ps) = &self.puli {
                ps.tap_pack_buf.ptr()
            } else {
                self.scratch.as_ref().unwrap().gate_up.ptr()
            };
            // 1 launch instead of 5*b individual cuMemcpyDtoDAsync calls!
            self.mfu.repack_taps_bf16(
                &self.gpu.compute,
                tap_buf_ptr,
                packed_ptr,
                stride_m,
                off,
                b,
                n_taps,
                h,
            )?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                packed_ptr,
                df.weights.fc_codes.ptr(),
                df.weights.fc_scales.ptr(),
                df.blk_sub.ptr(),
                b,
                h,
                n_taps * h,
                df.weights.fc_s2,
                false,
            )?;
            self.attn.rms_norm(
                &self.gpu.compute,
                df.blk_sub.ptr(),
                df.weights.hidden_norm.ptr(),
                df.ctx_fused.ptr(),
                b,
                h,
                df.weights.cfg.rms_norm_eps,
                false,
            )?;

            let q_rows = df.weights.cfg.num_q_heads * head_dim;
            let kv_codes_off = (q_rows * (h / 2)) as u64;
            let kv_scales_off = (q_rows * (h / 16)) as u64;
            for l in 0..df.weights.cfg.num_layers {
                let lw = &df.weights.layers[l];
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    df.ctx_fused.ptr(),
                    lw.qkv_codes.ptr() + kv_codes_off,
                    lw.qkv_scales.ptr() + kv_scales_off,
                    df.ctx_kv_tmp.ptr(),
                    b,
                    2 * kv_dim,
                    h,
                    lw.qkv_s2,
                    false,
                )?;
                // Directly reads interleaved [b, 2*kv_dim] -> 0 d2d copies!
                self.mfu.dflash2_ctx_kv_store_strided(
                    &self.gpu.compute,
                    df.ctx_kv_tmp.ptr(),
                    lw.k_norm.ptr(),
                    df.ctx_k[l].ptr(),
                    df.ctx_v[l].ptr(),
                    b,
                    start_pos + off,
                    n_kv,
                    DFLASH_RING_CAP,
                    df.weights.cfg.rms_norm_eps,
                    df.weights.cfg.rope_theta,
                )?;
            }
            off += b;
        }
        Ok(())
    }

    /// Record the full DFlash2 GPU forward pass for `k_draft` columns onto `self.gpu.compute`.
    fn record_dflash2_body(&self, k_draft: usize) -> EResult<()> {
        let df = self.dflash.as_ref().expect("dflash2 enabled");
        let c = &df.weights.cfg;
        let w_cols = k_draft + 1;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let n_q = c.num_q_heads;
        let n_kv = c.num_kv_heads;
        let head_dim = c.head_dim;
        let qkv_n = (n_q + 2 * n_kv) * head_dim;
        let conv_out_n = 4 * (h / c.conv_group_size);

        self.gpu.d2d(
            df.blk_x.ptr() + (h * 2) as u64,
            df.blk_x_mask.ptr() + (h * 2) as u64,
            k_draft * h * 2,
            &self.gpu.compute,
        )?;

        for l in 0..c.num_layers {
            let lw = &df.weights.layers[l];
            self.attn.rms_norm(
                &self.gpu.compute,
                df.blk_x.ptr(),
                lw.in_norm.ptr(),
                df.blk_norm.ptr(),
                w_cols,
                h,
                c.rms_norm_eps,
                false,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.attn_conv_proj.ptr(),
                df.blk_norm.ptr(),
                df.blk_conv_d.ptr(),
                w_cols,
                conv_out_n,
                h,
                false,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                df.blk_norm.ptr(),
                df.blk_conv_d.ptr(),
                lw.attn_conv_base.ptr(),
                0,
                df.blk_conv_y.ptr(),
                w_cols,
                h,
                c.conv_group_size,
                0,
            )?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                df.blk_conv_y.ptr(),
                lw.qkv_codes.ptr(),
                lw.qkv_scales.ptr(),
                df.blk_qkv.ptr(),
                w_cols,
                qkv_n,
                h,
                lw.qkv_s2,
                true,
            )?;
            self.attn.dflash2_blk_qk_prep_graph(
                &self.gpu.compute,
                df.blk_qkv.ptr(),
                lw.q_norm.ptr(),
                lw.k_norm.ptr(),
                df.blk_q.ptr(),
                df.blk_k.ptr(),
                df.blk_v.ptr(),
                df.graph_params.ptr(),
                w_cols,
                n_q,
                n_kv,
                qkv_n,
                c.rms_norm_eps,
                c.rope_theta,
            )?;
            // 16x-less-DRAM shared-KV tiled non-causal SWA!
            self.mfu.dflash2_noncausal_swa_tiled_graph(
                &self.gpu.compute,
                df.blk_q.ptr(),
                df.blk_k.ptr(),
                df.blk_v.ptr(),
                df.ctx_k[l].ptr(),
                df.ctx_v[l].ptr(),
                df.blk_attn.ptr(),
                df.graph_params.ptr(),
                w_cols,
                n_q,
                n_kv,
                c.sliding_window,
                DFLASH_RING_CAP,
            )?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                df.blk_attn.ptr(),
                lw.o_codes.ptr(),
                lw.o_scales.ptr(),
                df.blk_sub.ptr(),
                w_cols,
                h,
                n_q * head_dim,
                lw.o_s2,
                true,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                df.blk_sub.ptr(),
                df.blk_conv_d.ptr(),
                lw.attn_conv_base.ptr(),
                df.blk_x.ptr(),
                df.blk_x.ptr(),
                w_cols,
                h,
                c.conv_group_size,
                1,
            )?;

            self.attn.rms_norm(
                &self.gpu.compute,
                df.blk_x.ptr(),
                lw.post_norm.ptr(),
                df.blk_norm.ptr(),
                w_cols,
                h,
                c.rms_norm_eps,
                false,
            )?;
            self.bf16.linear(
                &self.gpu.compute,
                lw.mlp_conv_proj.ptr(),
                df.blk_norm.ptr(),
                df.blk_conv_d.ptr(),
                w_cols,
                conv_out_n,
                h,
                false,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                df.blk_norm.ptr(),
                df.blk_conv_d.ptr(),
                lw.mlp_conv_base.ptr(),
                0,
                df.blk_conv_y.ptr(),
                w_cols,
                h,
                c.conv_group_size,
                0,
            )?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                df.blk_conv_y.ptr(),
                lw.gu_codes.ptr(),
                lw.gu_scales.ptr(),
                df.blk_gu.ptr(),
                w_cols,
                2 * f,
                h,
                lw.gu_s2,
                true,
            )?;
            self.attn.swiglu_bf16(
                &self.gpu.compute,
                df.blk_gu.ptr(),
                df.blk_mid.ptr(),
                w_cols,
                f,
            )?;
            self.nvfp4.w4a16_slicedk_gemm(
                &self.gpu.compute,
                df.blk_mid.ptr(),
                lw.down_codes.ptr(),
                lw.down_scales.ptr(),
                df.blk_sub.ptr(),
                w_cols,
                h,
                f,
                lw.down_s2,
                true,
            )?;
            self.attn.dflash2_dynamic_conv(
                &self.gpu.compute,
                df.blk_sub.ptr(),
                df.blk_conv_d.ptr(),
                lw.mlp_conv_base.ptr(),
                df.blk_x.ptr(),
                df.blk_x.ptr(),
                w_cols,
                h,
                c.conv_group_size,
                1,
            )?;
        }

        let mask_x = df.blk_x.ptr() + (h * 2) as u64;
        self.attn.rms_norm(
            &self.gpu.compute,
            mask_x,
            df.weights.final_norm.ptr(),
            df.blk_norm.ptr(),
            k_draft,
            h,
            c.rms_norm_eps,
            false,
        )?;
        if let Some(ps) = &self.puli {
            ps.kernels.fwht512(
                &self.gpu.compute,
                df.blk_norm.ptr(),
                ps.weights.lm_head_d.ptr(),
                ps.x_rot_q.ptr(),
                k_draft,
                h,
                false,
            )?;
            ps.kernels.q4_linear(
                &self.gpu.compute,
                ps.x_rot_q.ptr(),
                ps.weights.lm_head_q.ptr(),
                ps.weights.lm_head_s.ptr(),
                df.raw_logits.ptr(),
                k_draft,
                self.cfg.vocab_size,
                h,
                1.0,
                0.0,
                0,
                false,
            )?;
        } else {
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                df.blk_norm.ptr(),
                self.w().lm_head_codes.ptr(),
                self.w().lm_head_scales.ptr(),
                df.raw_logits.ptr(),
                k_draft,
                self.cfg.vocab_size,
                h,
                self.w().lm_head_s2,
                1.0,
                0.0,
                true,
            )?;
        }
        // Single-pass exact Group-64 Max Top-16 (glimmer-bar style, 16x less DRAM traffic!)
        self.mfu.dflash2_topk16_g64(
            &self.gpu.compute,
            df.raw_logits.ptr(),
            df.cand_ids.ptr(),
            df.cand_vals.ptr(),
            k_draft,
            self.cfg.vocab_size,
            self.cfg.vocab_size,
        )?;
        self.bf16.linear(
            &self.gpu.compute,
            df.weights.sel_hidden_proj.ptr(),
            df.blk_norm.ptr(),
            df.sel_g.ptr(),
            k_draft,
            c.selector_rank,
            h,
            false,
        )?;
        self.mfu.dflash2_selector_walk_conf_graph(
            &self.gpu.compute,
            df.cand_ids.ptr(),
            df.cand_vals.ptr(),
            df.sel_g.ptr(),
            df.weights.sel_pred_cb.ptr(),
            df.weights.sel_succ_cb.ptr(),
            df.out_drafts.ptr(),
            df.out_conf.ptr(),
            df.graph_params.ptr(),
            k_draft,
        )?;
        Ok(())
    }

    /// Draft `k_draft` tokens in one CUDA-Graphed VRAM-resident DFlash2 pass,
    /// returning `(drafts, min_step_prob, prod_step_prob)` for confidence-gated chaining!
    pub(crate) fn draft_dflash2_with_conf(
        &mut self,
        anchor_id: u32,
        frontier: usize,
        ctx_end: usize,
        k_draft: usize,
        temperature: f32,
        seed: u64,
    ) -> EResult<(Vec<u32>, f32, f32)> {
        let h = self.cfg.hidden_size;

        let need_mask_upload = !self.dflash.as_ref().expect("dflash2 enabled").mask_uploaded;
        if need_mask_upload {
            let mask_id = self.dflash.as_ref().unwrap().weights.cfg.mask_token_id;
            let eps = self.dflash.as_ref().unwrap().weights.cfg.rms_norm_eps;
            let mut one_mask = vec![0u16; h];
            if let Some(ps) = &self.puli {
                embed_rows_puli_cpu_bf16(
                    &[mask_id],
                    &ps.weights.emb_q,
                    &ps.weights.emb_s,
                    &ps.weights.emb_d,
                    h,
                    false,
                    eps,
                    &mut one_mask,
                );
            } else {
                embed_rows_cpu_bf16(
                    &[mask_id],
                    &self.w().embed_codes,
                    &self.w().embed_scales,
                    self.w().embed_s2,
                    h,
                    false,
                    eps,
                    &mut one_mask,
                );
            }
            let mut all_mask = vec![0u16; DFLASH_MAX_W * h];
            for r in 0..DFLASH_MAX_W {
                all_mask[r * h..(r + 1) * h].copy_from_slice(&one_mask);
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(all_mask.as_ptr() as *const u8, all_mask.len() * 2)
            };
            let dst = self.dflash.as_ref().unwrap().blk_x_mask.ptr();
            self.gpu.h2d(dst, bytes, &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            self.dflash.as_mut().unwrap().mask_uploaded = true;
        }

        let has_graph = self.dflash.as_ref().unwrap().graphs.contains_key(&k_draft);
        if !has_graph {
            self.gpu.compute.synchronize()?;
            self.gpu.compute.begin_capture(CaptureMode::ThreadLocal)?;
            let cap_res = self.record_dflash2_body(k_draft);
            let graph = self.gpu.compute.end_capture()?;
            cap_res?;
            let exec = graph.instantiate()?;
            exec.upload(&self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            self.dflash.as_mut().unwrap().graphs.insert(k_draft, exec);
        }

        let eps = self.dflash.as_ref().unwrap().weights.cfg.rms_norm_eps;
        let df = self.dflash.as_mut().unwrap();
        {
            let anchor_u16 = unsafe {
                std::slice::from_raw_parts_mut(
                    df.anchor_emb_pin.as_mut_slice().as_mut_ptr() as *mut u16,
                    h,
                )
            };
            if let Some(ps) = &self.puli {
                embed_rows_puli_cpu_bf16(
                    &[anchor_id],
                    &ps.weights.emb_q,
                    &ps.weights.emb_s,
                    &ps.weights.emb_d,
                    h,
                    false,
                    eps,
                    anchor_u16,
                );
            } else {
                embed_rows_cpu_bf16(
                    &[anchor_id],
                    &self.weights.as_ref().unwrap().embed_codes,
                    &self.weights.as_ref().unwrap().embed_scales,
                    self.weights.as_ref().unwrap().embed_s2,
                    h,
                    false,
                    eps,
                    anchor_u16,
                );
            }
            let params = DFlash2GraphParams {
                frontier: frontier as i32,
                ctx_end: ctx_end as i32,
                anchor_id,
                temperature,
                seed,
            };
            let p_bytes = unsafe {
                std::slice::from_raw_parts(
                    (&params as *const DFlash2GraphParams) as *const u8,
                    std::mem::size_of::<DFlash2GraphParams>(),
                )
            };
            df.params_pin.as_mut_slice()[..p_bytes.len()].copy_from_slice(p_bytes);
        }
        self.gpu.h2d(
            df.blk_x.ptr(),
            &df.anchor_emb_pin.as_slice()[..h * 2],
            &self.gpu.compute,
        )?;
        self.gpu.h2d(
            df.graph_params.ptr(),
            &df.params_pin.as_slice()[..std::mem::size_of::<DFlash2GraphParams>()],
            &self.gpu.compute,
        )?;
        df.graphs[&k_draft].launch(&self.gpu.compute)?;
        self.gpu.d2h(
            &mut df.out_drafts_pin.as_mut_slice()[..k_draft * 4],
            df.out_drafts.ptr(),
            &self.gpu.compute,
        )?;
        self.gpu.d2h(
            &mut df.out_conf_pin.as_mut_slice()[..8],
            df.out_conf.ptr(),
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;

        let drafts_u32 = unsafe {
            std::slice::from_raw_parts(df.out_drafts_pin.as_slice().as_ptr() as *const u32, k_draft)
        };
        let conf_f32 = unsafe {
            std::slice::from_raw_parts(df.out_conf_pin.as_slice().as_ptr() as *const f32, 2)
        };
        Ok((drafts_u32.to_vec(), conf_f32[0], conf_f32[1]))
    }

    pub(crate) fn read_logits_rows(&self, rows: usize) -> EResult<Vec<f32>> {
        let n = rows * self.cfg.vocab_size;
        let mut out = vec![0.0f32; n];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        let lptr = if let Some(ps) = &self.puli {
            ps.logits_f32.ptr()
        } else {
            self.sc().logits_f32.ptr()
        };
        self.gpu.d2h(bytes, lptr, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }

    fn greedy_argmax_rows(&self, rows: usize) -> EResult<Vec<u32>> {
        let (lptr, aptr) = if let Some(ps) = &self.puli {
            (ps.logits_f32.ptr(), ps.argmax_ids.ptr())
        } else {
            (self.sc().logits_f32.ptr(), self.sc().argmax_ids.ptr())
        };
        self.attn.argmax_rows_f32(
            &self.gpu.compute,
            lptr,
            aptr,
            rows,
            self.cfg.vocab_size,
        )?;
        let mut out = vec![0u32; rows];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, rows * 4) };
        self.gpu.d2h(bytes, aptr, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }
}

impl ModelRunner for MuseRunner {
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
        let n = prompt_ids.len();
        if n == 0 {
            return Ok(0);
        }
        if self.puli.is_some() {
            return self.prefill_puli_tokens(prompt_ids);
        }
        let use_df = self.dflash.is_some();
        let tap_glob = use_df.then(|| n.saturating_sub(DFLASH_RING_CAP));

        if n <= PREFILL_CHUNK_EXACT {
            self.forward_target(prompt_ids, 0, false, use_df)?;
            if use_df {
                let tap_ptr = self.dflash.as_ref().unwrap().prefill_taps.ptr();
                self.materialize_dflash2_context(tap_ptr, n, n, 0)?;
            }
            self.gpu.compute.synchronize()?;
            self.pos = n;
            return Ok(n);
        }

        let super_cap = self.sc().x_group.len() / (self.cfg.hidden_size * 2);
        let mut off = 0usize;
        while off < n {
            let g_len = (n - off).min(super_cap);
            let is_last = off + g_len == n;
            self.forward_group_prefill(&prompt_ids[off..off + g_len], off, is_last, tap_glob)?;
            off += g_len;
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

        let tokenizer = self.tokenizer.clone();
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
            let delta = tokenizer.decode(&[id], false).unwrap_or_default();
            emitted.push(id);
            full_text.push_str(&delta);
            let keep = on_token(&GeneratedToken { id, text: delta });
            if tokenizer.is_eos(id) {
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

        let mut pld = PldIndex::new();
        if self.runner_cfg.use_pld_suffix {
            pld.extend(prompt_ids);
            pld.push(first_tok);
        }

        let use_spec = self.dflash.is_some() && opts.use_mtp.unwrap_or(true);
        let max_k1 = self.runner_cfg.draft_k.clamp(1, 15);
        let explicit_k2 = self.runner_cfg.draft_chain_k2.min(15);
        let mut last_acc = 0usize;
        let mut cur_tok = first_tok;
        let t_dec = Instant::now();
        let mut decode_tokens = 0usize;

        while emitted.len() < opts.max_tokens && self.pos + 1 < self.runner_cfg.ctx {
            if use_spec {
                let rem_budget = opts.max_tokens - emitted.len();
                let rem_ctx = self.runner_cfg.ctx - self.pos - 1;
                let max_total = rem_budget.min(rem_ctx).min(MAX_VERIFY_COLS - 1);
                let k1 = max_k1.min(max_total);
                if k1 >= 1 {
                    let t_dr = Instant::now();
                    // Adaptive PLD Burst Verify (glimmer-bar style): on exact >= 8-token suffix match
                    // with >= 12 continuation tokens, skip DFlash2 (0.0 ms draft!) and burst-verify up to 31 tokens!
                    let burst = if self.runner_cfg.use_pld_suffix && explicit_k2 == 0 {
                        pld.burst_draft(8, 12, max_total)
                    } else {
                        None
                    };
                    let drafts = if let Some(b_drafts) = burst {
                        self.stage_profile.pld_ext_tokens += b_drafts.len() as u64;
                        b_drafts
                    } else {
                        let (mut d1, _min_p, _prod_p) = self.draft_dflash2_with_conf(
                            cur_tok,
                            self.pos,
                            self.pos,
                            k1,
                            opts.temperature,
                            opts.seed,
                        )?;
                        self.stage_profile.draft_calls += 1;

                        // Adaptive 2-Step Chained DFlash2: only trigger when previous round achieved
                        // 100% acceptance (`last_acc == k1`), avoiding wasted CPU verify work!
                        let rem_after_k1 = max_total.saturating_sub(k1);
                        let want_k2 = if explicit_k2 > 0 {
                            explicit_k2.min(rem_after_k1)
                        } else if self.runner_cfg.adaptive_chain
                            && k1 == max_k1
                            && rem_after_k1 >= 4
                            && last_acc == k1
                        {
                            rem_after_k1.min(15)
                        } else {
                            0
                        };
                        if want_k2 >= 1 && k1 == max_k1 {
                            let anchor2 = d1[k1 - 1];
                            let (drafts2, _, _) = self.draft_dflash2_with_conf(
                                anchor2,
                                self.pos + k1,
                                self.pos,
                                want_k2,
                                opts.temperature,
                                opts.seed,
                            )?;
                            d1.extend_from_slice(&drafts2);
                            self.stage_profile.draft_calls += 1;
                            self.stage_profile.chain2_triggers += 1;
                        }
                        d1
                    };

                    self.stage_profile.draft_ms += t_dr.elapsed().as_secs_f64() * 1e3;
                    let k = drafts.len();
                    let mut verify_ids = Vec::with_capacity(k + 1);
                    verify_ids.push(cur_tok);
                    verify_ids.extend_from_slice(&drafts);
                    let w = verify_ids.len();

                    let t_ver = Instant::now();
                    self.forward_target(&verify_ids, self.pos, true, true)?;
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
                    self.stage_profile.verify_ms += t_ver.elapsed().as_secs_f64() * 1e3;

                    let mut acc = 0usize;
                    while acc < k && target_toks[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let committed = acc + 1;
                    last_acc = acc;
                    self.total_rounds += 1;
                    self.total_drafts += k as u64;
                    self.total_accepted += acc as u64;

                    let t_mat = Instant::now();
                    let tap_ptr = self.dflash.as_ref().unwrap().pending_taps.ptr();
                    self.materialize_dflash2_context(tap_ptr, w, committed, self.pos)?;
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.materialize_ms += t_mat.elapsed().as_secs_f64() * 1e3;
                    self.pos += committed;

                    let mut keep_going = true;
                    for &draft_id in &drafts[..acc] {
                        if self.runner_cfg.use_pld_suffix {
                            pld.push(draft_id);
                        }
                        decode_tokens += 1;
                        if !emit_tok(draft_id, &mut emitted, &mut full_text, &mut finish, on_token)
                        {
                            keep_going = false;
                            break;
                        }
                    }
                    if !keep_going {
                        break;
                    }
                    let bonus = target_toks[acc];
                    if self.runner_cfg.use_pld_suffix {
                        pld.push(bonus);
                    }
                    decode_tokens += 1;
                    if !emit_tok(bonus, &mut emitted, &mut full_text, &mut finish, on_token) {
                        break;
                    }
                    cur_tok = bonus;
                    continue;
                }
            }

            // Single-token fallback decode
            self.forward_target(&[cur_tok], self.pos, true, false)?;
            let next_tok = if opts.temperature <= 0.0 {
                self.greedy_argmax_rows(1)?[0]
            } else {
                let logits = self.read_logits_rows(1)?;
                sample_shared_gumbel(&logits, self.pos as u64, sample_cfg)
            };
            self.pos += 1;
            if self.runner_cfg.use_pld_suffix {
                pld.push(next_tok);
            }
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
