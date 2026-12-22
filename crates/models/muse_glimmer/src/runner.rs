//! Muse-Glimmer-1.5-30B-NVFP4 + DFlash2 RTX 5070 (`sm_120a`) inference runner.
//!
//! Features:
//! - Automatic 2-tier VRAM + Pinned DDR5 placement respecting 1 GiB VRAM / 4 GiB RAM floors
//! - Double-buffered single-DMA PCIe Gen5 x16 layer streaming overlapped with GPU compute
//! - 472 TFLOPS Blackwell `OMMA.SF` W4A4 2D-TMA prefill (`M > 16`)
//! - Bit-exact `0 ULP` column-stable PTX 9.2 W4A16 decode & verify (`M <= 16`)
//! - Native VRAM-resident DFlash2 block-diffusion drafter (`K = 15`, 16x PCIe amortization)
//!   with zero-rollback target SWA rings (`cap = 2063`) and lossless Shared-Gumbel coupling

use crate::config::{DFlash2Config, MuseConfig};
use crate::cpu_fsplit::CpuFSplitPool;
use crate::weights::{DFlash2Weights, MuseWeights};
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

const SWA_RING_CAP: usize = 2079; // sliding_window (2048) + max_verify (32) - 1 => zero rollback!
const DFLASH_RING_CAP: usize = 2048;
const MAX_VERIFY_COLS: usize = 32; // supports 1-step (16) and 2-step chained DFlash2 (up to 32)
const PREFILL_CHUNK: usize = 512;
const PREFILL_SUPER_CHUNK: usize = 4096;
const GQA_DECODE_SPLITS: usize = 32;

#[derive(Debug, Clone)]
pub struct MuseRunnerConfig {
    pub model_dir: PathBuf,
    pub draft_dir: Option<PathBuf>,
    pub ctx: usize,
    pub use_dflash2: bool,
    pub draft_k: usize,
    /// Optional 2nd-step chained DFlash2 draft count (`0` = disabled; `8..=15` -> total verify `M = 1 + draft_k + draft_chain_k2 <= 32`).
    pub draft_chain_k2: usize,
    pub vram_layers_override: Option<usize>,
    pub use_w4a4_prefill: bool,
    pub use_w4a4_attn_prefill: bool,
    /// Number of intermediate MLP channels (`F_cpu`, multiple of 128) kept in host DDR5
    /// and executed on 24-core VEX-AVX2 CPU in parallel with PCIe H2D during decode/verify.
    pub cpu_f_split: usize,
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
            } else {
                None
            }
        };
        MuseRunnerConfig {
            model_dir,
            draft_dir: auto_draft,
            ctx,
            use_dflash2,
            draft_k: 15, // 16-column verify amortizes PCIe Gen5 across 16 tokens on 1x 5070!
            draft_chain_k2: 0,
            vram_layers_override: None,
            use_w4a4_prefill: true,
            use_w4a4_attn_prefill: false,
            cpu_f_split: 4096,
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
    let mut tmp = vec![0.0f32; dim];

    for (r_idx, &tok_id) in ids.iter().enumerate() {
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
        let dst = &mut out_bf16[r_idx * dim..(r_idx + 1) * dim];
        for (o, &v) in dst.iter_mut().zip(tmp.iter()) {
            *o = f32_to_bf16_rn(v * inv);
        }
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

struct KvCache {
    /// 39 sliding layers: each `[2063, 2, 128]` BF16 for K and V.
    swa_k: Vec<DeviceBuf>,
    swa_v: Vec<DeviceBuf>,
    /// 13 full layers: each `[max_ctx, 2, 128]` BF16 for K and V.
    full_k: Vec<DeviceBuf>,
    full_v: Vec<DeviceBuf>,
    /// Map layer index `0..52` -> index into `swa_*` or `full_*`.
    slot_idx: Vec<usize>,
}

impl KvCache {
    fn alloc(cfg: &MuseConfig, max_ctx: usize) -> EResult<Self> {
        let kv_width = cfg.num_kv_heads * cfg.head_dim * 2; // 2 * 128 * 2 = 512 B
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

struct DFlash2State {
    weights: DFlash2Weights,
    /// 5 cyclic context KV rings `[2048, 8, 128]` BF16.
    ctx_k: Vec<DeviceBuf>,
    ctx_v: Vec<DeviceBuf>,
    /// Pending target hidden taps `[MAX_VERIFY_COLS, 5, H]` BF16 (interleaved per token).
    pending_taps: DeviceBuf,
    /// Prefill tap buffer `[5, DFLASH_RING_CAP, H]` BF16 (captures last <= 2048 prompt tokens).
    prefill_taps: DeviceBuf,
    /// Scratch for DFlash2 block forward (`W <= 16`).
    ctx_fused: DeviceBuf,    // [MAX_VERIFY_COLS, H]
    ctx_kv_tmp: DeviceBuf,   // [MAX_VERIFY_COLS, 2048]
    blk_x: DeviceBuf,        // [MAX_VERIFY_COLS, H]
    blk_x_mask: DeviceBuf,   // [MAX_VERIFY_COLS, H] pre-filled with mask_token_id embedding
    blk_norm: DeviceBuf,     // [MAX_VERIFY_COLS, H]
    blk_conv_d: DeviceBuf,   // [MAX_VERIFY_COLS, 1664]
    blk_conv_y: DeviceBuf,   // [MAX_VERIFY_COLS, H]
    blk_qkv: DeviceBuf,      // [MAX_VERIFY_COLS, 6144]
    blk_q: DeviceBuf,        // [MAX_VERIFY_COLS, 4096]
    blk_k: DeviceBuf,        // [MAX_VERIFY_COLS, 1024]
    blk_v: DeviceBuf,        // [MAX_VERIFY_COLS, 1024]
    blk_attn: DeviceBuf,     // [MAX_VERIFY_COLS, 4096]
    blk_sub: DeviceBuf,      // [MAX_VERIFY_COLS, H]
    blk_gu: DeviceBuf,       // [MAX_VERIFY_COLS, 39936]
    blk_mid: DeviceBuf,      // [MAX_VERIFY_COLS, 19968]
    raw_logits: DeviceBuf,   // [MAX_VERIFY_COLS, vocab_padded] BF16
    part_cand_ids: DeviceBuf,  // [MAX_VERIFY_COLS, 256] u32
    part_cand_vals: DeviceBuf, // [MAX_VERIFY_COLS, 256] f32
    cand_ids: DeviceBuf,     // [MAX_VERIFY_COLS, 16] u32
    cand_vals: DeviceBuf,    // [MAX_VERIFY_COLS, 16] f32
    sel_g: DeviceBuf,        // [MAX_VERIFY_COLS, 256] BF16
    out_drafts: DeviceBuf,   // [MAX_VERIFY_COLS] u32
    graph_params: DeviceBuf, // 24 B DFlash2GraphParams
    anchor_emb_pin: PinnedBuf, // [H] BF16 pinned staging for 1 anchor row (13 KB)
    params_pin: PinnedBuf,     // 64 B pinned staging for DFlash2GraphParams
    out_drafts_pin: PinnedBuf, // [MAX_VERIFY_COLS] u32 pinned staging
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
        Ok(DFlash2State {
            pending_taps: DeviceBuf::alloc(w * c.target_layer_ids.len() * h * 2)?,
            prefill_taps: DeviceBuf::alloc(c.target_layer_ids.len() * DFLASH_RING_CAP * h * 2)?,
            ctx_fused: DeviceBuf::alloc(w * h * 2)?,
            ctx_kv_tmp: DeviceBuf::alloc(w * 2 * c.num_kv_heads * c.head_dim * 2)?,
            blk_x: DeviceBuf::alloc(w * h * 2)?,
            blk_x_mask: DeviceBuf::alloc(w * h * 2)?,
            blk_norm: DeviceBuf::alloc(w * h * 2)?,
            blk_conv_d: DeviceBuf::alloc(w * 4 * (h / c.conv_group_size) * 2)?,
            blk_conv_y: DeviceBuf::alloc(w * h * 2)?,
            blk_qkv: DeviceBuf::alloc(w * (c.num_q_heads + 2 * c.num_kv_heads) * c.head_dim * 2)?,
            blk_q: DeviceBuf::alloc(w * c.num_q_heads * c.head_dim * 2)?,
            blk_k: DeviceBuf::alloc(w * c.num_kv_heads * c.head_dim * 2)?,
            blk_v: DeviceBuf::alloc(w * c.num_kv_heads * c.head_dim * 2)?,
            blk_attn: DeviceBuf::alloc(w * c.num_q_heads * c.head_dim * 2)?,
            blk_sub: DeviceBuf::alloc(w * h * 2)?,
            blk_gu: DeviceBuf::alloc(w * 2 * f * 2)?,
            blk_mid: DeviceBuf::alloc(w * f * 2)?,
            raw_logits: DeviceBuf::alloc(w * vocab_padded * 2)?,
            part_cand_ids: DeviceBuf::alloc(w * 256 * 4)?,
            part_cand_vals: DeviceBuf::alloc(w * 256 * 4)?,
            cand_ids: DeviceBuf::alloc(w * 16 * 4)?,
            cand_vals: DeviceBuf::alloc(w * 16 * 4)?,
            sel_g: DeviceBuf::alloc(w * c.selector_rank * 2)?,
            out_drafts: DeviceBuf::alloc(w * 4)?,
            graph_params: DeviceBuf::alloc(64)?,
            anchor_emb_pin: PinnedBuf::alloc(h * 2)?,
            params_pin: PinnedBuf::alloc(64)?,
            out_drafts_pin: PinnedBuf::alloc(w * 4)?,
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
    part_out: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    logits_f32: DeviceBuf,
    argmax_ids: DeviceBuf,
    /// Double-buffered PCIe staging slots for RAM-resident target layers (`ram_layout.total_bytes`).
    stage_layers: [DeviceBuf; 2],
    /// Double-buffered GPU staging slots for RAM-layer CPU F-split weights during prefill (`M > 32`).
    stage_cpu_gpu: Option<[DeviceBuf; 2]>,
    cpu_z_dev: DeviceBuf,
    h2_pin: PinnedBuf,
    z_cpu_pin: PinnedBuf,
    h2_ready: Event,
    h2_d2h_done: Event,
    /// Pre-encoded TMA maps for quantized activation buffer (`K=6656`, `K=4096`, `K=F`, `K=F_gpu`, `K=F_cpu`).
    a_map_h: CUtensorMap,
    a_map_o: CUtensorMap,
    a_map_f: CUtensorMap,
    a_map_f_gpu: CUtensorMap,
    a_map_f_cpu: Option<CUtensorMap>,
    /// Pre-encoded TMA maps for `qkvg`, `o`, `gu`, `down` on each VRAM layer + 2 stage slots + 2 CPU prefill slots.
    stage_qkvg_maps: [CUtensorMap; 2],
    stage_o_maps: [CUtensorMap; 2],
    stage_gu_maps: [CUtensorMap; 2],
    stage_dn_maps: [CUtensorMap; 2],
    stage_cpu_gu_map: Option<[CUtensorMap; 2]>,
    stage_cpu_dn_map: Option<[CUtensorMap; 2]>,
    vram_qkvg_maps: Vec<CUtensorMap>,
    vram_o_maps: Vec<CUtensorMap>,
    vram_gu_maps: Vec<CUtensorMap>,
    vram_dn_maps: Vec<CUtensorMap>,
}

impl Scratch {
    fn alloc(weights: &MuseWeights, max_chunk: usize, super_chunk: usize) -> EResult<Self> {
        let c = &weights.cfg;
        let l = &weights.layout;
        let rl = &weights.ram_layout;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let m_pad = max_chunk.next_multiple_of(128);

        let a_codes = DeviceBuf::alloc(m_pad * (f / 2))?;
        let a_scales = DeviceBuf::alloc(m_pad * (f / 16))?;
        let a_map_h = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, h)?;
        let a_map_o = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, l.o_k)?;
        let a_map_f = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, f)?;
        let a_map_f_gpu = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, rl.f_dim)?;

        let stage0 = DeviceBuf::alloc(rl.total_bytes)?;
        let stage1 = DeviceBuf::alloc(rl.total_bytes)?;
        let stage_qkvg_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.qkvg_codes as u64, rl.qkvg_n, h)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.qkvg_codes as u64, rl.qkvg_n, h)?,
        ];
        let stage_o_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.o_codes as u64, h, rl.o_k)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.o_codes as u64, h, rl.o_k)?,
        ];
        let stage_gu_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.gu_codes as u64, rl.gu_n, h)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.gu_codes as u64, rl.gu_n, h)?,
        ];
        let stage_dn_maps = [
            Nvfp4Sm120Kernels::encode_tma_map(stage0.ptr() + rl.down_codes as u64, h, rl.f_dim)?,
            Nvfp4Sm120Kernels::encode_tma_map(stage1.ptr() + rl.down_codes as u64, h, rl.f_dim)?,
        ];

        let (stage_cpu_gpu, stage_cpu_gu_map, stage_cpu_dn_map, a_map_f_cpu) =
            if let Some(cl) = &weights.cpu_layout {
                let b0 = DeviceBuf::alloc(cl.total_bytes)?;
                let b1 = DeviceBuf::alloc(cl.total_bytes)?;
                let gu_m = [
                    Nvfp4Sm120Kernels::encode_tma_map(b0.ptr() + cl.gu_codes as u64, cl.gu_n, h)?,
                    Nvfp4Sm120Kernels::encode_tma_map(b1.ptr() + cl.gu_codes as u64, cl.gu_n, h)?,
                ];
                let dn_m = [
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
                let af_m = Nvfp4Sm120Kernels::encode_tma_map(a_codes.ptr(), m_pad, cl.f_cpu)?;
                (Some([b0, b1]), Some(gu_m), Some(dn_m), Some(af_m))
            } else {
                (None, None, None, None)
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
            vram_gu_maps.push(Nvfp4Sm120Kernels::encode_tma_map(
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
            x_resid: DeviceBuf::alloc(max_chunk * h * 2)?,
            x_group: DeviceBuf::alloc(super_chunk * h * 2)?,
            x_norm: DeviceBuf::alloc(max_chunk * h * 2)?,
            qkvg: DeviceBuf::alloc(max_chunk * l.qkvg_n * 2)?,
            q_prep: DeviceBuf::alloc(max_chunk * l.o_k * 2)?,
            attn_out: DeviceBuf::alloc(max_chunk * l.o_k * 2)?,
            sub_out: DeviceBuf::alloc(max_chunk * h * 2)?,
            gate_up: DeviceBuf::alloc(max_chunk * l.gu_n * 2)?,
            ffn_mid: DeviceBuf::alloc(max_chunk * f * 2)?,
            a_codes,
            a_scales,
            part_out: DeviceBuf::alloc(MAX_VERIFY_COLS * c.num_q_heads * GQA_DECODE_SPLITS * c.head_dim * 4)?,
            part_m: DeviceBuf::alloc(MAX_VERIFY_COLS * c.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            part_l: DeviceBuf::alloc(MAX_VERIFY_COLS * c.num_q_heads * GQA_DECODE_SPLITS * 4)?,
            logits_f32: DeviceBuf::alloc(MAX_VERIFY_COLS * c.vocab_size * 4)?,
            argmax_ids: DeviceBuf::alloc(MAX_VERIFY_COLS * 4)?,
            stage_layers: [stage0, stage1],
            stage_cpu_gpu,
            cpu_z_dev: DeviceBuf::alloc(max_chunk * h * 2)?,
            h2_pin: PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            z_cpu_pin: PinnedBuf::alloc(MAX_VERIFY_COLS * h * 2)?,
            h2_ready: Event::new()?,
            h2_d2h_done: Event::new()?,
            a_map_h,
            a_map_o,
            a_map_f,
            a_map_f_gpu,
            a_map_f_cpu,
            stage_qkvg_maps,
            stage_o_maps,
            stage_gu_maps,
            stage_dn_maps,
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
    pub weights: MuseWeights,
    kv: KvCache,
    scratch: Scratch,
    dflash: Option<DFlash2State>,
    cpu_pool: Option<CpuFSplitPool>,
    nvfp4: Nvfp4Sm120Kernels,
    attn: AttnSm120Kernels,
    bf16: Bf16GemmKernels,
    gpu: GpuContext,
    model_id: String,
    pos: usize,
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

        // Load optional DFlash2 assistant first so VRAM auto-sizing accounts for it accurately.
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

        let kv = KvCache::alloc(&cfg, runner_cfg.ctx)?;
        let layout = crate::weights::LayerSlabLayout::for_config(&cfg);
        let f_cpu = (runner_cfg.cpu_f_split / 128) * 128;
        let ram_layout = crate::weights::LayerSlabLayout::for_config_f(&cfg, cfg.intermediate_size - f_cpu);
        let cpu_stage_bytes = if f_cpu > 0 {
            2 * crate::weights::CpuFSplitLayout::for_config(&cfg, f_cpu).total_bytes
        } else {
            0
        };

        // Compute safe VRAM-resident layer count leaving >= 1 GiB desktop safety floor + scratch + stage + lm_head.
        let super_chunk = PREFILL_SUPER_CHUNK.min(runner_cfg.ctx.max(PREFILL_CHUNK));
        let vram_layers = if let Some(ov) = runner_cfg.vram_layers_override {
            ov.min(cfg.num_layers)
        } else {
            let (free, _) = cuda::mem_get_info()?;
            let floor = 1usize << 30; // 1 GiB hard safety floor
            let fixed_overhead =
                760 * (1 << 20)                           // lm_head
                + 2 * ram_layout.total_bytes              // double-buffered PCIe staging (shrunk by CPU F-split!)
                + cpu_stage_bytes                         // prefill CPU-tail staging
                + super_chunk * cfg.hidden_size * 2       // x_group for grouped layer-major prefill
                + 225 * (1 << 20)                         // prefill scratch + logits + part_out + cpu_z_dev
                + 80 * (1 << 20);                         // safety headroom
            let avail = free.saturating_sub(floor + fixed_overhead);
            (avail / layout.total_bytes).min(cfg.num_layers)
        };

        let weights = MuseWeights::load(&runner_cfg.model_dir, &cfg, vram_layers, f_cpu)?;
        let scratch = Scratch::alloc(&weights, PREFILL_CHUNK, super_chunk)?;
        let cpu_pool = weights
            .cpu_layout
            .as_ref()
            .map(|cl| CpuFSplitPool::new(MAX_VERIFY_COLS, cfg.hidden_size, cl.f_cpu));

        let model_id = runner_cfg
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Muse-Glimmer-1.5-30B-NVFP4")
            .to_string();

        Ok(MuseRunner {
            cfg,
            runner_cfg,
            tokenizer: tok,
            weights,
            kv,
            scratch,
            dflash,
            cpu_pool,
            nvfp4,
            attn,
            bf16,
            gpu,
            model_id,
            pos: 0,
            total_drafts: 0,
            total_accepted: 0,
            total_rounds: 0,
            stage_profile: MuseStageProfile::default(),
        })
    }

    pub fn vram_layers(&self) -> usize {
        self.weights.vram_layers
    }

    pub fn ram_layers(&self) -> usize {
        self.weights.ram_layer_bufs.len()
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

    /// Run a forward pass over `tokens` (<= PREFILL_CHUNK) and return `(embed_last, layer0_last, full_logits_last)`
    /// in FP32 for independent numerical parity verification against `glref.py`.
    pub fn debug_parity_forward(
        &mut self,
        tokens: &[u32],
    ) -> EResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.gpu.make_current()?;
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        assert!((1..=PREFILL_CHUNK).contains(&m));

        // 0. Embed output
        let mut emb_bf16 = vec![0u16; m * h];
        embed_rows_cpu_bf16(
            tokens,
            &self.weights.embed_codes,
            &self.weights.embed_scales,
            self.weights.embed_s2,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let embed_last: Vec<f32> = emb_bf16[(m - 1) * h..m * h]
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        // Run layer 0 only by running full target with a tap capture right after layer 0?
        // Cleanest: run layer 0 separately into x_resid and read it, then run full forward_target!
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(self.scratch.x_resid.ptr(), emb_bytes, &self.gpu.compute)?;
        let lay = self.weights.layout;
        let base0 = if self.weights.vram_layers > 0 {
            self.weights.vram_layer_bufs[0].ptr()
        } else {
            self.gpu.h2d(
                self.scratch.stage_layers[0].ptr(),
                self.weights.ram_layer_bufs[0].as_slice(),
                &self.gpu.compute,
            )?;
            self.scratch.stage_layers[0].ptr()
        };
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.x_resid.ptr(),
            base0 + lay.in_norm as u64,
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;
        let sc0 = self.weights.layer_scales[0];
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.scratch.x_norm.ptr(),
            base0 + lay.qkvg_codes as u64,
            base0 + lay.qkvg_scales as u64,
            self.scratch.qkvg.ptr(),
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
            self.scratch.qkvg.ptr(),
            0,
            0,
            self.scratch.q_prep.ptr(),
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
            self.scratch.q_prep.ptr(),
            kc_ptr,
            vc_ptr,
            self.scratch.qkvg.ptr(),
            self.scratch.attn_out.ptr(),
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
            self.scratch.attn_out.ptr(),
            base0 + lay.o_codes as u64,
            base0 + lay.o_scales as u64,
            self.scratch.sub_out.ptr(),
            m,
            h,
            lay.o_k,
            sc0.o_s2,
            false,
        )?;
        self.attn.norm_resid_norm(
            &self.gpu.compute,
            self.scratch.x_resid.ptr(),
            self.scratch.sub_out.ptr(),
            base0 + lay.post_attn_norm as u64,
            base0 + lay.pre_ffn_norm as u64,
            self.scratch.x_norm.ptr(),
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
            self.scratch.x_norm.ptr(),
            base0 + lay.gu_codes as u64,
            base0 + lay.gu_scales as u64,
            self.scratch.gate_up.ptr(),
            m,
            lay.gu_n,
            h,
            sc0.gu_s2,
            false,
        )?;
        self.attn.swiglu_bf16(
            &self.gpu.compute,
            self.scratch.gate_up.ptr(),
            self.scratch.ffn_mid.ptr(),
            m,
            f,
        )?;
        self.nvfp4.w4a16_slicedk_gemm(
            &self.gpu.compute,
            self.scratch.ffn_mid.ptr(),
            base0 + lay.down_codes as u64,
            base0 + lay.down_scales as u64,
            self.scratch.sub_out.ptr(),
            m,
            h,
            f,
            sc0.down_s2,
            false,
        )?;
        self.attn.norm_resid_norm(
            &self.gpu.compute,
            self.scratch.x_resid.ptr(),
            self.scratch.sub_out.ptr(),
            base0 + lay.post_ffn_norm as u64,
            self.weights.final_norm.ptr(),
            self.scratch.x_norm.ptr(),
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
            self.scratch.x_resid.ptr() + ((m - 1) * h * 2) as u64,
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let layer0_last: Vec<f32> = l0_bf16
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        // Full 52-layer forward
        let logits = self.prefill_logits(tokens)?;
        Ok((embed_last, layer0_last, logits))
    }

    /// Run one target forward over `tokens` (`1 <= tokens.len() <= PREFILL_CHUNK`) starting at `start_pos`.
    /// When `capture_all_logits` is true, runs `lm_head` on ALL `tokens.len()` rows (for `M <= 16` verify);
    /// otherwise runs `lm_head` only on the last token (`tokens.len() - 1`) for prefill.
    /// Captures target taps `[1, 13, 25, 37, 49]` when `capture_taps` is true.
    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_all_logits: bool,
        capture_taps: bool,
    ) -> EResult<()> {
        let m = tokens.len();
        assert!((1..=PREFILL_CHUNK).contains(&m));
        let h = self.cfg.hidden_size;
        let vram_lay = self.weights.layout;
        let ram_lay = self.weights.ram_layout;
        let cpu_lay = self.weights.cpu_layout;

        // 0. Host NVFP4 embed lookup + unweighted RMSNorm (eps=1e-5) -> H2D x_resid
        let mut emb_bf16 = vec![0u16; m * h];
        embed_rows_cpu_bf16(
            tokens,
            &self.weights.embed_codes,
            &self.weights.embed_scales,
            self.weights.embed_s2,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(self.scratch.x_resid.ptr(), emb_bytes, &self.gpu.compute)?;

        let vram_n = self.weights.vram_layers;
        let ram_n = self.weights.ram_layer_bufs.len();

        // Prime first RAM layer DMA immediately (even when vram_n > 0!) so its PCIe transfer
        // hides completely behind VRAM layers 0..vram_n!
        if ram_n > 0 {
            let first_slot = vram_n & 1;
            self.gpu.h2d(
                self.scratch.stage_layers[first_slot].ptr(),
                self.weights.ram_layer_bufs[0].as_slice(),
                &self.gpu.dma,
            )?;
            if let Some(cbufs) = &self.scratch.stage_cpu_gpu {
                self.gpu.h2d(
                    cbufs[first_slot].ptr(),
                    self.weights.ram_cpu_bufs[0].as_slice(),
                    &self.gpu.dma,
                )?;
            }
            self.gpu.stage_done[first_slot].record(&self.gpu.dma)?;
        }

        // Initial layer 0 input_layernorm
        let l0_lay = if vram_n > 0 { vram_lay } else { ram_lay };
        let l0_base = if vram_n > 0 {
            self.weights.vram_layer_bufs[0].ptr()
        } else {
            self.gpu.compute.wait_event(&self.gpu.stage_done[0])?;
            self.scratch.stage_layers[0].ptr()
        };
        self.attn.rms_norm(
            &self.gpu.compute,
            self.scratch.x_resid.ptr(),
            l0_base + l0_lay.in_norm as u64,
            self.scratch.x_norm.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
            true,
        )?;

        // Pre-compute tap target indices -> slot 0..4
        const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
        let compute_done = [Event::new()?, Event::new()?];
        let mut stage_in_use = [false, false];

        let use_w4a4_ffn = self.runner_cfg.use_w4a4_prefill && m > MAX_VERIFY_COLS;
        let use_w4a4_attn = self.runner_cfg.use_w4a4_prefill
            && self.runner_cfg.use_w4a4_attn_prefill
            && m >= 128;
        let use_pdl = m <= MAX_VERIFY_COLS;
        let prof = self.stage_profile.enabled;

        let timed = |stream: &nemochonk_cuda::Stream| -> EResult<Instant> {
            stream.synchronize()?;
            Ok(Instant::now())
        };

        for l in 0..self.cfg.num_layers {
            let is_ram = l >= vram_n;
            let lay = if is_ram { ram_lay } else { vram_lay };
            let f_layer = lay.f_dim;
            let base = if !is_ram {
                self.weights.vram_layer_bufs[l].ptr()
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
                // Issue async DMA for next RAM layer into the OTHER staging slot!
                if l + 1 < self.cfg.num_layers {
                    let next_ram = (l + 1) - vram_n;
                    let next_slot = (l + 1) & 1;
                    if stage_in_use[next_slot] {
                        self.gpu.dma.wait_event(&compute_done[next_slot])?;
                    }
                    self.gpu.h2d(
                        self.scratch.stage_layers[next_slot].ptr(),
                        self.weights.ram_layer_bufs[next_ram].as_slice(),
                        &self.gpu.dma,
                    )?;
                    self.gpu.stage_done[next_slot].record(&self.gpu.dma)?;
                }
                self.scratch.stage_layers[slot].ptr()
            };

            let sc = self.weights.layer_scales[l];

            // 1. Attention input projection [q, k, v, gate]
            let t_qkv = if prof { Some(timed(&self.gpu.compute)?) } else { None };
            if use_w4a4_attn {
                let qkvg_map = if l < vram_n {
                    &self.scratch.vram_qkvg_maps[l]
                } else {
                    &self.scratch.stage_qkvg_maps[l & 1]
                };
                self.nvfp4.quantize_bf16_to_a4(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    self.scratch.a_codes.ptr(),
                    self.scratch.a_scales.ptr(),
                    m,
                    h,
                    16.0,
                )?;
                self.nvfp4.w4a4_gemm_tma(
                    &self.gpu.compute,
                    &self.scratch.a_map_h,
                    qkvg_map,
                    self.scratch.a_scales.ptr(),
                    base + lay.qkvg_scales as u64,
                    self.scratch.qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    h,
                    sc.qkvg_s2 * (1.0 / 16.0),
                )?;
            } else if m >= 64 {
                self.nvfp4.w4a16_prefill_gemm(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    base + lay.qkvg_codes as u64,
                    base + lay.qkvg_scales as u64,
                    self.scratch.qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    h,
                    sc.qkvg_s2,
                )?;
            } else {
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    base + lay.qkvg_codes as u64,
                    base + lay.qkvg_scales as u64,
                    self.scratch.qkvg.ptr(),
                    m,
                    lay.qkvg_n,
                    h,
                    sc.qkvg_s2,
                    use_pdl,
                )?;
            }
            if let Some(t) = t_qkv {
                self.gpu.compute.synchronize()?;
                self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 2. QK-Norm + optional NEOX RoPE + KV cache store
            let t_attn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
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
            self.attn.qk_prep_kv_store(
                &self.gpu.compute,
                self.scratch.qkvg.ptr(),
                0,
                0,
                self.scratch.q_prep.ptr(),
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

            // 3. GQA Attention + Fused Elementwise Sigmoid Attention Gate
            let gate_col_off =
                (self.cfg.num_q_heads + 2 * self.cfg.num_kv_heads) * self.cfg.head_dim;
            if m <= MAX_VERIFY_COLS {
                // Deterministic absolute split_len independent of `m` => bit-identical T=1 vs T=2..32!
                let (split_len, splits) = if is_swa {
                    let sl = 256usize;
                    let k_start = start_pos.saturating_sub(self.cfg.sliding_window - 1);
                    let base_blk = k_start / sl;
                    let k_end = start_pos + m;
                    let s = k_end.saturating_sub(base_blk * sl).div_ceil(sl).clamp(1, GQA_DECODE_SPLITS);
                    (sl, s)
                } else {
                    let sl = (self.runner_cfg.ctx / GQA_DECODE_SPLITS)
                        .next_power_of_two()
                        .max(256);
                    let s = (start_pos + m).div_ceil(sl).clamp(1, GQA_DECODE_SPLITS);
                    (sl, s)
                };
                self.attn.gqa_decode_split_merge(
                    &self.gpu.compute,
                    self.scratch.q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    self.scratch.qkvg.ptr(),
                    self.scratch.part_out.ptr(),
                    self.scratch.part_m.ptr(),
                    self.scratch.part_l.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    start_pos,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    win,
                    rcap,
                    splits,
                    split_len,
                    lay.qkvg_n,
                    gate_col_off,
                )?;
            } else {
                self.attn.gqa_prefill(
                    &self.gpu.compute,
                    self.scratch.q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    self.scratch.qkvg.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    start_pos,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    win,
                    rcap,
                    lay.qkvg_n,
                    gate_col_off,
                )?;
            }
            if let Some(t) = t_attn {
                self.gpu.compute.synchronize()?;
                self.stage_profile.attn_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 4. o_proj
            let t_o = if prof { Some(timed(&self.gpu.compute)?) } else { None };
            if use_w4a4_attn {
                let o_map = if l < vram_n {
                    &self.scratch.vram_o_maps[l]
                } else {
                    &self.scratch.stage_o_maps[l & 1]
                };
                self.nvfp4.quantize_bf16_to_a4(
                    &self.gpu.compute,
                    self.scratch.attn_out.ptr(),
                    self.scratch.a_codes.ptr(),
                    self.scratch.a_scales.ptr(),
                    m,
                    lay.o_k,
                    16.0,
                )?;
                self.nvfp4.w4a4_gemm_tma(
                    &self.gpu.compute,
                    &self.scratch.a_map_o,
                    o_map,
                    self.scratch.a_scales.ptr(),
                    base + lay.o_scales as u64,
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    lay.o_k,
                    sc.o_s2 * (1.0 / 16.0),
                )?;
            } else if m >= 64 {
                self.nvfp4.w4a16_prefill_gemm(
                    &self.gpu.compute,
                    self.scratch.attn_out.ptr(),
                    base + lay.o_codes as u64,
                    base + lay.o_scales as u64,
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    lay.o_k,
                    sc.o_s2,
                )?;
            } else {
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.scratch.attn_out.ptr(),
                    base + lay.o_codes as u64,
                    base + lay.o_scales as u64,
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    lay.o_k,
                    sc.o_s2,
                    use_pdl,
                )?;
            }
            if let Some(t) = t_o {
                self.gpu.compute.synchronize()?;
                self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 5. Fused Post-Attn Norm + Residual Add + Pre-FFN Norm
            let t_norm = if prof { Some(timed(&self.gpu.compute)?) } else { None };
            self.attn.norm_resid_norm(
                &self.gpu.compute,
                self.scratch.x_resid.ptr(),
                self.scratch.sub_out.ptr(),
                base + lay.post_attn_norm as u64,
                base + lay.pre_ffn_norm as u64,
                self.scratch.x_norm.ptr(),
                0,
                m,
                h,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                true,
            )?;
            if let Some(t) = t_norm {
                self.gpu.compute.synchronize()?;
                self.stage_profile.norm_other_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 6. SwiGLU FFN: 472 TF W4A4 TMA for prefill (M > 32), 0-ULP W4A16 (+ optional 24-core VEX-AVX2 CPU F-split!) for decode/verify
            let t_ffn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
            let do_cpu_fsplit = is_ram && m <= MAX_VERIFY_COLS && cpu_lay.is_some();
            if do_cpu_fsplit {
                // Async D2H of h2 (x_norm) on stage_stream while GPU immediately runs GPU slice `f_layer`!
                self.scratch.h2_ready.record(&self.gpu.compute)?;
                self.gpu.stage_stream.wait_event(&self.scratch.h2_ready)?;
                self.gpu.d2h(
                    &mut self.scratch.h2_pin.as_mut_slice()[..m * h * 2],
                    self.scratch.x_norm.ptr(),
                    &self.gpu.stage_stream,
                )?;
                self.scratch.h2_d2h_done.record(&self.gpu.stage_stream)?;
            }

            if use_w4a4_ffn {
                let (gu_map, dn_map, a_map_dn) = if !is_ram {
                    (
                        &self.scratch.vram_gu_maps[l],
                        &self.scratch.vram_dn_maps[l],
                        &self.scratch.a_map_f,
                    )
                } else {
                    let s = l & 1;
                    (
                        &self.scratch.stage_gu_maps[s],
                        &self.scratch.stage_dn_maps[s],
                        &self.scratch.a_map_f_gpu,
                    )
                };
                self.nvfp4.quantize_bf16_to_a4(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    self.scratch.a_codes.ptr(),
                    self.scratch.a_scales.ptr(),
                    m,
                    h,
                    1.0 / sc.gu_in_scale,
                )?;
                self.nvfp4.w4a4_gemm_tma(
                    &self.gpu.compute,
                    &self.scratch.a_map_h,
                    gu_map,
                    self.scratch.a_scales.ptr(),
                    base + lay.gu_scales as u64,
                    self.scratch.gate_up.ptr(),
                    m,
                    lay.gu_n,
                    h,
                    sc.gu_in_scale * sc.gu_s2,
                )?;
                self.nvfp4.swiglu_quantize_a4(
                    &self.gpu.compute,
                    self.scratch.gate_up.ptr(),
                    self.scratch.a_codes.ptr(),
                    self.scratch.a_scales.ptr(),
                    m,
                    f_layer,
                    1.0 / sc.down_in_scale,
                )?;
                self.nvfp4.w4a4_gemm_tma(
                    &self.gpu.compute,
                    a_map_dn,
                    dn_map,
                    self.scratch.a_scales.ptr(),
                    base + lay.down_scales as u64,
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    f_layer,
                    sc.down_in_scale * sc.down_s2,
                )?;
                if is_ram {
                    if let Some(cl) = cpu_lay {
                        let ram_idx = l - vram_n;
                        let s = l & 1;
                        let cbase = self.scratch.stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                        self.gpu.h2d(
                            cbase,
                            self.weights.ram_cpu_bufs[ram_idx].as_slice(),
                            &self.gpu.compute,
                        )?;
                        self.nvfp4.quantize_bf16_to_a4(
                            &self.gpu.compute,
                            self.scratch.x_norm.ptr(),
                            self.scratch.a_codes.ptr(),
                            self.scratch.a_scales.ptr(),
                            m,
                            h,
                            1.0 / sc.gu_in_scale,
                        )?;
                        self.nvfp4.w4a4_gemm_tma(
                            &self.gpu.compute,
                            &self.scratch.a_map_h,
                            &self.scratch.stage_cpu_gu_map.as_ref().unwrap()[s],
                            self.scratch.a_scales.ptr(),
                            cbase + cl.gu_scales as u64,
                            self.scratch.gate_up.ptr(),
                            m,
                            cl.gu_n,
                            h,
                            sc.gu_in_scale * sc.gu_s2,
                        )?;
                        self.nvfp4.swiglu_quantize_a4(
                            &self.gpu.compute,
                            self.scratch.gate_up.ptr(),
                            self.scratch.a_codes.ptr(),
                            self.scratch.a_scales.ptr(),
                            m,
                            cl.f_cpu,
                            1.0 / sc.down_in_scale,
                        )?;
                        self.nvfp4.w4a4_gemm_tma(
                            &self.gpu.compute,
                            self.scratch.a_map_f_cpu.as_ref().unwrap(),
                            &self.scratch.stage_cpu_dn_map.as_ref().unwrap()[s],
                            self.scratch.a_scales.ptr(),
                            cbase + cl.down_scales as u64,
                            self.scratch.cpu_z_dev.ptr(),
                            m,
                            h,
                            cl.f_cpu,
                            sc.down_in_scale * sc.down_s2,
                        )?;
                        self.attn.add_inplace_bf16(
                            &self.gpu.compute,
                            self.scratch.sub_out.ptr(),
                            self.scratch.cpu_z_dev.ptr(),
                            m * h,
                        )?;
                    }
                }
            } else {
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.scratch.x_norm.ptr(),
                    base + lay.gu_codes as u64,
                    base + lay.gu_scales as u64,
                    self.scratch.gate_up.ptr(),
                    m,
                    lay.gu_n,
                    h,
                    sc.gu_s2,
                    use_pdl,
                )?;
                self.attn.swiglu_bf16(
                    &self.gpu.compute,
                    self.scratch.gate_up.ptr(),
                    self.scratch.ffn_mid.ptr(),
                    m,
                    f_layer,
                )?;
                self.nvfp4.w4a16_slicedk_gemm(
                    &self.gpu.compute,
                    self.scratch.ffn_mid.ptr(),
                    base + lay.down_codes as u64,
                    base + lay.down_scales as u64,
                    self.scratch.sub_out.ptr(),
                    m,
                    h,
                    f_layer,
                    sc.down_s2,
                    use_pdl,
                )?;

                if do_cpu_fsplit {
                    let cl = cpu_lay.unwrap();
                    let ram_idx = l - vram_n;
                    self.scratch.h2_d2h_done.synchronize()?;
                    let t_cpu = Instant::now();
                    let h2_u16 = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.h2_pin.as_slice().as_ptr() as *const u16,
                            m * h,
                        )
                    };
                    let z_u16 = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.z_cpu_pin.as_mut_slice().as_mut_ptr() as *mut u16,
                            m * h,
                        )
                    };
                    let cslab = self.weights.ram_cpu_bufs[ram_idx].as_slice();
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
                    self.stage_profile.cpu_fsplit_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                    self.gpu.h2d(
                        self.scratch.cpu_z_dev.ptr(),
                        &self.scratch.z_cpu_pin.as_slice()[..m * h * 2],
                        &self.gpu.compute,
                    )?;
                    self.attn.add_inplace_bf16(
                        &self.gpu.compute,
                        self.scratch.sub_out.ptr(),
                        self.scratch.cpu_z_dev.ptr(),
                        m * h,
                    )?;
                } else if is_ram {
                    // Exact W4A16 prefill (m > MAX_VERIFY_COLS, use_w4a4_ffn == false) with CPU F-split
                    if let Some(cl) = cpu_lay {
                        let ram_idx = l - vram_n;
                        let s = l & 1;
                        let cbase = self.scratch.stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                        self.gpu.h2d(
                            cbase,
                            self.weights.ram_cpu_bufs[ram_idx].as_slice(),
                            &self.gpu.compute,
                        )?;
                        self.nvfp4.w4a16_slicedk_gemm(
                            &self.gpu.compute,
                            self.scratch.x_norm.ptr(),
                            cbase + cl.gu_codes as u64,
                            cbase + cl.gu_scales as u64,
                            self.scratch.gate_up.ptr(),
                            m,
                            cl.gu_n,
                            h,
                            sc.gu_s2,
                            false,
                        )?;
                        self.attn.swiglu_bf16(
                            &self.gpu.compute,
                            self.scratch.gate_up.ptr(),
                            self.scratch.ffn_mid.ptr(),
                            m,
                            cl.f_cpu,
                        )?;
                        self.nvfp4.w4a16_slicedk_gemm(
                            &self.gpu.compute,
                            self.scratch.ffn_mid.ptr(),
                            cbase + cl.down_codes as u64,
                            cbase + cl.down_scales as u64,
                            self.scratch.cpu_z_dev.ptr(),
                            m,
                            h,
                            cl.f_cpu,
                            sc.down_s2,
                            false,
                        )?;
                        self.attn.add_inplace_bf16(
                            &self.gpu.compute,
                            self.scratch.sub_out.ptr(),
                            self.scratch.cpu_z_dev.ptr(),
                            m * h,
                        )?;
                    }
                }
            }
            if let Some(t) = t_ffn {
                self.gpu.compute.synchronize()?;
                self.stage_profile.ffn_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 7. Fused Post-FFN Norm + Residual Add + Next Pre-Attn Norm (or Final Norm plain w at L=51)
            let tap_ptr = if capture_taps {
                if let Some(ti) = TAP_LAYERS.iter().position(|&id| id == l) {
                    if let Some(df) = &self.dflash {
                        if m <= MAX_VERIFY_COLS {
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
                    self.weights.final_norm.ptr()
                } else {
                    self.weights.vram_layer_bufs[l + 1].ptr() + vram_lay.in_norm as u64
                };
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    self.scratch.x_resid.ptr(),
                    self.scratch.sub_out.ptr(),
                    base + lay.post_ffn_norm as u64,
                    next_w,
                    self.scratch.x_norm.ptr(),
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
                // Wait for next RAM layer's DMA so we can fuse its in_norm immediately!
                let next_slot = (l + 1) & 1;
                self.gpu.compute.wait_event(&self.gpu.stage_done[next_slot])?;
                let next_w = self.scratch.stage_layers[next_slot].ptr() + ram_lay.in_norm as u64;
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    self.scratch.x_resid.ptr(),
                    self.scratch.sub_out.ptr(),
                    base + lay.post_ffn_norm as u64,
                    next_w,
                    self.scratch.x_norm.ptr(),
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

        // 8. lm_head (613 GB/s streaming W4A16 with output_multiplier + tanh softcap 20.0)
        if capture_all_logits {
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                self.scratch.x_norm.ptr(),
                self.weights.lm_head_codes.ptr(),
                self.weights.lm_head_scales.ptr(),
                self.scratch.logits_f32.ptr(),
                m,
                self.cfg.vocab_size,
                h,
                self.weights.lm_head_s2,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                false,
            )?;
        } else {
            let last_x = self.scratch.x_norm.ptr() + ((m - 1) * h * 2) as u64;
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                last_x,
                self.weights.lm_head_codes.ptr(),
                self.weights.lm_head_scales.ptr(),
                self.scratch.logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                self.weights.lm_head_s2,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                false,
            )?;
        }

        Ok(())
    }

    /// Grouped Layer-Major Prefill: streams each RAM layer ONCE per super-chunk of up to
    /// `PREFILL_SUPER_CHUNK` (4096) tokens, processing sub-chunks of `PREFILL_CHUNK` (512)
    /// tokens in-place on `scratch.x_group` for 1 PCIe pass per 4K tokens!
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
        let vram_lay = self.weights.layout;
        let ram_lay = self.weights.ram_layout;
        let cpu_lay = self.weights.cpu_layout;

        // 0. Embed all `g_len` tokens into `scratch.x_group`
        let mut emb_bf16 = vec![0u16; g_len * h];
        embed_rows_cpu_bf16(
            tokens,
            &self.weights.embed_codes,
            &self.weights.embed_scales,
            self.weights.embed_s2,
            h,
            true,
            self.cfg.rms_norm_eps,
            &mut emb_bf16,
        );
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
        };
        self.gpu.h2d(self.scratch.x_group.ptr(), emb_bytes, &self.gpu.compute)?;

        let vram_n = self.weights.vram_layers;
        let ram_n = self.weights.ram_layer_bufs.len();
        if ram_n > 0 {
            let first_slot = vram_n & 1;
            self.gpu.h2d(
                self.scratch.stage_layers[first_slot].ptr(),
                self.weights.ram_layer_bufs[0].as_slice(),
                &self.gpu.dma,
            )?;
            if let Some(cbufs) = &self.scratch.stage_cpu_gpu {
                self.gpu.h2d(
                    cbufs[first_slot].ptr(),
                    self.weights.ram_cpu_bufs[0].as_slice(),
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

        // Determine which local range [tap_local_lo..g_len] needs DFlash2 tap capture
        let tap_local_lo = tap_global_start.and_then(|t_glob| {
            let g_end = group_start + g_len;
            if g_end > t_glob {
                Some(t_glob.saturating_sub(group_start))
            } else {
                None
            }
        });
        let tap_stride = tap_local_lo.map(|lo| g_len - lo).unwrap_or(0);

        for l in 0..self.cfg.num_layers {
            let is_ram = l >= vram_n;
            let lay = if is_ram { ram_lay } else { vram_lay };
            let f_layer = lay.f_dim;
            let base = if !is_ram {
                self.weights.vram_layer_bufs[l].ptr()
            } else {
                let slot = l & 1;
                let t0 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.gpu.compute.wait_event(&self.gpu.stage_done[slot])?;
                if let Some(t) = t0 {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.dma_wait_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                // Async DMA next RAM layer (+ its CPU-split tail slab) into OTHER staging slot!
                if l + 1 < self.cfg.num_layers {
                    let next_ram = (l + 1) - vram_n;
                    let next_slot = (l + 1) & 1;
                    if stage_in_use[next_slot] {
                        self.gpu.dma.wait_event(&compute_done[next_slot])?;
                    }
                    self.gpu.h2d(
                        self.scratch.stage_layers[next_slot].ptr(),
                        self.weights.ram_layer_bufs[next_ram].as_slice(),
                        &self.gpu.dma,
                    )?;
                    if let Some(cbufs) = &self.scratch.stage_cpu_gpu {
                        self.gpu.h2d(
                            cbufs[next_slot].ptr(),
                            self.weights.ram_cpu_bufs[next_ram].as_slice(),
                            &self.gpu.dma,
                        )?;
                    }
                    self.gpu.stage_done[next_slot].record(&self.gpu.dma)?;
                }
                self.scratch.stage_layers[slot].ptr()
            };

            let sc = self.weights.layer_scales[l];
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

            let mut sub_off = 0usize;
            while sub_off < g_len {
                let m = (g_len - sub_off).min(PREFILL_CHUNK);
                let x_sub = self.scratch.x_group.ptr() + (sub_off * h * 2) as u64;
                let use_w4a4_ffn = self.runner_cfg.use_w4a4_prefill && m > MAX_VERIFY_COLS;
                let use_w4a4_attn = self.runner_cfg.use_w4a4_prefill
                    && self.runner_cfg.use_w4a4_attn_prefill
                    && m >= 128;

                // 1. Pre-attention norm
                let t_n0 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.rms_norm(
                    &self.gpu.compute,
                    x_sub,
                    base + lay.in_norm as u64,
                    self.scratch.x_norm.ptr(),
                    m,
                    h,
                    self.cfg.rms_norm_eps,
                    true,
                )?;
                if let Some(t) = t_n0 {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.norm_other_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 2. qkvg
                let t_qkv = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                if use_w4a4_attn {
                    let qkvg_map = if l < vram_n {
                        &self.scratch.vram_qkvg_maps[l]
                    } else {
                        &self.scratch.stage_qkvg_maps[l & 1]
                    };
                    self.nvfp4.quantize_bf16_to_a4(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        self.scratch.a_codes.ptr(),
                        self.scratch.a_scales.ptr(),
                        m,
                        h,
                        16.0,
                    )?;
                    self.nvfp4.w4a4_gemm_tma(
                        &self.gpu.compute,
                        &self.scratch.a_map_h,
                        qkvg_map,
                        self.scratch.a_scales.ptr(),
                        base + lay.qkvg_scales as u64,
                        self.scratch.qkvg.ptr(),
                        m,
                        lay.qkvg_n,
                        h,
                        sc.qkvg_s2 * (1.0 / 16.0),
                    )?;
                } else if m >= 64 {
                    self.nvfp4.w4a16_prefill_gemm(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        base + lay.qkvg_codes as u64,
                        base + lay.qkvg_scales as u64,
                        self.scratch.qkvg.ptr(),
                        m,
                        lay.qkvg_n,
                        h,
                        sc.qkvg_s2,
                    )?;
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        base + lay.qkvg_codes as u64,
                        base + lay.qkvg_scales as u64,
                        self.scratch.qkvg.ptr(),
                        m,
                        lay.qkvg_n,
                        h,
                        sc.qkvg_s2,
                        false,
                    )?;
                }
                if let Some(t) = t_qkv {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 3. QK-prep + KV store + BF16 MMA FlashAttention-2
                let t_attn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.qk_prep_kv_store(
                    &self.gpu.compute,
                    self.scratch.qkvg.ptr(),
                    0,
                    0,
                    self.scratch.q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    m,
                    group_start + sub_off,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    lay.qkvg_n,
                    self.cfg.qk_scale_factor,
                    self.cfg.rms_norm_eps,
                    self.cfg.rope_theta[l],
                    rcap as i32,
                    false,
                )?;
                self.attn.gqa_prefill(
                    &self.gpu.compute,
                    self.scratch.q_prep.ptr(),
                    kc_ptr,
                    vc_ptr,
                    self.scratch.qkvg.ptr(),
                    self.scratch.attn_out.ptr(),
                    m,
                    group_start + sub_off,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    win,
                    rcap,
                    lay.qkvg_n,
                    gate_col_off,
                )?;
                if let Some(t) = t_attn {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.attn_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 4. o_proj
                let t_o = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                if use_w4a4_attn {
                    let o_map = if l < vram_n {
                        &self.scratch.vram_o_maps[l]
                    } else {
                        &self.scratch.stage_o_maps[l & 1]
                    };
                    self.nvfp4.quantize_bf16_to_a4(
                        &self.gpu.compute,
                        self.scratch.attn_out.ptr(),
                        self.scratch.a_codes.ptr(),
                        self.scratch.a_scales.ptr(),
                        m,
                        lay.o_k,
                        16.0,
                    )?;
                    self.nvfp4.w4a4_gemm_tma(
                        &self.gpu.compute,
                        &self.scratch.a_map_o,
                        o_map,
                        self.scratch.a_scales.ptr(),
                        base + lay.o_scales as u64,
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        lay.o_k,
                        sc.o_s2 * (1.0 / 16.0),
                    )?;
                } else if m >= 64 {
                    self.nvfp4.w4a16_prefill_gemm(
                        &self.gpu.compute,
                        self.scratch.attn_out.ptr(),
                        base + lay.o_codes as u64,
                        base + lay.o_scales as u64,
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        lay.o_k,
                        sc.o_s2,
                    )?;
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.scratch.attn_out.ptr(),
                        base + lay.o_codes as u64,
                        base + lay.o_scales as u64,
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        lay.o_k,
                        sc.o_s2,
                        false,
                    )?;
                }
                if let Some(t) = t_o {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.qkvg_o_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 5. Post-attn norm + resid + pre-FFN norm
                let t_n1 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    x_sub,
                    self.scratch.sub_out.ptr(),
                    base + lay.post_attn_norm as u64,
                    base + lay.pre_ffn_norm as u64,
                    self.scratch.x_norm.ptr(),
                    0,
                    m,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    true,
                )?;
                if let Some(t) = t_n1 {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.norm_other_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 6. SwiGLU FFN
                let t_ffn = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                if use_w4a4_ffn {
                    let (gu_map, dn_map, a_map_dn) = if !is_ram {
                        (
                            &self.scratch.vram_gu_maps[l],
                            &self.scratch.vram_dn_maps[l],
                            &self.scratch.a_map_f,
                        )
                    } else {
                        let s = l & 1;
                        (
                            &self.scratch.stage_gu_maps[s],
                            &self.scratch.stage_dn_maps[s],
                            &self.scratch.a_map_f_gpu,
                        )
                    };
                    self.nvfp4.quantize_bf16_to_a4(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        self.scratch.a_codes.ptr(),
                        self.scratch.a_scales.ptr(),
                        m,
                        h,
                        1.0 / sc.gu_in_scale,
                    )?;
                    self.nvfp4.w4a4_gemm_tma(
                        &self.gpu.compute,
                        &self.scratch.a_map_h,
                        gu_map,
                        self.scratch.a_scales.ptr(),
                        base + lay.gu_scales as u64,
                        self.scratch.gate_up.ptr(),
                        m,
                        lay.gu_n,
                        h,
                        sc.gu_in_scale * sc.gu_s2,
                    )?;
                    // Reuse quantized `x_norm` (`a_codes`/`a_scales`) directly for CPU-split tail `gu_cpu`!
                    let gu_cpu_ptr = self.scratch.gate_up.ptr() + (m * lay.gu_n * 2) as u64;
                    if is_ram {
                        if let Some(cl) = cpu_lay {
                            let s = l & 1;
                            let cbase = self.scratch.stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                            self.nvfp4.w4a4_gemm_tma(
                                &self.gpu.compute,
                                &self.scratch.a_map_h,
                                &self.scratch.stage_cpu_gu_map.as_ref().unwrap()[s],
                                self.scratch.a_scales.ptr(),
                                cbase + cl.gu_scales as u64,
                                gu_cpu_ptr,
                                m,
                                cl.gu_n,
                                h,
                                sc.gu_in_scale * sc.gu_s2,
                            )?;
                        }
                    }
                    self.nvfp4.swiglu_quantize_a4(
                        &self.gpu.compute,
                        self.scratch.gate_up.ptr(),
                        self.scratch.a_codes.ptr(),
                        self.scratch.a_scales.ptr(),
                        m,
                        f_layer,
                        1.0 / sc.down_in_scale,
                    )?;
                    self.nvfp4.w4a4_gemm_tma(
                        &self.gpu.compute,
                        a_map_dn,
                        dn_map,
                        self.scratch.a_scales.ptr(),
                        base + lay.down_scales as u64,
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        f_layer,
                        sc.down_in_scale * sc.down_s2,
                    )?;
                    if is_ram {
                        if let Some(cl) = cpu_lay {
                            let s = l & 1;
                            let cbase = self.scratch.stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                            self.nvfp4.swiglu_quantize_a4(
                                &self.gpu.compute,
                                gu_cpu_ptr,
                                self.scratch.a_codes.ptr(),
                                self.scratch.a_scales.ptr(),
                                m,
                                cl.f_cpu,
                                1.0 / sc.down_in_scale,
                            )?;
                            self.nvfp4.w4a4_gemm_tma(
                                &self.gpu.compute,
                                self.scratch.a_map_f_cpu.as_ref().unwrap(),
                                &self.scratch.stage_cpu_dn_map.as_ref().unwrap()[s],
                                self.scratch.a_scales.ptr(),
                                cbase + cl.down_scales as u64,
                                self.scratch.cpu_z_dev.ptr(),
                                m,
                                h,
                                cl.f_cpu,
                                sc.down_in_scale * sc.down_s2,
                            )?;
                            self.attn.add_inplace_bf16(
                                &self.gpu.compute,
                                self.scratch.sub_out.ptr(),
                                self.scratch.cpu_z_dev.ptr(),
                                m * h,
                            )?;
                        }
                    }
                } else {
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.scratch.x_norm.ptr(),
                        base + lay.gu_codes as u64,
                        base + lay.gu_scales as u64,
                        self.scratch.gate_up.ptr(),
                        m,
                        lay.gu_n,
                        h,
                        sc.gu_s2,
                        false,
                    )?;
                    self.attn.swiglu_bf16(
                        &self.gpu.compute,
                        self.scratch.gate_up.ptr(),
                        self.scratch.ffn_mid.ptr(),
                        m,
                        f_layer,
                    )?;
                    self.nvfp4.w4a16_slicedk_gemm(
                        &self.gpu.compute,
                        self.scratch.ffn_mid.ptr(),
                        base + lay.down_codes as u64,
                        base + lay.down_scales as u64,
                        self.scratch.sub_out.ptr(),
                        m,
                        h,
                        f_layer,
                        sc.down_s2,
                        false,
                    )?;
                    if is_ram {
                        if let Some(cl) = cpu_lay {
                            let s = l & 1;
                            let cbase = self.scratch.stage_cpu_gpu.as_ref().unwrap()[s].ptr();
                            self.nvfp4.w4a16_slicedk_gemm(
                                &self.gpu.compute,
                                self.scratch.x_norm.ptr(),
                                cbase + cl.gu_codes as u64,
                                cbase + cl.gu_scales as u64,
                                self.scratch.gate_up.ptr(),
                                m,
                                cl.gu_n,
                                h,
                                sc.gu_s2,
                                false,
                            )?;
                            self.attn.swiglu_bf16(
                                &self.gpu.compute,
                                self.scratch.gate_up.ptr(),
                                self.scratch.ffn_mid.ptr(),
                                m,
                                cl.f_cpu,
                            )?;
                            self.nvfp4.w4a16_slicedk_gemm(
                                &self.gpu.compute,
                                self.scratch.ffn_mid.ptr(),
                                cbase + cl.down_codes as u64,
                                cbase + cl.down_scales as u64,
                                self.scratch.cpu_z_dev.ptr(),
                                m,
                                h,
                                cl.f_cpu,
                                sc.down_s2,
                                false,
                            )?;
                            self.attn.add_inplace_bf16(
                                &self.gpu.compute,
                                self.scratch.sub_out.ptr(),
                                self.scratch.cpu_z_dev.ptr(),
                                m * h,
                            )?;
                        }
                    }
                }
                if let Some(t) = t_ffn {
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.ffn_ms += t.elapsed().as_secs_f64() * 1e3;
                }

                // 7. Post-FFN norm + resid in-place on `x_sub` (no cross-layer wait!)
                let t_n2 = if prof { Some(timed(&self.gpu.compute)?) } else { None };
                self.attn.norm_resid_norm(
                    &self.gpu.compute,
                    x_sub,
                    self.scratch.sub_out.ptr(),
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
                // Copy overlapping tap rows (if any) into df.prefill_taps[ti, ..]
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

        // Materialize DFlash2 context taps for the captured tail of this group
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

        // Final norm + lm_head on last token ONLY if this is the final super-chunk
        if run_lm_head {
            let last_x = self.scratch.x_group.ptr() + ((g_len - 1) * h * 2) as u64;
            self.attn.rms_norm(
                &self.gpu.compute,
                last_x,
                self.weights.final_norm.ptr(),
                self.scratch.x_norm.ptr(),
                1,
                h,
                self.cfg.rms_norm_eps,
                false,
            )?;
            self.nvfp4.lm_head_w4a16(
                &self.gpu.compute,
                self.scratch.x_norm.ptr(),
                self.weights.lm_head_codes.ptr(),
                self.weights.lm_head_scales.ptr(),
                self.scratch.logits_f32.ptr(),
                1,
                self.cfg.vocab_size,
                h,
                self.weights.lm_head_s2,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
                false,
            )?;
        }

        Ok(())
    }

    /// Project committed target taps `[count, 5*H]` into DFlash2's 5 cyclic KV rings.
    /// `tap_buf` is stored tap-major `[5, stride_m, H]` BF16; we repack `0..count` into
    /// token-major `[count, 5*H]` before calling `fc`.
    fn materialize_dflash2_context(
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
        let kv_dim = n_kv * head_dim; // 1024

        // Process in mini-batches of up to MAX_VERIFY_COLS (16) so we reuse DFlash2 scratch cleanly.
        let mut off = 0usize;
        while off < count {
            let b = (count - off).min(MAX_VERIFY_COLS);
            // Repack tap-major `[5, stride_m, H]` -> token-major `[b, 5*H]` in `scratch.gate_up` (plenty of room!)
            let packed_ptr = self.scratch.gate_up.ptr();
            for t in 0..b {
                for ti in 0..n_taps {
                    let src = tap_buf_ptr + (((ti * stride_m) + (off + t)) * h * 2) as u64;
                    let dst = packed_ptr + ((t * n_taps + ti) * h * 2) as u64;
                    self.gpu.d2d(dst, src, h * 2, &self.gpu.compute)?;
                }
            }
            // c = plain_rmsnorm(W_fc @ s, hidden_norm, eps=1e-5)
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

            // Project K and V for each of the 5 DFlash2 layers using the [k, v] slice (rows 4096..6144) of stacked qkv!
            let q_rows = df.weights.cfg.num_q_heads * head_dim; // 4096 (exact 128-row boundary!)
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
                // `ctx_kv_tmp` is `[b, 2048]` = `[k(1024), v(1024)]` per row -> copy into separate k/v buffers for clean stride
                for t in 0..b {
                    let row_p = df.ctx_kv_tmp.ptr() + (t * 2 * kv_dim * 2) as u64;
                    self.gpu.d2d(
                        df.blk_k.ptr() + (t * kv_dim * 2) as u64,
                        row_p,
                        kv_dim * 2,
                        &self.gpu.compute,
                    )?;
                    self.gpu.d2d(
                        df.blk_v.ptr() + (t * kv_dim * 2) as u64,
                        row_p + (kv_dim * 2) as u64,
                        kv_dim * 2,
                        &self.gpu.compute,
                    )?;
                }
                self.attn.dflash2_ctx_kv_store(
                    &self.gpu.compute,
                    df.blk_k.ptr(),
                    df.blk_v.ptr(),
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
        let qkv_n = (n_q + 2 * n_kv) * head_dim; // 6144
        let conv_out_n = 4 * (h / c.conv_group_size); // 1664

        // Copy pre-uploaded constant mask embeddings into rows 1..w_cols of blk_x!
        self.gpu.d2d(
            df.blk_x.ptr() + (h * 2) as u64,
            df.blk_x_mask.ptr() + (h * 2) as u64,
            k_draft * h * 2,
            &self.gpu.compute,
        )?;

        // 5 VRAM-resident DFlash2 layers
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
            self.attn.dflash2_noncausal_swa_graph(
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

            // MLP branch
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

        // Final norm on mask columns 1..=k_draft + RAW BF16 target lm_head (no mult, no softcap!)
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
        self.nvfp4.lm_head_w4a16(
            &self.gpu.compute,
            df.blk_norm.ptr(),
            self.weights.lm_head_codes.ptr(),
            self.weights.lm_head_scales.ptr(),
            df.raw_logits.ptr(),
            k_draft,
            self.cfg.vocab_size,
            h,
            self.weights.lm_head_s2,
            1.0,
            0.0,
            true,
        )?;

        // Fast 2-stage top-16 per column + rank-256 conditional selector walk on GPU!
        self.attn.dflash2_topk16_fast(
            &self.gpu.compute,
            df.raw_logits.ptr(),
            df.part_cand_ids.ptr(),
            df.part_cand_vals.ptr(),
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
        self.attn.dflash2_selector_walk_graph(
            &self.gpu.compute,
            df.cand_ids.ptr(),
            df.cand_vals.ptr(),
            df.sel_g.ptr(),
            df.weights.sel_pred_cb.ptr(),
            df.weights.sel_succ_cb.ptr(),
            df.out_drafts.ptr(),
            df.graph_params.ptr(),
            k_draft,
        )?;
        Ok(())
    }

    /// Draft `k_draft` tokens in one single CUDA-Graphed VRAM-resident DFlash2 pass (`< 3.5 ms`!).
    fn draft_dflash2(
        &mut self,
        anchor_id: u32,
        frontier: usize,
        ctx_end: usize,
        k_draft: usize,
        temperature: f32,
        seed: u64,
    ) -> EResult<Vec<u32>> {
        let h = self.cfg.hidden_size;

        // One-time upload of constant mask_token_id embeddings into `blk_x_mask[0..MAX_VERIFY_COLS]`
        let need_mask_upload = !self.dflash.as_ref().expect("dflash2 enabled").mask_uploaded;
        if need_mask_upload {
            let mask_id = self.dflash.as_ref().unwrap().weights.cfg.mask_token_id;
            let eps = self.dflash.as_ref().unwrap().weights.cfg.rms_norm_eps;
            let mut one_mask = vec![0u16; h];
            embed_rows_cpu_bf16(
                &[mask_id],
                &self.weights.embed_codes,
                &self.weights.embed_scales,
                self.weights.embed_s2,
                h,
                false,
                eps,
                &mut one_mask,
            );
            let mut all_mask = vec![0u16; MAX_VERIFY_COLS * h];
            for r in 0..MAX_VERIFY_COLS {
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

        // Capture CUDA Graph once per `k_draft` width (works for ALL frontier/anchor_id values!)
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

        // Decode ONLY the 1 anchor row on CPU into pinned buffer + update 24B graph params!
        let eps = self.dflash.as_ref().unwrap().weights.cfg.rms_norm_eps;
        let df = self.dflash.as_mut().unwrap();
        {
            let anchor_u16 = unsafe {
                std::slice::from_raw_parts_mut(df.anchor_emb_pin.as_mut_slice().as_mut_ptr() as *mut u16, h)
            };
            embed_rows_cpu_bf16(
                &[anchor_id],
                &self.weights.embed_codes,
                &self.weights.embed_scales,
                self.weights.embed_s2,
                h,
                false,
                eps,
                anchor_u16,
            );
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
        self.gpu.h2d(df.blk_x.ptr(), &df.anchor_emb_pin.as_slice()[..h * 2], &self.gpu.compute)?;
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
        self.gpu.compute.synchronize()?;

        let drafts_u32 = unsafe {
            std::slice::from_raw_parts(df.out_drafts_pin.as_slice().as_ptr() as *const u32, k_draft)
        };
        Ok(drafts_u32.to_vec())
    }

    fn read_logits_rows(&self, rows: usize) -> EResult<Vec<f32>> {
        let n = rows * self.cfg.vocab_size;
        let mut out = vec![0.0f32; n];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.gpu.d2h(bytes, self.scratch.logits_f32.ptr(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(out)
    }

    fn greedy_argmax_rows(&self, rows: usize) -> EResult<Vec<u32>> {
        self.attn.argmax_rows_f32(
            &self.gpu.compute,
            self.scratch.logits_f32.ptr(),
            self.scratch.argmax_ids.ptr(),
            rows,
            self.cfg.vocab_size,
        )?;
        let mut out = vec![0u32; rows];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, rows * 4) };
        self.gpu.d2h(bytes, self.scratch.argmax_ids.ptr(), &self.gpu.compute)?;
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
        let use_df = self.dflash.is_some();
        let tap_glob = use_df.then(|| n.saturating_sub(DFLASH_RING_CAP));

        if n <= PREFILL_CHUNK {
            self.forward_target(prompt_ids, 0, false, use_df)?;
            if use_df {
                let tap_ptr = self.dflash.as_ref().unwrap().prefill_taps.ptr();
                self.materialize_dflash2_context(tap_ptr, n, n, 0)?;
            }
            self.gpu.compute.synchronize()?;
            self.pos = n;
            return Ok(n);
        }

        // Grouped layer-major prefill: 1 PCIe pass per 4096-token super-chunk!
        let super_cap = self.scratch.x_group.len() / (self.cfg.hidden_size * 2);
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

        // First generated token from prefill logits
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

        let use_spec = self.dflash.is_some() && opts.use_mtp.unwrap_or(true);
        let max_k1 = self.runner_cfg.draft_k.clamp(1, 15);
        let max_k2 = self.runner_cfg.draft_chain_k2.min(15);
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
                    let mut drafts = self.draft_dflash2(
                        cur_tok,
                        self.pos,
                        self.pos,
                        k1,
                        opts.temperature,
                        opts.seed,
                    )?;
                    self.stage_profile.draft_calls += 1;
                    // Optional 2-step chained DFlash2: draft `k2` additional tokens anchored on `drafts[k1-1]`!
                    let k2 = max_k2.min(max_total.saturating_sub(k1));
                    if k2 >= 1 && k1 == max_k1 {
                        let anchor2 = drafts[k1 - 1];
                        let drafts2 = self.draft_dflash2(
                            anchor2,
                            self.pos + k1,
                            self.pos, // only attend to valid committed context [0..self.pos)!
                            k2,
                            opts.temperature,
                            opts.seed,
                        )?;
                        drafts.extend_from_slice(&drafts2);
                        self.stage_profile.draft_calls += 1;
                    }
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

                    // Longest accepted prefix `a` in 0..=k -> emits `a + 1` tokens!
                    let mut acc = 0usize;
                    while acc < k && target_toks[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let committed = acc + 1;
                    self.total_rounds += 1;
                    self.total_drafts += k as u64;
                    self.total_accepted += acc as u64;

                    // Materialize ONLY the committed target taps `[0..committed]` into DFlash2 rings!
                    let t_mat = Instant::now();
                    let tap_ptr = self.dflash.as_ref().unwrap().pending_taps.ptr();
                    self.materialize_dflash2_context(tap_ptr, w, committed, self.pos)?;
                    self.gpu.compute.synchronize()?;
                    self.stage_profile.materialize_ms += t_mat.elapsed().as_secs_f64() * 1e3;
                    self.pos += committed;

                    let mut keep_going = true;
                    for &draft_id in &drafts[..acc] {
                        decode_tokens += 1;
                        if !emit_tok(draft_id, &mut emitted, &mut full_text, &mut finish, on_token) {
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

            // Single-token fallback decode
            self.forward_target(&[cur_tok], self.pos, true, false)?;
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
