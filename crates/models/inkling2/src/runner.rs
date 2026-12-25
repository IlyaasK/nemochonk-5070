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
    Inkling2WeightsFormat, LamqInkling2Weights, LamqLayerAttnKind, LamqLinear,
};
use crate::weights::{
    ControllerWeights, DSparkMat, DSparkWeights, Inkling2Weights, LayerAttnDense, LayerMoEStorage,
    StageLayout,
};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, Event, PinnedBuf, Stream};
use nemochonk_kernels::{Bf16GemmKernels, GpuContext};
use nemochonk_quant_lowbit::{
    lamq::hadamard_factors, LamqFusedRtrMoeTile, LamqTmaMoeTile, LamqWaveUnpackItem,
    LowbitSm120Kernels,
};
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
const PREFILL_CHUNK_NATIVE: usize = 4096; // Phase-A sub-chunk + wave-bounded MoE -> 1 PCIe pass at pp4096 (3x less PCIe)!
const PREFILL_CHUNK_LAMQ: usize = 256;    // Safety fallback when free VRAM is tight at ctx=8192
fn attn_rel_subchunk() -> usize {
    static SUB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SUB.get_or_init(|| {
        std::env::var("NEMOCHONK_ATTN_REL_SUB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v == 128 || v == 256 || v == 512 || v == 1024)
            .unwrap_or(512)
    })
}
const ATTN_DECODE_SPLITS: usize = 16;

#[inline]
fn env_prefill_chunk(default_val: usize) -> usize {
    std::env::var("NEMOCHONK_INKLING_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(128, 4096))
        .unwrap_or(default_val)
}

#[inline]
fn env_pa_sub(default_val: usize) -> usize {
    std::env::var("NEMOCHONK_INKLING_PA_SUB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(256, 4096))
        .unwrap_or(default_val)
}

#[inline]
fn env_lamq_tma() -> bool {
    std::env::var("NEMOCHONK_LAMQ_TMA").as_deref() != Ok("0")
}

#[inline]
fn env_lamq_tma_moe() -> bool {
    std::env::var("NEMOCHONK_LAMQ_TMA_MOE").as_deref() != Ok("0")
}

fn env_lamq_max_wave_e() -> usize {
    static WE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WE.get_or_init(|| {
        std::env::var("NEMOCHONK_LAMQ_MAX_WAVE_E")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, 8))
            .unwrap_or(2)
    })
}

#[inline]
fn env_lamq_wave_bm128() -> bool {
    std::env::var("NEMOCHONK_LAMQ_WAVE_BM128").as_deref() == Ok("1")
}

#[inline]
fn env_cpu_split_experts() -> usize {
    std::env::var("NEMOCHONK_INKLING_CPU_SPLIT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.min(4))
        .unwrap_or(0)
}

#[inline]
fn env_lamq_fused_rtr() -> u8 {
    match std::env::var("NEMOCHONK_LAMQ_FUSED_RTR").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 0,
    }
}

#[inline]
fn env_lamq_lut2() -> bool {
    static L2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *L2.get_or_init(|| std::env::var("NEMOCHONK_LAMQ_LUT2").as_deref() != Ok("0"))
}

#[inline]
fn env_lamq_lut_mode() -> u8 {
    match std::env::var("NEMOCHONK_LAMQ_LUT_MODE").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 0,
    }
}

#[inline]
fn env_lamq_mr_gemv() -> bool {
    std::env::var("NEMOCHONK_LAMQ_MR_GEMV").as_deref() != Ok("0")
}

#[inline]
fn env_inkling_fp8_kv(format: Inkling2WeightsFormat) -> bool {
    match std::env::var("NEMOCHONK_INKLING_FP8_KV").as_deref() {
        Ok("1") | Ok("true") => true,
        Ok("0") | Ok("false") => false,
        _ => format == Inkling2WeightsFormat::LamqTrellis,
    }
}

#[inline]
fn env_inkling_attn_fp8(fp8_kv: bool) -> bool {
    if !fp8_kv {
        return false;
    }
    std::env::var("NEMOCHONK_INKLING_ATTN_FP8").as_deref() != Ok("0")
}

#[inline]
fn env_inkling_dspark_q4(format: Inkling2WeightsFormat) -> bool {
    match std::env::var("NEMOCHONK_INKLING_DSPARK_Q4").as_deref() {
        Ok("1") | Ok("true") => true,
        Ok("0") | Ok("false") => false,
        _ => format == Inkling2WeightsFormat::LamqTrellis,
    }
}

#[inline]
fn dspark_mat_linear(
    k: &Inkling2Kernels,
    bf16: &Bf16GemmKernels,
    stream: &Stream,
    mat: &DSparkMat,
    x: u64,
    y: u64,
    m: usize,
    n: usize,
    k_dim: usize,
) -> EResult<()> {
    match mat {
        DSparkMat::Bf16(w) => bf16.linear(stream, w.ptr(), x, y, m, n, k_dim, false),
        DSparkMat::Q4G64 {
            codes, scales, ..
        } => k.q4_g64_gemm_bf16(stream, codes.ptr(), scales.ptr(), x, y, m, n, k_dim),
    }
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn capped_swiglu_cpu(mut gate: f32, mut up: f32, gamma: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + (-gate).exp());
    if gate_cap > 0.0 {
        gate = gate_cap * (gate / gate_cap).tanh();
    }
    if up_cap > 0.0 {
        up = up_cap * (up / up_cap).tanh();
    }
    (gate * sig) * up * gamma
}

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
    build_moe_wave_plan_cap(expert_ids, top_k, wave_cap, 8)
}

/// Pure-CPU grouping with configurable `tile_cap` (`8` for scalar GEMV, `64` for SM120 OMMA.SF/QMMA.SF!).
pub fn build_moe_wave_plan_cap(
    expert_ids: &[i32],
    top_k: usize,
    wave_cap: usize,
    tile_cap: usize,
) -> Vec<MoeWave> {
    // Group route indices by global expert ID (deterministic sorted order).
    let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (route_idx, &eid) in expert_ids.iter().enumerate() {
        by_expert.entry(eid as usize).or_default().push(route_idx);
    }
    let active: Vec<(usize, Vec<usize>)> = by_expert.into_iter().collect();
    let cap = wave_cap.max(1);
    let tcap = tile_cap.max(1);
    let mut waves = Vec::with_capacity(active.len().div_ceil(cap));

    for chunk in active.chunks(cap) {
        let mut experts = Vec::with_capacity(chunk.len());
        let mut tiles = Vec::new();
        let mut w13_src_rows = Vec::new();
        let mut w13_dst_rows = Vec::new();
        let mut w2_rows = Vec::new();

        for (local_slot, (eid, routes)) in chunk.iter().enumerate() {
            experts.push(*eid);
            for tile_routes in routes.chunks(tcap) {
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
    build_vram_moe_tiles_cap(expert_ids, top_k, 8)
}

/// Build direct VRAM-resident tiles with configurable `tile_cap` (`8` or `64`).
pub fn build_vram_moe_tiles_cap(
    expert_ids: &[i32],
    top_k: usize,
    tile_cap: usize,
) -> (Vec<MoeTile>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (route_idx, &eid) in expert_ids.iter().enumerate() {
        by_expert.entry(eid as usize).or_default().push(route_idx);
    }
    let tcap = tile_cap.max(1);
    let mut tiles = Vec::new();
    let mut w13_src_rows = Vec::new();
    let mut w13_dst_rows = Vec::new();
    let mut w2_rows = Vec::new();
    for (eid, routes) in by_expert {
        for tile_routes in routes.chunks(tcap) {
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

fn upload_tile_meta_with_toks(
    gpu: &GpuContext,
    scratch: &mut TargetScratch,
    tiles: &[MoeTile],
    w13_src: &[i32],
    w13_dst: &[i32],
    w2_rows: &[i32],
    w2_toks: &[i32],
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
    let kb =
        unsafe { std::slice::from_raw_parts(w2_toks.as_ptr() as *const u8, w2_toks.len() * 4) };

    let o1 = tb.len();
    let o2 = o1 + sb.len();
    let o3 = o2 + db.len();
    let o4 = o3 + wb.len();
    let o5 = o4 + kb.len();
    let pin = scratch.meta_pin.as_mut_slice();
    pin[..o1].copy_from_slice(tb);
    pin[o1..o2].copy_from_slice(sb);
    pin[o2..o3].copy_from_slice(db);
    pin[o3..o4].copy_from_slice(wb);
    pin[o4..o5].copy_from_slice(kb);

    let pin_ro = scratch.meta_pin.as_slice();
    gpu.h2d(scratch.d_tiles.ptr(), &pin_ro[..o1], &gpu.compute)?;
    gpu.h2d(scratch.d_w13_src.ptr(), &pin_ro[o1..o2], &gpu.compute)?;
    gpu.h2d(scratch.d_w13_dst.ptr(), &pin_ro[o2..o3], &gpu.compute)?;
    gpu.h2d(scratch.d_w2_rows.ptr(), &pin_ro[o3..o4], &gpu.compute)?;
    gpu.h2d(scratch.d_w2_toks.ptr(), &pin_ro[o4..o5], &gpu.compute)?;
    Ok(())
}

/// Group route indices into waves bounded by BOTH `wave_exp_cap` AND `wave_routes_cap`.
fn build_moe_wave_plan_bounded(
    expert_ids: &[i32],
    top_k: usize,
    wave_exp_cap: usize,
    wave_routes_cap: usize,
    tile_cap: usize,
) -> Vec<MoeWave> {
    let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (route_idx, &eid) in expert_ids.iter().enumerate() {
        by_expert.entry(eid as usize).or_default().push(route_idx);
    }
    let ecap = wave_exp_cap.max(1);
    let rcap = wave_routes_cap.max(1);
    let tcap = tile_cap.max(1);
    let mut waves = Vec::new();
    let mut experts: Vec<usize> = Vec::new();
    let mut tiles: Vec<MoeTile> = Vec::new();
    let mut w13_src_rows: Vec<i32> = Vec::new();
    let mut w13_dst_rows: Vec<i32> = Vec::new();
    let mut w2_rows: Vec<i32> = Vec::new();

    let flush = |waves: &mut Vec<MoeWave>,
                 experts: &mut Vec<usize>,
                 tiles: &mut Vec<MoeTile>,
                 w13_src_rows: &mut Vec<i32>,
                 w13_dst_rows: &mut Vec<i32>,
                 w2_rows: &mut Vec<i32>| {
        if !tiles.is_empty() {
            waves.push(MoeWave {
                experts: std::mem::take(experts),
                tiles: std::mem::take(tiles),
                w13_src_rows: std::mem::take(w13_src_rows),
                w13_dst_rows: std::mem::take(w13_dst_rows),
                w2_rows: std::mem::take(w2_rows),
            });
        }
    };

    for (eid, routes) in by_expert {
        let mut off = 0usize;
        while off < routes.len() {
            if experts.len() >= ecap || w2_rows.len() >= rcap {
                flush(&mut waves, &mut experts, &mut tiles, &mut w13_src_rows, &mut w13_dst_rows, &mut w2_rows);
            }
            let room = rcap - w2_rows.len();
            let take = (routes.len() - off).min(room);
            let local_slot = experts.len() as i32;
            experts.push(eid);
            for tile_routes in routes[off..off + take].chunks(tcap) {
                let start = w13_src_rows.len() as i32;
                for &r in tile_routes {
                    w13_src_rows.push((r / top_k) as i32);
                    w13_dst_rows.push(r as i32);
                    w2_rows.push(r as i32);
                }
                tiles.push(MoeTile {
                    expert_slot: local_slot,
                    tile_start: start,
                    tile_len: tile_routes.len() as i32,
                });
            }
            off += take;
        }
    }
    flush(&mut waves, &mut experts, &mut tiles, &mut w13_src_rows, &mut w13_dst_rows, &mut w2_rows);
    waves
}

enum KvBuf {
    Bf16(DeviceBuf),
    Fp8 { data: DeviceBuf, scale: DeviceBuf },
}

impl KvBuf {
    fn alloc(cap: usize, n_kv: usize, head_dim: usize, fp8: bool) -> EResult<Self> {
        if fp8 {
            Ok(KvBuf::Fp8 {
                data: DeviceBuf::alloc(cap * n_kv * head_dim)?,
                scale: DeviceBuf::alloc(cap * n_kv * 4)?,
            })
        } else {
            Ok(KvBuf::Bf16(DeviceBuf::alloc(cap * n_kv * head_dim * 2)?))
        }
    }

    #[inline]
    fn data_ptr(&self) -> u64 {
        match self {
            KvBuf::Bf16(b) => b.ptr(),
            KvBuf::Fp8 { data, .. } => data.ptr(),
        }
    }

    #[inline]
    fn scale_ptr(&self) -> u64 {
        match self {
            KvBuf::Bf16(_) => 0,
            KvBuf::Fp8 { scale, .. } => scale.ptr(),
        }
    }
}

struct TargetKvAndState {
    fp8_kv: bool,
    max_ctx: usize,
    /// 40 local visits: `[SWA_RING_CAP, 8, 128]` BF16 or FP8+F32-scale.
    local_k: Vec<KvBuf>,
    local_v: Vec<KvBuf>,
    /// 8 global visits: `[max_ctx, 8, 128]` BF16 or FP8+F32-scale.
    global_k: Vec<KvBuf>,
    global_v: Vec<KvBuf>,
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
    fn alloc(cfg: &Inkling2Config, max_ctx: usize, fp8_kv: bool) -> EResult<Self> {
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let n_local = cfg.execution_local_count();
        let n_global = cfg.execution_global_count();
        let mut local_k = Vec::with_capacity(n_local);
        let mut local_v = Vec::with_capacity(n_local);
        for _ in 0..n_local {
            local_k.push(KvBuf::alloc(SWA_RING_CAP, n_kv, hd, fp8_kv)?);
            local_v.push(KvBuf::alloc(SWA_RING_CAP, n_kv, hd, fp8_kv)?);
        }
        let mut global_k = Vec::with_capacity(n_global);
        let mut global_v = Vec::with_capacity(n_global);
        for _ in 0..n_global {
            global_k.push(KvBuf::alloc(max_ctx, n_kv, hd, fp8_kv)?);
            global_v.push(KvBuf::alloc(max_ctx, n_kv, hd, fp8_kv)?);
        }
        let visits = cfg.execution_layer_count();
        let sconv_stride = cfg.sconv_state_width();
        let sconv_state = DeviceBuf::alloc(visits * 3 * sconv_stride * 2)?;
        let sconv_next = DeviceBuf::alloc(visits * 3 * sconv_stride * 2)?;
        let sconv_raw_verify = DeviceBuf::alloc(visits * MAX_VERIFY_COLS * sconv_stride * 2)?;
        zero_device_buf(&sconv_state)?;
        Ok(TargetKvAndState {
            fp8_kv,
            max_ctx,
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
    fp8_kv: bool,
    ctx_batch: usize,
    /// Per-layer KV cache (local layers `[0, 2]` use cyclic `SWA_RING_CAP`, global `[1]` uses `max_ctx`).
    k_cache: Vec<KvBuf>,
    v_cache: Vec<KvBuf>,
    ring_caps: Vec<usize>,
    /// Last accepted target feature `f_rnn` (`[2304]` BF16) for next proposal block!
    last_f_rnn: DeviceBuf,
    /// Scratch for context injection (`M <= ctx_batch`).
    ctx_mixed: DeviceBuf,           // [ctx_batch, 2304] BF16
    ctx_kv: DeviceBuf,              // [ctx_batch, 2048] BF16
    f_rnn_batch: DeviceBuf,         // [ctx_batch, 2304] BF16
    ctx_taps_stage: Option<DeviceBuf>, // [4, ctx_batch, 2304] BF16 when taps live in DDR5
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
    fn new(
        weights: DSparkWeights,
        max_ctx: usize,
        ctx_batch: usize,
        fp8_kv: bool,
        need_taps_stage: bool,
    ) -> EResult<Self> {
        let c = &weights.cfg;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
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
            k_cache.push(KvBuf::alloc(cap, c.num_key_value_heads, c.head_dim, fp8_kv)?);
            v_cache.push(KvBuf::alloc(cap, c.num_key_value_heads, c.head_dim, fp8_kv)?);
            ring_caps.push(rcap);
        }

        let last_f_rnn = DeviceBuf::alloc(h * 2)?;
        zero_device_buf(&last_f_rnn)?;
        let ctx_taps_stage = if need_taps_stage {
            Some(DeviceBuf::alloc(4 * ctx_batch * h * 2)?)
        } else {
            None
        };

        Ok(DSparkState {
            weights,
            fp8_kv,
            ctx_batch,
            k_cache,
            v_cache,
            ring_caps,
            last_f_rnn,
            ctx_mixed: DeviceBuf::alloc(ctx_batch * h * 2)?,
            ctx_kv: DeviceBuf::alloc(ctx_batch * 2 * kv_dim * 2)?,
            f_rnn_batch: DeviceBuf::alloc(ctx_batch * h * 2)?,
            ctx_taps_stage,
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

/// Zero-overhead device slice view inside `TargetScratch::phase_pool` (256-byte aligned).
#[derive(Debug, Clone, Copy)]
struct AliasedBuf {
    ptr: u64,
}

impl AliasedBuf {
    #[inline]
    fn ptr(&self) -> u64 {
        self.ptr
    }
}

struct StashSlot {
    dev: Option<DeviceBuf>,
    pin: Option<PinnedBuf>,
    small_bytes: usize,
}

impl StashSlot {
    fn new(bytes: usize, to_ram: bool, small_bytes: usize) -> EResult<Self> {
        if to_ram {
            Ok(StashSlot {
                dev: Some(DeviceBuf::alloc(small_bytes.max(256))?),
                pin: Some(PinnedBuf::alloc(bytes.next_multiple_of(4096))?),
                small_bytes,
            })
        } else {
            Ok(StashSlot {
                dev: Some(DeviceBuf::alloc(bytes)?),
                pin: None,
                small_bytes: bytes,
            })
        }
    }

    #[inline]
    fn dev_ptr(&self) -> u64 {
        self.dev.as_ref().expect("StashSlot is on device").ptr()
    }

    fn store_from_dev(&mut self, gpu: &GpuContext, src_ptr: u64, bytes: usize) -> EResult<()> {
        if let Some(pin) = self.pin.as_mut().filter(|_| bytes > self.small_bytes) {
            gpu.d2h(&mut pin.as_mut_slice()[..bytes], src_ptr, &gpu.compute)?;
            gpu.compute.synchronize()?;
        } else {
            gpu.d2d(self.dev_ptr(), src_ptr, bytes, &gpu.compute)?;
        }
        Ok(())
    }

    fn load_to_dev(&self, gpu: &GpuContext, dst_ptr: u64, byte_off: usize, bytes: usize) -> EResult<()> {
        if let Some(pin) = self
            .pin
            .as_ref()
            .filter(|_| byte_off + bytes > self.small_bytes)
        {
            gpu.h2d(dst_ptr, &pin.as_slice()[byte_off..byte_off + bytes], &gpu.compute)?;
        } else {
            gpu.d2d(dst_ptr, self.dev_ptr() + byte_off as u64, bytes, &gpu.compute)?;
        }
        Ok(())
    }
}

struct TargetScratch {
    // Shared 2-phase scratch pool:
    //   Phase A (BlockAttnRes + Controller + Attention, sub-chunked at `pa_max`!)
    //   Phase B (MoE routed GEMM / quant / LAMQ TMA waves, bounded to `wave_routes_max`!)
    _phase_pool: DeviceBuf,
    pa_max: usize,
    wave_routes_max: usize,
    stash_ram: bool,
    // Permanent cross-phase residual/state buffers (all BF16 [M, H])
    partial: DeviceBuf,
    blocks: [DeviceBuf; 4],
    prelude_block0: StashSlot,
    prelude_partial: StashSlot,
    msg_bank: [StashSlot; 2],
    x_norm: DeviceBuf,    // [3, pa_max, H] BF16 (Q/K/V normalized inputs inside Phase A)
    attn_conv: DeviceBuf, // [M, H] BF16 (live through Step 9 sconv_static!)
    mlp_raw: DeviceBuf,   // [M, H] BF16
    // Phase A aliased buffers (BlockAttnRes + Controller + Attention)
    streams_f32: AliasedBuf,
    messages_f32: AliasedBuf,
    msg_tmp: [AliasedBuf; 2],
    ctrl_out_f32: AliasedBuf,
    ctrl_norm_bf16: AliasedBuf,   // [3, pa_max, 2*H] BF16
    ctrl_hidden_bf16: AliasedBuf, // [pa_max, 64] BF16
    qkv_proj: AliasedBuf,         // [pa_max, 8600] BF16
    k_proj_buf: AliasedBuf,       // [pa_max, 1056] BF16
    v_proj_buf: AliasedBuf,       // [pa_max, 1056] BF16
    k_conv_out: AliasedBuf,       // [pa_max, 1024] BF16
    v_conv_out: AliasedBuf,       // [pa_max, 1024] BF16
    q_prep: AliasedBuf,           // [pa_max, 3072] BF16
    r_prep: AliasedBuf,           // [pa_max, 384] BF16
    rel_logits: AliasedBuf,       // [ATTN_REL_SUBCHUNK, 24, 1024] BF16
    attn_out: AliasedBuf,         // [pa_max, 3072] BF16
    attn_proj: AliasedBuf,        // [pa_max, H] BF16
    part_out: DeviceBuf,          // [MAX_VERIFY_COLS, 24, SPLITS, 128] FP32
    part_m: DeviceBuf,            // [MAX_VERIFY_COLS, 24, SPLITS] FP32
    part_l: DeviceBuf,            // [MAX_VERIFY_COLS, 24, SPLITS] FP32
    // Phase B aliased buffers (MoE, wave-bounded to `wave_routes_max`!)
    router_logits: AliasedBuf,    // [M, 128] FP32
    expert_ids: AliasedBuf,       // [M, 8] i32
    expert_weights: AliasedBuf,   // [M, 8] f32
    x_q_codes: AliasedBuf,        // [M, H/2] u8
    x_q_scales: AliasedBuf,       // [M, H/16] u8
    x_q_amax: AliasedBuf,         // [M] f32
    w13_out: AliasedBuf,          // [wave_routes_max, 2*F] BF16
    mid_bf16: AliasedBuf,         // [wave_routes_max, F] BF16
    mid_codes: AliasedBuf,        // [wave_routes_max, F/2] u8
    mid_scales: AliasedBuf,       // [wave_routes_max, F/16] u8
    mid_amax: AliasedBuf,         // [wave_routes_max] f32
    w2_out: AliasedBuf,           // [wave_routes_max, H] BF16
    mlp_raw_f32: AliasedBuf,      // [M, H] FP32
    mlp_x_norm: AliasedBuf,       // [M, H] BF16 (aliases wave_w_fp8[0..1] on LAMQ!)
    cpu_routed_f32: DeviceBuf,    // [MAX_VERIFY_COLS, H] FP32
    x_mxfp8_fp8: AliasedBuf,      // [M, H] u8 (Native only)
    x_mxfp8_scales: AliasedBuf,   // [M, H/32] u8
    mid_mxfp8_fp8: AliasedBuf,    // [wave_routes_max, F] u8
    mid_mxfp8_scales: AliasedBuf, // [wave_routes_max, F/32] u8
    #[allow(dead_code)]
    fp8_w_scratch: AliasedBuf,    // unused legacy slot (dedicated buffer lives in LamqScratch)
    // Grouped tile metadata on GPU (max M*8 tiles/routes across all waves, disjoint per wave!)
    d_tiles: DeviceBuf,
    d_w13_src: DeviceBuf,
    d_w13_dst: DeviceBuf,
    d_w2_rows: DeviceBuf,
    d_w2_toks: DeviceBuf,
    meta_pin: PinnedBuf,
    // 2-slot double-buffered async PCIe staging for streamed DDR5 MoE waves (Native only!)
    stage_slots: Option<[DeviceBuf; 2]>,
    stage_amax_pin: PinnedBuf,
    comp_done: [Event; 2],
    // LookAtMyQuant scratch buffers (LAMQ only!)
    lamq: Option<LamqScratch>,
    // Target taps [4, M, H] BF16 for DSpark injection (DDR5-stashed on LAMQ pchunk>256 -> 0.14 MiB VRAM!)
    taps: StashSlot,
    // Logits [MAX_VERIFY_COLS, unpadded_vocab] FP32 + raw + argmax + device pos for CUDA graph
    raw_logits: DeviceBuf,
    logits_f32: DeviceBuf,
    argmax_ids: DeviceBuf,
    d_pos: DeviceBuf,
}

struct LamqScratch {
    rht_in_buf: DeviceBuf,      // [pa_max, 3072] BF16 (also used by lamq_head_project!)
    lin_u_buf: DeviceBuf,       // [pa_max, 3072] BF16
    lin_y_buf: DeviceBuf,       // [pa_max, 3072] BF16
    head_bucket_out: DeviceBuf, // [MAX_VERIFY_COLS, max_bucket_rows] BF16
    moe_x_rot: AliasedBuf,      // [max_m, H] BF16 (Phase B aliased!)
    moe_mid_rot: AliasedBuf,    // [wave_routes_max, F] BF16 (Phase B aliased!)
    lin_x_mxfp8_fp8: DeviceBuf,    // [pa_max, max_lin] u8 (dedicated: used during Phase A dense QMMA!)
    lin_x_mxfp8_scales: DeviceBuf, // [pa_max, max_lin/32] u8 (dedicated!)
    lin_fp8_w_scratch: DeviceBuf,  // [3072 * 2304] u8 (dedicated: L2-hot FP8 scratch, never aliases Phase A!)
    moe_direct_rot: DeviceBuf,  // [MAX_VERIFY_COLS * 8, 2*F] BF16 (288 KiB, zero-sync decode/verify!)
    moe_dedup_buf: DeviceBuf,   // [4 + 64 + 64 + 256] i32 (1.5 KiB, zero-sync MoE expert dedup!)
    combine_done_cnt: DeviceBuf,// [MAX_VERIFY_COLS] u32 zero-init last-finisher counter
    // R3 Double-buffered L2-hot FP8 wave buffers (`2 * 10.125 MiB` inside Phase B!)
    wave_w_fp8: [AliasedBuf; 2],
    wave_a_fp8: AliasedBuf,
    wave_a_scales: AliasedBuf,
    wave_a_pad_max: usize,
    // Pre-uploaded wave metadata (1 H2D upfront, zero CPU sync in 64-wave loop!)
    wave_items_dev: DeviceBuf,
    wave_items_pin: PinnedBuf,
    wave_tma_tiles_dev: DeviceBuf,
    wave_tma_tiles_pin: PinnedBuf,
    wave_fused_tiles_dev: DeviceBuf,
    wave_fused_tiles_pin: PinnedBuf,
    wave_a_src_dev: DeviceBuf,
    wave_a_dst_dev: DeviceBuf,
    wave_eids_dev: DeviceBuf,
    wave_gammas_dev: DeviceBuf,
    wave_toks_dev: DeviceBuf,
    wave_meta_pin: PinnedBuf,
    wave_ids_pin: PinnedBuf,
    wave_weights_pin: PinnedBuf,
}

impl TargetScratch {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        cfg: &Inkling2Config,
        stage_layout: &StageLayout,
        max_m: usize,
        format: Inkling2WeightsFormat,
        lamq_max_bucket_rows: usize,
        alloc_taps: bool,
        pa_sub: usize,
        stash_ram: bool,
        wave_routes_cap: usize,
    ) -> EResult<Self> {
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let n_q = cfg.num_attention_heads;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = n_q * cfg.head_dim;
        let r_dim = n_q * cfg.d_rel;
        let max_routes = max_m * cfg.experts_per_token;
        let v = cfg.unpadded_vocab_size;
        let is_native = format == Inkling2WeightsFormat::NativeNvfp4Mxfp8;
        let is_lamq = format == Inkling2WeightsFormat::LamqTrellis;
        let pa_max = max_m.min(pa_sub.max(MAX_VERIFY_COLS));
        let wave_routes_max =
            max_routes.min(wave_routes_cap.max(MAX_VERIFY_COLS * cfg.experts_per_token));
        let wave_a_pad_max = wave_routes_max + 4 * 128;

        // Compute 256-byte-aligned byte offsets for Phase A (Ctrl+Attn) and Phase B (MoE).
        let align256 = |n: usize| n.next_multiple_of(256);
        let mut pa = 0usize;
        let mut next_a = |bytes: usize| -> usize {
            let off = pa;
            pa += align256(bytes.max(256));
            off
        };
        let off_streams_f32 = next_a(3 * pa_max * h * 4);
        let off_messages_f32 = next_a(4 * pa_max * h * 4);
        let off_msg_tmp0 = next_a(if stash_ram { pa_max * h * 2 } else { 256 });
        let off_msg_tmp1 = next_a(if stash_ram { pa_max * h * 2 } else { 256 });
        let off_ctrl_out_f32 = next_a(3 * pa_max * h * 4);
        let off_ctrl_norm_bf16 = next_a(3 * pa_max * (2 * h) * 2);
        let off_ctrl_hidden_bf16 = next_a(pa_max * 64 * 2);
        let off_qkv_proj = next_a(pa_max * (q_dim + r_dim + q_dim + n_q + 2 * kv_dim) * 2);
        let off_k_proj_buf = next_a(pa_max * (kv_dim + cfg.num_key_value_heads * 4) * 2);
        let off_v_proj_buf = next_a(pa_max * (kv_dim + cfg.num_key_value_heads * 4) * 2);
        let off_k_conv_out = next_a(pa_max * kv_dim * 2);
        let off_v_conv_out = next_a(pa_max * kv_dim * 2);
        let off_q_prep = next_a(pa_max * q_dim * 2);
        let off_r_prep = next_a(pa_max * r_dim * 2);
        let off_rel_logits = next_a(attn_rel_subchunk().min(pa_max) * n_q * cfg.rel_extent * 2);
        let off_attn_out = next_a(pa_max * q_dim * 2);
        let off_attn_proj = next_a(pa_max * h * 2);

        let mut pb = 0usize;
        let mut next_b = |bytes: usize| -> usize {
            let off = pb;
            pb += align256(bytes.max(256));
            off
        };
        let off_router_logits = next_b(max_m * cfg.num_routed_experts * 4);
        let off_expert_ids = next_b(max_routes * 4);
        let off_expert_weights = next_b(max_routes * 4);
        let off_w13_out = next_b(wave_routes_max * (2 * f) * 2);
        let off_mid_bf16 = next_b(wave_routes_max * f * 2);
        let off_w2_out = next_b(wave_routes_max * h * 2);
        let off_x_q_codes = next_b(max_m * (h / 2));
        let off_x_q_scales = next_b(max_m * (h / 16));
        let off_x_q_amax = next_b(max_m * 4);
        let off_mid_codes = next_b(wave_routes_max * (f / 2));
        let off_mid_scales = next_b(wave_routes_max * (f / 16));
        let off_mid_amax = next_b(wave_routes_max * 4);
        let off_mlp_raw_f32 = next_b(max_m * h * 4);
        let off_x_mxfp8_fp8 = next_b(if is_native { max_m * h } else { 256 });
        let off_x_mxfp8_scales = next_b(if is_native { max_m * (h / 32) } else { 256 });
        let off_mid_mxfp8_fp8 = next_b(wave_routes_max * f);
        let off_mid_mxfp8_scales = next_b(wave_routes_max * (f / 32));
        let off_fp8_w_scratch = next_b(64);
        let off_lamq_moe_x_rot = next_b(if is_lamq { max_m * h * 2 } else { 256 });
        let off_lamq_moe_mid_rot = next_b(if is_lamq { wave_routes_max * f * 2 } else { 256 });
        // `mlp_x_norm` (aliased into `wave_w0..wave_w1` on LAMQ when `max_m > pa_max`) MUST stay
        // strictly disjoint from Phase A (`0..pa`) because Phase A loops across all `pa_si` slices
        // before Phase B consumes `mlp_x_norm`!
        let _ = next_b;
        if max_m > pa_max {
            pb = pb.max(pa);
        }
        let mut next_b = |bytes: usize| -> usize {
            let off = pb;
            pb += align256(bytes.max(256));
            off
        };
        let max_we = if is_lamq { env_lamq_max_wave_e() } else { 2 };
        let off_wave_w0 = next_b(if is_lamq { max_we * 2304 * 2304 } else { 256 });
        let off_wave_w1 = next_b(if is_lamq {
            (max_we * 2304 * 1152).max(2 * 2304 * 2304)
        } else {
            256
        });
        let off_wave_a_fp8 = next_b(if is_lamq { wave_a_pad_max * 2304 } else { 256 });
        let off_wave_a_scales = next_b(if is_lamq { wave_a_pad_max * (2304 / 32) } else { 256 });
        let off_mlp_x_norm = if is_lamq
            && max_m * h * 2 <= max_we * 2304 * 2304 + (max_we * 2304 * 1152).max(2 * 2304 * 2304)
        {
            off_wave_w0
        } else {
            next_b(if max_m > pa_max { max_m * h * 2 } else { 256 })
        };

        let phase_pool = DeviceBuf::alloc(pa.max(pb))?;
        let base = phase_pool.ptr();
        let ab = |off: usize| AliasedBuf {
            ptr: base + off as u64,
        };

        let stage_slots = if is_native {
            Some([
                DeviceBuf::alloc(stage_layout.slot_bytes)?,
                DeviceBuf::alloc(stage_layout.slot_bytes)?,
            ])
        } else {
            None
        };
        const LAMQ_WAVE_ITEMS_CAP: usize = 512;
        const LAMQ_WAVE_TILES_CAP: usize = 1536;
        let lamq = if is_lamq {
            let max_lin = q_dim.max(h).max(2 * f);
            let max_a_pad_all = 2 * max_routes + 512 * 128;
            Some(LamqScratch {
                rht_in_buf: DeviceBuf::alloc(pa_max * max_lin * 2)?,
                lin_u_buf: DeviceBuf::alloc(pa_max * max_lin * 2)?,
                lin_y_buf: DeviceBuf::alloc(pa_max * max_lin * 2)?,
                head_bucket_out: DeviceBuf::alloc(MAX_VERIFY_COLS * lamq_max_bucket_rows.max(1) * 2)?,
                moe_x_rot: ab(off_lamq_moe_x_rot),
                moe_mid_rot: ab(off_lamq_moe_mid_rot),
                lin_x_mxfp8_fp8: DeviceBuf::alloc(pa_max * max_lin)?,
                lin_x_mxfp8_scales: DeviceBuf::alloc(pa_max * (max_lin / 32))?,
                lin_fp8_w_scratch: DeviceBuf::alloc(
                    if pa_max < max_m && max_m >= 1024 {
                        (3072 + 384 + 3072 + 1024 + 1024 + 3072) * 2304
                    } else {
                        3072 * 2304
                    },
                )?,
                moe_direct_rot: DeviceBuf::alloc(
                    MAX_VERIFY_COLS * cfg.experts_per_token * (2 * f).max(h) * 2,
                )?,
                moe_dedup_buf: DeviceBuf::alloc(2048)?,
                combine_done_cnt: {
                    let b = DeviceBuf::alloc(MAX_VERIFY_COLS * 4)?;
                    zero_device_buf(&b)?;
                    b
                },
                wave_w_fp8: [ab(off_wave_w0), ab(off_wave_w1)],
                wave_a_fp8: ab(off_wave_a_fp8),
                wave_a_scales: ab(off_wave_a_scales),
                wave_a_pad_max,
                wave_items_dev: DeviceBuf::alloc(
                    LAMQ_WAVE_ITEMS_CAP * std::mem::size_of::<LamqWaveUnpackItem>(),
                )?,
                wave_items_pin: PinnedBuf::alloc(
                    (LAMQ_WAVE_ITEMS_CAP * std::mem::size_of::<LamqWaveUnpackItem>())
                        .next_multiple_of(4096),
                )?,
                wave_tma_tiles_dev: DeviceBuf::alloc(
                    LAMQ_WAVE_TILES_CAP * std::mem::size_of::<LamqTmaMoeTile>(),
                )?,
                wave_tma_tiles_pin: PinnedBuf::alloc(
                    (LAMQ_WAVE_TILES_CAP * std::mem::size_of::<LamqTmaMoeTile>())
                        .next_multiple_of(4096),
                )?,
                wave_fused_tiles_dev: DeviceBuf::alloc(
                    LAMQ_WAVE_TILES_CAP * std::mem::size_of::<LamqFusedRtrMoeTile>(),
                )?,
                wave_fused_tiles_pin: PinnedBuf::alloc(
                    (LAMQ_WAVE_TILES_CAP * std::mem::size_of::<LamqFusedRtrMoeTile>())
                        .next_multiple_of(4096),
                )?,
                wave_a_src_dev: DeviceBuf::alloc(max_a_pad_all * 4)?,
                wave_a_dst_dev: DeviceBuf::alloc(max_a_pad_all * 4)?,
                wave_eids_dev: DeviceBuf::alloc(max_routes * 4)?,
                wave_gammas_dev: DeviceBuf::alloc(max_routes * 4)?,
                wave_toks_dev: DeviceBuf::alloc(max_routes * 4)?,
                wave_meta_pin: PinnedBuf::alloc(
                    ((max_a_pad_all * 2 + max_routes * 3) * 4).next_multiple_of(4096),
                )?,
                wave_ids_pin: PinnedBuf::alloc((max_routes * 4).next_multiple_of(4096))?,
                wave_weights_pin: PinnedBuf::alloc((max_routes * 4).next_multiple_of(4096))?,
            })
        } else {
            None
        };

        let mh_bytes_max = max_m * h * 2;
        let small_stash_bytes = MAX_VERIFY_COLS * h * 2;
        Ok(TargetScratch {
            _phase_pool: phase_pool,
            pa_max,
            wave_routes_max,
            stash_ram,
            partial: DeviceBuf::alloc(mh_bytes_max)?,
            blocks: [
                DeviceBuf::alloc(mh_bytes_max)?,
                DeviceBuf::alloc(mh_bytes_max)?,
                DeviceBuf::alloc(mh_bytes_max)?,
                DeviceBuf::alloc(mh_bytes_max)?,
            ],
            prelude_block0: StashSlot::new(mh_bytes_max, stash_ram, small_stash_bytes)?,
            prelude_partial: StashSlot::new(mh_bytes_max, stash_ram, small_stash_bytes)?,
            msg_bank: [
                StashSlot::new(mh_bytes_max, stash_ram, small_stash_bytes)?,
                StashSlot::new(mh_bytes_max, stash_ram, small_stash_bytes)?,
            ],
            x_norm: DeviceBuf::alloc(3 * pa_max * h * 2)?,
            attn_conv: DeviceBuf::alloc(mh_bytes_max)?,
            mlp_raw: DeviceBuf::alloc(mh_bytes_max)?,
            streams_f32: ab(off_streams_f32),
            messages_f32: ab(off_messages_f32),
            msg_tmp: [ab(off_msg_tmp0), ab(off_msg_tmp1)],
            ctrl_out_f32: ab(off_ctrl_out_f32),
            ctrl_norm_bf16: ab(off_ctrl_norm_bf16),
            ctrl_hidden_bf16: ab(off_ctrl_hidden_bf16),
            qkv_proj: ab(off_qkv_proj),
            k_proj_buf: ab(off_k_proj_buf),
            v_proj_buf: ab(off_v_proj_buf),
            k_conv_out: ab(off_k_conv_out),
            v_conv_out: ab(off_v_conv_out),
            q_prep: ab(off_q_prep),
            r_prep: ab(off_r_prep),
            rel_logits: ab(off_rel_logits),
            attn_out: ab(off_attn_out),
            attn_proj: ab(off_attn_proj),
            part_out: DeviceBuf::alloc(MAX_VERIFY_COLS * n_q * ATTN_DECODE_SPLITS * cfg.head_dim * 4)?,
            part_m: DeviceBuf::alloc(MAX_VERIFY_COLS * n_q * ATTN_DECODE_SPLITS * 4)?,
            part_l: DeviceBuf::alloc(MAX_VERIFY_COLS * n_q * ATTN_DECODE_SPLITS * 4)?,
            router_logits: ab(off_router_logits),
            expert_ids: ab(off_expert_ids),
            expert_weights: ab(off_expert_weights),
            x_q_codes: ab(off_x_q_codes),
            x_q_scales: ab(off_x_q_scales),
            x_q_amax: ab(off_x_q_amax),
            w13_out: ab(off_w13_out),
            mid_bf16: ab(off_mid_bf16),
            mid_codes: ab(off_mid_codes),
            mid_scales: ab(off_mid_scales),
            mid_amax: ab(off_mid_amax),
            w2_out: ab(off_w2_out),
            mlp_raw_f32: ab(off_mlp_raw_f32),
            mlp_x_norm: ab(off_mlp_x_norm),
            cpu_routed_f32: DeviceBuf::alloc(if is_native { MAX_VERIFY_COLS * h * 4 } else { 64 })?,
            x_mxfp8_fp8: ab(off_x_mxfp8_fp8),
            x_mxfp8_scales: ab(off_x_mxfp8_scales),
            mid_mxfp8_fp8: ab(off_mid_mxfp8_fp8),
            mid_mxfp8_scales: ab(off_mid_mxfp8_scales),
            fp8_w_scratch: ab(off_fp8_w_scratch),
            d_tiles: DeviceBuf::alloc(max_routes * std::mem::size_of::<MoeTile>())?,
            d_w13_src: DeviceBuf::alloc(max_routes * 4)?,
            d_w13_dst: DeviceBuf::alloc(max_routes * 4)?,
            d_w2_rows: DeviceBuf::alloc(max_routes * 4)?,
            d_w2_toks: DeviceBuf::alloc(max_routes * 4)?,
            meta_pin: PinnedBuf::alloc(max_routes * (std::mem::size_of::<MoeTile>() + 16))?,
            stage_slots,
            stage_amax_pin: PinnedBuf::alloc(2048)?,
            comp_done: [Event::new()?, Event::new()?],
            lamq,
            taps: if alloc_taps {
                StashSlot::new(
                    4 * max_m * h * 2,
                    is_lamq && max_m > 256,
                    4 * MAX_VERIFY_COLS * h * 2,
                )?
            } else {
                StashSlot::new(64, false, 64)?
            },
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
    } else if b == 72 && (a == 16 || a == 32) {
        lowbit.lamq_rht_kronecker_p72(stream, x, signs_in, lw.paley72_bf16_ptr(), out, rows, a, false)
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
    } else if b == 72 && (a == 16 || a == 32) {
        lowbit.lamq_rht_kronecker_p72(stream, u, signs_out, lw.paley72_t_bf16_ptr(), out, rows, a, true)
    } else {
        lowbit.lamq_rht_kronecker(stream, u, signs_out, lw.paley_ptr(b)?, out, rows, a, b, true)
    }
}

#[derive(Debug, Clone, Copy)]
struct LamqExecCtx {
    r2_decode: bool,
    lut_mode: u8,
    mr_gemv: bool,
    qmma_prefill: bool,
    tma_dense: bool,
    x_mxfp8_fp8: u64,
    x_mxfp8_scales: u64,
    fp8_w_scratch: u64,
    cache_w_off: usize,
    skip_unpack: bool,
    skip_discard: bool,
}

fn lamq_gemv_only(
    lowbit: &LowbitSm120Kernels,
    _k: &Inkling2Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    lin: &LamqLinear,
    x_rot: u64,
    dst: u64,
    rows: usize,
    ctx: LamqExecCtx,
) -> EResult<()> {
    // R3 Prefill: L2-hot E4M3 unpack + BK=128 3-stage TMA warp-spec QMMA.SF (228+ TF!) + discard.global.L2!
    if ctx.qmma_prefill
        && rows >= 32
        && lin.n.is_multiple_of(128)
        && lin.n <= 3072
        && lin.m <= 3072
        && lin.m * lin.n <= 3072 * 2304
    {
        let use_tma = ctx.tma_dense && lin.m.is_multiple_of(128) && rows >= 64;
        let w_fp8 = ctx.fp8_w_scratch + ctx.cache_w_off as u64;
        if let Some(spec) = lin.format.rtr_spec() {
            if spec.wpr(lin.n) >= 36 && lin.codes.ptr().is_multiple_of(32) {
                if !ctx.skip_unpack {
                    lowbit.lamq_unpack_rtr_to_e4m3(
                        stream,
                        lin.codes.ptr(),
                        lw.lut_e4m3_ptr(lin.format)?,
                        w_fp8,
                        lin.m,
                        lin.n,
                        spec,
                    )?;
                }
                lowbit.lamq_mxfp8_quant_bf16(
                    stream,
                    x_rot,
                    ctx.x_mxfp8_fp8,
                    ctx.x_mxfp8_scales,
                    rows,
                    lin.n,
                )?;
                if use_tma {
                    lowbit.lamq_mxfp8_tma_bf16(
                        stream,
                        ctx.x_mxfp8_fp8,
                        ctx.x_mxfp8_scales,
                        w_fp8,
                        lin.scales.ptr(),
                        dst,
                        rows,
                        lin.m,
                        lin.n,
                    )?;
                } else {
                    lowbit.lamq_mxfp8_gemm_qmma(
                        stream,
                        ctx.x_mxfp8_fp8,
                        ctx.x_mxfp8_scales,
                        w_fp8,
                        lin.scales.ptr(),
                        dst,
                        0,
                        0,
                        0,
                        0.0,
                        rows,
                        lin.m,
                        lin.n,
                    )?;
                }
                if !ctx.skip_discard {
                    return lowbit.lamq_discard_l2(stream, w_fp8, lin.m * lin.n);
                }
                return Ok(());
            }
        } else if let Some(bits) = lin.format.lm_bits() {
            if !ctx.skip_unpack {
                let levels = lin
                    .levels
                    .as_ref()
                    .ok_or("missing Lloyd-Max levels in LamqLinear")?
                    .ptr();
                lowbit.lamq_unpack_lm_to_e4m3(
                    stream,
                    lin.codes.ptr(),
                    levels,
                    w_fp8,
                    lin.m,
                    lin.n,
                    lin.row_bytes,
                    bits,
                )?;
            }
            lowbit.lamq_mxfp8_quant_bf16(
                stream,
                x_rot,
                ctx.x_mxfp8_fp8,
                ctx.x_mxfp8_scales,
                rows,
                lin.n,
            )?;
            if use_tma {
                lowbit.lamq_mxfp8_tma_bf16(
                    stream,
                    ctx.x_mxfp8_fp8,
                    ctx.x_mxfp8_scales,
                    w_fp8,
                    lin.scales.ptr(),
                    dst,
                    rows,
                    lin.m,
                    lin.n,
                )?;
            } else {
                lowbit.lamq_mxfp8_gemm_qmma(
                    stream,
                    ctx.x_mxfp8_fp8,
                    ctx.x_mxfp8_scales,
                    w_fp8,
                    lin.scales.ptr(),
                    dst,
                    0,
                    0,
                    0,
                    0.0,
                    rows,
                    lin.m,
                    lin.n,
                )?;
            }
            if !ctx.skip_discard {
                return lowbit.lamq_discard_l2(stream, w_fp8, lin.m * lin.n);
            }
            return Ok(());
        }
    }

    // Wall #2B: Multi-row (2..=8) weight reuse (decodes EACH weight & LUT once across all rows!).
    if ctx.mr_gemv && (2..=8).contains(&rows) && lin.n <= 3072 && lin.codes.ptr().is_multiple_of(32) {
        if let Some(spec) = lin.format.rtr_spec() {
            if spec.wpr(lin.n) >= 36 {
                return lowbit.lamq_rtr_gemv_mr(
                    stream,
                    x_rot,
                    lin.codes.ptr(),
                    lin.scales.ptr(),
                    lw.lut_ptr(lin.format)?,
                    dst,
                    0,
                    0,
                    0,
                    0.0,
                    rows,
                    lin.m,
                    lin.n,
                    spec,
                );
            }
        } else if let Some(bits) = lin.format.lm_bits() {
            if lin.row_bytes.is_multiple_of(32) {
                let levels = lin
                    .levels
                    .as_ref()
                    .ok_or("missing Lloyd-Max levels in LamqLinear")?
                    .ptr();
                return lowbit.lamq_lm_gemv_mr(
                    stream,
                    x_rot,
                    lin.codes.ptr(),
                    lin.scales.ptr(),
                    levels,
                    dst,
                    0,
                    0,
                    0,
                    0.0,
                    rows,
                    lin.m,
                    lin.n,
                    lin.row_bytes,
                    bits,
                );
            }
        }
    }

    // R9 Decode: adaptive rpc (8/16/24/32 -> rpw=1/2/4/4, exact 2.0 waves on o_proj M=2304!)
    if ctx.r2_decode && rows == 1 && lin.n <= 3072 && lin.codes.ptr().is_multiple_of(32) {
        let rpc_div: usize = {
            static RD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *RD.get_or_init(|| {
                std::env::var("NEMOCHONK_LAMQ_RPC_DIV")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&v| v == 1 || v == 2 || v == 4)
                    .unwrap_or(1)
            })
        };
        let rpc = (if lin.m <= 512 {
            8usize
        } else if lin.m <= 1024 {
            16usize
        } else if lin.m == 2304 {
            24usize
        } else {
            32usize
        } / rpc_div)
            .max(8);
        if let Some(spec) = lin.format.rtr_spec() {
            if spec.wpr(lin.n) >= 36 {
                if ctx.lut_mode > 0 {
                    return lowbit.lamq_rtr_gemv_v3(
                        stream,
                        x_rot,
                        lin.codes.ptr(),
                        lin.scales.ptr(),
                        lw.lut_ptr(lin.format)?,
                        lw.lut_f32_ptr(lin.format)?,
                        dst,
                        0,
                        0,
                        0.0,
                        lin.m,
                        lin.n,
                        spec,
                        rpc,
                        ctx.lut_mode,
                    );
                }
                return lowbit.lamq_rtr_gemv_r2(
                    stream,
                    x_rot,
                    lin.codes.ptr(),
                    lin.scales.ptr(),
                    lw.lut_ptr(lin.format)?,
                    dst,
                    0,
                    0,
                    0.0,
                    lin.m,
                    lin.n,
                    spec,
                    rpc,
                    0,
                );
            }
        } else if let Some(bits) = lin.format.lm_bits() {
            if lin.row_bytes.is_multiple_of(32) {
                let levels = lin
                    .levels
                    .as_ref()
                    .ok_or("missing Lloyd-Max levels in LamqLinear")?
                    .ptr();
                return lowbit.lamq_lm_gemv_r2(
                    stream,
                    x_rot,
                    lin.codes.ptr(),
                    lin.scales.ptr(),
                    levels,
                    dst,
                    0,
                    0,
                    0.0,
                    lin.m,
                    lin.n,
                    lin.row_bytes,
                    bits,
                    rpc,
                    0,
                );
            }
        }
    }

    if let Some(spec) = lin.format.rtr_spec() {
        lowbit.lamq_rtr_gemv(
            stream,
            x_rot,
            lin.codes.ptr(),
            lin.scales.ptr(),
            lw.lut_ptr(lin.format)?,
            dst,
            rows,
            lin.m,
            lin.n,
            spec,
            true,
        )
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
            dst,
            rows,
            lin.m,
            lin.n,
            lin.row_bytes,
            bits,
        )
    } else {
        Err(format!("unsupported LamqLinear format {:?}", lin.format).into())
    }
}

fn lamq_linear_from_rot(
    lowbit: &LowbitSm120Kernels,
    k: &Inkling2Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    ls: &LamqScratch,
    lin: &LamqLinear,
    x_rot: u64,
    dst: u64,
    rows: usize,
    ctx: LamqExecCtx,
) -> EResult<()> {
    let gemv_dst = if lin.out_rot { ls.lin_u_buf.ptr() } else { dst };
    lamq_gemv_only(lowbit, k, stream, lw, lin, x_rot, gemv_dst, rows, ctx)?;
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
    k: &Inkling2Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    ls: &LamqScratch,
    lin: &LamqLinear,
    x: u64,
    dst: u64,
    rows: usize,
    ctx: LamqExecCtx,
) -> EResult<()> {
    lamq_rht_in(lowbit, stream, lw, x, lin.signs_in.ptr(), ls.rht_in_buf.ptr(), rows, lin.n)?;
    lamq_linear_from_rot(lowbit, k, stream, lw, ls, lin, ls.rht_in_buf.ptr(), dst, rows, ctx)
}

#[allow(clippy::too_many_arguments)]
fn lamq_head_project_fused(
    lowbit: &LowbitSm120Kernels,
    k: &Inkling2Kernels,
    stream: &Stream,
    lw: &LamqInkling2Weights,
    ls: &LamqScratch,
    hidden_bf16: u64,
    dst_f32: u64,
    softcap: f32,
    lut_mode: u8,
) -> EResult<()> {
    let h = lw.head.hidden_size;
    debug_assert_eq!(lw.head.buckets.len(), 8);
    let signs: [u64; 8] = [
        lw.head.buckets[0].signs_in.ptr(),
        lw.head.buckets[1].signs_in.ptr(),
        lw.head.buckets[2].signs_in.ptr(),
        lw.head.buckets[3].signs_in.ptr(),
        lw.head.buckets[4].signs_in.ptr(),
        lw.head.buckets[5].signs_in.ptr(),
        lw.head.buckets[6].signs_in.ptr(),
        lw.head.buckets[7].signs_in.ptr(),
    ];
    let rbuf = ls.rht_in_buf.ptr();
    k.lamq_rht_in_batch8(stream, hidden_bf16, &signs, lw.paley72_bf16_ptr(), rbuf)?;
    let h_bytes = (h * 2) as u64;
    for (bi, b) in lw.head.buckets.iter().enumerate() {
        let xr = rbuf + (bi as u64) * h_bytes;
        if let Some(spec) = b.format.rtr_spec() {
            if env_lamq_lut2() && lut_mode == 0 {
                if let Some(lut2_p) = lw.lut2_f16_ptr(b.format) {
                    k.lamq_rtr_gemv_lut2_f16(
                        stream,
                        xr,
                        b.codes.ptr(),
                        b.scales.ptr(),
                        lw.lut_ptr(b.format)?,
                        lut2_p,
                        0,
                        b.order.ptr(),
                        dst_f32,
                        softcap,
                        b.rows,
                        h,
                        spec.wpr(h),
                        spec.period_len,
                        spec.bits_per_period,
                    )?;
                    continue;
                }
            }
            if lut_mode > 0 {
                lowbit.lamq_rtr_gemv_v3(
                    stream,
                    xr,
                    b.codes.ptr(),
                    b.scales.ptr(),
                    lw.lut_ptr(b.format)?,
                    lw.lut_f32_ptr(b.format)?,
                    0,
                    b.order.ptr(),
                    dst_f32,
                    softcap,
                    b.rows,
                    h,
                    spec,
                    32,
                    lut_mode,
                )?;
            } else {
                lowbit.lamq_rtr_gemv_r2(
                    stream,
                    xr,
                    b.codes.ptr(),
                    b.scales.ptr(),
                    lw.lut_ptr(b.format)?,
                    0,
                    b.order.ptr(),
                    dst_f32,
                    softcap,
                    b.rows,
                    h,
                    spec,
                    32,
                    0,
                )?;
            }
        } else if let Some(bits) = b.format.lm_bits() {
            let levels = b
                .levels
                .as_ref()
                .ok_or("missing levels in LamqHeadBucket")?
                .ptr();
            lowbit.lamq_lm_gemv_r2(
                stream,
                xr,
                b.codes.ptr(),
                b.scales.ptr(),
                levels,
                0,
                b.order.ptr(),
                dst_f32,
                softcap,
                b.rows,
                h,
                b.row_bytes,
                bits,
                32,
                0,
            )?;
        } else {
            return Err(format!("unsupported LamqHeadBucket format {:?}", b.format).into());
        }
    }
    Ok(())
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
    mr_gemv: bool,
) -> EResult<()> {
    let h = lw.head.hidden_size;
    let vocab = lw.head.unpadded_vocab_size;
    let use_mr = mr_gemv && (2..=8).contains(&rows);
    for b in &lw.head.buckets {
        lamq_rht_in(lowbit, stream, lw, hidden_bf16, b.signs_in.ptr(), ls.rht_in_buf.ptr(), rows, h)?;
        if let Some(spec) = b.format.rtr_spec() {
            if use_mr {
                lowbit.lamq_rtr_gemv_mr(
                    stream,
                    ls.rht_in_buf.ptr(),
                    b.codes.ptr(),
                    b.scales.ptr(),
                    lw.lut_ptr(b.format)?,
                    ls.head_bucket_out.ptr(),
                    0,
                    0,
                    0,
                    0.0,
                    rows,
                    b.rows,
                    h,
                    spec,
                )?;
            } else {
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
            }
        } else if let Some(bits) = b.format.lm_bits() {
            let levels = b
                .levels
                .as_ref()
                .ok_or("missing levels in LamqHeadBucket")?
                .ptr();
            if use_mr {
                lowbit.lamq_lm_gemv_mr(
                    stream,
                    ls.rht_in_buf.ptr(),
                    b.codes.ptr(),
                    b.scales.ptr(),
                    levels,
                    ls.head_bucket_out.ptr(),
                    0,
                    0,
                    0,
                    0.0,
                    rows,
                    b.rows,
                    h,
                    b.row_bytes,
                    bits,
                )?;
            } else {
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
            }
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

type LamqGraphKey = (usize, bool, bool, bool);
type NativeCoreGraphKey = (usize, usize, usize, bool, bool);
type NativeCoreGraphEntry = (cuda::GraphExec, usize, bool, bool);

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
    /// Captured CUDA graphs for 100%-VRAM LAMQ M=1..=8 decode & DSpark verify (all 48 visits!).
    /// Declared BEFORE `gpu: GpuContext` so they destroy cleanly before the CUDA context.
    lamq_graphs: BTreeMap<LamqGraphKey, cuda::GraphExec>,
    /// Captured CUDA graphs for Native contiguous 36 VRAM-pinned core visits (`visits 6..42`),
    /// keyed by `(m, capture_taps, record_verify_sconv)` -> `(GraphExec, exit_blocks, exit_prelude, exit_msg)`.
    native_core_graphs: BTreeMap<NativeCoreGraphKey, NativeCoreGraphEntry>,
    graphs_enabled: bool,
    lamq_r2_decode: bool,
    lamq_qmma_prefill: bool,
    lamq_tma_dense: bool,
    lamq_tma_moe: bool,
    lamq_wave_bm128: bool,
    lamq_fused_rtr: u8,
    lamq_lut_mode: u8,
    lamq_mr_gemv: bool,
    fp8_kv: bool,
    attn_fp8: bool,
    dspark_q4: bool,
    cpu_split_experts: usize,
    mxfp8_exact_prefill: bool,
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

        let fp8_kv = env_inkling_fp8_kv(format);
        let attn_fp8 = env_inkling_attn_fp8(fp8_kv);
        let dspark_q4 = env_inkling_dspark_q4(format);
        let lamq_mr_gemv = env_lamq_mr_gemv();
        let lamq_fused_rtr = env_lamq_fused_rtr();
        let lamq_lut_mode = env_lamq_lut_mode();

        let stage_layout = StageLayout::for_config(&cfg);
        let kv_state = TargetKvAndState::alloc(&cfg, runner_cfg.ctx, fp8_kv)?;
        let mtp_path = runner_cfg.resolve_mtp_path(format);
        let will_load_dspark = mtp_path.is_some() && cfg.dspark.is_some();

        let (weights, scratch, prefill_chunk) = match format {
            Inkling2WeightsFormat::NativeNvfp4Mxfp8 => {
                let pchunk = env_prefill_chunk(PREFILL_CHUNK_NATIVE);
                let pa_sub = env_pa_sub(512);
                let scratch = TargetScratch::alloc(
                    &cfg,
                    &stage_layout,
                    pchunk,
                    format,
                    0,
                    will_load_dspark,
                    pa_sub,
                    false,
                    4096,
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
                        if dspark_q4 {
                            180 * (1 << 20) + runner_cfg.ctx * if fp8_kv { 2112 } else { 4096 }
                        } else {
                            650 * (1 << 20) + runner_cfg.ctx * if fp8_kv { 2112 } else { 4096 }
                        }
                    } else {
                        0
                    };
                    let per_core_nvfp4 = 550 * (1 << 20);
                    let avail = free.saturating_sub(floor + dense_overhead + dspark_overhead);
                    (avail / per_core_nvfp4).min(core_total)
                };
                let w = Inkling2Weights::load(&runner_cfg.model_dir, &cfg, max_vram_core)?;
                (WeightBackend::Native(Box::new(w)), scratch, pchunk)
            }
            Inkling2WeightsFormat::LamqTrellis => {
                // 100% VRAM-resident on RTX 5070 12 GB (`~8.81 GiB` GPU weights, ZERO PCIe streaming!).
                // Empirical winner across Locks #10-#15 (R4): default 0 MiB persisting L2!
                let persist_mb = std::env::var("NEMOCHONK_LAMQ_PERSIST_L2_MB")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0)
                    .min(30);
                if persist_mb > 0 {
                    let _ = cuda::set_persisting_l2_cache_size(persist_mb << 20);
                }
                let w = LamqInkling2Weights::load(&runner_cfg.model_dir, &cfg)?;
                let (vfree_now, _) = cuda::mem_get_info().unwrap_or((0, 0));
                // Phase-A sub-chunking (`pa_sub=256`) + wave-bounded MoE (`wave_routes=1024`)
                // + DDR5 stash of `prelude_block0/partial` + `msg_bank[2]` (`72 MiB`) enables
                // `pchunk=4096` (1x unpack pass!) in ~215 MiB total VRAM, or `2048` in ~145 MiB!
                let default_chunk = if vfree_now >= 1_300usize * (1 << 20) {
                    4096
                } else if vfree_now >= 1_210usize * (1 << 20) {
                    2048
                } else {
                    PREFILL_CHUNK_LAMQ
                };
                let pchunk = env_prefill_chunk(default_chunk);
                let stash_ram = match std::env::var("NEMOCHONK_LAMQ_STASH_RAM").as_deref() {
                    Ok("0") | Ok("false") => false,
                    Ok("1") | Ok("true") => true,
                    _ => pchunk > 2048 && vfree_now < 1_450usize * (1 << 20),
                };
                let pa_sub = env_pa_sub(if vfree_now >= 1_340usize * (1 << 20) {
                    512
                } else if pchunk >= 2048 {
                    256
                } else {
                    pchunk
                });
                let wave_routes_cap = std::env::var("NEMOCHONK_LAMQ_WAVE_ROUTES")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|v| v.clamp(256, 4096))
                    .unwrap_or(1024);
                // With Q4_G64 DSpark (~161 MiB) + FP8 KV (+202 MiB freed!) + pinned taps (0.14 MiB VRAM),
                // DSpark fits inside ctx=8192 with >= 1.05 GiB VRAM free!
                let ds_est = if dspark_q4 {
                    185usize * (1 << 20) + runner_cfg.ctx * if fp8_kv { 2112 } else { 4096 }
                } else {
                    740usize * (1 << 20) + runner_cfg.ctx * 4096
                };
                let ds_fits = will_load_dspark && vfree_now >= (1usize << 30) + ds_est;
                let scratch = TargetScratch::alloc(
                    &cfg,
                    &stage_layout,
                    pchunk,
                    format,
                    w.head.max_bucket_rows,
                    ds_fits,
                    pa_sub,
                    stash_ram,
                    wave_routes_cap,
                )?;
                (WeightBackend::Lamq(Box::new(w)), scratch, pchunk)
            }
        };

        let dspark = if let (Some(mtp), Some(dcfg)) = (mtp_path, cfg.dspark.as_ref()) {
            let (vfree_now, _) = cuda::mem_get_info()?;
            let ds_need = if dspark_q4 {
                172usize * (1 << 20) + runner_cfg.ctx * if fp8_kv { 2112 } else { 4096 }
            } else {
                640usize * (1 << 20) + runner_cfg.ctx * if fp8_kv { 2112 } else { 4096 }
            };
            let floor = 1usize << 30;
            let taps_ready = scratch.taps.dev_ptr() != 0 && scratch.taps.pin.as_ref().is_some_and(|p| p.len() >= 4 * prefill_chunk * cfg.hidden_size * 2) || scratch.taps.dev.as_ref().is_some_and(|d| d.len() >= 4 * prefill_chunk * cfg.hidden_size * 2);
            if vfree_now < floor + ds_need || !taps_ready {
                None
            } else {
                let is_lamq = matches!(&weights, WeightBackend::Lamq(_));
                let dw = match &weights {
                    WeightBackend::Native(nw) => DSparkWeights::load_with_folder_opt(
                        &mtp,
                        dcfg,
                        cfg.unpadded_vocab_size,
                        dspark_q4,
                        Some(&k),
                        Some(&gpu),
                        |d_ho_t, d_ho_b, fold_bias, q4| {
                            let h = dcfg.hidden_size;
                            let r = dcfg.markov_rank;
                            let fw_bf16 = DeviceBuf::alloc(cfg.unpadded_vocab_size * r * 2)?;
                            let chunk = 4096usize;
                            let mut start = 0usize;
                            while start < cfg.unpadded_vocab_size {
                                let rows = (cfg.unpadded_vocab_size - start).min(chunk);
                                let un_ptr = nw.unembed.ptr() + (start * h * 2) as u64;
                                let fw_ptr = fw_bf16.ptr() + (start * r * 2) as u64;
                                let fb_ptr = fold_bias.ptr() + (start * 2) as u64;
                                bf16.linear(&gpu.compute, d_ho_t.ptr(), un_ptr, fw_ptr, rows, r, h, false)?;
                                bf16.linear(&gpu.compute, un_ptr, d_ho_b.ptr(), fb_ptr, 1, rows, h, false)?;
                                start += rows;
                            }
                            gpu.compute.synchronize()?;
                            if q4 {
                                let codes = DeviceBuf::alloc(cfg.unpadded_vocab_size * (r / 2))?;
                                let scales = DeviceBuf::alloc(cfg.unpadded_vocab_size * (r / 64) * 2)?;
                                k.q4_g64_quant_bf16(&gpu.compute, fw_bf16.ptr(), codes.ptr(), scales.ptr(), cfg.unpadded_vocab_size, r)?;
                                gpu.compute.synchronize()?;
                                Ok(DSparkMat::Q4G64 { codes, scales, m: cfg.unpadded_vocab_size, k: r })
                            } else {
                                Ok(DSparkMat::Bf16(fw_bf16))
                            }
                        },
                    )?,
                    WeightBackend::Lamq(lw) => {
                        let lb = lowbit.as_ref().unwrap();
                        let ls = scratch.lamq.as_ref().unwrap();
                        let h = dcfg.hidden_size;
                        let rank = dcfg.markov_rank;
                        DSparkWeights::load_with_folder_opt(
                            &mtp,
                            dcfg,
                            cfg.unpadded_vocab_size,
                            dspark_q4,
                            Some(&k),
                            Some(&gpu),
                            |d_ho_t, d_ho_b, fold_bias, q4| {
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
                                    false,
                                )?;
                                // Fold weight: 256 columns in chunks of MAX_VERIFY_COLS -> [vocab, 256] BF16 (mode 2)
                                let fw_bf16 = DeviceBuf::alloc(cfg.unpadded_vocab_size * rank * 2)?;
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
                                        fw_bf16.ptr(),
                                        rank,
                                        col0,
                                        2,
                                        lamq_mr_gemv,
                                    )?;
                                    col0 += chunk;
                                }
                                gpu.compute.synchronize()?;
                                if q4 {
                                    let codes = DeviceBuf::alloc(cfg.unpadded_vocab_size * (rank / 2))?;
                                    let scales = DeviceBuf::alloc(cfg.unpadded_vocab_size * (rank / 64) * 2)?;
                                    k.q4_g64_quant_bf16(&gpu.compute, fw_bf16.ptr(), codes.ptr(), scales.ptr(), cfg.unpadded_vocab_size, rank)?;
                                    gpu.compute.synchronize()?;
                                    Ok(DSparkMat::Q4G64 { codes, scales, m: cfg.unpadded_vocab_size, k: rank })
                                } else {
                                    Ok(DSparkMat::Bf16(fw_bf16))
                                }
                            },
                        )?
                    }
                };
                let ctx_batch = if is_lamq {
                    prefill_chunk.min(128)
                } else {
                    prefill_chunk.min(1024)
                };
                let need_taps_stage = scratch.taps.pin.is_some();
                Some(DSparkState::new(
                    dw,
                    runner_cfg.ctx,
                    ctx_batch,
                    fp8_kv,
                    need_taps_stage,
                )?)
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
            lamq_graphs: BTreeMap::new(),
            native_core_graphs: BTreeMap::new(),
            graphs_enabled: std::env::var("NEMOCHONK_NO_GRAPHS").as_deref() != Ok("1"),
            lamq_r2_decode: std::env::var("NEMOCHONK_LAMQ_R1_DECODE").as_deref() != Ok("1"),
            lamq_qmma_prefill: std::env::var("NEMOCHONK_LAMQ_NO_QMMA").as_deref() != Ok("1"),
            lamq_tma_dense: env_lamq_tma(),
            lamq_tma_moe: env_lamq_tma_moe(),
            lamq_wave_bm128: env_lamq_wave_bm128(),
            lamq_fused_rtr,
            lamq_lut_mode,
            lamq_mr_gemv,
            fp8_kv,
            attn_fp8,
            dspark_q4,
            cpu_split_experts: env_cpu_split_experts(),
            mxfp8_exact_prefill: std::env::var("NEMOCHONK_INKLING_MXFP8_EXACT").as_deref()
                == Ok("1"),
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

    #[inline]
    fn lamq_exec_ctx(&self) -> LamqExecCtx {
        let ls = self.scratch.lamq.as_ref().expect("LamqScratch allocated");
        LamqExecCtx {
            r2_decode: self.lamq_r2_decode,
            lut_mode: self.lamq_lut_mode,
            mr_gemv: self.lamq_mr_gemv,
            qmma_prefill: self.lamq_qmma_prefill,
            tma_dense: self.lamq_tma_dense,
            x_mxfp8_fp8: ls.lin_x_mxfp8_fp8.ptr(),
            x_mxfp8_scales: ls.lin_x_mxfp8_scales.ptr(),
            fp8_w_scratch: ls.lin_fp8_w_scratch.ptr(),
            cache_w_off: 0,
            skip_unpack: false,
            skip_discard: false,
        }
    }

    #[inline]
    fn lamq_exec_ctx_dense_slot(&self, cache_on: bool, off: usize, pa_si: usize, n_pa: usize) -> LamqExecCtx {
        let mut c = self.lamq_exec_ctx();
        if cache_on {
            c.cache_w_off = off;
            c.skip_unpack = pa_si > 0;
            c.skip_discard = pa_si + 1 < n_pa;
        }
        c
    }

    pub fn fp8_kv_enabled(&self) -> bool {
        self.fp8_kv
    }

    pub fn dspark_q4_enabled(&self) -> bool {
        self.dspark_q4
    }

    pub fn lamq_r2_decode_enabled(&self) -> bool {
        self.lamq_r2_decode
    }

    pub fn lamq_qmma_prefill_enabled(&self) -> bool {
        self.lamq_qmma_prefill
    }

    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk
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
                self.run_moe_layer(l, 1, self.scratch.x_norm.ptr())?;
            }
            self.gpu.compute.synchronize()?;
        }
        let moe_ms = tm.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let extra = if let WeightBackend::Lamq(lw) = &self.weights {
            let lb = self.lowbit.as_ref().unwrap();
            let ls = self.scratch.lamq.as_ref().unwrap();
            let th = Instant::now();
            for _ in 0..iters {
                if self.lamq_r2_decode && lw.head.buckets.len() == 8 {
                    lamq_head_project_fused(
                        lb,
                        &self.k,
                        &self.gpu.compute,
                        lw,
                        ls,
                        self.scratch.x_norm.ptr(),
                        self.scratch.logits_f32.ptr(),
                        self.cfg.final_logit_softcapping,
                        self.lamq_lut_mode,
                    )?;
                } else {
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
                        false,
                    )?;
                }
            }
            self.gpu.compute.synchronize()?;
            let head_ms = th.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let td = Instant::now();
            let h_bytes = (self.cfg.hidden_size * 2) as u64;
            let p72_in = lw.paley72_bf16_ptr();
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
                        p72_in,
                        rbuf,
                    )?;
                    lamq_linear_from_rot(lb, &self.k, &self.gpu.compute, lw, ls, &a.q_proj, rbuf, y, 1, self.lamq_exec_ctx())?;
                    lamq_linear_from_rot(lb, &self.k, &self.gpu.compute, lw, ls, &a.r_proj, rbuf + h_bytes, y, 1, self.lamq_exec_ctx())?;
                    lamq_linear_from_rot(lb, &self.k, &self.gpu.compute, lw, ls, &a.gate_proj, rbuf + 2 * h_bytes, y, 1, self.lamq_exec_ctx())?;
                    lamq_linear_from_rot(lb, &self.k, &self.gpu.compute, lw, ls, &a.k_proj, rbuf + 3 * h_bytes, y, 1, self.lamq_exec_ctx())?;
                    lamq_linear_from_rot(lb, &self.k, &self.gpu.compute, lw, ls, &a.v_proj, rbuf + 4 * h_bytes, y, 1, self.lamq_exec_ctx())?;
                    lamq_linear_exec(lb, &self.k, &self.gpu.compute, lw, ls, &a.o_proj, self.scratch.attn_out.ptr(), self.scratch.attn_proj.ptr(), 1, self.lamq_exec_ctx())?;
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
                        p72_in,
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

    /// High-MFU BF16 linear: uses our 128x128x32 2-stage cp.async HMMA GEMM (~115-130 TF)
    /// whenever `m >= 128 && n >= 256 && k % 32 == 0 && n % 8 == 0`, falling back to `self.bf16.linear` otherwise.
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
            self.k
                .bf16_gemm_tc(&self.gpu.compute, w, x, ob, of, m, n, k)
        } else {
            self.bf16
                .linear(&self.gpu.compute, w, x, out, m, n, k, out_f32)
        }
    }

    /// Execute one MoE layer (Native VRAM/DDR5 streaming OR 100%-VRAM LAMQ Trellis/NVFP4!).
    fn run_moe_layer(&mut self, layer: usize, m: usize, x_norm_ptr: u64) -> EResult<()> {
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let top_k = self.cfg.experts_per_token;
        let routes = m * top_k;

        // 1. Router linear [M, 128] FP32 + top-8 biased sigmoid selection / unbiased logsigmoid renorm
        self.bf16_linear_fast(
            self.weights.layer_gate_w_ptr(layer),
            x_norm_ptr,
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
                let (da, db) = hadamard_factors(h)?;

                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    x_norm_ptr,
                    moe.gu_signs_in.ptr(),
                    ls.moe_x_rot.ptr(),
                    m,
                    h,
                )?;
                if self.lamq_r2_decode {
                    let use_dedup = m >= 2
                        && self.lamq_lut_mode == 0
                        && std::env::var("NEMOCHONK_LAMQ_DEDUP").as_deref() != Ok("0");
                    if use_dedup {
                        self.k.build_moe_dedup(
                            &self.gpu.compute,
                            self.scratch.expert_ids.ptr(),
                            ls.moe_dedup_buf.ptr(),
                            routes,
                        )?;
                        self.k.lamq_moe_direct_gemv_dedup4(
                            &self.gpu.compute,
                            x_norm_ptr,
                            ls.moe_x_rot.ptr(),
                            ls.moe_dedup_buf.ptr(),
                            moe.gu_map_gpu.ptr(),
                            moe.gu_table_gpu.ptr(),
                            ls.moe_direct_rot.ptr(),
                            self.scratch.w13_out.ptr(),
                            routes,
                            top_k,
                            2 * f,
                            h,
                        )?;
                    } else if self.lamq_lut_mode > 0 {
                        self.k.lamq_moe_direct_gemv_v3(
                            &self.gpu.compute,
                            x_norm_ptr,
                            ls.moe_x_rot.ptr(),
                            self.scratch.expert_ids.ptr(),
                            moe.gu_map_gpu.ptr(),
                            moe.gu_table_gpu.ptr(),
                            lw.lut_f32_table_gpu.ptr(),
                            ls.moe_direct_rot.ptr(),
                            self.scratch.w13_out.ptr(),
                            routes,
                            top_k,
                            2 * f,
                            h,
                            self.lamq_lut_mode,
                        )?;
                    } else {
                        self.k.lamq_moe_direct_gemv_r2(
                            &self.gpu.compute,
                            x_norm_ptr,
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
                    }
                    // Use 1 route/CTA (8 CTAs on 48 SMs!) for decode/verify, 4 routes/CTA only on large batches!
                    if routes >= 32 {
                        self.k.lamq_moe_mid_fused_r2(
                            &self.gpu.compute,
                            ls.moe_direct_rot.ptr(),
                            self.scratch.w13_out.ptr(),
                            moe.gu_signs_out.ptr(),
                            moe.dn_signs_in.ptr(),
                            lw.paley72_bf16_ptr(),
                            self.scratch.expert_ids.ptr(),
                            moe.gu_map_gpu.ptr(),
                            moe.dn_map_gpu.ptr(),
                            self.scratch.expert_weights.ptr(),
                            self.scratch.mid_bf16.ptr(),
                            ls.moe_mid_rot.ptr(),
                            routes,
                            self.cfg.mlp_gate_softcap,
                            self.cfg.mlp_up_softcap,
                        )?;
                    } else {
                        self.k.lamq_moe_mid_fused(
                            &self.gpu.compute,
                            ls.moe_direct_rot.ptr(),
                            self.scratch.w13_out.ptr(),
                            moe.gu_signs_out.ptr(),
                            moe.dn_signs_in.ptr(),
                            lw.paley72_bf16_ptr(),
                            self.scratch.expert_ids.ptr(),
                            moe.gu_map_gpu.ptr(),
                            moe.dn_map_gpu.ptr(),
                            self.scratch.expert_weights.ptr(),
                            self.scratch.mid_bf16.ptr(),
                            ls.moe_mid_rot.ptr(),
                            routes,
                            self.cfg.mlp_gate_softcap,
                            self.cfg.mlp_up_softcap,
                        )?;
                    }
                    if use_dedup {
                        self.k.lamq_moe_direct_gemv_dedup4(
                            &self.gpu.compute,
                            self.scratch.mid_bf16.ptr(),
                            ls.moe_mid_rot.ptr(),
                            ls.moe_dedup_buf.ptr(),
                            moe.dn_map_gpu.ptr(),
                            moe.dn_table_gpu.ptr(),
                            ls.moe_direct_rot.ptr(),
                            self.scratch.w2_out.ptr(),
                            routes,
                            1,
                            h,
                            f,
                        )?;
                    } else if self.lamq_lut_mode > 0 {
                        self.k.lamq_moe_direct_gemv_v3(
                            &self.gpu.compute,
                            self.scratch.mid_bf16.ptr(),
                            ls.moe_mid_rot.ptr(),
                            self.scratch.expert_ids.ptr(),
                            moe.dn_map_gpu.ptr(),
                            moe.dn_table_gpu.ptr(),
                            lw.lut_f32_table_gpu.ptr(),
                            ls.moe_direct_rot.ptr(),
                            self.scratch.w2_out.ptr(),
                            routes,
                            1,
                            h,
                            f,
                            self.lamq_lut_mode,
                        )?;
                    } else {
                        self.k.lamq_moe_direct_gemv_r2(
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
                    }
                    // FUSED rht_out_masked + last-finisher atomic moe_combine_top8 (-48 launches/tok!).
                    return self.k.lamq_rht_out_combine_top8(
                        &self.gpu.compute,
                        ls.moe_direct_rot.ptr(),
                        moe.dn_signs_out.ptr(),
                        lw.paley72_t_bf16_ptr(),
                        self.scratch.expert_ids.ptr(),
                        moe.dn_map_gpu.ptr(),
                        self.scratch.w2_out.ptr(),
                        self.scratch.mlp_raw.ptr(),
                        ls.combine_done_cnt.ptr(),
                        routes,
                    );
                }
                self.k.lamq_moe_direct_gemv(
                    &self.gpu.compute,
                    x_norm_ptr,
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
                // FUSED mid-stage: rht_out_masked(gu) + capped_swiglu_split + rht_in(dn) in ONE launch!
                self.k.lamq_moe_mid_fused(
                    &self.gpu.compute,
                    ls.moe_direct_rot.ptr(),
                    self.scratch.w13_out.ptr(),
                    moe.gu_signs_out.ptr(),
                    moe.dn_signs_in.ptr(),
                    lw.paley72_bf16_ptr(),
                    self.scratch.expert_ids.ptr(),
                    moe.gu_map_gpu.ptr(),
                    moe.dn_map_gpu.ptr(),
                    self.scratch.expert_weights.ptr(),
                    self.scratch.mid_bf16.ptr(),
                    ls.moe_mid_rot.ptr(),
                    routes,
                    self.cfg.mlp_gate_softcap,
                    self.cfg.mlp_up_softcap,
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
                let p_dn = if db == 72 { lw.paley72_t_bf16_ptr() } else { lw.paley_ptr(db)? };
                self.k.lamq_rht_out_masked(
                    &self.gpu.compute,
                    ls.moe_direct_rot.ptr(),
                    moe.dn_signs_out.ptr(),
                    p_dn,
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
            WeightBackend::Native(nw) if m <= MAX_VERIFY_COLS => {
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
                    // ZERO CPU-GPU SYNC for ALL VRAM-pinned core visits during M=1..=8 decode & DSpark verify!
                    self.k.build_vram_tiles_direct(
                        &self.gpu.compute,
                        self.scratch.expert_ids.ptr(),
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w13_src.ptr(),
                        self.scratch.d_w13_dst.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        routes,
                        top_k,
                    )?;
                    self.k.nvfp4_quant_fouroversix(
                        &self.gpu.compute,
                        x_norm_ptr,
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
                        routes,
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
                        routes,
                    )?;
                    return self.k.moe_combine_top8(
                        &self.gpu.compute,
                        self.scratch.w2_out.ptr(),
                        self.scratch.mlp_raw.ptr(),
                        m,
                        h,
                    );
                }
            }
            _ => {}
        }

        // Pre-compute LAMQ input rotation + optional NVFP4 quant BEFORE syncing D2H so
        // `mlp_x_norm` (which aliases `wave_w_fp8[0..1]`) is 100% consumed before DMA wave 0!
        let use_lamq_tma_wave = matches!(&self.weights, WeightBackend::Lamq(_))
            && self.lamq_qmma_prefill
            && self.lamq_tma_moe
            && m >= 64
            && h == 2304
            && f == 1152;
        if use_lamq_tma_wave {
            if let WeightBackend::Lamq(lw) = &self.weights {
                let lb = self.lowbit.as_ref().unwrap();
                let ls = self.scratch.lamq.as_ref().unwrap();
                let moe = &lw.layers[layer].moe;
                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    x_norm_ptr,
                    moe.gu_signs_in.ptr(),
                    ls.moe_x_rot.ptr(),
                    m,
                    h,
                )?;
                if moe.has_nvfp4_gu {
                    self.k.nvfp4_quant_fouroversix(
                        &self.gpu.compute,
                        x_norm_ptr,
                        self.scratch.x_q_codes.ptr(),
                        self.scratch.x_q_scales.ptr(),
                        self.scratch.x_q_amax.ptr(),
                        m,
                        h,
                    )?;
                }
            }
        }

        // Read compact expert_ids [M*8] (and expert_weights for LAMQ TMA waves) into pinned RAM!
        let (host_ids_owned, host_ids_slice_ptr, host_weights_ptr) = if use_lamq_tma_wave {
            let ls = self.scratch.lamq.as_mut().unwrap();
            let id_bytes = &mut ls.wave_ids_pin.as_mut_slice()[..routes * 4];
            self.gpu.d2h(id_bytes, self.scratch.expert_ids.ptr(), &self.gpu.compute)?;
            let w_bytes = &mut ls.wave_weights_pin.as_mut_slice()[..routes * 4];
            self.gpu.d2h(w_bytes, self.scratch.expert_weights.ptr(), &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            (
                Vec::new(),
                ls.wave_ids_pin.as_slice().as_ptr() as *const i32,
                ls.wave_weights_pin.as_slice().as_ptr() as *const f32,
            )
        } else {
            let mut host_ids = vec![0i32; routes];
            let id_bytes = unsafe {
                std::slice::from_raw_parts_mut(host_ids.as_mut_ptr() as *mut u8, routes * 4)
            };
            self.gpu.d2h(id_bytes, self.scratch.expert_ids.ptr(), &self.gpu.compute)?;
            self.gpu.compute.synchronize()?;
            let ptr = host_ids.as_ptr();
            (host_ids, ptr, std::ptr::null())
        };
        let host_ids: &[i32] = if use_lamq_tma_wave {
            unsafe { std::slice::from_raw_parts(host_ids_slice_ptr, routes) }
        } else {
            &host_ids_owned
        };
        let host_weights_lamq: &[f32] = if use_lamq_tma_wave {
            unsafe { std::slice::from_raw_parts(host_weights_ptr, routes) }
        } else {
            &[]
        };

        match &self.weights {
            WeightBackend::Lamq(lw) if use_lamq_tma_wave => {
                // R3 2-Stream Overlapped `W_wave[2]` R7 Unpack (`gpu.dma`) + `BK=128` 3-Stage
                // TMA Warp-Spec `QMMA.SF` (`gpu.compute`, 228+ TF ceiling!) + mixed `fid==7` NVFP4!
                let lb = self.lowbit.as_ref().unwrap();
                let moe = &lw.layers[layer].moe;
                let (_da, db) = hadamard_factors(h)?;
                let fused_mode = self.lamq_fused_rtr;
                let bm = if fused_mode == 1 || fused_mode == 2 || (fused_mode == 0 && self.lamq_wave_bm128) {
                    128usize
                } else {
                    64usize
                };
                let wave_rcap = self.scratch.wave_routes_max;
                let max_wave_e = env_lamq_max_wave_e();

                // Flat O(routes) counting-sort CSR (0 BTreeMap, 0 per-expert heap allocs, 0 rlist cloning!).
                let n_exp = moe.gu_map.len();
                let mut counts = vec![0usize; n_exp];
                for &eid in host_ids {
                    counts[eid as usize] += 1;
                }
                let mut offsets = vec![0usize; n_exp + 1];
                for e in 0..n_exp {
                    offsets[e + 1] = offsets[e] + counts[e];
                }
                let mut cursor = offsets[..n_exp].to_vec();
                let mut sorted_r = vec![0usize; routes];
                for (r_idx, &eid) in host_ids.iter().enumerate() {
                    let e = eid as usize;
                    sorted_r[cursor[e]] = r_idx;
                    cursor[e] += 1;
                }
                let mut wave_groups: Vec<Vec<(usize, &[usize])>> =
                    Vec::with_capacity(n_exp / max_wave_e + 8);
                let mut cur_w: Vec<(usize, &[usize])> = Vec::with_capacity(max_wave_e);
                let mut cur_r = 0usize;
                for eid in 0..n_exp {
                    let rlist = &sorted_r[offsets[eid]..offsets[eid + 1]];
                    let mut off = 0usize;
                    while off < rlist.len() {
                        if cur_w.len() >= max_wave_e || cur_r >= wave_rcap {
                            wave_groups
                                .push(std::mem::replace(&mut cur_w, Vec::with_capacity(max_wave_e)));
                            cur_r = 0;
                        }
                        let take = (rlist.len() - off).min(wave_rcap - cur_r);
                        cur_w.push((eid, &rlist[off..off + take]));
                        cur_r += take;
                        off += take;
                    }
                }
                if !cur_w.is_empty() {
                    wave_groups.push(cur_w);
                }

                // Pre-build ALL wave unpack items, TMA tiles, A gather/dst maps, and wave-local metadata!
                let ls = self.scratch.lamq.as_ref().unwrap();
                let w_wave_ptrs = [ls.wave_w_fp8[0].ptr(), ls.wave_w_fp8[1].ptr()];
                let gu_exp_bytes = (2 * f) * h; // 2304 * 2304 = 5.0625 MiB
                let dn_exp_bytes = h * f;       // 2304 * 1152 = 2.53125 MiB

                struct PreparedWave {
                    w_routes: usize,
                    meta_off: usize,
                    gu_unpack_off: usize,
                    gu_unpack_cnt: usize,
                    gu_tile_off: usize,
                    gu_tile_cnt: usize,
                    gu_a_off: usize,
                    gu_a_rows: usize,
                    gu_nv_tiles: (usize, usize), // (tile_off, tile_cnt)
                    gu_nv_roff: usize,
                    dn_unpack_off: usize,
                    dn_unpack_cnt: usize,
                    dn_tile_off: usize,
                    dn_tile_cnt: usize,
                    dn_a_off: usize,
                    dn_a_rows: usize,
                    dn_nv_tiles: (usize, usize),
                    dn_nv_roff: usize,
                    has_dn_nv: bool,
                }

                let mut all_unpack: Vec<LamqWaveUnpackItem> = Vec::with_capacity(n_exp * 2);
                let mut all_tma_tiles: Vec<LamqTmaMoeTile> =
                    Vec::with_capacity(routes / bm * 2 + n_exp * 2);
                let mut all_fused_tiles: Vec<LamqFusedRtrMoeTile> = if fused_mode > 0 {
                    Vec::with_capacity(routes / bm * 2 + n_exp * 2)
                } else {
                    Vec::new()
                };
                let mut all_a_src: Vec<i32> = Vec::with_capacity(routes * 2 + n_exp * bm * 2);
                let mut all_a_dst: Vec<i32> = Vec::with_capacity(routes * 2 + n_exp * bm * 2);
                let mut all_eids: Vec<i32> = Vec::with_capacity(routes);
                let mut all_gammas: Vec<f32> = Vec::with_capacity(routes);
                let mut all_toks: Vec<i32> = Vec::with_capacity(routes);
                let mut all_nv_tiles: Vec<MoeTile> = Vec::with_capacity(64);
                let mut all_nv_src: Vec<i32> = Vec::with_capacity(routes / 4 + 64);
                let mut all_nv_dst: Vec<i32> = Vec::with_capacity(routes / 4 + 64);
                let mut prep: Vec<PreparedWave> = Vec::with_capacity(wave_groups.len());

                let lookup_rtr = |buckets: &BTreeMap<i16, crate::lamq_weights::LamqExpertBucket>,
                                  fid: i16,
                                  loc: usize,
                                  m_out: usize,
                                  n_in: usize|
                 -> EResult<(u64, u64, u64, i32, i32, i32, u32)> {
                    let b = buckets.get(&fid).ok_or("missing LAMQ expert bucket")?;
                    match b {
                        crate::lamq_weights::LamqExpertBucket::Rtr {
                            format,
                            spec,
                            codes,
                            scales,
                            codes_stride_bytes,
                            scales_stride_bytes,
                            ..
                        } => {
                            let _ = (m_out, n_in);
                            Ok((
                                codes.ptr() + (loc * codes_stride_bytes) as u64,
                                scales.ptr() + (loc * scales_stride_bytes) as u64,
                                lw.lut_e4m3_ptr(*format)?,
                                spec.wpr(n_in) as i32,
                                spec.period_len as i32,
                                spec.bits_per_period as i32,
                                spec.packed_period_offs(),
                            ))
                        }
                        _ => Err("expected RTR bucket for fid != 7".into()),
                    }
                };

                for grp in &wave_groups {
                    let meta_off = all_eids.len();
                    let gu_unpack_off = all_unpack.len();
                    let gu_tile_off = all_tma_tiles.len();
                    let gu_a_off = all_a_src.len();
                    let gu_nv_toff = all_nv_tiles.len();
                    let gu_nv_roff = all_nv_src.len();
                    let mut gu_rtr_idx = 0usize;
                    let mut c_cursor = 0usize;

                    // Assign wave-local compact indices `0..w_routes` and build `gu` descriptors.
                    let mut spans: Vec<(usize, usize, usize, &[usize])> = Vec::with_capacity(grp.len());
                    for (eid, rlist) in grp {
                        let c0 = c_cursor;
                        for &r in *rlist {
                            all_eids.push(*eid as i32);
                            all_gammas.push(host_weights_lamq[r]);
                            all_toks.push((r / top_k) as i32);
                        }
                        c_cursor += rlist.len();
                        spans.push((*eid, c0, rlist.len(), *rlist));
                    }
                    let w_routes = c_cursor;

                    for &(eid, c0, len, rlist) in &spans {
                        let (fid, loc) = moe.gu_map[eid];
                        if fid == 7 {
                            for (chunk_i, chunk) in rlist.chunks(64).enumerate() {
                                let start = (all_nv_src.len() - gu_nv_roff) as i32;
                                for (j, &r) in chunk.iter().enumerate() {
                                    all_nv_src.push((r / top_k) as i32);
                                    all_nv_dst.push((c0 + chunk_i * 64 + j) as i32);
                                }
                                all_nv_tiles.push(MoeTile {
                                    expert_slot: loc as i32,
                                    tile_start: start,
                                    tile_len: chunk.len() as i32,
                                });
                            }
                        } else {
                            let (c_ptr, s_ptr, lut_ptr, wpr, plen, bpp, poffs) =
                                lookup_rtr(&moe.gu_buckets, fid, loc, 2 * f, h)?;
                            let dst_fp8 = w_wave_ptrs[0] + (gu_rtr_idx * gu_exp_bytes) as u64;
                            all_unpack.push(LamqWaveUnpackItem {
                                codes_ptr: c_ptr,
                                lut_e4m3_ptr: lut_ptr,
                                dst_fp8_ptr: dst_fp8,
                                wpr,
                                period_len: plen,
                                bits_per_period: bpp,
                                period_offs: poffs,
                            });
                            let pad_len = len.next_multiple_of(bm);
                            let a_local_base = all_a_src.len() - gu_a_off;
                            for (j, &r) in rlist.iter().enumerate() {
                                all_a_src.push((r / top_k) as i32);
                                all_a_dst.push((c0 + j) as i32);
                            }
                            for _ in len..pad_len {
                                all_a_src.push(-1);
                                all_a_dst.push(-1);
                            }
                            let mut off = 0usize;
                            while off < len {
                                let ml = (len - off).min(bm);
                                all_tma_tiles.push(LamqTmaMoeTile {
                                    a_row_off: (a_local_base + off) as i32,
                                    w_row_off: (gu_rtr_idx * (2 * f)) as i32,
                                    m_len: ml as i32,
                                    n_len: (2 * f) as i32,
                                    dst_off: (a_local_base + off) as i32,
                                    _pad: 0,
                                    w_scales: s_ptr,
                                });
                                if fused_mode > 0 {
                                    all_fused_tiles.push(LamqFusedRtrMoeTile {
                                        codes_ptr: c_ptr,
                                        w_scales: s_ptr,
                                        lut_e4m3_ptr: lut_ptr,
                                        a_row_off: (a_local_base + off) as i32,
                                        m_len: ml as i32,
                                        n_len: (2 * f) as i32,
                                        dst_off: (a_local_base + off) as i32,
                                        wpr,
                                        period_len: plen,
                                        bits_per_period: bpp,
                                        period_offs: poffs,
                                    });
                                }
                                off += bm;
                            }
                            gu_rtr_idx += 1;
                        }
                    }
                    let gu_unpack_cnt = all_unpack.len() - gu_unpack_off;
                    let gu_tile_cnt = all_tma_tiles.len() - gu_tile_off;
                    let gu_a_rows = all_a_src.len() - gu_a_off;
                    let gu_nv_tcnt = all_nv_tiles.len() - gu_nv_toff;

                    // Build `dn` descriptors (reusing compacted wave rows `0..w_routes`!).
                    let dn_unpack_off = all_unpack.len();
                    let dn_tile_off = all_tma_tiles.len();
                    let dn_a_off = all_a_src.len();
                    let dn_nv_toff = all_nv_tiles.len();
                    let dn_nv_roff = all_nv_src.len();
                    let mut dn_rtr_idx = 0usize;
                    let mut has_dn_nv = false;

                    for &(eid, c0, len, rlist) in &spans {
                        let (fid, loc) = moe.dn_map[eid];
                        if fid == 7 {
                            has_dn_nv = true;
                            let mut off = 0usize;
                            while off < len {
                                let ml = (len - off).min(64);
                                let start = (all_nv_src.len() - dn_nv_roff) as i32;
                                for j in 0..ml {
                                    all_nv_src.push((c0 + off + j) as i32);
                                    all_nv_dst.push((rlist[off + j] / top_k) as i32);
                                }
                                all_nv_tiles.push(MoeTile {
                                    expert_slot: loc as i32,
                                    tile_start: start,
                                    tile_len: ml as i32,
                                });
                                off += ml;
                            }
                        } else {
                            let (c_ptr, s_ptr, lut_ptr, wpr, plen, bpp, poffs) =
                                lookup_rtr(&moe.dn_buckets, fid, loc, h, f)?;
                            let dst_fp8 = w_wave_ptrs[1] + (dn_rtr_idx * dn_exp_bytes) as u64;
                            all_unpack.push(LamqWaveUnpackItem {
                                codes_ptr: c_ptr,
                                lut_e4m3_ptr: lut_ptr,
                                dst_fp8_ptr: dst_fp8,
                                wpr,
                                period_len: plen,
                                bits_per_period: bpp,
                                period_offs: poffs,
                            });
                            let pad_len = len.next_multiple_of(bm);
                            let a_local_base = all_a_src.len() - dn_a_off;
                            for j in 0..len {
                                let ci = (c0 + j) as i32;
                                all_a_src.push(ci);
                                all_a_dst.push(ci);
                            }
                            for _ in len..pad_len {
                                all_a_src.push(-1);
                                all_a_dst.push(-1);
                            }
                            let mut off = 0usize;
                            while off < len {
                                let ml = (len - off).min(bm);
                                all_tma_tiles.push(LamqTmaMoeTile {
                                    a_row_off: (a_local_base + off) as i32,
                                    w_row_off: (dn_rtr_idx * h) as i32,
                                    m_len: ml as i32,
                                    n_len: h as i32,
                                    dst_off: (a_local_base + off) as i32,
                                    _pad: 0,
                                    w_scales: s_ptr,
                                });
                                if fused_mode > 0 {
                                    all_fused_tiles.push(LamqFusedRtrMoeTile {
                                        codes_ptr: c_ptr,
                                        w_scales: s_ptr,
                                        lut_e4m3_ptr: lut_ptr,
                                        a_row_off: (a_local_base + off) as i32,
                                        m_len: ml as i32,
                                        n_len: h as i32,
                                        dst_off: (a_local_base + off) as i32,
                                        wpr,
                                        period_len: plen,
                                        bits_per_period: bpp,
                                        period_offs: poffs,
                                    });
                                }
                                off += bm;
                            }
                            dn_rtr_idx += 1;
                        }
                    }
                    let dn_unpack_cnt = all_unpack.len() - dn_unpack_off;
                    let dn_tile_cnt = all_tma_tiles.len() - dn_tile_off;
                    let dn_a_rows = all_a_src.len() - dn_a_off;
                    let dn_nv_tcnt = all_nv_tiles.len() - dn_nv_toff;

                    prep.push(PreparedWave {
                        w_routes,
                        meta_off,
                        gu_unpack_off,
                        gu_unpack_cnt,
                        gu_tile_off,
                        gu_tile_cnt,
                        gu_a_off,
                        gu_a_rows,
                        gu_nv_tiles: (gu_nv_toff, gu_nv_tcnt),
                        gu_nv_roff,
                        dn_unpack_off,
                        dn_unpack_cnt,
                        dn_tile_off,
                        dn_tile_cnt,
                        dn_a_off,
                        dn_a_rows,
                        dn_nv_tiles: (dn_nv_toff, dn_nv_tcnt),
                        dn_nv_roff,
                        has_dn_nv,
                    });
                }

                // Upload ALL wave metadata ONCE upfront (zero CPU stalls inside the wave loop!).
                {
                    let ls = self.scratch.lamq.as_mut().unwrap();
                    if all_unpack.len() > 512 {
                        return Err(format!(
                            "LAMQ wave unpack items {} exceed cap 512",
                            all_unpack.len()
                        )
                        .into());
                    }
                    if all_tma_tiles.len() > 1536 {
                        return Err(format!(
                            "LAMQ wave TMA tiles {} exceed cap 1536",
                            all_tma_tiles.len()
                        )
                        .into());
                    }
                    let max_a_pad_all = 2 * routes + 512 * 128;
                    if all_a_src.len() > max_a_pad_all {
                        return Err(format!(
                            "LAMQ wave a_src len {} exceeds cap {max_a_pad_all}",
                            all_a_src.len()
                        )
                        .into());
                    }
                    for pw in &prep {
                        if pw.gu_a_rows > ls.wave_a_pad_max || pw.dn_a_rows > ls.wave_a_pad_max {
                            return Err(format!(
                                "LAMQ wave padded rows (gu={}, dn={}) exceed wave_a_pad_max={}",
                                pw.gu_a_rows, pw.dn_a_rows, ls.wave_a_pad_max
                            )
                            .into());
                        }
                    }
                    let u_bytes = std::mem::size_of_val(all_unpack.as_slice());
                    if u_bytes > 0 {
                        ls.wave_items_pin.as_mut_slice()[..u_bytes].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_unpack.as_ptr() as *const u8, u_bytes)
                        });
                        self.gpu.h2d(
                            ls.wave_items_dev.ptr(),
                            &ls.wave_items_pin.as_slice()[..u_bytes],
                            &self.gpu.compute,
                        )?;
                    }
                    let t_bytes = std::mem::size_of_val(all_tma_tiles.as_slice());
                    if fused_mode == 0 && t_bytes > 0 {
                        ls.wave_tma_tiles_pin.as_mut_slice()[..t_bytes].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_tma_tiles.as_ptr() as *const u8, t_bytes)
                        });
                        self.gpu.h2d(
                            ls.wave_tma_tiles_dev.ptr(),
                            &ls.wave_tma_tiles_pin.as_slice()[..t_bytes],
                            &self.gpu.compute,
                        )?;
                    }
                    let f_bytes = std::mem::size_of_val(all_fused_tiles.as_slice());
                    if fused_mode > 0 && f_bytes > 0 {
                        ls.wave_fused_tiles_pin.as_mut_slice()[..f_bytes].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_fused_tiles.as_ptr() as *const u8, f_bytes)
                        });
                        self.gpu.h2d(
                            ls.wave_fused_tiles_dev.ptr(),
                            &ls.wave_fused_tiles_pin.as_slice()[..f_bytes],
                            &self.gpu.compute,
                        )?;
                    }
                    let a_bytes = all_a_src.len() * 4;
                    let r_bytes = all_eids.len() * 4;
                    let o1 = a_bytes;
                    let o2 = o1 + a_bytes;
                    let o3 = o2 + r_bytes;
                    let o4 = o3 + r_bytes;
                    let pin = ls.wave_meta_pin.as_mut_slice();
                    if a_bytes > 0 {
                        pin[..o1].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_a_src.as_ptr() as *const u8, a_bytes)
                        });
                        pin[o1..o2].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_a_dst.as_ptr() as *const u8, a_bytes)
                        });
                    }
                    if r_bytes > 0 {
                        pin[o2..o3].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_eids.as_ptr() as *const u8, r_bytes)
                        });
                        pin[o3..o4].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_gammas.as_ptr() as *const u8, r_bytes)
                        });
                        pin[o4..o4 + r_bytes].copy_from_slice(unsafe {
                            std::slice::from_raw_parts(all_toks.as_ptr() as *const u8, r_bytes)
                        });
                    }
                    let pin_ro = ls.wave_meta_pin.as_slice();
                    if a_bytes > 0 {
                        self.gpu.h2d(ls.wave_a_src_dev.ptr(), &pin_ro[..o1], &self.gpu.compute)?;
                        self.gpu.h2d(ls.wave_a_dst_dev.ptr(), &pin_ro[o1..o2], &self.gpu.compute)?;
                    }
                    if r_bytes > 0 {
                        self.gpu.h2d(ls.wave_eids_dev.ptr(), &pin_ro[o2..o3], &self.gpu.compute)?;
                        self.gpu.h2d(ls.wave_gammas_dev.ptr(), &pin_ro[o3..o4], &self.gpu.compute)?;
                        self.gpu.h2d(ls.wave_toks_dev.ptr(), &pin_ro[o4..o4 + r_bytes], &self.gpu.compute)?;
                    }
                }
                if !all_nv_tiles.is_empty() {
                    let nv_w2_dummy = vec![0i32; all_nv_src.len()];
                    upload_tile_meta_async(
                        &self.gpu,
                        &mut self.scratch,
                        &all_nv_tiles,
                        &all_nv_src,
                        &all_nv_dst,
                        &nv_w2_dummy,
                    )?;
                }

                // Make `gpu.dma` wait for the upfront metadata upload (and zero mlp_raw_f32)!
                let ls = self.scratch.lamq.as_ref().unwrap();
                let items_dev = ls.wave_items_dev.ptr();
                let tma_tiles_dev = ls.wave_tma_tiles_dev.ptr();
                let fused_tiles_dev = ls.wave_fused_tiles_dev.ptr();
                let a_src_dev = ls.wave_a_src_dev.ptr();
                let a_dst_dev = ls.wave_a_dst_dev.ptr();
                let eids_dev = ls.wave_eids_dev.ptr();
                let gammas_dev = ls.wave_gammas_dev.ptr();
                let toks_dev = ls.wave_toks_dev.ptr();
                let a_wave_fp8 = ls.wave_a_fp8.ptr();
                let a_wave_sc = ls.wave_a_scales.ptr();
                let item_sz = std::mem::size_of::<LamqWaveUnpackItem>() as u64;
                let tma_tile_sz = std::mem::size_of::<LamqTmaMoeTile>() as u64;
                let fused_tile_sz = std::mem::size_of::<LamqFusedRtrMoeTile>() as u64;
                let nv_tile_sz = std::mem::size_of::<MoeTile>() as u64;
                let p_dn = if db == 72 {
                    lw.paley72_t_bf16_ptr()
                } else {
                    lw.paley_ptr(db)?
                };
                let w4_mode = {
                    static W4: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
                    *W4.get_or_init(|| match std::env::var("NEMOCHONK_LAMQ_W4").as_deref() {
                        Ok("1") | Ok("true") => 1,
                        Ok("0") | Ok("false") => 0,
                        Ok("3") => 3,
                        _ => 2,
                    })
                };
                let use_mid_w4 = w4_mode == 1 || w4_mode == 2;
                let use_rht_w4 = w4_mode == 1 || w4_mode == 3;
                let r_batch = {
                    static RB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    *RB.get_or_init(|| {
                        std::env::var("NEMOCHONK_LAMQ_MID_RB")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .map(|v| v.clamp(1, 16))
                            .unwrap_or(1)
                    })
                };
                let discard_l2 = {
                    static DISCARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *DISCARD.get_or_init(|| {
                        std::env::var("NEMOCHONK_LAMQ_DISCARD_L2")
                            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                            .unwrap_or(false)
                    })
                };
                let gu_nv_ptrs = moe.gu_buckets.get(&7).and_then(|b| match b {
                    crate::lamq_weights::LamqExpertBucket::Nvfp4 {
                        codes,
                        scales,
                        outer_gpu,
                        ..
                    } => Some((codes.ptr(), scales.ptr(), outer_gpu.ptr())),
                    _ => None,
                });
                let dn_nv_ptrs = moe.dn_buckets.get(&7).and_then(|b| match b {
                    crate::lamq_weights::LamqExpertBucket::Nvfp4 {
                        codes,
                        scales,
                        outer_gpu,
                        ..
                    } => Some((codes.ptr(), scales.ptr(), outer_gpu.ptr())),
                    _ => None,
                });
                let comp_done = &self.scratch.comp_done;
                let mut bank_busy = [false, false];

                // Record metadata ready on compute -> DMA waits before launching unpack wave 0!
                if fused_mode == 0 {
                    comp_done[0].record(&self.gpu.compute)?;
                    self.gpu.dma.wait_event(&comp_done[0])?;
                }
                self.k.zero_f32(&self.gpu.compute, self.scratch.mlp_raw_f32.ptr(), m * h)?;

                // Kick off wave-0 `gu` unpack on `gpu.dma` immediately (skip when fused_rtr > 0)!
                if fused_mode == 0 {
                    if let Some(p0) = prep.first() {
                        if p0.gu_unpack_cnt > 0 {
                            lb.lamq_unpack_wave_rtr_to_e4m3(
                                &self.gpu.dma,
                                items_dev + (p0.gu_unpack_off as u64) * item_sz,
                                2 * f,
                                h,
                                p0.gu_unpack_cnt,
                            )?;
                            self.gpu.stage_done[0].record(&self.gpu.dma)?;
                        }
                    }
                }

                for (wi, pw) in prep.iter().enumerate() {
                    // --- GU Phase (bank 0) ---
                    if pw.gu_unpack_cnt > 0 {
                        // Overlap A_wave gather+quant on `gpu.compute` behind `gu` unpack on `gpu.dma`!
                        lb.lamq_mxfp8_quant_gather_bf16(
                            &self.gpu.compute,
                            ls.moe_x_rot.ptr(),
                            a_src_dev + (pw.gu_a_off * 4) as u64,
                            a_wave_fp8,
                            a_wave_sc,
                            pw.gu_a_rows,
                            h,
                        )?;
                        if fused_mode > 0 {
                            lb.lamq_mxfp8_fused_rtr_moe(
                                &self.gpu.compute,
                                a_wave_fp8,
                                a_wave_sc,
                                pw.gu_a_rows,
                                fused_tiles_dev + (pw.gu_tile_off as u64) * fused_tile_sz,
                                a_dst_dev + (pw.gu_a_off * 4) as u64,
                                self.scratch.w2_out.ptr(),
                                pw.gu_tile_cnt,
                                2 * f,
                                h,
                                fused_mode,
                            )?;
                        } else {
                            self.gpu.compute.wait_event(&self.gpu.stage_done[0])?;
                            // Enqueue `dn(wi)` unpack on `gpu.dma` (bank 1) BEFORE `tma_moe(gu(wi))`
                            // so `unpack(dn)` immediately fills idle SMs on `tma_moe(gu)`'s tail wave!
                            if pw.dn_unpack_cnt > 0 {
                                if bank_busy[1] {
                                    self.gpu.dma.wait_event(&comp_done[1])?;
                                }
                                lb.lamq_unpack_wave_rtr_to_e4m3(
                                    &self.gpu.dma,
                                    items_dev + (pw.dn_unpack_off as u64) * item_sz,
                                    h,
                                    f,
                                    pw.dn_unpack_cnt,
                                )?;
                                self.gpu.stage_done[1].record(&self.gpu.dma)?;
                            }
                            lb.lamq_mxfp8_tma_moe(
                                &self.gpu.compute,
                                a_wave_fp8,
                                a_wave_sc,
                                pw.gu_a_rows,
                                w_wave_ptrs[0],
                                pw.gu_unpack_cnt * (2 * f),
                                tma_tiles_dev + (pw.gu_tile_off as u64) * tma_tile_sz,
                                a_dst_dev + (pw.gu_a_off * 4) as u64,
                                self.scratch.w2_out.ptr(),
                                pw.gu_tile_cnt,
                                2 * f,
                                h,
                                self.lamq_wave_bm128,
                            )?;
                            if discard_l2 {
                                lb.lamq_discard_l2(
                                    &self.gpu.compute,
                                    w_wave_ptrs[0],
                                    pw.gu_unpack_cnt * gu_exp_bytes,
                                )?;
                            }
                            comp_done[0].record(&self.gpu.compute)?;
                            bank_busy[0] = true;
                        }
                    } else if fused_mode == 0 && pw.dn_unpack_cnt > 0 {
                        if bank_busy[1] {
                            self.gpu.dma.wait_event(&comp_done[1])?;
                        }
                        lb.lamq_unpack_wave_rtr_to_e4m3(
                            &self.gpu.dma,
                            items_dev + (pw.dn_unpack_off as u64) * item_sz,
                            h,
                            f,
                            pw.dn_unpack_cnt,
                        )?;
                        self.gpu.stage_done[1].record(&self.gpu.dma)?;
                    }
                    if pw.gu_nv_tiles.1 > 0 {
                        let (wc, ws, wa) = gu_nv_ptrs.ok_or("missing LAMQ gu NVFP4 bucket")?;
                        self.k.nvfp4_moe_omma(
                            &self.gpu.compute,
                            self.scratch.x_q_codes.ptr(),
                            self.scratch.x_q_scales.ptr(),
                            self.scratch.x_q_amax.ptr(),
                            wc,
                            ws,
                            wa,
                            1.0f32,
                            self.scratch.d_tiles.ptr() + (pw.gu_nv_tiles.0 as u64) * nv_tile_sz,
                            self.scratch.d_w13_src.ptr() + (pw.gu_nv_roff * 4) as u64,
                            self.scratch.d_w13_dst.ptr() + (pw.gu_nv_roff * 4) as u64,
                            self.scratch.w13_out.ptr(),
                            0,
                            2 * f,
                            h,
                            pw.gu_nv_tiles.1,
                        )?;
                    }

                    // --- Mid-stage Fused (W4 warp-per-route in-register FWHT+SwiGLU default!) ---
                    if use_mid_w4 {
                        self.k.lamq_moe_mid_fused_w4(
                            &self.gpu.compute,
                            self.scratch.w2_out.ptr(),
                            self.scratch.w13_out.ptr(),
                            moe.gu_signs_out.ptr(),
                            moe.dn_signs_in.ptr(),
                            lw.paley72_bf16_ptr(),
                            eids_dev + (pw.meta_off * 4) as u64,
                            moe.gu_map_gpu.ptr(),
                            moe.dn_map_gpu.ptr(),
                            gammas_dev + (pw.meta_off * 4) as u64,
                            self.scratch.mid_bf16.ptr(),
                            ls.moe_mid_rot.ptr(),
                            pw.w_routes,
                            self.cfg.mlp_gate_softcap,
                            self.cfg.mlp_up_softcap,
                        )?;
                    } else {
                        self.k.lamq_moe_mid_fused_r3(
                            &self.gpu.compute,
                            self.scratch.w2_out.ptr(),
                            self.scratch.w13_out.ptr(),
                            moe.gu_signs_out.ptr(),
                            moe.dn_signs_in.ptr(),
                            lw.paley72_bf16_ptr(),
                            eids_dev + (pw.meta_off * 4) as u64,
                            moe.gu_map_gpu.ptr(),
                            moe.dn_map_gpu.ptr(),
                            gammas_dev + (pw.meta_off * 4) as u64,
                            self.scratch.mid_bf16.ptr(),
                            ls.moe_mid_rot.ptr(),
                            pw.w_routes,
                            r_batch,
                            self.cfg.mlp_gate_softcap,
                            self.cfg.mlp_up_softcap,
                        )?;
                    }

                    // --- DN Phase (bank 1) ---
                    if pw.dn_unpack_cnt > 0 {
                        lb.lamq_mxfp8_quant_gather_bf16(
                            &self.gpu.compute,
                            ls.moe_mid_rot.ptr(),
                            a_src_dev + (pw.dn_a_off * 4) as u64,
                            a_wave_fp8,
                            a_wave_sc,
                            pw.dn_a_rows,
                            f,
                        )?;
                        if fused_mode > 0 {
                            lb.lamq_mxfp8_fused_rtr_moe(
                                &self.gpu.compute,
                                a_wave_fp8,
                                a_wave_sc,
                                pw.dn_a_rows,
                                fused_tiles_dev + (pw.dn_tile_off as u64) * fused_tile_sz,
                                a_dst_dev + (pw.dn_a_off * 4) as u64,
                                self.scratch.w13_out.ptr(),
                                pw.dn_tile_cnt,
                                h,
                                f,
                                fused_mode,
                            )?;
                        } else {
                            self.gpu.compute.wait_event(&self.gpu.stage_done[1])?;
                            // Enqueue `gu(wi+1)` unpack on `gpu.dma` (bank 0) BEFORE `tma_moe(dn(wi))`
                            // so `unpack(gu+1)` overlaps `tma_moe(dn)`'s tail wave + `rht_out_scatter`!
                            if let Some(pn) = prep.get(wi + 1) {
                                if pn.gu_unpack_cnt > 0 {
                                    if bank_busy[0] {
                                        self.gpu.dma.wait_event(&comp_done[0])?;
                                    }
                                    lb.lamq_unpack_wave_rtr_to_e4m3(
                                        &self.gpu.dma,
                                        items_dev + (pn.gu_unpack_off as u64) * item_sz,
                                        2 * f,
                                        h,
                                        pn.gu_unpack_cnt,
                                    )?;
                                    self.gpu.stage_done[0].record(&self.gpu.dma)?;
                                }
                            }
                            lb.lamq_mxfp8_tma_moe(
                                &self.gpu.compute,
                                a_wave_fp8,
                                a_wave_sc,
                                pw.dn_a_rows,
                                w_wave_ptrs[1],
                                pw.dn_unpack_cnt * h,
                                tma_tiles_dev + (pw.dn_tile_off as u64) * tma_tile_sz,
                                a_dst_dev + (pw.dn_a_off * 4) as u64,
                                self.scratch.w13_out.ptr(),
                                pw.dn_tile_cnt,
                                h,
                                f,
                                self.lamq_wave_bm128,
                            )?;
                            if discard_l2 {
                                lb.lamq_discard_l2(
                                    &self.gpu.compute,
                                    w_wave_ptrs[1],
                                    pw.dn_unpack_cnt * dn_exp_bytes,
                                )?;
                            }
                            comp_done[1].record(&self.gpu.compute)?;
                            bank_busy[1] = true;
                        }
                    } else if fused_mode == 0 {
                        if let Some(pn) = prep.get(wi + 1) {
                            if pn.gu_unpack_cnt > 0 {
                                if bank_busy[0] {
                                    self.gpu.dma.wait_event(&comp_done[0])?;
                                }
                                lb.lamq_unpack_wave_rtr_to_e4m3(
                                    &self.gpu.dma,
                                    items_dev + (pn.gu_unpack_off as u64) * item_sz,
                                    2 * f,
                                    h,
                                    pn.gu_unpack_cnt,
                                )?;
                                self.gpu.stage_done[0].record(&self.gpu.dma)?;
                            }
                        }
                    }
                    if pw.has_dn_nv {
                        let (wc, ws, wa) = dn_nv_ptrs.ok_or("missing LAMQ dn NVFP4 bucket")?;
                        self.k.nvfp4_quant_fouroversix(
                            &self.gpu.compute,
                            self.scratch.mid_bf16.ptr(),
                            self.scratch.mid_codes.ptr(),
                            self.scratch.mid_scales.ptr(),
                            self.scratch.mid_amax.ptr(),
                            pw.w_routes,
                            f,
                        )?;
                        self.k.nvfp4_moe_omma(
                            &self.gpu.compute,
                            self.scratch.mid_codes.ptr(),
                            self.scratch.mid_scales.ptr(),
                            self.scratch.mid_amax.ptr(),
                            wc,
                            ws,
                            wa,
                            1.0f32,
                            self.scratch.d_tiles.ptr() + (pw.dn_nv_tiles.0 as u64) * nv_tile_sz,
                            self.scratch.d_w13_src.ptr() + (pw.dn_nv_roff * 4) as u64,
                            self.scratch.d_w13_dst.ptr() + (pw.dn_nv_roff * 4) as u64,
                            0,
                            self.scratch.mlp_raw_f32.ptr(),
                            h,
                            f,
                            pw.dn_nv_tiles.1,
                        )?;
                    }
                    if pw.dn_unpack_cnt > 0 {
                        if use_rht_w4 {
                            self.k.lamq_rht_out_scatter_w4(
                                &self.gpu.compute,
                                self.scratch.w13_out.ptr(),
                                moe.dn_signs_out.ptr(),
                                p_dn,
                                eids_dev + (pw.meta_off * 4) as u64,
                                toks_dev + (pw.meta_off * 4) as u64,
                                moe.dn_map_gpu.ptr(),
                                self.scratch.mlp_raw_f32.ptr(),
                                pw.w_routes,
                            )?;
                        } else {
                            self.k.lamq_rht_out_scatter_f32(
                                &self.gpu.compute,
                                self.scratch.w13_out.ptr(),
                                moe.dn_signs_out.ptr(),
                                p_dn,
                                eids_dev + (pw.meta_off * 4) as u64,
                                toks_dev + (pw.meta_off * 4) as u64,
                                moe.dn_map_gpu.ptr(),
                                self.scratch.mlp_raw_f32.ptr(),
                                pw.w_routes,
                                r_batch,
                            )?;
                        }
                    }
                }
                return self.k.f32_to_bf16_add(
                    &self.gpu.compute,
                    self.scratch.mlp_raw_f32.ptr(),
                    0,
                    self.scratch.mlp_raw.ptr(),
                    m * h,
                );
            }
            WeightBackend::Lamq(lw) => {
                // Fallback path (`!use_lamq_tma_wave` or small batch `9..63`):
                // Wave-safe if `routes > wave_routes_max` via `build_moe_wave_plan_bounded`.
                let lb = self.lowbit.as_ref().unwrap();
                let moe = &lw.layers[layer].moe;
                let (da, db) = hadamard_factors(h)?;

                let use_qmma = self.lamq_qmma_prefill
                    && m >= 16
                    && h.is_multiple_of(128)
                    && f.is_multiple_of(128);
                let tile_cap = if use_qmma {
                    std::env::var("NEMOCHONK_LAMQ_TILE_CAP")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|&v| v == 64 || v == 128)
                        .unwrap_or(128)
                } else {
                    32
                };
                if routes > self.scratch.wave_routes_max {
                    // Wave-bounded fallback for `NEMOCHONK_LAMQ_TMA_MOE=0` A/B at pchunk=2048/4096!
                    let waves = build_moe_wave_plan_bounded(
                        host_ids,
                        top_k,
                        128,
                        self.scratch.wave_routes_max,
                        tile_cap,
                    );
                    let ls = self.scratch.lamq.as_ref().unwrap();
                    lamq_rht_in(
                        lb,
                        &self.gpu.compute,
                        lw,
                        x_norm_ptr,
                        moe.gu_signs_in.ptr(),
                        ls.moe_x_rot.ptr(),
                        m,
                        h,
                    )?;
                    if use_qmma && moe.has_nvfp4_gu {
                        self.k.nvfp4_quant_fouroversix(
                            &self.gpu.compute,
                            x_norm_ptr,
                            self.scratch.x_q_codes.ptr(),
                            self.scratch.x_q_scales.ptr(),
                            self.scratch.x_q_amax.ptr(),
                            m,
                            h,
                        )?;
                    }
                    self.k.zero_f32(&self.gpu.compute, self.scratch.mlp_raw_f32.ptr(), m * h)?;
                    let p_dn = if db == 72 {
                        lw.paley72_t_bf16_ptr()
                    } else {
                        lw.paley_ptr(db)?
                    };
                    let mut host_weights_fb = vec![0.0f32; routes];
                    let wb = unsafe {
                        std::slice::from_raw_parts_mut(host_weights_fb.as_mut_ptr() as *mut u8, routes * 4)
                    };
                    self.gpu.d2h(wb, self.scratch.expert_weights.ptr(), &self.gpu.compute)?;
                    self.gpu.compute.synchronize()?;
                    for wave in waves {
                        let rcnt = wave.w2_rows.len();
                        let compact: Vec<i32> = (0..rcnt as i32).collect();
                        let w_eids: Vec<i32> = wave.w2_rows.iter().map(|&r| host_ids[r as usize]).collect();
                        let w_toks: Vec<i32> = wave.w2_rows.iter().map(|&r| r / top_k as i32).collect();
                        let w_gammas: Vec<f32> = wave.w2_rows.iter().map(|&r| host_weights_fb[r as usize]).collect();
                        let mut tiles_g = wave.tiles;
                        for t in &mut tiles_g {
                            t.expert_slot = wave.experts[t.expert_slot as usize] as i32;
                        }
                        // Partition once BEFORE uploading so `d_tiles` holds `[rtr_tiles..., nv_tiles...]`
                        // contiguously: zero extra H2D, zero `meta_pin` race, and `dn` covers all tiles!
                        let (mut rtr_tiles, nv_tiles): (Vec<MoeTile>, Vec<MoeTile>) = tiles_g
                            .into_iter()
                            .partition(|t| moe.gu_map[t.expert_slot as usize].0 != 7);
                        let rtr_len = rtr_tiles.len();
                        let nv_len = nv_tiles.len();
                        rtr_tiles.extend(nv_tiles);
                        let total_tiles = rtr_tiles.len();
                        upload_tile_meta_with_toks(
                            &self.gpu,
                            &mut self.scratch,
                            &rtr_tiles,
                            &wave.w13_src_rows,
                            &compact,
                            &w_eids,
                            &w_toks,
                        )?;
                        let gb = unsafe {
                            std::slice::from_raw_parts(w_gammas.as_ptr() as *const u8, rcnt * 4)
                        };
                        let ls = self.scratch.lamq.as_mut().unwrap();
                        ls.wave_meta_pin.as_mut_slice()[..gb.len()].copy_from_slice(gb);
                        self.gpu.h2d(
                            ls.wave_gammas_dev.ptr(),
                            &ls.wave_meta_pin.as_slice()[..gb.len()],
                            &self.gpu.compute,
                        )?;
                        let ls = self.scratch.lamq.as_ref().unwrap();
                        if use_qmma {
                            lb.lamq_mxfp8_quant_gather_bf16(
                                &self.gpu.compute,
                                ls.moe_x_rot.ptr(),
                                self.scratch.d_w13_src.ptr(),
                                ls.wave_a_fp8.ptr(),
                                ls.wave_a_scales.ptr(),
                                rcnt,
                                h,
                            )?;
                            let t_sz = std::mem::size_of::<MoeTile>() as u64;
                            if rtr_len > 0 {
                                self.k.lamq_moe_grouped_qmma(
                                    &self.gpu.compute,
                                    self.scratch.x_q_codes.ptr(),
                                    self.scratch.x_q_scales.ptr(),
                                    self.scratch.x_q_amax.ptr(),
                                    ls.wave_a_fp8.ptr(),
                                    ls.wave_a_scales.ptr(),
                                    moe.gu_map_gpu.ptr(),
                                    moe.gu_table_gpu.ptr(),
                                    lw.lut_e4m3_table_gpu.ptr(),
                                    self.scratch.d_tiles.ptr(),
                                    self.scratch.d_w13_dst.ptr(),
                                    self.scratch.d_w13_dst.ptr(),
                                    self.scratch.w2_out.ptr(),
                                    self.scratch.w13_out.ptr(),
                                    2 * f,
                                    h,
                                    rtr_len,
                                )?;
                            }
                            if nv_len > 0 {
                                self.k.lamq_moe_grouped_qmma(
                                    &self.gpu.compute,
                                    self.scratch.x_q_codes.ptr(),
                                    self.scratch.x_q_scales.ptr(),
                                    self.scratch.x_q_amax.ptr(),
                                    ls.wave_a_fp8.ptr(),
                                    ls.wave_a_scales.ptr(),
                                    moe.gu_map_gpu.ptr(),
                                    moe.gu_table_gpu.ptr(),
                                    lw.lut_e4m3_table_gpu.ptr(),
                                    self.scratch.d_tiles.ptr() + (rtr_len as u64) * t_sz,
                                    self.scratch.d_w13_src.ptr(),
                                    self.scratch.d_w13_dst.ptr(),
                                    self.scratch.w2_out.ptr(),
                                    self.scratch.w13_out.ptr(),
                                    2 * f,
                                    h,
                                    nv_len,
                                )?;
                            }
                            self.k.lamq_moe_mid_fused_r2(
                                &self.gpu.compute,
                                self.scratch.w2_out.ptr(),
                                self.scratch.w13_out.ptr(),
                                moe.gu_signs_out.ptr(),
                                moe.dn_signs_in.ptr(),
                                lw.paley72_bf16_ptr(),
                                self.scratch.d_w2_rows.ptr(),
                                moe.gu_map_gpu.ptr(),
                                moe.dn_map_gpu.ptr(),
                                ls.wave_gammas_dev.ptr(),
                                self.scratch.mid_bf16.ptr(),
                                ls.moe_mid_rot.ptr(),
                                rcnt,
                                self.cfg.mlp_gate_softcap,
                                self.cfg.mlp_up_softcap,
                            )?;
                            if moe.has_nvfp4_dn {
                                self.k.nvfp4_quant_fouroversix(
                                    &self.gpu.compute,
                                    self.scratch.mid_bf16.ptr(),
                                    self.scratch.mid_codes.ptr(),
                                    self.scratch.mid_scales.ptr(),
                                    self.scratch.mid_amax.ptr(),
                                    rcnt,
                                    f,
                                )?;
                            }
                            lb.lamq_mxfp8_quant_bf16(
                                &self.gpu.compute,
                                ls.moe_mid_rot.ptr(),
                                self.scratch.mid_mxfp8_fp8.ptr(),
                                self.scratch.mid_mxfp8_scales.ptr(),
                                rcnt,
                                f,
                            )?;
                            self.k.lamq_moe_grouped_qmma(
                                &self.gpu.compute,
                                self.scratch.mid_codes.ptr(),
                                self.scratch.mid_scales.ptr(),
                                self.scratch.mid_amax.ptr(),
                                self.scratch.mid_mxfp8_fp8.ptr(),
                                self.scratch.mid_mxfp8_scales.ptr(),
                                moe.dn_map_gpu.ptr(),
                                moe.dn_table_gpu.ptr(),
                                lw.lut_e4m3_table_gpu.ptr(),
                                self.scratch.d_tiles.ptr(),
                                self.scratch.d_w13_dst.ptr(),
                                self.scratch.d_w13_dst.ptr(),
                                self.scratch.w13_out.ptr(),
                                self.scratch.w2_out.ptr(),
                                h,
                                f,
                                total_tiles,
                            )?;
                        } else {
                            self.k.lamq_moe_grouped_tc(
                                &self.gpu.compute,
                                x_norm_ptr,
                                ls.moe_x_rot.ptr(),
                                moe.gu_map_gpu.ptr(),
                                moe.gu_table_gpu.ptr(),
                                self.scratch.d_tiles.ptr(),
                                self.scratch.d_w13_src.ptr(),
                                self.scratch.d_w13_dst.ptr(),
                                self.scratch.w2_out.ptr(),
                                self.scratch.w13_out.ptr(),
                                2 * f,
                                h,
                                total_tiles,
                            )?;
                            self.k.lamq_moe_mid_fused(
                                &self.gpu.compute,
                                self.scratch.w2_out.ptr(),
                                self.scratch.w13_out.ptr(),
                                moe.gu_signs_out.ptr(),
                                moe.dn_signs_in.ptr(),
                                lw.paley72_bf16_ptr(),
                                self.scratch.d_w2_rows.ptr(),
                                moe.gu_map_gpu.ptr(),
                                moe.dn_map_gpu.ptr(),
                                ls.wave_gammas_dev.ptr(),
                                self.scratch.mid_bf16.ptr(),
                                ls.moe_mid_rot.ptr(),
                                rcnt,
                                self.cfg.mlp_gate_softcap,
                                self.cfg.mlp_up_softcap,
                            )?;
                            self.k.lamq_moe_grouped_tc(
                                &self.gpu.compute,
                                self.scratch.mid_bf16.ptr(),
                                ls.moe_mid_rot.ptr(),
                                moe.dn_map_gpu.ptr(),
                                moe.dn_table_gpu.ptr(),
                                self.scratch.d_tiles.ptr(),
                                self.scratch.d_w13_dst.ptr(),
                                self.scratch.d_w13_dst.ptr(),
                                self.scratch.w13_out.ptr(),
                                self.scratch.w2_out.ptr(),
                                h,
                                f,
                                total_tiles,
                            )?;
                        }
                        self.k.lamq_rht_out_masked(
                            &self.gpu.compute,
                            self.scratch.w13_out.ptr(),
                            moe.dn_signs_out.ptr(),
                            p_dn,
                            self.scratch.d_w2_rows.ptr(),
                            moe.dn_map_gpu.ptr(),
                            self.scratch.w2_out.ptr(),
                            rcnt,
                            da,
                            db,
                        )?;
                        self.k.scatter_accum_bf16_to_f32(
                            &self.gpu.compute,
                            self.scratch.w2_out.ptr(),
                            self.scratch.d_w2_toks.ptr(),
                            self.scratch.mlp_raw_f32.ptr(),
                            rcnt,
                            h,
                        )?;
                        self.gpu.compute.synchronize()?;
                    }
                    return self.k.f32_to_bf16_add(
                        &self.gpu.compute,
                        self.scratch.mlp_raw_f32.ptr(),
                        0,
                        self.scratch.mlp_raw.ptr(),
                        m * h,
                    );
                }
                let (tiles, w13_src, w13_dst, w2_rows) =
                    build_vram_moe_tiles_cap(host_ids, top_k, tile_cap);
                upload_tile_meta_async(
                    &self.gpu,
                    &mut self.scratch,
                    &tiles,
                    &w13_src,
                    &w13_dst,
                    &w2_rows,
                )?;
                let ls = self.scratch.lamq.as_ref().unwrap();

                // Step A: Pre-rotate x_norm [M, H] once for `gu` rtr* experts (keep x_norm unrotated for fid==7!).
                lamq_rht_in(
                    lb,
                    &self.gpu.compute,
                    lw,
                    x_norm_ptr,
                    moe.gu_signs_in.ptr(),
                    ls.moe_x_rot.ptr(),
                    m,
                    h,
                )?;
                if use_qmma {
                    // R2 Double-Rate Grouped QMMA.SF (281.2 TF!) + OMMA.SF (557 TF for fid==7!)
                    if moe.has_nvfp4_gu {
                        self.k.nvfp4_quant_fouroversix(
                            &self.gpu.compute,
                            x_norm_ptr,
                            self.scratch.x_q_codes.ptr(),
                            self.scratch.x_q_scales.ptr(),
                            self.scratch.x_q_amax.ptr(),
                            m,
                            h,
                        )?;
                    }
                    lb.lamq_mxfp8_quant_bf16(
                        &self.gpu.compute,
                        ls.moe_x_rot.ptr(),
                        ls.wave_a_fp8.ptr(),
                        ls.wave_a_scales.ptr(),
                        m,
                        h,
                    )?;
                    self.k.lamq_moe_grouped_qmma(
                        &self.gpu.compute,
                        self.scratch.x_q_codes.ptr(),
                        self.scratch.x_q_scales.ptr(),
                        self.scratch.x_q_amax.ptr(),
                        ls.wave_a_fp8.ptr(),
                        ls.wave_a_scales.ptr(),
                        moe.gu_map_gpu.ptr(),
                        moe.gu_table_gpu.ptr(),
                        lw.lut_e4m3_table_gpu.ptr(),
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w13_src.ptr(),
                        self.scratch.d_w13_dst.ptr(),
                        self.scratch.w2_out.ptr(),
                        self.scratch.w13_out.ptr(),
                        2 * f,
                        h,
                        tiles.len(),
                    )?;
                    // Batched R2 mid-stage (Paley-72 BF16 loaded via 3 uint4s once per 4 routes!)
                    self.k.lamq_moe_mid_fused_r2(
                        &self.gpu.compute,
                        self.scratch.w2_out.ptr(),
                        self.scratch.w13_out.ptr(),
                        moe.gu_signs_out.ptr(),
                        moe.dn_signs_in.ptr(),
                        lw.paley72_bf16_ptr(),
                        self.scratch.expert_ids.ptr(),
                        moe.gu_map_gpu.ptr(),
                        moe.dn_map_gpu.ptr(),
                        self.scratch.expert_weights.ptr(),
                        self.scratch.mid_bf16.ptr(),
                        ls.moe_mid_rot.ptr(),
                        routes,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    )?;
                    if moe.has_nvfp4_dn {
                        self.k.nvfp4_quant_fouroversix(
                            &self.gpu.compute,
                            self.scratch.mid_bf16.ptr(),
                            self.scratch.mid_codes.ptr(),
                            self.scratch.mid_scales.ptr(),
                            self.scratch.mid_amax.ptr(),
                            routes,
                            f,
                        )?;
                    }
                    lb.lamq_mxfp8_quant_bf16(
                        &self.gpu.compute,
                        ls.moe_mid_rot.ptr(),
                        self.scratch.mid_mxfp8_fp8.ptr(),
                        self.scratch.mid_mxfp8_scales.ptr(),
                        routes,
                        f,
                    )?;
                    self.k.lamq_moe_grouped_qmma(
                        &self.gpu.compute,
                        self.scratch.mid_codes.ptr(),
                        self.scratch.mid_scales.ptr(),
                        self.scratch.mid_amax.ptr(),
                        self.scratch.mid_mxfp8_fp8.ptr(),
                        self.scratch.mid_mxfp8_scales.ptr(),
                        moe.dn_map_gpu.ptr(),
                        moe.dn_table_gpu.ptr(),
                        lw.lut_e4m3_table_gpu.ptr(),
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        self.scratch.w13_out.ptr(),
                        self.scratch.w2_out.ptr(),
                        h,
                        f,
                        tiles.len(),
                    )?;
                    let p_dn = if db == 72 { lw.paley72_t_bf16_ptr() } else { lw.paley_ptr(db)? };
                    self.k.lamq_rht_out_masked(
                        &self.gpu.compute,
                        self.scratch.w13_out.ptr(),
                        moe.dn_signs_out.ptr(),
                        p_dn,
                        self.scratch.expert_ids.ptr(),
                        moe.dn_map_gpu.ptr(),
                        self.scratch.w2_out.ptr(),
                        routes,
                        da,
                        db,
                    )?;
                } else {
                    // Step B: ONE grouped TC launch for ALL 128 `gu` experts!
                    self.k.lamq_moe_grouped_tc(
                        &self.gpu.compute,
                        x_norm_ptr,
                        ls.moe_x_rot.ptr(),
                        moe.gu_map_gpu.ptr(),
                        moe.gu_table_gpu.ptr(),
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w13_src.ptr(),
                        self.scratch.d_w13_dst.ptr(),
                        self.scratch.w2_out.ptr(),
                        self.scratch.w13_out.ptr(),
                        2 * f,
                        h,
                        tiles.len(),
                    )?;
                    self.k.lamq_moe_mid_fused(
                        &self.gpu.compute,
                        self.scratch.w2_out.ptr(),
                        self.scratch.w13_out.ptr(),
                        moe.gu_signs_out.ptr(),
                        moe.dn_signs_in.ptr(),
                        lw.paley72_bf16_ptr(),
                        self.scratch.expert_ids.ptr(),
                        moe.gu_map_gpu.ptr(),
                        moe.dn_map_gpu.ptr(),
                        self.scratch.expert_weights.ptr(),
                        self.scratch.mid_bf16.ptr(),
                        ls.moe_mid_rot.ptr(),
                        routes,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    )?;
                    self.k.lamq_moe_grouped_tc(
                        &self.gpu.compute,
                        self.scratch.mid_bf16.ptr(),
                        ls.moe_mid_rot.ptr(),
                        moe.dn_map_gpu.ptr(),
                        moe.dn_table_gpu.ptr(),
                        self.scratch.d_tiles.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        self.scratch.d_w2_rows.ptr(),
                        self.scratch.w13_out.ptr(),
                        self.scratch.w2_out.ptr(),
                        h,
                        f,
                        tiles.len(),
                    )?;
                    let p_dn = if db == 72 { lw.paley72_t_bf16_ptr() } else { lw.paley_ptr(db)? };
                    self.k.lamq_rht_out_masked(
                        &self.gpu.compute,
                        self.scratch.w13_out.ptr(),
                        moe.dn_signs_out.ptr(),
                        p_dn,
                        self.scratch.expert_ids.ptr(),
                        moe.dn_map_gpu.ptr(),
                        self.scratch.w2_out.ptr(),
                        routes,
                        da,
                        db,
                    )?;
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
                // ZERO PCIe! All VRAM-pinned core layers execute 100% in VRAM via SM120 OMMA.SF!
                let use_omma = m >= 16;
                let tile_cap = if use_omma { 64 } else { 8 };
                let wave_rcap = self.scratch.wave_routes_max;
                if routes > wave_rcap && use_omma {
                    // Wave-bounded OMMA.SF: direct FP32 atomicAdd into mlp_raw_f32 -> ZERO oversized w13/w2 buffers!
                    let waves = build_moe_wave_plan_bounded(host_ids, top_k, 128, wave_rcap, tile_cap);
                    self.k.zero_f32(&self.gpu.compute, self.scratch.mlp_raw_f32.ptr(), m * h)?;
                    self.k.nvfp4_quant_fouroversix(
                        &self.gpu.compute,
                        x_norm_ptr,
                        self.scratch.x_q_codes.ptr(),
                        self.scratch.x_q_scales.ptr(),
                        self.scratch.x_q_amax.ptr(),
                        m,
                        h,
                    )?;
                    let mut all_tiles: Vec<MoeTile> = Vec::new();
                    let mut all_src: Vec<i32> = Vec::new();
                    let mut all_dst: Vec<i32> = Vec::new();
                    let mut all_w2_rows: Vec<i32> = Vec::new();
                    let mut all_w2_toks: Vec<i32> = Vec::new();
                    let mut spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(waves.len());
                    for wave in waves {
                        let t_off = all_tiles.len();
                        let r_off = all_w2_rows.len();
                        let rcnt = wave.w2_rows.len();
                        for t in wave.tiles {
                            all_tiles.push(MoeTile {
                                expert_slot: wave.experts[t.expert_slot as usize] as i32,
                                tile_start: t.tile_start,
                                tile_len: t.tile_len,
                            });
                        }
                        all_src.extend_from_slice(&wave.w13_src_rows);
                        all_dst.extend(0..rcnt as i32);
                        for &r in &wave.w2_rows {
                            all_w2_rows.push(r);
                            all_w2_toks.push(r / top_k as i32);
                        }
                        spans.push((t_off, all_tiles.len() - t_off, r_off, rcnt));
                    }
                    upload_tile_meta_with_toks(
                        &self.gpu,
                        &mut self.scratch,
                        &all_tiles,
                        &all_src,
                        &all_dst,
                        &all_w2_rows,
                        &all_w2_toks,
                    )?;
                    let t_sz = std::mem::size_of::<MoeTile>() as u64;
                    for (t_off, t_cnt, r_off, rcnt) in spans {
                        let r_b = (r_off * 4) as u64;
                        self.k.nvfp4_moe_omma(
                            &self.gpu.compute,
                            self.scratch.x_q_codes.ptr(),
                            self.scratch.x_q_scales.ptr(),
                            self.scratch.x_q_amax.ptr(),
                            w13_codes.ptr(),
                            w13_scales.ptr(),
                            w13_amax.ptr(),
                            *w13_denom,
                            self.scratch.d_tiles.ptr() + (t_off as u64) * t_sz,
                            self.scratch.d_w13_src.ptr() + r_b,
                            self.scratch.d_w13_dst.ptr() + r_b,
                            self.scratch.w13_out.ptr(),
                            0,
                            2 * f,
                            h,
                            t_cnt,
                        )?;
                        self.k.capped_swiglu_nvfp4_quant(
                            &self.gpu.compute,
                            self.scratch.w13_out.ptr(),
                            self.scratch.expert_weights.ptr(),
                            self.scratch.d_w2_rows.ptr() + r_b,
                            self.scratch.mid_codes.ptr(),
                            self.scratch.mid_scales.ptr(),
                            self.scratch.mid_amax.ptr(),
                            rcnt,
                            f,
                            self.cfg.mlp_gate_softcap,
                            self.cfg.mlp_up_softcap,
                        )?;
                        self.k.nvfp4_moe_omma(
                            &self.gpu.compute,
                            self.scratch.mid_codes.ptr(),
                            self.scratch.mid_scales.ptr(),
                            self.scratch.mid_amax.ptr(),
                            w2_codes.ptr(),
                            w2_scales.ptr(),
                            w2_amax.ptr(),
                            *w2_denom,
                            self.scratch.d_tiles.ptr() + (t_off as u64) * t_sz,
                            self.scratch.d_w13_dst.ptr() + r_b,
                            self.scratch.d_w2_toks.ptr() + r_b,
                            0,
                            self.scratch.mlp_raw_f32.ptr(),
                            h,
                            f,
                            t_cnt,
                        )?;
                    }
                    return self.k.f32_to_bf16_add(
                        &self.gpu.compute,
                        self.scratch.mlp_raw_f32.ptr(),
                        0,
                        self.scratch.mlp_raw.ptr(),
                        m * h,
                    );
                }
                let (tiles, w13_src, w13_dst, w2_rows) =
                    build_vram_moe_tiles_cap(host_ids, top_k, tile_cap);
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
                    x_norm_ptr,
                    self.scratch.x_q_codes.ptr(),
                    self.scratch.x_q_scales.ptr(),
                    self.scratch.x_q_amax.ptr(),
                    m,
                    h,
                )?;
                if use_omma {
                    // SM120 OMMA.SF (`m16n8k64`, 507 TF peak) W13 + direct FP32 atomicAdd W2!
                    self.k.nvfp4_moe_omma(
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
                        0,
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
                    self.k.nvfp4_moe_omma(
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
                        0,
                        h,
                        f,
                        tiles.len(),
                    )?;
                    return self.k.moe_combine_top8(
                        &self.gpu.compute,
                        self.scratch.w2_out.ptr(),
                        self.scratch.mlp_raw.ptr(),
                        m,
                        h,
                    );
                }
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
                let use_omma = m >= 16;
                let tile_cap = if use_omma { 64 } else { 8 };

                // Simultaneous VEX-AVX2 CPU + PCIe Gen5 split on small-M decode/verify (`~25-33%` CPU
                // saturates Arrow Lake-S's 76.5 GB/s DDR5 controller = 1.42x over pure 53.8 GB/s PCIe!).
                let do_cpu_split = m <= MAX_VERIFY_COLS && self.cpu_split_experts > 0;
                let mut cpu_experts: Vec<(usize, Vec<usize>)> = Vec::new();
                let mut gpu_by_exp: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (r, &eid) in host_ids.iter().enumerate() {
                    gpu_by_exp.entry(eid as usize).or_default().push(r);
                }
                if do_cpu_split && gpu_by_exp.len() > 2 {
                    let take = self.cpu_split_experts.min(gpu_by_exp.len() / 2);
                    let keys: Vec<usize> = gpu_by_exp.keys().copied().take(take).collect();
                    for eid in keys {
                        if let Some(rlist) = gpu_by_exp.remove(&eid) {
                            cpu_experts.push((eid, rlist));
                        }
                    }
                }

                // If splitting to CPU, fetch x_norm [m, H] BF16 (4.6..36.8 KiB) + expert_weights [routes] FP32!
                let mut host_x_f32 = Vec::new();
                let mut host_weights = Vec::new();
                if !cpu_experts.is_empty() {
                    let mut x_bf16 = vec![0u16; m * h];
                    let xb = unsafe {
                        std::slice::from_raw_parts_mut(x_bf16.as_mut_ptr() as *mut u8, m * h * 2)
                    };
                    host_weights.resize(routes, 0.0f32);
                    let wb = unsafe {
                        std::slice::from_raw_parts_mut(
                            host_weights.as_mut_ptr() as *mut u8,
                            routes * 4,
                        )
                    };
                    self.gpu.d2h(xb, x_norm_ptr, &self.gpu.compute)?;
                    self.gpu.d2h(wb, self.scratch.expert_weights.ptr(), &self.gpu.compute)?;
                    self.gpu.compute.synchronize()?;
                    host_x_f32 = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                }

                // Build GPU waves bounded by BOTH `sl.nvfp4_cap` AND `wave_routes_max`!
                let active_gpu: Vec<(usize, Vec<usize>)> = gpu_by_exp.into_iter().collect();
                let wave_rcap = self.scratch.wave_routes_max;
                let use_f32_accum = use_omma && routes > wave_rcap;
                let mut waves = Vec::with_capacity(active_gpu.len().div_ceil(sl.nvfp4_cap));
                let mut w_experts: Vec<usize> = Vec::new();
                let mut w_tiles: Vec<MoeTile> = Vec::new();
                let mut w_src: Vec<i32> = Vec::new();
                let mut w_dst: Vec<i32> = Vec::new();
                let mut w_rows: Vec<i32> = Vec::new();
                for (eid, rlist) in active_gpu {
                    let mut roff = 0usize;
                    while roff < rlist.len() {
                        if w_experts.len() >= sl.nvfp4_cap || (use_f32_accum && w_rows.len() >= wave_rcap) {
                            waves.push(MoeWave {
                                experts: std::mem::take(&mut w_experts),
                                tiles: std::mem::take(&mut w_tiles),
                                w13_src_rows: std::mem::take(&mut w_src),
                                w13_dst_rows: std::mem::take(&mut w_dst),
                                w2_rows: std::mem::take(&mut w_rows),
                            });
                        }
                        let take = if use_f32_accum {
                            (rlist.len() - roff).min(wave_rcap - w_rows.len())
                        } else {
                            rlist.len() - roff
                        };
                        let local_slot = w_experts.len() as i32;
                        w_experts.push(eid);
                        for tile_routes in rlist[roff..roff + take].chunks(tile_cap) {
                            let start = w_src.len() as i32;
                            for &r in tile_routes {
                                w_src.push((r / top_k) as i32);
                                w_dst.push(r as i32);
                                w_rows.push(r as i32);
                            }
                            w_tiles.push(MoeTile {
                                expert_slot: local_slot,
                                tile_start: start,
                                tile_len: tile_routes.len() as i32,
                            });
                        }
                        roff += take;
                    }
                }
                if !w_tiles.is_empty() {
                    waves.push(MoeWave {
                        experts: w_experts,
                        tiles: w_tiles,
                        w13_src_rows: w_src,
                        w13_dst_rows: w_dst,
                        w2_rows: w_rows,
                    });
                }

                // Pack ALL waves' tiles, compact route indices, and expert amax ONCE before the loop!
                let mut all_tiles = Vec::new();
                let mut all_w13_src = Vec::new();
                let mut all_compact = Vec::new();
                let mut all_orig_routes = Vec::new();
                let mut all_orig_toks = Vec::new();
                let mut wave_spans = Vec::with_capacity(waves.len());
                let amax_pin = self.scratch.stage_amax_pin.as_mut_slice();
                let mut exp_cursor = 0usize;

                for wave in &waves {
                    let tile_off = all_tiles.len();
                    let route_off = all_w13_src.len();
                    let exp_off = exp_cursor;
                    for &eid in &wave.experts {
                        amax_pin[exp_cursor * 4..(exp_cursor + 1) * 4]
                            .copy_from_slice(&w13_amax[eid].to_le_bytes());
                        amax_pin[1024 + exp_cursor * 4..1024 + (exp_cursor + 1) * 4]
                            .copy_from_slice(&w2_amax[eid].to_le_bytes());
                        exp_cursor += 1;
                    }
                    all_tiles.extend_from_slice(&wave.tiles);
                    all_w13_src.extend_from_slice(&wave.w13_src_rows);
                    for j in 0..wave.w2_rows.len() {
                        all_compact.push(j as i32);
                    }
                    for &r in &wave.w2_rows {
                        all_orig_toks.push(r / top_k as i32);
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
                if !all_tiles.is_empty() {
                    upload_tile_meta_with_toks(
                        &self.gpu,
                        &mut self.scratch,
                        &all_tiles,
                        &all_w13_src,
                        &all_compact,
                        &all_orig_routes,
                        &all_orig_toks,
                    )?;
                }

                let comp_done = &self.scratch.comp_done;
                let mut slot_busy = [false, false];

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
                        &amax_ro[1024 + am_start..1024 + am_end],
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
                // Zero mlp_raw_f32 (for OMMA.SF W2 atomicAdd) OR w2_out if CPU split leaves skipped route slots!
                if use_omma {
                    self.k.zero_f32(&self.gpu.compute, self.scratch.mlp_raw_f32.ptr(), m * h)?;
                } else if !cpu_experts.is_empty() {
                    // Zero w2_out [routes, H] BF16 via GPU zero_f32 (routes*H/2 u32 words)!
                    self.k.zero_f32(&self.gpu.compute, self.scratch.w2_out.ptr(), (routes * h) / 2)?;
                }
                // Overlap M-row activation quantization on `gpu.compute` with wave-0 PCIe DMA!
                self.k.nvfp4_quant_fouroversix(
                    &self.gpu.compute,
                    x_norm_ptr,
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
                    let orig_tok_ptr = self.scratch.d_w2_toks.ptr() + (route_off * 4) as u64;

                    if use_omma {
                        self.k.nvfp4_moe_omma(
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
                            0,
                            2 * f,
                            h,
                            tile_cnt,
                        )?;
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
                        let (w2_dst, w2_bf16, w2_f32) = if use_f32_accum {
                            (orig_tok_ptr, 0, self.scratch.mlp_raw_f32.ptr())
                        } else {
                            (orig_ptr, self.scratch.w2_out.ptr(), 0)
                        };
                        self.k.nvfp4_moe_omma(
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
                            w2_dst,
                            w2_bf16,
                            w2_f32,
                            h,
                            f,
                            tile_cnt,
                        )?;
                    } else {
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
                    }
                    comp_done[slot].record(&self.gpu.compute)?;
                    slot_busy[slot] = true;
                }

                // Run CPU VEX-AVX2 experts concurrently while GPU executes its async waves above!
                if !cpu_experts.is_empty() {
                    let c13_all = w13_codes.as_slice();
                    let s13_all = w13_scales.as_slice();
                    let c2_all = w2_codes.as_slice();
                    let s2_all = w2_scales.as_slice();
                    let c13_sz = sl.nvfp4_w13_codes_per_exp;
                    let s13_sz = sl.nvfp4_w13_scales_per_exp;
                    let c2_sz = sl.nvfp4_w2_codes_per_exp;
                    let s2_sz = sl.nvfp4_w2_scales_per_exp;
                    let gcap = self.cfg.mlp_gate_softcap;
                    let ucap = self.cfg.mlp_up_softcap;
                    let wd13 = *w13_denom;
                    let wd2 = *w2_denom;
                    let x_ref = &host_x_f32;
                    let w_ref = &host_weights;

                    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(cpu_experts.len());
                        for (eid, rlist) in &cpu_experts {
                            let eid = *eid;
                            let rlist = rlist.as_slice();
                            handles.push(s.spawn(move || {
                                let m_e = rlist.len();
                                let mut x_sub = vec![0.0f32; m_e * h];
                                for (i, &r) in rlist.iter().enumerate() {
                                    let tok = r / top_k;
                                    x_sub[i * h..(i + 1) * h]
                                        .copy_from_slice(&x_ref[tok * h..(tok + 1) * h]);
                                }
                                let mut w13_out = vec![0.0f32; m_e * 2 * f];
                                nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32(
                                    &x_sub,
                                    &c13_all[eid * c13_sz..(eid + 1) * c13_sz],
                                    &s13_all[eid * s13_sz..(eid + 1) * s13_sz],
                                    w13_amax[eid] / wd13,
                                    m_e,
                                    2 * f,
                                    h,
                                    &mut w13_out,
                                );
                                let mut mid = vec![0.0f32; m_e * f];
                                for (i, &r) in rlist.iter().enumerate() {
                                    let gamma = w_ref[r];
                                    let src = &w13_out[i * 2 * f..(i + 1) * 2 * f];
                                    let dst = &mut mid[i * f..(i + 1) * f];
                                    for j in 0..f {
                                        dst[j] = capped_swiglu_cpu(
                                            src[2 * j],
                                            src[2 * j + 1],
                                            gamma,
                                            gcap,
                                            ucap,
                                        );
                                    }
                                }
                                let mut w2_out = vec![0.0f32; m_e * h];
                                nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32(
                                    &mid,
                                    &c2_all[eid * c2_sz..(eid + 1) * c2_sz],
                                    &s2_all[eid * s2_sz..(eid + 1) * s2_sz],
                                    w2_amax[eid] / wd2,
                                    m_e,
                                    h,
                                    f,
                                    &mut w2_out,
                                );
                                let mut accum = vec![0.0f32; m * h];
                                for (i, &r) in rlist.iter().enumerate() {
                                    let tok = r / top_k;
                                    let dst = &mut accum[tok * h..(tok + 1) * h];
                                    let src = &w2_out[i * h..(i + 1) * h];
                                    for c in 0..h {
                                        dst[c] += src[c];
                                    }
                                }
                                accum
                            }));
                        }
                        handles.into_iter().map(|jh| jh.join().unwrap()).collect()
                    });

                    let mut cpu_sum = vec![0.0f32; m * h];
                    for p in partials {
                        for (d, v) in cpu_sum.iter_mut().zip(p.iter()) {
                            *d += *v;
                        }
                    }
                    let cb = unsafe {
                        std::slice::from_raw_parts(cpu_sum.as_ptr() as *const u8, m * h * 4)
                    };
                    self.gpu.h2d(self.scratch.cpu_routed_f32.ptr(), cb, &self.gpu.compute)?;
                    self.k.moe_combine_top8(
                        &self.gpu.compute,
                        self.scratch.w2_out.ptr(),
                        self.scratch.mlp_raw.ptr(),
                        m,
                        h,
                    )?;
                    return self.k.add_f32_to_bf16_inplace(
                        &self.gpu.compute,
                        self.scratch.mlp_raw.ptr(),
                        self.scratch.cpu_routed_f32.ptr(),
                        m * h,
                    );
                }

                if use_f32_accum {
                    return self.k.f32_to_bf16_add(
                        &self.gpu.compute,
                        self.scratch.mlp_raw_f32.ptr(),
                        0,
                        self.scratch.mlp_raw.ptr(),
                        m * h,
                    );
                }
                if use_omma {
                    // Falls through to deterministic moe_combine_top8!
                }
            }
            LayerMoEStorage::PinnedMxfp8 {
                w13_fp8,
                w13_scales,
                w2_fp8,
                w2_scales,
            } => {
                let sl = nw.stage_layout;
                let use_qmma = m >= 64 && !self.mxfp8_exact_prefill;
                let tile_cap = if use_qmma { 64 } else { 8 };
                let wave_rcap = self.scratch.wave_routes_max;
                let use_f32_accum = use_qmma && routes > wave_rcap;
                let waves = build_moe_wave_plan_bounded(
                    host_ids,
                    top_k,
                    sl.mxfp8_cap,
                    if use_f32_accum { wave_rcap } else { usize::MAX },
                    tile_cap,
                );

                let mut all_tiles = Vec::new();
                let mut all_w13_src = Vec::new();
                let mut all_compact = Vec::new();
                let mut all_orig_routes = Vec::new();
                let mut all_orig_toks = Vec::new();
                let mut wave_spans = Vec::with_capacity(waves.len());
                for wave in &waves {
                    let tile_off = all_tiles.len();
                    let route_off = all_w13_src.len();
                    all_tiles.extend_from_slice(&wave.tiles);
                    all_w13_src.extend_from_slice(&wave.w13_src_rows);
                    for j in 0..wave.w2_rows.len() {
                        all_compact.push(j as i32);
                    }
                    for &r in &wave.w2_rows {
                        all_orig_toks.push(r / top_k as i32);
                    }
                    all_orig_routes.extend_from_slice(&wave.w2_rows);
                    wave_spans.push((tile_off, wave.tiles.len(), route_off, wave.w2_rows.len()));
                }
                upload_tile_meta_with_toks(
                    &self.gpu,
                    &mut self.scratch,
                    &all_tiles,
                    &all_w13_src,
                    &all_compact,
                    &all_orig_routes,
                    &all_orig_toks,
                )?;

                let comp_done = &self.scratch.comp_done;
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
                if use_qmma {
                    self.k.zero_f32(&self.gpu.compute, self.scratch.mlp_raw_f32.ptr(), m * h)?;
                    // Overlap M-row MXFP8 activation quantization with wave-0 PCIe DMA!
                    self.k.mxfp8_quant(
                        &self.gpu.compute,
                        x_norm_ptr,
                        self.scratch.x_mxfp8_fp8.ptr(),
                        self.scratch.x_mxfp8_scales.ptr(),
                        m,
                        h,
                    )?;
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

                    if use_qmma {
                        // Full-rate 286 TF SM120 QMMA.SF W13 + Capped SwiGLU + MXFP8 quant + QMMA.SF W2!
                        self.k.mxfp8_moe_qmma(
                            &self.gpu.compute,
                            self.scratch.x_mxfp8_fp8.ptr(),
                            self.scratch.x_mxfp8_scales.ptr(),
                            base + sl.mxfp8_w13_fp8_off as u64,
                            base + sl.mxfp8_w13_scales_off as u64,
                            tiles_ptr,
                            w13_src_ptr,
                            compact_ptr,
                            self.scratch.w13_out.ptr(),
                            0,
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
                        self.k.mxfp8_quant(
                            &self.gpu.compute,
                            self.scratch.mid_bf16.ptr(),
                            self.scratch.mid_mxfp8_fp8.ptr(),
                            self.scratch.mid_mxfp8_scales.ptr(),
                            route_cnt,
                            f,
                        )?;
                        let orig_tok_ptr = self.scratch.d_w2_toks.ptr() + (route_off * 4) as u64;
                        let (w2_dst, w2_bf16, w2_f32) = if use_f32_accum {
                            (orig_tok_ptr, 0, self.scratch.mlp_raw_f32.ptr())
                        } else {
                            (orig_ptr, self.scratch.w2_out.ptr(), 0)
                        };
                        self.k.mxfp8_moe_qmma(
                            &self.gpu.compute,
                            self.scratch.mid_mxfp8_fp8.ptr(),
                            self.scratch.mid_mxfp8_scales.ptr(),
                            base + sl.mxfp8_w2_fp8_off as u64,
                            base + sl.mxfp8_w2_scales_off as u64,
                            tiles_ptr,
                            compact_ptr,
                            w2_dst,
                            w2_bf16,
                            w2_f32,
                            h,
                            f,
                            tile_cnt,
                        )?;
                    } else {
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
                    }
                    comp_done[slot].record(&self.gpu.compute)?;
                    slot_busy[slot] = true;
                }
                if use_f32_accum {
                    return self.k.f32_to_bf16_add(
                        &self.gpu.compute,
                        self.scratch.mlp_raw_f32.ptr(),
                        0,
                        self.scratch.mlp_raw.ptr(),
                        m * h,
                    );
                }
                if use_qmma {
                    // Falls through to deterministic moe_combine_top8!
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

        // 0. Embedding lookup -> `mlp_raw` when `m > pa_max` (else `x_norm`, keeping CUDA graph unchanged!).
        let embed_dst = if m > self.scratch.pa_max {
            self.scratch.mlp_raw.ptr()
        } else {
            self.scratch.x_norm.ptr()
        };
        self.embed_lookup_h2d(tokens, embed_dst)?;

        // Fast CUDA Graph capture/replay for 100%-VRAM LAMQ M=1..=8 decode & DSpark verify
        // (ZERO host launch overhead across all 48 visits!).
        let use_lamq_graph = self.graphs_enabled
            && self.weights.format() == Inkling2WeightsFormat::LamqTrellis
            && m <= MAX_VERIFY_COLS;
        if use_lamq_graph {
            let pos_i32 = start_pos as i32;
            self.gpu
                .h2d(self.scratch.d_pos.ptr(), &pos_i32.to_le_bytes(), &self.gpu.compute)?;
            let key = (m, capture_all_logits, capture_taps, record_verify_sconv);
            if !self.lamq_graphs.contains_key(&key) {
                self.gpu.compute.synchronize()?;
                self.gpu
                    .compute
                    .begin_capture(cuda::CaptureMode::ThreadLocal)?;
                let cap_res = self.forward_target_gpu_body(
                    m,
                    0,
                    capture_all_logits,
                    capture_taps,
                    record_verify_sconv,
                    self.scratch.d_pos.ptr(),
                );
                let end_res = self.gpu.compute.end_capture();
                cap_res?;
                let graph = end_res?;
                let exec = graph.instantiate()?;
                exec.upload(&self.gpu.compute)?;
                self.lamq_graphs.insert(key, exec);
            }
            return Ok(self.lamq_graphs[&key].launch(&self.gpu.compute)?);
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
        let mh_bytes = m * h * 2;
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

        // 0b. embed_norm(embed_dst) -> partial
        let embed_src = if m > self.scratch.pa_max {
            self.scratch.mlp_raw.ptr()
        } else {
            self.scratch.x_norm.ptr()
        };
        self.k.rms_norm_bf16(
            &self.gpu.compute,
            embed_src,
            self.weights.embed_norm_ptr(),
            self.scratch.partial.ptr(),
            m,
            h,
            self.cfg.rms_norm_eps,
        )?;

        let mut num_blocks = 0usize;
        let mut has_prelude = false;
        let mut has_msg = false;

        // Generalized Native VRAM-Pinned Core CUDA Graphs:
        // Finds ALL contiguous runs of >= 4 VRAM-pinned visits (works for 12/12 -> 1x36-visit graph
        // AND for partial pinning like 9/12 -> 3x9-visit = 27 visits CUDA-graphed!).
        let vram_runs: Vec<(usize, usize)> = if self.graphs_enabled
            && pos_ptr == 0
            && m <= MAX_VERIFY_COLS
            && self.weights.format() == Inkling2WeightsFormat::NativeNvfp4Mxfp8
        {
            if let WeightBackend::Native(nw) = &self.weights {
                let mut runs = Vec::new();
                let mut cur_start: Option<usize> = None;
                for (vi, v) in self.schedule.iter().enumerate() {
                    if nw.moe_layers[v.physical_layer].is_vram_resident() {
                        if cur_start.is_none() {
                            cur_start = Some(vi);
                        }
                    } else if let Some(st) = cur_start.take() {
                        if vi - st >= 4 {
                            runs.push((st, vi));
                        }
                    }
                }
                if let Some(st) = cur_start {
                    if self.schedule.len() - st >= 4 {
                        runs.push((st, self.schedule.len()));
                    }
                }
                runs
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        if !vram_runs.is_empty() {
            let pos_i32 = start_pos as i32;
            self.gpu.h2d(
                self.scratch.d_pos.ptr(),
                &pos_i32.to_le_bytes(),
                &self.gpu.compute,
            )?;
            let mut cursor = 0usize;
            for (v_start, v_end) in vram_runs {
                if cursor < v_start {
                    self.run_visit_range(
                        cursor,
                        v_start,
                        &mut num_blocks,
                        &mut has_prelude,
                        &mut has_msg,
                        m,
                        start_pos,
                        capture_taps,
                        record_verify_sconv,
                        0,
                    )?;
                }
                let key = (v_start, v_end, m, capture_taps, record_verify_sconv);
                if !self.native_core_graphs.contains_key(&key) {
                    let mut cap_blocks = num_blocks;
                    let mut cap_prelude = has_prelude;
                    let mut cap_msg = has_msg;
                    self.gpu.compute.synchronize()?;
                    self.gpu
                        .compute
                        .begin_capture(cuda::CaptureMode::ThreadLocal)?;
                    let cap_res = self.run_visit_range(
                        v_start,
                        v_end,
                        &mut cap_blocks,
                        &mut cap_prelude,
                        &mut cap_msg,
                        m,
                        0,
                        capture_taps,
                        record_verify_sconv,
                        self.scratch.d_pos.ptr(),
                    );
                    let graph = self.gpu.compute.end_capture()?;
                    cap_res?;
                    let exec = graph.instantiate()?;
                    exec.upload(&self.gpu.compute)?;
                    self.native_core_graphs
                        .insert(key, (exec, cap_blocks, cap_prelude, cap_msg));
                }
                let (ref exec, exit_blocks, exit_prelude, exit_msg) =
                    self.native_core_graphs[&key];
                exec.launch(&self.gpu.compute)?;
                num_blocks = exit_blocks;
                has_prelude = exit_prelude;
                has_msg = exit_msg;
                cursor = v_end;
            }
            if cursor < self.schedule.len() {
                self.run_visit_range(
                    cursor,
                    self.schedule.len(),
                    &mut num_blocks,
                    &mut has_prelude,
                    &mut has_msg,
                    m,
                    start_pos,
                    capture_taps,
                    record_verify_sconv,
                    0,
                )?;
            }
        } else {
            self.run_visit_range(
                0,
                self.schedule.len(),
                &mut num_blocks,
                &mut has_prelude,
                &mut has_msg,
                m,
                start_pos,
                capture_taps,
                record_verify_sconv,
                pos_ptr,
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

        // 10. Final Block Attention Residual -> Final RMSNorm (sub-sliced when `m > pa_max`!)
        let pa_max = self.scratch.pa_max;
        let final_out_ptr = if m > pa_max && !capture_all_logits {
            let mut off = 0usize;
            let mut last_ptr = self.scratch.x_norm.ptr();
            while off < m {
                let sub = (m - off).min(pa_max);
                let byte_off = (off * h * 2) as u64;
                let mut final_srcs = Vec::with_capacity(num_blocks + 1);
                for b in 0..num_blocks {
                    final_srcs.push(self.scratch.blocks[b].ptr() + byte_off);
                }
                final_srcs.push(self.scratch.partial.ptr() + byte_off);
                self.k.block_attn_res(
                    &self.gpu.compute,
                    &final_srcs,
                    0,
                    self.weights.attn_res_output_query_ptr(),
                    self.scratch.streams_f32.ptr(),
                    sub,
                    h,
                    1,
                    self.cfg.attn_res_normalize_values,
                )?;
                self.k.rms_norm_f32_to_bf16(
                    &self.gpu.compute,
                    self.scratch.streams_f32.ptr(),
                    self.weights.final_norm_ptr(),
                    self.scratch.x_norm.ptr(),
                    sub,
                    h,
                    self.cfg.rms_norm_eps,
                )?;
                if capture_taps && tap_ids[3] == self.schedule.len() {
                    let plane = m * h * 2;
                    if let Some(pin) = self.scratch.taps.pin.as_mut().filter(|_| 4 * plane > self.scratch.taps.small_bytes) {
                        self.gpu.d2h(&mut pin.as_mut_slice()[3 * plane + byte_off as usize..3 * plane + byte_off as usize + sub * h * 2], self.scratch.x_norm.ptr(), &self.gpu.compute)?;
                        self.gpu.compute.synchronize()?;
                    } else {
                        let dst = self.scratch.taps.dev_ptr() + (3 * plane) as u64 + byte_off;
                        self.gpu.d2d(dst, self.scratch.x_norm.ptr(), sub * h * 2, &self.gpu.compute)?;
                    }
                }
                last_ptr = self.scratch.x_norm.ptr() + ((sub - 1) * h * 2) as u64;
                off += sub;
            }
            last_ptr
        } else {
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
                if let Some(pin) = self.scratch.taps.pin.as_mut().filter(|_| 4 * mh_bytes > self.scratch.taps.small_bytes) {
                    self.gpu.d2h(&mut pin.as_mut_slice()[3 * mh_bytes..4 * mh_bytes], self.scratch.x_norm.ptr(), &self.gpu.compute)?;
                    self.gpu.compute.synchronize()?;
                } else {
                    let dst = self.scratch.taps.dev_ptr() + (3 * m * h * 2) as u64;
                    self.gpu.d2d(dst, self.scratch.x_norm.ptr(), mh_bytes, &self.gpu.compute)?;
                }
            }
            self.scratch.x_norm.ptr() + ((m - 1) * h * 2) as u64
        };

        // 11. Unembed + softcap 30.0 * tanh(z / 30.0) over unpadded_vocab_size (200058)
        let v_unpad = self.cfg.unpadded_vocab_size;
        let (logit_rows, hidden_ptr) = if capture_all_logits {
            (m, self.scratch.x_norm.ptr())
        } else {
            (1, final_out_ptr)
        };
        let mut fused_softcap = false;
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
                if self.lamq_r2_decode && logit_rows == 1 && lw.head.buckets.len() == 8 {
                    lamq_head_project_fused(
                        lb,
                        &self.k,
                        &self.gpu.compute,
                        lw,
                        ls,
                        hidden_ptr,
                        self.scratch.logits_f32.ptr(),
                        self.cfg.final_logit_softcapping,
                        self.lamq_lut_mode,
                    )?;
                    fused_softcap = true;
                } else {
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
                        self.lamq_mr_gemv,
                    )?;
                }
            }
        }
        if fused_softcap {
            return Ok(());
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

    #[allow(clippy::too_many_arguments)]
    fn run_visit_range(
        &mut self,
        start_visit: usize,
        end_visit: usize,
        num_blocks_ref: &mut usize,
        has_prelude_ref: &mut bool,
        has_msg_ref: &mut bool,
        m: usize,
        start_pos: usize,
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

        let mut num_blocks = *num_blocks_ref;
        let mut has_prelude = *has_prelude_ref;
        let mut has_msg = *has_msg_ref;

        let prof = pos_ptr == 0 && m >= 128 && std::env::var("NEMOCHONK_PROFILE").as_deref() == Ok("1");
        let mut t_ctrl = 0.0f64;
        let mut t_attn_lin = 0.0f64;
        let mut t_attn_core = 0.0f64;
        let mut t_moe = 0.0f64;

        for visit_idx in start_visit..end_visit {
            let v = self.schedule[visit_idx];
            let l = v.physical_layer;
            // Loop pass boundary transitions (exact match to model.py lines 787-799!)
            let full_m = m;
            let full_mh_bytes = mh_bytes;
            let pa_max = self.scratch.pa_max;
            let n_pa = full_m.div_ceil(pa_max);
            let attn_state_bytes = (2 * kv_dim + h) * 2;
            let stash_ram = self.scratch.stash_ram;

            if l == core_start {
                if !has_prelude {
                    debug_assert_eq!(num_blocks, 1);
                    self.scratch.prelude_block0.store_from_dev(
                        &self.gpu,
                        self.scratch.blocks[0].ptr(),
                        full_mh_bytes,
                    )?;
                    self.scratch.prelude_partial.store_from_dev(
                        &self.gpu,
                        self.scratch.partial.ptr(),
                        full_mh_bytes,
                    )?;
                    has_prelude = true;
                } else {
                    // message_bank = [blocks[len(prelude_blocks)+1..], partial] = [blocks[2], partial]
                    debug_assert_eq!(num_blocks, 3);
                    self.scratch.msg_bank[0].store_from_dev(
                        &self.gpu,
                        self.scratch.blocks[2].ptr(),
                        full_mh_bytes,
                    )?;
                    self.scratch.msg_bank[1].store_from_dev(
                        &self.gpu,
                        self.scratch.partial.ptr(),
                        full_mh_bytes,
                    )?;
                    // Reset blocks & partial back to prelude state!
                    self.scratch.prelude_block0.load_to_dev(
                        &self.gpu,
                        self.scratch.blocks[0].ptr(),
                        0,
                        full_mh_bytes,
                    )?;
                    self.scratch.prelude_partial.load_to_dev(
                        &self.gpu,
                        self.scratch.partial.ptr(),
                        0,
                        full_mh_bytes,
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
                        if let Some(pin) = self.scratch.taps.pin.as_mut().filter(|_| 4 * full_mh_bytes > self.scratch.taps.small_bytes) {
                            self.gpu.d2h(&mut pin.as_mut_slice()[ti * full_mh_bytes..(ti + 1) * full_mh_bytes], self.scratch.partial.ptr(), &self.gpu.compute)?;
                            self.gpu.compute.synchronize()?;
                        } else {
                            let dst = self.scratch.taps.dev_ptr() + (ti * full_m * h * 2) as u64;
                            self.gpu.d2d(dst, self.scratch.partial.ptr(), full_mh_bytes, &self.gpu.compute)?;
                        }
                    }
                }
            }

            let s_in_base = self.kv_state.sconv_state.ptr() + (visit_idx * visit_state_bytes) as u64;
            let s_out_base = self.kv_state.sconv_next.ptr() + (visit_idx * visit_state_bytes) as u64;
            let raw_base = if record_verify_sconv {
                self.kv_state.sconv_raw_verify.ptr()
                    + (visit_idx * MAX_VERIFY_COLS * state_stride * 2) as u64
            } else {
                0
            };
            let full_start_pos = start_pos;
            let mlp_x_norm_base = if full_m <= pa_max {
                self.scratch.x_norm.ptr()
            } else {
                self.scratch.mlp_x_norm.ptr()
            };

            let dense_cache_on = {
                static DC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *DC.get_or_init(|| std::env::var("NEMOCHONK_LAMQ_DENSE_CACHE").as_deref() != Ok("0"))
            } && n_pa > 1
                && self.weights.format() == Inkling2WeightsFormat::LamqTrellis
                && q_dim <= 3072
                && r_dim <= 384
                && kv_dim <= 1024
                && h <= 2304
                && self
                    .scratch
                    .lamq
                    .as_ref()
                    .is_some_and(|ls| ls.lin_fp8_w_scratch.len() >= (3072 + 384 + 3072 + 1024 + 1024 + 3072) * 2304);
            // Slot offsets inside `lin_fp8_w_scratch` for Q/R/Gate/K/V/O (25.59 MiB < 48 MiB L2).
            const DC_Q: usize = 0;
            const DC_R: usize = 3072 * 2304;
            const DC_G: usize = (3072 + 384) * 2304;
            const DC_K: usize = (3072 + 384 + 3072) * 2304;
            const DC_V: usize = (3072 + 384 + 3072 + 1024) * 2304;
            const DC_O: usize = (3072 + 384 + 3072 + 1024 + 1024) * 2304;

            // Sub-slice Phase A (BlockAttnRes -> Ctrl -> QKV -> sconv -> Attn -> o_proj -> attn_sconv
            // + MLP BlockAttnRes -> MLP Ctrl -> mlp_norm) at `pa_max` (256..512)!
            // Phase B (MoE) executes ONCE over ALL `full_m` tokens below -> ZERO repeated unpacks/PCIe!
            for pa_si in 0..n_pa {
                let tp_ctrl = if prof {
                    self.gpu.compute.synchronize()?;
                    Some(Instant::now())
                } else {
                    None
                };
                let pa_off = pa_si * pa_max;
                let m = (full_m - pa_off).min(pa_max);
                let start_pos = full_start_pos + pa_off;
                let mh_bytes = m * h * 2;
                let mh_f32_bytes = m * h * 4;
                let slice_off = (pa_off * h * 2) as u64;
                let partial_ptr = self.scratch.partial.ptr() + slice_off;
                let attn_conv_ptr = self.scratch.attn_conv.ptr() + slice_off;

                let (msg0_ptr, msg1_ptr) = if has_msg {
                    if stash_ram {
                        self.scratch.msg_bank[0].load_to_dev(
                            &self.gpu,
                            self.scratch.msg_tmp[0].ptr(),
                            slice_off as usize,
                            mh_bytes,
                        )?;
                        self.scratch.msg_bank[1].load_to_dev(
                            &self.gpu,
                            self.scratch.msg_tmp[1].ptr(),
                            slice_off as usize,
                            mh_bytes,
                        )?;
                        (self.scratch.msg_tmp[0].ptr(), self.scratch.msg_tmp[1].ptr())
                    } else {
                        (
                            self.scratch.msg_bank[0].dev_ptr() + slice_off,
                            self.scratch.msg_bank[1].dev_ptr() + slice_off,
                        )
                    }
                } else {
                    (0, 0)
                };

            // 1. Attention input streams via Block Attention Residuals
            let n_attn_q = if v.is_local { 1 } else { 3 };
            if num_blocks > 0 {
                let mut srcs = Vec::with_capacity(num_blocks + 1);
                for b in 0..num_blocks {
                    srcs.push(self.scratch.blocks[b].ptr() + slice_off);
                }
                srcs.push(partial_ptr);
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
                    &[msg0_ptr, msg1_ptr],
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
                    self.bf16_linear_fast(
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
            if let Some(t0) = tp_ctrl {
                self.gpu.compute.synchronize()?;
                t_ctrl += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let tp_alin = if prof { Some(Instant::now()) } else { None };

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
                                    partial_ptr,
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
                            self.bf16_linear_fast(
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
                            self.bf16_linear_fast(
                                q_rg_s_kv.ptr(),
                                self.scratch.x_norm.ptr(),
                                self.scratch.qkv_proj.ptr(),
                                m,
                                q_rg_s_rows,
                                h,
                                false,
                            )?;
                            self.bf16_linear_fast(
                                q_rg_s_kv.ptr() + wk_byte_off,
                                self.scratch.x_norm.ptr() + mh_bytes as u64,
                                self.scratch.k_proj_buf.ptr(),
                                m,
                                kv_dim,
                                h,
                                false,
                            )?;
                            self.bf16_linear_fast(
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
                        self.bf16_linear_fast(
                            q_rg_s.ptr(),
                            self.scratch.x_norm.ptr(),
                            self.scratch.qkv_proj.ptr(),
                            m,
                            q_stride,
                            h,
                            false,
                        )?;
                        self.bf16_linear_fast(
                            k_proj_dyn.ptr(),
                            self.scratch.x_norm.ptr() + mh_bytes as u64,
                            self.scratch.k_proj_buf.ptr(),
                            m,
                            kv_dyn_rows,
                            h,
                            false,
                        )?;
                        self.bf16_linear_fast(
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
                                        partial_ptr,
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

                    // 3b. Q / R / Gate / K / V (LAMQ) + Sink (exact BF16):
                    // When m == 1: batch ALL 5 input RHTs (5-CTA) -> 5 raw GEMVs -> batch ALL 5 output RHTs (5-CTA in-place!)
                    let rbuf = ls.rht_in_buf.ptr();
                    let h_bytes = (h * 2) as u64;
                    let batched_m1 = m == 1
                        && attn.q_proj.out_rot
                        && attn.r_proj.out_rot
                        && attn.gate_proj.out_rot
                        && attn.k_proj.out_rot
                        && attn.v_proj.out_rot;
                    if batched_m1 {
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
                            lw.paley72_bf16_ptr(),
                            rbuf,
                        )?;
                        let qp = self.scratch.qkv_proj.ptr();
                        let rp = qp + (r_col_off * 2) as u64;
                        let gp = qp + (gate_col_off * 2) as u64;
                        let kp = self.scratch.k_proj_buf.ptr();
                        let vp = self.scratch.v_proj_buf.ptr();
                        let lctx = self.lamq_exec_ctx();
                        lamq_gemv_only(lb, &self.k, &self.gpu.compute, lw, &attn.q_proj, rbuf, qp, 1, lctx)?;
                        lamq_gemv_only(lb, &self.k, &self.gpu.compute, lw, &attn.r_proj, rbuf + h_bytes, rp, 1, lctx)?;
                        lamq_gemv_only(lb, &self.k, &self.gpu.compute, lw, &attn.gate_proj, rbuf + 2 * h_bytes, gp, 1, lctx)?;
                        lamq_gemv_only(lb, &self.k, &self.gpu.compute, lw, &attn.k_proj, rbuf + 3 * h_bytes, kp, 1, lctx)?;
                        lamq_gemv_only(lb, &self.k, &self.gpu.compute, lw, &attn.v_proj, rbuf + 4 * h_bytes, vp, 1, lctx)?;
                        self.k.lamq_rht_out_batch5(
                            &self.gpu.compute,
                            qp,
                            rp,
                            gp,
                            kp,
                            vp,
                            attn.q_proj.signs_out.as_ref().unwrap().ptr(),
                            attn.r_proj.signs_out.as_ref().unwrap().ptr(),
                            attn.gate_proj.signs_out.as_ref().unwrap().ptr(),
                            attn.k_proj.signs_out.as_ref().unwrap().ptr(),
                            attn.v_proj.signs_out.as_ref().unwrap().ptr(),
                            lw.paley_ptr(12)?,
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
                    } else if m == 1 {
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
                            lw.paley72_bf16_ptr(),
                            rbuf,
                        )?;
                        let qp = self.scratch.qkv_proj.ptr();
                        let lctx = self.lamq_exec_ctx();
                        lamq_linear_from_rot(lb, &self.k, &self.gpu.compute, lw, ls, &attn.q_proj, rbuf, qp, 1, lctx)?;
                        lamq_linear_from_rot(
                            lb,
                            &self.k,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.r_proj,
                            rbuf + h_bytes,
                            qp + (r_col_off * 2) as u64,
                            1,
                            lctx,
                        )?;
                        lamq_linear_from_rot(
                            lb,
                            &self.k,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.gate_proj,
                            rbuf + 2 * h_bytes,
                            qp + (gate_col_off * 2) as u64,
                            1,
                            lctx,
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
                            &self.k,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.q_proj,
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                            self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_Q, pa_si, n_pa),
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
                            &self.k,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.r_proj,
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                            self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_R, pa_si, n_pa),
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
                            &self.k,
                            &self.gpu.compute,
                            lw,
                            ls,
                            &attn.gate_proj,
                            x_q,
                            ls.lin_y_buf.ptr(),
                            m,
                            self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_G, pa_si, n_pa),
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
                            if batched_m1 {
                                // k_proj & v_proj already computed + RHT-out batched above!
                            } else if m == 1 {
                                let lctx = self.lamq_exec_ctx();
                                lamq_linear_from_rot(
                                    lb,
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    rbuf + 3 * h_bytes,
                                    self.scratch.k_proj_buf.ptr(),
                                    1,
                                    lctx,
                                )?;
                                lamq_linear_from_rot(
                                    lb,
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    rbuf + 4 * h_bytes,
                                    self.scratch.v_proj_buf.ptr(),
                                    1,
                                    lctx,
                                )?;
                            } else {
                                lamq_linear_exec(
                                    lb,
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    x_k,
                                    self.scratch.k_proj_buf.ptr(),
                                    m,
                                    self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_K, pa_si, n_pa),
                                )?;
                                lamq_linear_exec(
                                    lb,
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    x_v,
                                    self.scratch.v_proj_buf.ptr(),
                                    m,
                                    self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_V, pa_si, n_pa),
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

                            if batched_m1 {
                                let kp = self.scratch.k_proj_buf.ptr();
                                let vp = self.scratch.v_proj_buf.ptr();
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
                            } else if m == 1 {
                                let kp = self.scratch.k_proj_buf.ptr();
                                let vp = self.scratch.v_proj_buf.ptr();
                                let lctx = self.lamq_exec_ctx();
                                lamq_linear_from_rot(
                                    lb,
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    rbuf + 3 * h_bytes,
                                    kp,
                                    1,
                                    lctx,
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
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    rbuf + 4 * h_bytes,
                                    vp,
                                    1,
                                    lctx,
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
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.k_proj,
                                    x_k,
                                    ls.lin_y_buf.ptr(),
                                    m,
                                    self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_K, pa_si, n_pa),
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
                                    &self.k,
                                    &self.gpu.compute,
                                    lw,
                                    ls,
                                    &attn.v_proj,
                                    x_v,
                                    ls.lin_y_buf.ptr(),
                                    m,
                                    self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_V, pa_si, n_pa),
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
            if let Some(t0) = tp_alin {
                self.gpu.compute.synchronize()?;
                t_attn_lin += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let tp_acore = if prof { Some(Instant::now()) } else { None };
            let (kc_ptr, vc_ptr, ks_ptr, vs_ptr, win, rcap) = if v.is_local {
                (
                    self.kv_state.local_k[v.kv_cache_slot].data_ptr(),
                    self.kv_state.local_v[v.kv_cache_slot].data_ptr(),
                    self.kv_state.local_k[v.kv_cache_slot].scale_ptr(),
                    self.kv_state.local_v[v.kv_cache_slot].scale_ptr(),
                    self.cfg.sliding_window_size,
                    SWA_RING_CAP,
                )
            } else {
                (
                    self.kv_state.global_k[v.kv_cache_slot].data_ptr(),
                    self.kv_state.global_v[v.kv_cache_slot].data_ptr(),
                    self.kv_state.global_k[v.kv_cache_slot].scale_ptr(),
                    self.kv_state.global_v[v.kv_cache_slot].scale_ptr(),
                    0usize,
                    0usize,
                )
            };

            if self.kv_state.fp8_kv {
                self.k.attn_prep_kv_store_fp8(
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
                    ks_ptr,
                    vs_ptr,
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
            } else {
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
            }
            // 5. NoPE + rel_logits + Sink + Channel Gate Attention
            if m <= MAX_VERIFY_COLS {
                self.k.rel_logits_proj(
                    &self.gpu.compute,
                    self.scratch.r_prep.ptr(),
                    self.weights.layer_rel_proj_ptr(l),
                    self.scratch.rel_logits.ptr(),
                    m,
                    n_q,
                    self.cfg.rel_extent,
                )?;
                let splits = if pos_ptr != 0 {
                    // Static splits for CUDA graph capture (empty splits cleanly emit l=0, m=-INF!)
                    if v.is_local {
                        if self.kv_state.fp8_kv { 6 } else { 5 }
                    } else {
                        ATTN_DECODE_SPLITS
                    }
                } else {
                    let kv_len = if v.is_local {
                        (start_pos + m).min(self.cfg.sliding_window_size)
                    } else {
                        start_pos + m
                    };
                    if v.is_local {
                        if kv_len <= 256 {
                            1
                        } else if self.kv_state.fp8_kv {
                            6
                        } else {
                            5
                        }
                    } else if kv_len <= 256 {
                        1
                    } else if kv_len <= 1024 {
                        4
                    } else {
                        ATTN_DECODE_SPLITS
                    }
                };
                if self.kv_state.fp8_kv {
                    self.k.attn_decode_split_merge_fp8(
                        &self.gpu.compute,
                        self.scratch.q_prep.ptr(),
                        kc_ptr,
                        vc_ptr,
                        ks_ptr,
                        vs_ptr,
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
                }
            } else {
                // 256-token Q sub-sliced rel_logits + SM120 FA4 QMMA.SF FP8 (or BF16 HMMA)!
                let mut q_off = 0usize;
                while q_off < m {
                    let sub = (m - q_off).min(attn_rel_subchunk());
                    let r_sub_ptr = self.scratch.r_prep.ptr() + (q_off * r_dim * 2) as u64;
                    let q_sub_ptr = self.scratch.q_prep.ptr() + (q_off * q_dim * 2) as u64;
                    let gs_sub_ptr = self.scratch.qkv_proj.ptr() + (q_off * q_stride * 2) as u64;
                    let out_sub_ptr = self.scratch.attn_out.ptr() + (q_off * q_dim * 2) as u64;
                    self.k.rel_logits_proj(
                        &self.gpu.compute,
                        r_sub_ptr,
                        self.weights.layer_rel_proj_ptr(l),
                        self.scratch.rel_logits.ptr(),
                        sub,
                        n_q,
                        self.cfg.rel_extent,
                    )?;
                    if self.kv_state.fp8_kv && self.attn_fp8 && m >= 64 {
                        self.k.attn_prefill_fp8_qmma(
                            &self.gpu.compute,
                            q_sub_ptr,
                            kc_ptr,
                            vc_ptr,
                            ks_ptr,
                            vs_ptr,
                            self.scratch.rel_logits.ptr(),
                            gs_sub_ptr,
                            gs_sub_ptr,
                            out_sub_ptr,
                            sub,
                            start_pos + q_off,
                            n_q,
                            n_kv,
                            win,
                            self.cfg.rel_extent,
                            rcap,
                            self.kv_state.max_ctx,
                            q_stride,
                            gate_col_off,
                            q_stride,
                            sink_col_off,
                        )?;
                    } else if self.kv_state.fp8_kv {
                        // Small prefill (9..63) with FP8 KV uses column-stable FP8 split-KV decode!
                        let kv_len = if v.is_local {
                            (start_pos + q_off + sub).min(self.cfg.sliding_window_size)
                        } else {
                            start_pos + q_off + sub
                        };
                        let splits = if v.is_local {
                            if kv_len <= 256 { 1 } else { 5 }
                        } else if kv_len <= 256 {
                            1
                        } else if kv_len <= 1024 {
                            4
                        } else {
                            ATTN_DECODE_SPLITS
                        };
                        let mut c0 = 0usize;
                        while c0 < sub {
                            let cw = (sub - c0).min(MAX_VERIFY_COLS);
                            self.k.attn_decode_split_merge_fp8(
                                &self.gpu.compute,
                                q_sub_ptr + (c0 * q_dim * 2) as u64,
                                kc_ptr,
                                vc_ptr,
                                ks_ptr,
                                vs_ptr,
                                self.scratch.rel_logits.ptr() + (c0 * n_q * self.cfg.rel_extent * 2) as u64,
                                gs_sub_ptr + (c0 * q_stride * 2) as u64,
                                gs_sub_ptr + (c0 * q_stride * 2) as u64,
                                self.scratch.part_out.ptr(),
                                self.scratch.part_m.ptr(),
                                self.scratch.part_l.ptr(),
                                out_sub_ptr + (c0 * q_dim * 2) as u64,
                                cw,
                                start_pos + q_off + c0,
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
                                0,
                            )?;
                            c0 += cw;
                        }
                    } else if m >= 64 {
                        self.k.attn_prefill_tc(
                            &self.gpu.compute,
                            q_sub_ptr,
                            kc_ptr,
                            vc_ptr,
                            self.scratch.rel_logits.ptr(),
                            gs_sub_ptr,
                            gs_sub_ptr,
                            out_sub_ptr,
                            sub,
                            start_pos + q_off,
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
                    } else {
                        self.k.attn_prefill(
                            &self.gpu.compute,
                            q_sub_ptr,
                            kc_ptr,
                            vc_ptr,
                            self.scratch.rel_logits.ptr(),
                            gs_sub_ptr,
                            gs_sub_ptr,
                            out_sub_ptr,
                            sub,
                            start_pos + q_off,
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
                    q_off += sub;
                }
            }

            // 6. wo_ud + attn_sconv
            if let Some(t0) = tp_acore {
                self.gpu.compute.synchronize()?;
                t_attn_core += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let tp_wo = if prof { Some(Instant::now()) } else { None };
            match &self.weights {
                WeightBackend::Native(nw) => {
                    self.bf16_linear_fast(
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
                        &self.k,
                        &self.gpu.compute,
                        lw,
                        ls,
                        &lw.layers[l].attn.o_proj,
                        self.scratch.attn_out.ptr(),
                        self.scratch.attn_proj.ptr(),
                        m,
                        self.lamq_exec_ctx_dense_slot(dense_cache_on, DC_O, pa_si, n_pa),
                    )?;
                }
            }
            let attn_s_off = (2 * kv_dim * 2) as u64;
            self.k.sconv_static(
                &self.gpu.compute,
                self.scratch.attn_proj.ptr(),
                s_in_base + attn_s_off,
                self.weights.layer_attn_sconv_ptr(l),
                attn_conv_ptr,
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
            if let Some(t0) = tp_wo {
                self.gpu.compute.synchronize()?;
                t_attn_lin += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let tp_mctrl = if prof { Some(Instant::now()) } else { None };
            let boundary = v.is_attn_res_boundary;
            let mut mlp_srcs = Vec::with_capacity(num_blocks + 2);
            for b in 0..num_blocks {
                mlp_srcs.push(self.scratch.blocks[b].ptr() + slice_off);
            }
            mlp_srcs.push(partial_ptr);
            let mlp_addend = if boundary {
                mlp_srcs.push(attn_conv_ptr);
                0
            } else {
                attn_conv_ptr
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
                self.bf16_linear_fast(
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

            // 8a. mlp_norm -> slice of `mlp_x_norm_base` (which aliases `wave_w_fp8` on LAMQ!)
            if let Some(t0) = tp_mctrl {
                self.gpu.compute.synchronize()?;
                t_ctrl += t0.elapsed().as_secs_f64() * 1000.0;
            }
            self.k.rms_norm_f32_to_bf16(
                &self.gpu.compute,
                mlp_stream_f32,
                self.weights.layer_mlp_norm_ptr(l),
                mlp_x_norm_base + slice_off,
                m,
                h,
                self.cfg.rms_norm_eps,
            )?;
            // Commit only `(k, v, attn)` sconv state between Phase-A slices (`mlp_s_off` untouched!).
            if pa_si + 1 < n_pa {
                self.gpu.d2d(s_in_base, s_out_base, attn_state_bytes, &self.gpu.compute)?;
            }
            } // end Phase-A `pa_si` loop

            // 8b. Sparse MoE over ALL `full_m` tokens ONCE (zero repeated unpacks / PCIe!).
            let tp_moe = if prof { Some(Instant::now()) } else { None };
            self.run_moe_layer(l, full_m, mlp_x_norm_base)?;
            if let Some(t0) = tp_moe {
                self.gpu.compute.synchronize()?;
                t_moe += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // 9. Boundary block push + fused mlp_sconv & residual update (full_m)
            let boundary = v.is_attn_res_boundary;
            if boundary {
                self.gpu.d2d(
                    self.scratch.blocks[num_blocks].ptr(),
                    self.scratch.partial.ptr(),
                    full_mh_bytes,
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
                full_m,
                h,
                h,
                0,
                state_stride,
            )?;
        }

        if prof {
            eprintln!(
                "[inkling2_prof m={m} pos={start_pos}] ctrl={t_ctrl:.2}ms attn_lin={t_attn_lin:.2}ms attn_core={t_attn_core:.2}ms moe={t_moe:.2}ms tot={:.2}ms",
                t_ctrl + t_attn_lin + t_attn_core + t_moe
            );
        }
        *num_blocks_ref = num_blocks;
        *has_prelude_ref = has_prelude;
        *has_msg_ref = has_msg;
        Ok(())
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
        let ctx_batch = ds.ctx_batch;
        let plane_bytes = tap_stride * h * 2;
        let from_pin = self.scratch.taps.pin.as_ref().filter(|_| 4 * plane_bytes > self.scratch.taps.small_bytes);

        let mut off = 0usize;
        while off < count {
            let sub = (count - off).min(ctx_batch);
            let (taps_sub, eff_stride) = if let Some(pin) = from_pin {
                let stage = ds.ctx_taps_stage.as_ref().expect("ctx_taps_stage allocated").ptr();
                let row_b = h * 2;
                let sub_b = sub * row_b;
                let pin_sl = pin.as_slice();
                for ti in 0..4 {
                    let s0 = ti * plane_bytes + off * row_b;
                    self.gpu.h2d(stage + (ti * sub_b) as u64, &pin_sl[s0..s0 + sub_b], &self.gpu.compute)?;
                }
                (stage, sub)
            } else {
                (self.scratch.taps.dev_ptr() + (off * h * 2) as u64, tap_stride)
            };
            for l in 0..c.num_hidden_layers {
                let lw = &ds.weights.layers[l];
                self.k.dspark_mix_rmsnorm(
                    &self.gpu.compute,
                    taps_sub,
                    ds.weights.fuse_alpha[l],
                    lw.dflare_norm.ptr(),
                    ds.ctx_mixed.ptr(),
                    sub,
                    eff_stride,
                    h,
                    c.rms_norm_eps,
                )?;
                dspark_mat_linear(
                    &self.k,
                    &self.bf16,
                    &self.gpu.compute,
                    &lw.kv_proj_ctx,
                    ds.ctx_mixed.ptr(),
                    ds.ctx_kv.ptr(),
                    sub,
                    2 * kv_dim,
                    h,
                )?;
                if ds.fp8_kv {
                    self.k.dspark_rope_kv_store_fp8(
                        &self.gpu.compute,
                        ds.ctx_kv.ptr(),
                        0,
                        lw.k_norm_ctx.ptr(),
                        0,
                        ds.k_cache[l].data_ptr(),
                        ds.v_cache[l].data_ptr(),
                        ds.k_cache[l].scale_ptr(),
                        ds.v_cache[l].scale_ptr(),
                        sub,
                        start_pos + off,
                        n_q,
                        n_kv,
                        ds.ring_caps[l],
                        0,
                        c.rms_norm_eps,
                        c.rope_theta,
                    )?;
                } else {
                    self.k.dspark_rope_kv_store(
                        &self.gpu.compute,
                        ds.ctx_kv.ptr(),
                        0,
                        lw.k_norm_ctx.ptr(),
                        0,
                        ds.k_cache[l].data_ptr(),
                        ds.v_cache[l].data_ptr(),
                        sub,
                        start_pos + off,
                        n_q,
                        n_kv,
                        ds.ring_caps[l],
                        0,
                        c.rms_norm_eps,
                        c.rope_theta,
                    )?;
                }
            }
            self.k.dspark_mix_rmsnorm(
                &self.gpu.compute,
                taps_sub,
                ds.weights.fuse_alpha[3],
                ds.weights.markov_dflare_norm.ptr(),
                ds.f_rnn_batch.ptr(),
                sub,
                eff_stride,
                h,
                c.rms_norm_eps,
            )?;
            if off + sub == count {
                self.gpu.d2d(
                    ds.last_f_rnn.ptr(),
                    ds.f_rnn_batch.ptr() + ((sub - 1) * h * 2) as u64,
                    h * 2,
                    &self.gpu.compute,
                )?;
            }
            off += sub;
        }
        Ok(())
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
            dspark_mat_linear(
                &self.k,
                &self.bf16,
                &self.gpu.compute,
                &lw.qkv_proj,
                ds.blk_norm.ptr(),
                ds.blk_qkv.ptr(),
                blk,
                q_dim + 2 * kv_dim,
                h,
            )?;
            if ds.fp8_kv {
                self.k.dspark_rope_kv_store_fp8(
                    &self.gpu.compute,
                    ds.blk_qkv.ptr(),
                    lw.q_norm.ptr(),
                    lw.k_norm.ptr(),
                    ds.blk_q.ptr(),
                    ds.k_cache[l].data_ptr(),
                    ds.v_cache[l].data_ptr(),
                    ds.k_cache[l].scale_ptr(),
                    ds.v_cache[l].scale_ptr(),
                    blk,
                    frontier,
                    n_q,
                    n_kv,
                    ds.ring_caps[l],
                    1,
                    c.rms_norm_eps,
                    c.rope_theta,
                )?;
                self.k.dspark_noncausal_attn_fp8(
                    &self.gpu.compute,
                    ds.blk_q.ptr(),
                    ds.k_cache[l].data_ptr(),
                    ds.v_cache[l].data_ptr(),
                    ds.k_cache[l].scale_ptr(),
                    ds.v_cache[l].scale_ptr(),
                    ds.blk_attn.ptr(),
                    blk,
                    frontier,
                    n_q,
                    n_kv,
                    win,
                    ds.ring_caps[l],
                )?;
            } else {
                self.k.dspark_rope_kv_store(
                    &self.gpu.compute,
                    ds.blk_qkv.ptr(),
                    lw.q_norm.ptr(),
                    lw.k_norm.ptr(),
                    ds.blk_q.ptr(),
                    ds.k_cache[l].data_ptr(),
                    ds.v_cache[l].data_ptr(),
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
                    ds.k_cache[l].data_ptr(),
                    ds.v_cache[l].data_ptr(),
                    ds.blk_attn.ptr(),
                    blk,
                    frontier,
                    n_q,
                    n_kv,
                    win,
                    ds.ring_caps[l],
                )?;
            }
            dspark_mat_linear(
                &self.k,
                &self.bf16,
                &self.gpu.compute,
                &lw.o_proj,
                ds.blk_attn.ptr(),
                ds.blk_sub.ptr(),
                blk,
                h,
                q_dim,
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
            dspark_mat_linear(
                &self.k,
                &self.bf16,
                &self.gpu.compute,
                &lw.gate_up_proj,
                ds.blk_norm.ptr(),
                ds.blk_gu.ptr(),
                blk,
                2 * f,
                h,
            )?;
            self.k.dspark_swiglu(&self.gpu.compute, ds.blk_gu.ptr(), ds.blk_mid.ptr(), blk, f)?;
            dspark_mat_linear(
                &self.k,
                &self.bf16,
                &self.gpu.compute,
                &lw.down_proj,
                ds.blk_mid.ptr(),
                ds.blk_sub.ptr(),
                blk,
                h,
                f,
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
                    self.lamq_mr_gemv,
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
            dspark_mat_linear(
                &self.k,
                &self.bf16,
                &self.gpu.compute,
                &ds.weights.rnn_proj_w,
                ds.rnn_in.ptr(),
                ds.rnn_proj.ptr(),
                1,
                3 * rank,
                2 * rank + 2 * h,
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
            dspark_mat_linear(
                &self.k,
                &self.bf16,
                &self.gpu.compute,
                &ds.weights.fold_weight,
                ds.rnn_latent.ptr(),
                ds.bias_logits.ptr(),
                1,
                v,
                rank,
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
            // Cleanly stop on ChatML `<|im_end|>` or Inkling native `<|end_message|>`/`<|endoftext|>` (#81 polish).
            if full_text.ends_with("<|im_end|>") {
                let new_len = full_text.len() - "<|im_end|>".len();
                full_text.truncate(new_len);
                *finish = GenFinish::Stop;
                return false;
            }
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
