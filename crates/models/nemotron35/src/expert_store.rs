//! Zero-pad `pack_v2` (`3,096,576 B = 756 * 4096 B`) LatentMoE packer, 3-tier
//! VRAM + Pinned DDR5 + `io_uring` `O_DIRECT` NVMe store, and VEX-AVX2 CPU lane.
//!
//! Per-expert NVFP4 layout (ZERO padding bytes, 100% 4 KiB aligned):
//! - `up_proj.weight`         U8      `[2688,  512]` = `1,376,256 B` @ offset `0`
//! - `up_proj.weight_scale`   F8_E4M3 `[2688,   64]` = `  172,032 B` @ offset `1,376,256`
//! - `down_proj.weight`       U8      `[1024, 1344]` = `1,376,256 B` @ offset `1,548,288`
//! - `down_proj.weight_scale` F8_E4M3 `[1024,  168]` = `  172,032 B` @ offset `2,924,544`
//! - Total = **EXACTLY `3,096,576 B = 756 * 4096 B`**!
//!
//! The 16-byte FP32 scalar side-table (`[up_s2, up_in_scale, down_s2, down_in_scale]`)
//! is stored separately in `<rpk_path>.scales` (`41 * 512 * 16 B = 328 KiB` total).

use crate::config::{DynamicTopKConfig, Nemotron35Config};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, PinnedBuf, Stream};
use nemochonk_model::pack_v2::{RecordFormat, RpkHeader, RpkLayerEntry, RPK2_PAGE_BYTES};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::{ModelError, Result};
use nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32;
use nemochonk_store::{IoUringFile, ReadReq};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const LATENT_DIM: usize = 1024;
pub const MOE_INTERMEDIATE: usize = 2688;
pub const NUM_ROUTED_EXPERTS: usize = 512;

pub const UP_CODES_BYTES: usize = MOE_INTERMEDIATE * (LATENT_DIM / 2); // 1,376,256
pub const UP_SCALES_BYTES: usize = MOE_INTERMEDIATE * (LATENT_DIM / 16); // 172,032
pub const DOWN_CODES_BYTES: usize = LATENT_DIM * (MOE_INTERMEDIATE / 2); // 1,376,256
pub const DOWN_SCALES_BYTES: usize = LATENT_DIM * (MOE_INTERMEDIATE / 16); // 172,032

pub const UP_CODES_OFFSET: usize = 0;
pub const UP_SCALES_OFFSET: usize = UP_CODES_OFFSET + UP_CODES_BYTES; // 1,376,256
pub const DOWN_CODES_OFFSET: usize = UP_SCALES_OFFSET + UP_SCALES_BYTES; // 1,548,288
pub const DOWN_SCALES_OFFSET: usize = DOWN_CODES_OFFSET + DOWN_CODES_BYTES; // 2,924,544

/// Exact 0-pad `O_DIRECT` record size = `3,096,576 B = 756 * 4096 B`.
pub const EXPERT_RECORD_BYTES: usize = DOWN_SCALES_OFFSET + DOWN_SCALES_BYTES;
pub const EXPERT_RECORD_PAGES: usize = EXPERT_RECORD_BYTES / RPK2_PAGE_BYTES;

const _: () = {
    assert!(EXPERT_RECORD_BYTES == 3_096_576);
    assert!(EXPERT_RECORD_BYTES.is_multiple_of(RPK2_PAGE_BYTES));
    assert!(EXPERT_RECORD_PAGES == 756);
};

/// `RpkHeader.model_family` tag for Nemotron-3.5 LatentMoE packs.
pub const NEMOTRON35_RPK2_FAMILY: u32 = 3;

/// Raw layer index assigned to the built-in MTP L1 LatentMoE layer inside `.rpk`.
pub const MTP_MOE_RAW_LAYER_IDX: u32 = 88;

const SCALES_MAGIC: [u8; 8] = *b"N35SCAL1";

/// Separate 16-byte per-expert FP32 scalar side-table entry.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExpertScalars {
    pub up_weight_scale_2: f32,
    pub up_input_scale: f32,
    pub down_weight_scale_2: f32,
    pub down_input_scale: f32,
}

const _: () = {
    assert!(std::mem::size_of::<ExpertScalars>() == 16);
};

impl ExpertScalars {
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.up_weight_scale_2.to_le_bytes());
        out[4..8].copy_from_slice(&self.up_input_scale.to_le_bytes());
        out[8..12].copy_from_slice(&self.down_weight_scale_2.to_le_bytes());
        out[12..16].copy_from_slice(&self.down_input_scale.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        ExpertScalars {
            up_weight_scale_2: f32::from_le_bytes(b[0..4].try_into().unwrap()),
            up_input_scale: f32::from_le_bytes(b[4..8].try_into().unwrap()),
            down_weight_scale_2: f32::from_le_bytes(b[8..12].try_into().unwrap()),
            down_input_scale: f32::from_le_bytes(b[12..16].try_into().unwrap()),
        }
    }
}

pub fn scales_sidecar_path(rpk_path: impl AsRef<Path>) -> PathBuf {
    let mut os = rpk_path.as_ref().as_os_str().to_os_string();
    os.push(".scales");
    PathBuf::from(os)
}

pub fn write_scales_sidecar(path: impl AsRef<Path>, scalars: &[ExpertScalars]) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&SCALES_MAGIC)?;
    w.write_all(&(scalars.len() as u64).to_le_bytes())?;
    for s in scalars {
        w.write_all(&s.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

pub fn read_scales_sidecar(path: impl AsRef<Path>) -> Result<Vec<ExpertScalars>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr)?;
    if hdr[0..8] != SCALES_MAGIC {
        return Err(ModelError::Invalid("bad Nemotron-3.5 scales sidecar magic".into()));
    }
    let count = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let mut raw = vec![0u8; count * 16];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(16) {
        out.push(ExpertScalars::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

fn read_f32_scalar(ckpt: &Checkpoint, name: &str) -> Result<f32> {
    let t = ckpt.tensor(name)?;
    if t.data.len() < 4 {
        return Err(ModelError::Invalid(format!(
            "scalar tensor {name} shorter than 4 bytes"
        )));
    }
    Ok(f32::from_le_bytes(t.data[0..4].try_into().unwrap()))
}

/// Pack one routed expert into a 3,096,576-byte 0-pad record and return its 16-byte scalars.
pub fn pack_single_expert_record(
    up_codes: &[u8],
    up_scales: &[u8],
    down_codes: &[u8],
    down_scales: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    if dst.len() != EXPERT_RECORD_BYTES {
        return Err(ModelError::Invalid(format!(
            "expert record dst len {} != {}",
            dst.len(),
            EXPERT_RECORD_BYTES
        )));
    }
    if up_codes.len() != UP_CODES_BYTES
        || up_scales.len() != UP_SCALES_BYTES
        || down_codes.len() != DOWN_CODES_BYTES
        || down_scales.len() != DOWN_SCALES_BYTES
    {
        return Err(ModelError::Invalid(format!(
            "unexpected expert tensor sizes: up=({}, {}), down=({}, {})",
            up_codes.len(),
            up_scales.len(),
            down_codes.len(),
            down_scales.len()
        )));
    }
    dst[UP_CODES_OFFSET..UP_CODES_OFFSET + UP_CODES_BYTES].copy_from_slice(up_codes);
    dst[UP_SCALES_OFFSET..UP_SCALES_OFFSET + UP_SCALES_BYTES].copy_from_slice(up_scales);
    dst[DOWN_CODES_OFFSET..DOWN_CODES_OFFSET + DOWN_CODES_BYTES].copy_from_slice(down_codes);
    dst[DOWN_SCALES_OFFSET..DOWN_SCALES_OFFSET + DOWN_SCALES_BYTES].copy_from_slice(down_scales);
    Ok(())
}

/// Pack all 40 backbone LatentMoE layers (+ optional 41st MTP L1 layer) from a
/// HuggingFace safetensors directory into a zero-pad `pack_v2` `.rpk` file + `.scales` sidecar.
pub fn pack_nemotron35_rpk2(
    model_dir: impl AsRef<Path>,
    out_rpk: impl AsRef<Path>,
    cfg: &Nemotron35Config,
    include_mtp: bool,
) -> Result<RpkHeader> {
    let ckpt = Checkpoint::open_filtered(&model_dir, |name| name.contains(".mixer.experts."))?;
    let moe_indices = cfg.moe_layer_indices();
    let has_mtp = include_mtp
        && ckpt
            .tensors
            .contains_key("language_model.mtp.layers.1.mixer.experts.0.up_proj.weight");

    let total_layers = moe_indices.len() + usize::from(has_mtp);
    let header_bytes = RpkHeader::aligned_header_bytes(total_layers);
    let mut entries = Vec::with_capacity(total_layers);
    let mut data_off = header_bytes as u64;
    let layer_bytes = (cfg.n_routed_experts * EXPERT_RECORD_BYTES) as u64;

    for &raw_l in &moe_indices {
        entries.push(RpkLayerEntry {
            raw_layer_idx: raw_l as u32,
            num_items: cfg.n_routed_experts as u32,
            class_id: 0,
            format: RecordFormat::Nvfp4Relu2LatentMoe,
            data_offset: data_off,
            record_bytes: EXPERT_RECORD_BYTES as u32,
            flags: 0,
            meta: [LATENT_DIM as u64, MOE_INTERMEDIATE as u64],
        });
        data_off += layer_bytes;
    }
    if has_mtp {
        entries.push(RpkLayerEntry {
            raw_layer_idx: MTP_MOE_RAW_LAYER_IDX,
            num_items: cfg.n_routed_experts as u32,
            class_id: 0,
            format: RecordFormat::Nvfp4Relu2LatentMoe,
            data_offset: data_off,
            record_bytes: EXPERT_RECORD_BYTES as u32,
            flags: 1, // MTP L1 marker
            meta: [LATENT_DIM as u64, MOE_INTERMEDIATE as u64],
        });
    }

    let mut record_sizes = [0u32; 8];
    record_sizes[0] = EXPERT_RECORD_BYTES as u32;
    let header = RpkHeader {
        model_family: NEMOTRON35_RPK2_FAMILY,
        num_classes: 1,
        record_sizes,
        header_bytes: header_bytes as u32,
        fingerprint: [0u8; 32],
        layers: entries,
    };

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&out_rpk)?;
    let mut writer = BufWriter::with_capacity(8 << 20, file);
    header.write_to(&mut writer)?;

    let mut record_buf = vec![0u8; EXPERT_RECORD_BYTES];
    let mut scalars = Vec::with_capacity(total_layers * cfg.n_routed_experts);

    let mut pack_layer = |prefix: &str| -> Result<()> {
        for e in 0..cfg.n_routed_experts {
            let ep = format!("{prefix}.mixer.experts.{e}");
            let up_w = ckpt.tensor(&format!("{ep}.up_proj.weight"))?;
            let up_s = ckpt.tensor(&format!("{ep}.up_proj.weight_scale"))?;
            let dn_w = ckpt.tensor(&format!("{ep}.down_proj.weight"))?;
            let dn_s = ckpt.tensor(&format!("{ep}.down_proj.weight_scale"))?;
            pack_single_expert_record(up_w.data, up_s.data, dn_w.data, dn_s.data, &mut record_buf)?;
            writer.write_all(&record_buf)?;
            scalars.push(ExpertScalars {
                up_weight_scale_2: read_f32_scalar(&ckpt, &format!("{ep}.up_proj.weight_scale_2"))?,
                up_input_scale: read_f32_scalar(&ckpt, &format!("{ep}.up_proj.input_scale"))?,
                down_weight_scale_2: read_f32_scalar(
                    &ckpt,
                    &format!("{ep}.down_proj.weight_scale_2"),
                )?,
                down_input_scale: read_f32_scalar(&ckpt, &format!("{ep}.down_proj.input_scale"))?,
            });
        }
        Ok(())
    };

    for &raw_l in &moe_indices {
        pack_layer(&format!("language_model.backbone.layers.{raw_l}"))?;
    }
    if has_mtp {
        pack_layer("language_model.mtp.layers.1")?;
    }
    writer.flush()?;

    write_scales_sidecar(scales_sidecar_path(&out_rpk), &scalars)?;
    Ok(header)
}

/// CPU reference router matching `nemotron35_router_topk_kernel` bit-for-bit:
/// FP32 sigmoid + `e_score_correction_bias` selection + optional `--dynamic-topk` +
/// unbiased renormalization * `routed_scaling_factor`.
pub fn route_latent_moe_cpu(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    dynamic_topk: DynamicTopKConfig,
    routed_scaling_factor: f32,
) -> (Vec<i32>, Vec<f32>, usize) {
    assert_eq!(logits.len(), bias.len());
    let n = logits.len();
    let mut sig = vec![0.0f32; n];
    let mut biased = vec![0.0f32; n];
    for e in 0..n {
        let s = 1.0f32 / (1.0f32 + (-logits[e]).exp());
        sig[e] = s;
        biased[e] = s + bias[e];
    }

    let mut ids = Vec::with_capacity(top_k);
    let mut raw_w = Vec::with_capacity(top_k);
    for _ in 0..top_k {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_e = n;
        for (e, &v) in biased.iter().enumerate() {
            if v > best_v || (v == best_v && e < best_e) {
                best_v = v;
                best_e = e;
            }
        }
        ids.push(best_e as i32);
        raw_w.push(sig[best_e]);
        biased[best_e] = f32::NEG_INFINITY;
    }

    let total_mass: f32 = raw_w.iter().sum();
    let min_k = dynamic_topk.effective_min_k(top_k);
    let thresh = dynamic_topk.effective_threshold();
    let mut active = top_k;
    let mut kept_mass = total_mass;
    if min_k < top_k && thresh < 1.0 && total_mass > 0.0 {
        let target = total_mass * thresh;
        let mut cum = 0.0f32;
        for (r, &w) in raw_w.iter().enumerate() {
            cum += w;
            if r + 1 >= min_k && cum >= target {
                active = r + 1;
                break;
            }
        }
        kept_mass = cum;
    }

    let inv = if kept_mass > 0.0 {
        routed_scaling_factor / kept_mass
    } else {
        0.0
    };
    let mut out_ids = vec![-1i32; top_k];
    let mut out_w = vec![0.0f32; top_k];
    for r in 0..active {
        out_ids[r] = ids[r];
        out_w[r] = raw_w[r] * inv;
    }
    (out_ids, out_w, active)
}

/// Reusable scratch buffers for zero-allocation VEX-AVX2 CPU LatentMoE execution.
#[derive(Default)]
pub struct CpuExpertScratch {
    pub inter: Vec<f32>,
    pub out: Vec<f32>,
}

/// Zero-allocation VEX-AVX2 CPU execution of one NVFP4 LatentMoE expert (`relu2` non-gated).
pub fn execute_latent_expert_cpu_f32_with_scratch(
    x_latent_f32: &[f32],
    record: &[u8],
    scalars: ExpertScalars,
    route_weights: &[f32],
    m_rows: usize,
    accum_f32: &mut [f32],
    scratch: &mut CpuExpertScratch,
) {
    assert_eq!(record.len(), EXPERT_RECORD_BYTES);
    assert_eq!(x_latent_f32.len(), m_rows * LATENT_DIM);
    assert_eq!(route_weights.len(), m_rows);
    assert_eq!(accum_f32.len(), m_rows * LATENT_DIM);

    let up_codes = &record[UP_CODES_OFFSET..UP_CODES_OFFSET + UP_CODES_BYTES];
    let up_scales = &record[UP_SCALES_OFFSET..UP_SCALES_OFFSET + UP_SCALES_BYTES];
    let down_codes = &record[DOWN_CODES_OFFSET..DOWN_CODES_OFFSET + DOWN_CODES_BYTES];
    let down_scales = &record[DOWN_SCALES_OFFSET..DOWN_SCALES_OFFSET + DOWN_SCALES_BYTES];

    scratch.inter.resize(m_rows * MOE_INTERMEDIATE, 0.0);
    nvfp4_matmul_f32(
        x_latent_f32,
        up_codes,
        up_scales,
        scalars.up_weight_scale_2,
        m_rows,
        MOE_INTERMEDIATE,
        LATENT_DIM,
        &mut scratch.inter,
    );
    for v in &mut scratch.inter[..m_rows * MOE_INTERMEDIATE] {
        *v = if *v > 0.0 { *v * *v } else { 0.0 };
    }

    scratch.out.resize(m_rows * LATENT_DIM, 0.0);
    nvfp4_matmul_f32(
        &scratch.inter[..m_rows * MOE_INTERMEDIATE],
        down_codes,
        down_scales,
        scalars.down_weight_scale_2,
        m_rows,
        LATENT_DIM,
        MOE_INTERMEDIATE,
        &mut scratch.out,
    );

    for m in 0..m_rows {
        let w = route_weights[m];
        let src = &scratch.out[m * LATENT_DIM..(m + 1) * LATENT_DIM];
        let dst = &mut accum_f32[m * LATENT_DIM..(m + 1) * LATENT_DIM];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += w * s;
        }
    }
}

/// Strictly VEX AVX2+FMA CPU execution of one NVFP4 LatentMoE expert (`relu2` non-gated)
/// using `nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32`.
///
/// Computes for `m in 0..m_rows`:
///   `inter[m, 0..2688] = relu2(x_latent[m, 0..1024] @ W_up^T * up_weight_scale_2)`
///   `accum_f32[m, 0..1024] += route_weights[m] * (inter[m, 0..2688] @ W_down^T * down_weight_scale_2)`
pub fn execute_latent_expert_cpu_f32(
    x_latent_f32: &[f32],
    record: &[u8],
    scalars: ExpertScalars,
    route_weights: &[f32],
    m_rows: usize,
    accum_f32: &mut [f32],
) {
    let mut scratch = CpuExpertScratch::default();
    execute_latent_expert_cpu_f32_with_scratch(
        x_latent_f32,
        record,
        scalars,
        route_weights,
        m_rows,
        accum_f32,
        &mut scratch,
    );
}

/// NVMe-miss-aware `--dynamic-topk` routing filter for decode / speculative verify!
///
/// 1. Keeps **100%** of VRAM-resident and RAM-resident experts (fast/free cache hits).
/// 2. Unconditionally protects top `min_rank` (at least top-2) experts per token.
/// 3. Prunes ONLY low-weight `NvmeOnly` tail experts in ascending weight order while
///    `kept > min_k` and cumulative kept mass stays `>= mass_threshold * orig_sum`.
/// 4. Free batch piggyback: if ANY token in the `m_rows` verify batch still fetches an
///    `NvmeOnly` expert, un-drop it for ALL other tokens in the batch (0 extra NVMe bytes!).
/// 5. Exact mass-preserving renormalization so each token's kept weights still sum to
///    `routed_scaling_factor` (5.0).
pub fn apply_nvme_aware_dynamic_topk<F>(
    m_rows: usize,
    top_k: usize,
    ids: &mut [i32],
    weights: &mut [f32],
    cfg: DynamicTopKConfig,
    routed_scaling_factor: f32,
    is_resident: F,
) -> usize
where
    F: Fn(usize) -> bool,
{
    if !cfg.enabled || m_rows == 0 {
        return 0;
    }
    let min_k = cfg.effective_min_k(top_k);
    let thresh = cfg.effective_threshold();
    if min_k >= top_k || thresh >= 1.0 {
        return 0;
    }
    let min_rank = 2usize.min(min_k);
    let n = m_rows * top_k;
    let mut keep = vec![true; n];
    let mut resident = vec![false; n];
    for idx in 0..n {
        let e = ids[idx];
        if e >= 0 {
            resident[idx] = is_resident(e as usize);
        } else {
            keep[idx] = false;
        }
    }

    // Pass 1: per-token prune of smallest-weight cold NVMe tail slots.
    for tok in 0..m_rows {
        let base = tok * top_k;
        let orig_sum: f32 = weights[base..base + top_k].iter().sum();
        if orig_sum <= 0.0 {
            continue;
        }
        let mut cold_cands = SmallVec::<[(usize, f32); 22]>::new();
        let mut kept = 0usize;
        for r in 0..top_k {
            let idx = base + r;
            if keep[idx] {
                kept += 1;
                if r >= min_rank && !resident[idx] {
                    cold_cands.push((idx, weights[idx]));
                }
            }
        }
        cold_cands.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let max_drop_mass = orig_sum * (1.0 - thresh).clamp(0.0, 0.55);
        let mut dropped_mass = 0.0f32;
        for (idx, w) in cold_cands {
            if kept <= min_k {
                break;
            }
            if dropped_mass + w <= max_drop_mass {
                keep[idx] = false;
                kept -= 1;
                dropped_mass += w;
            } else {
                break;
            }
        }
    }

    // Pass 2: free batch piggyback — restore any cold expert fetched by another token.
    let mut fetched_cold = [0u64; 8]; // 512 experts
    for idx in 0..n {
        if keep[idx] && !resident[idx] && ids[idx] >= 0 {
            let e = ids[idx] as usize;
            if e < NUM_ROUTED_EXPERTS {
                fetched_cold[e >> 6] |= 1u64 << (e & 63);
            }
        }
    }
    for idx in 0..n {
        if !keep[idx] && ids[idx] >= 0 {
            let e = ids[idx] as usize;
            if e < NUM_ROUTED_EXPERTS && ((fetched_cold[e >> 6] >> (e & 63)) & 1) != 0 {
                keep[idx] = true;
            }
        }
    }

    // Pass 3: exact renormalization to routed_scaling_factor.
    let mut total_dropped = 0usize;
    for tok in 0..m_rows {
        let base = tok * top_k;
        let mut kept_sum = 0.0f32;
        let mut dropped_tok = 0usize;
        for r in 0..top_k {
            let idx = base + r;
            if keep[idx] {
                kept_sum += weights[idx];
            } else if ids[idx] >= 0 {
                dropped_tok += 1;
                ids[idx] = -1;
                weights[idx] = 0.0;
            }
        }
        if dropped_tok > 0 && kept_sum > 0.0 {
            let scale = routed_scaling_factor / kept_sum;
            for r in 0..top_k {
                let idx = base + r;
                if keep[idx] {
                    weights[idx] *= scale;
                }
            }
            total_dropped += dropped_tok;
        }
    }
    total_dropped
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLoc {
    /// Resident in VRAM pool at `slot` (and may also be mirrored in RAM).
    Vram { vram_slot: u32, ram_slot: Option<u32> },
    /// Resident in pinned DDR5 RAM pool at `ram_slot`.
    Ram(u32),
    /// Cold on NVMe `.rpk` file.
    NvmeOnly,
}

#[derive(Debug, Clone)]
pub struct LatentMoeStoreConfig {
    pub rpk_path: PathBuf,
    pub ram_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub io_queue_depth: u32,
}

impl LatentMoeStoreConfig {
    pub fn safe_defaults(rpk_path: impl Into<PathBuf>) -> Result<Self> {
        let avail = cuda::mem_available_bytes()
            .map_err(|e| ModelError::Invalid(format!("mem_available_bytes failed: {e}")))?;
        // Reserve MIN_AVAILABLE_RAM (4 GiB) + 2.0 GiB headroom so even after 100% of
        // demand-faulted cuMemHostAlloc pinned pages are touched during prefill/decode,
        // MemAvailable stays safely >= 5.0 GiB on 32 GiB desktop hosts while unlocking
        // ~12-14 GiB (~4,200-4,600 expert slots = 22% of all 20,480 experts!).
        let ram_room = avail
            .saturating_sub(cuda::MIN_AVAILABLE_RAM as u64)
            .saturating_sub(2048 << 20);
        let ram_cap = if avail <= (24u64 << 30) {
            13u64 << 30
        } else {
            48u64 << 30
        };
        let ram_budget = ram_room.min(ram_cap);
        let vram_budget = match cuda::mem_get_info() {
            Ok((free, _)) => (free as u64)
                .saturating_sub(cuda::MIN_FREE_VRAM as u64)
                // Reserve 304 MiB above MIN_FREE_VRAM so 32K layer-major super-chunked prefill
                // fits in ONE single sequential NVMe pass while keeping VRAM free >= 1.0 GiB!
                .saturating_sub(304 << 20),
            Err(_) => 0,
        };
        Ok(LatentMoeStoreConfig {
            rpk_path: rpk_path.into(),
            ram_budget_bytes: ram_budget,
            vram_budget_bytes: vram_budget,
            io_queue_depth: 64,
        })
    }
}

/// Number of pinned RAM slots reserved as a dedicated prefill streaming ring
/// (when `ram_slots >= 240`) so `io_uring` stays saturated at QD=64 even while
/// 16 slots sit in double-buffered PCIe H2D, and bulk prefill never thrashes
/// the Zipfian decode RAM cache!
pub const PREFILL_RING_SLOTS: usize = 80;

/// 3-tier Zipfian LFU-LRU VRAM + Pinned DDR5 + `io_uring` `O_DIRECT` NVMe store
/// for Nemotron-3.5 LatentMoE.
pub struct LatentMoeStore {
    // Drop `uring` BEFORE `ram_arena` so registered buffers are released first!
    uring: IoUringFile,
    header: RpkHeader,
    raw_to_pack_layer: HashMap<u32, usize>,
    scalars: Vec<ExpertScalars>,
    ram_arena: PinnedBuf,
    ram_slots: usize,
    /// Persistent Zipfian cache RAM slots `[0 .. cache_ram_slots)`.
    /// Dedicated prefill streaming ring occupies `[cache_ram_slots .. ram_slots)`.
    cache_ram_slots: usize,
    vram_pool: Option<DeviceBuf>,
    vram_slots: usize,
    /// Per-expert residence indexed by `pack_layer * 512 + expert_id`.
    locs: Vec<ExpertLoc>,
    /// Per-expert Zipfian frequency counter (decayed periodically).
    freq: Vec<u16>,
    /// Owner eid (`Some(eid)`) occupying each RAM slot.
    ram_owner: Vec<Option<usize>>,
    /// Per-layer count of resident RAM slots (for balanced Zipfian admission across all 40 layers).
    layer_ram_count: Vec<u16>,
    /// True iff `ram_arena[s]` currently belongs to the `PREFILL_RING_SLOTS` streaming ring
    /// (invariant: `sum(is_ring) == ram_slots - cache_ram_slots`, and `ram_owner[s].is_none()`
    /// for every ring slot). Enables **0-byte `O(1)` ring <-> cache swap** during prefill!
    is_ring: Vec<bool>,
    /// Owner eid (`Some(eid)`) occupying each VRAM slot.
    vram_owner: Vec<Option<usize>>,
    /// Last access tick per RAM/VRAM slot for LFU-LRU eviction.
    ram_last_use: Vec<u64>,
    vram_last_use: Vec<u64>,
    tick: u64,
    ram_clock: usize,
    vram_clock: usize,
    /// Number of currently in-flight `io_uring` reads.
    in_flight_nvme: usize,
}

impl LatentMoeStore {
    pub fn open(cfg: LatentMoeStoreConfig) -> Result<Self> {
        let mut f = File::open(&cfg.rpk_path)?;
        let header = RpkHeader::read_from(&mut f)?;
        if header.model_family != NEMOTRON35_RPK2_FAMILY {
            return Err(ModelError::Invalid(format!(
                "unexpected RPK2 model_family {} (expected {})",
                header.model_family, NEMOTRON35_RPK2_FAMILY
            )));
        }
        if header.record_sizes[0] as usize != EXPERT_RECORD_BYTES {
            return Err(ModelError::Invalid(format!(
                "unexpected RPK2 record size {} (expected {})",
                header.record_sizes[0], EXPERT_RECORD_BYTES
            )));
        }
        let scalars = read_scales_sidecar(scales_sidecar_path(&cfg.rpk_path))?;
        let total_experts = header.layers.len() * NUM_ROUTED_EXPERTS;
        if scalars.len() != total_experts {
            return Err(ModelError::Invalid(format!(
                "scales sidecar count {} != {}",
                scalars.len(),
                total_experts
            )));
        }

        let mut raw_to_pack_layer = HashMap::with_capacity(header.layers.len());
        for (idx, l) in header.layers.iter().enumerate() {
            raw_to_pack_layer.insert(l.raw_layer_idx, idx);
        }

        let ram_slots = ((cfg.ram_budget_bytes as usize) / EXPERT_RECORD_BYTES)
            .clamp(1, total_experts);
        let cache_ram_slots = if ram_slots >= PREFILL_RING_SLOTS * 3 {
            ram_slots - PREFILL_RING_SLOTS
        } else {
            ram_slots
        };
        let ram_bytes = ram_slots * EXPERT_RECORD_BYTES;
        cuda::check_ram_floor(ram_bytes)
            .map_err(|e| ModelError::Invalid(format!("RAM floor check failed: {e}")))?;
        let ram_arena = PinnedBuf::alloc(ram_bytes)
            .map_err(|e| ModelError::Invalid(format!("PinnedBuf alloc failed: {e}")))?;

        let vram_slots = ((cfg.vram_budget_bytes as usize) / EXPERT_RECORD_BYTES).min(total_experts);
        let vram_pool = if vram_slots > 0 {
            let vbytes = vram_slots * EXPERT_RECORD_BYTES;
            cuda::check_vram_floor(vbytes)
                .map_err(|e| ModelError::Invalid(format!("VRAM floor check failed: {e}")))?;
            Some(
                DeviceBuf::alloc(vbytes)
                    .map_err(|e| ModelError::Invalid(format!("DeviceBuf alloc failed: {e}")))?,
            )
        } else {
            None
        };

        let mut uring = IoUringFile::open_direct(&cfg.rpk_path, cfg.io_queue_depth.clamp(1, 128))
            .map_err(|e| ModelError::Invalid(format!("IoUringFile open failed: {e}")))?;
        let mut addrs = Vec::with_capacity(ram_slots);
        let mut lens = Vec::with_capacity(ram_slots);
        for s in 0..ram_slots {
            addrs.push(unsafe { ram_arena.as_ptr().add(s * EXPERT_RECORD_BYTES) });
            lens.push(EXPERT_RECORD_BYTES);
        }
        let _ = uring
            .register_buffers_or_fallback(&addrs, &lens)
            .map_err(|e| ModelError::Invalid(format!("io_uring register failed: {e}")))?;

        let n_layers = header.layers.len();
        let mut is_ring = vec![false; ram_slots];
        if cache_ram_slots < ram_slots {
            for flag in &mut is_ring[cache_ram_slots..ram_slots] {
                *flag = true;
            }
        }
        Ok(LatentMoeStore {
            uring,
            header,
            raw_to_pack_layer,
            scalars,
            ram_arena,
            ram_slots,
            cache_ram_slots,
            vram_pool,
            vram_slots,
            locs: vec![ExpertLoc::NvmeOnly; total_experts],
            freq: vec![0u16; total_experts],
            ram_owner: vec![None; ram_slots],
            layer_ram_count: vec![0u16; n_layers],
            is_ring,
            vram_owner: vec![None; vram_slots],
            ram_last_use: vec![0; ram_slots],
            vram_last_use: vec![0; vram_slots],
            tick: 1,
            ram_clock: 0,
            vram_clock: 0,
            in_flight_nvme: 0,
        })
    }

    pub fn header(&self) -> &RpkHeader {
        &self.header
    }

    pub fn pack_layer_idx(&self, raw_layer_idx: u32) -> Option<usize> {
        self.raw_to_pack_layer.get(&raw_layer_idx).copied()
    }

    pub fn vram_pool_ptr(&self) -> u64 {
        self.vram_pool.as_ref().map_or(0, DeviceBuf::ptr)
    }

    pub fn vram_slots(&self) -> usize {
        self.vram_slots
    }

    pub fn ram_slots(&self) -> usize {
        self.ram_slots
    }

    pub fn cache_ram_slots(&self) -> usize {
        self.cache_ram_slots
    }

    pub fn prefill_ring_slots(&self) -> Vec<u32> {
        if self.cache_ram_slots < self.ram_slots {
            self.is_ring
                .iter()
                .enumerate()
                .filter_map(|(s, &r)| r.then_some(s as u32))
                .collect()
        } else {
            (0..self.ram_slots as u32).collect()
        }
    }

    pub fn io_queue_depth(&self) -> usize {
        self.uring.entries() as usize
    }

    pub fn in_flight_nvme(&self) -> usize {
        self.in_flight_nvme
    }

    #[inline]
    pub fn eid(pack_layer: usize, expert: usize) -> usize {
        pack_layer * NUM_ROUTED_EXPERTS + expert
    }

    #[inline]
    pub fn scalars(&self, pack_layer: usize, expert: usize) -> ExpertScalars {
        self.scalars[Self::eid(pack_layer, expert)]
    }

    #[inline]
    pub fn location(&self, pack_layer: usize, expert: usize) -> ExpertLoc {
        self.locs[Self::eid(pack_layer, expert)]
    }

    #[inline]
    pub fn is_resident(&self, pack_layer: usize, expert: usize) -> bool {
        !matches!(self.locs[Self::eid(pack_layer, expert)], ExpertLoc::NvmeOnly)
    }

    #[inline]
    pub fn bump_freq(&mut self, pack_layer: usize, expert: usize, delta: u16) -> u16 {
        let eid = Self::eid(pack_layer, expert);
        let nf = self.freq[eid].saturating_add(delta);
        self.freq[eid] = nf;
        if nf >= 16_384 {
            for f in &mut self.freq {
                *f >>= 1;
            }
            self.freq[eid]
        } else {
            nf
        }
    }

    pub fn expert_file_offset(&self, pack_layer: usize, expert: usize) -> u64 {
        let entry = &self.header.layers[pack_layer];
        entry.data_offset + (expert as u64) * (EXPERT_RECORD_BYTES as u64)
    }

    pub fn ram_slot_slice(&self, slot: u32) -> &[u8] {
        let off = (slot as usize) * EXPERT_RECORD_BYTES;
        &self.ram_arena.as_slice()[off..off + EXPERT_RECORD_BYTES]
    }

    /// Read-only view of the pinned RAM arena (`[ram_slots * EXPERT_RECORD_BYTES]`)
    /// for parallel read-only CPU expert execution across worker threads.
    pub fn ram_arena_slice(&self) -> &[u8] {
        self.ram_arena.as_slice()
    }

    /// Read-only view of the 16-byte scalar side-table (`[num_layers * 512]`).
    pub fn scalars_slice(&self) -> &[ExpertScalars] {
        &self.scalars
    }

    /// Allocate a persistent Zipfian LFU-LRU cache slot (never picks a streaming ring slot).
    fn alloc_ram_slot(&mut self, protect: &[u32]) -> u32 {
        let total = self.ram_slots.max(1);
        for _ in 0..total {
            let s = self.ram_clock % total;
            self.ram_clock = (s + 1) % total;
            if !self.is_ring[s] && self.ram_owner[s].is_none() {
                return s as u32;
            }
        }
        // Zipfian LFU-LRU eviction: pick minimum (freq, last_use) unprotected non-ring slot.
        let mut best_s = usize::MAX;
        let mut best_key = (u16::MAX, u64::MAX);
        for s in 0..total {
            if self.is_ring[s] || protect.contains(&(s as u32)) {
                continue;
            }
            let f = self.ram_owner[s].map_or(0u16, |eid| self.freq[eid]);
            let key = (f, self.ram_last_use[s]);
            if key < best_key {
                best_key = key;
                best_s = s;
            }
        }
        if best_s == usize::MAX {
            best_s = (0..total).find(|&s| !self.is_ring[s]).unwrap_or(0);
        }
        if let Some(old_eid) = self.ram_owner[best_s].take() {
            let old_layer = old_eid / NUM_ROUTED_EXPERTS;
            self.layer_ram_count[old_layer] = self.layer_ram_count[old_layer].saturating_sub(1);
            self.locs[old_eid] = match self.locs[old_eid] {
                ExpertLoc::Vram { vram_slot, .. } => ExpertLoc::Vram {
                    vram_slot,
                    ram_slot: None,
                },
                ExpertLoc::Ram(_) | ExpertLoc::NvmeOnly => ExpertLoc::NvmeOnly,
            };
        }
        best_s as u32
    }

    /// Allocate a VRAM slot using frequency-gated Zipfian LFU-LRU with 2× hysteresis.
    /// Returns `None` if `incoming_freq` does not beat the coldest unprotected victim.
    fn alloc_vram_slot_lfu(&mut self, incoming_freq: u16, protect: &[u32]) -> Option<u32> {
        if self.vram_slots == 0 {
            return None;
        }
        for _ in 0..self.vram_slots {
            let s = self.vram_clock % self.vram_slots;
            self.vram_clock = (s + 1) % self.vram_slots;
            if self.vram_owner[s].is_none() {
                return Some(s as u32);
            }
        }
        let mut best_s = usize::MAX;
        let mut best_key = (u16::MAX, u64::MAX);
        for s in 0..self.vram_slots {
            if protect.contains(&(s as u32)) {
                continue;
            }
            let f = self.vram_owner[s].map_or(0u16, |eid| self.freq[eid]);
            let key = (f, self.vram_last_use[s]);
            if key < best_key {
                best_key = key;
                best_s = s;
            }
        }
        if best_s == usize::MAX {
            return None;
        }
        // Require 2x frequency hysteresis before evicting an existing hot VRAM expert!
        if incoming_freq < best_key.0.saturating_mul(2).max(2) {
            return None;
        }
        if let Some(old_eid) = self.vram_owner[best_s].take() {
            self.locs[old_eid] = match self.locs[old_eid] {
                ExpertLoc::Vram {
                    ram_slot: Some(rs), ..
                } => ExpertLoc::Ram(rs),
                _ => ExpertLoc::NvmeOnly,
            };
        }
        Some(best_s as u32)
    }

    /// Submit one async `io_uring` `O_DIRECT` read into an explicit pinned `slot`
    /// (used by overlapped prefill streaming ring and overlapped decode).
    /// Encodes `user_data = ((pack_layer as u64) << 48) | ((expert as u64) << 32) | (slot as u64)`.
    pub fn submit_nvme_read_into_slot(
        &mut self,
        pack_layer: usize,
        expert: usize,
        slot: u32,
        publish_to_cache: bool,
    ) -> Result<()> {
        let off = self.expert_file_offset(pack_layer, expert);
        let flag = u64::from(publish_to_cache) << 63;
        let ud = flag
            | ((pack_layer as u64 & 0x7fff) << 48)
            | ((expert as u64 & 0xffff) << 32)
            | (slot as u64);
        let req = ReadReq {
            offset: off,
            len: EXPERT_RECORD_BYTES as u32,
            dst_buf_idx: slot,
            user_data: ud,
        };
        loop {
            let n = self
                .uring
                .submit_reads(std::slice::from_ref(&req))
                .map_err(|e| ModelError::Invalid(format!("io_uring submit failed: {e}")))?;
            if n == 1 {
                self.in_flight_nvme += 1;
                return Ok(());
            }
            // SQ full -> drain one completion first.
            let _ = self.wait_nvme_one()?;
        }
    }

    /// Wait for one in-flight `io_uring` CQE, updating residency if `publish_to_cache` was set.
    /// Returns `(pack_layer, expert, ram_slot)`.
    pub fn wait_nvme_one(&mut self) -> Result<(usize, usize, u32)> {
        let (ud, res) = self
            .uring
            .wait_cqe()
            .map_err(|e| ModelError::Invalid(format!("io_uring wait failed: {e}")))?;
        self.in_flight_nvme = self.in_flight_nvme.saturating_sub(1);
        if res != EXPERT_RECORD_BYTES as i32 {
            return Err(ModelError::Invalid(format!(
                "io_uring short/err read {res} for ud={ud:#x}"
            )));
        }
        let publish = (ud >> 63) != 0;
        let pack_layer = ((ud >> 48) & 0x7fff) as usize;
        let expert = ((ud >> 32) & 0xffff) as usize;
        let slot = (ud & 0xffff_ffff) as u32;
        if publish {
            let eid = Self::eid(pack_layer, expert);
            if let Some(prev_eid) = self.ram_owner[slot as usize].replace(eid) {
                let pl = prev_eid / NUM_ROUTED_EXPERTS;
                self.layer_ram_count[pl] = self.layer_ram_count[pl].saturating_sub(1);
            }
            self.layer_ram_count[pack_layer] = self.layer_ram_count[pack_layer].saturating_add(1);
            self.ram_last_use[slot as usize] = self.tick;
            self.locs[eid] = match self.locs[eid] {
                ExpertLoc::Vram { vram_slot, .. } => ExpertLoc::Vram {
                    vram_slot,
                    ram_slot: Some(slot),
                },
                _ => ExpertLoc::Ram(slot),
            };
        }
        Ok((pack_layer, expert, slot))
    }

    /// Drain all currently in-flight `io_uring` completions cleanly.
    pub fn drain_all_nvme(&mut self) -> Result<()> {
        while self.in_flight_nvme > 0 {
            let _ = self.wait_nvme_one()?;
        }
        Ok(())
    }

    /// Reserve persistent Zipfian RAM slots for a decode batch of `NvmeOnly` experts and
    /// immediately submit async `io_uring` reads WITHOUT waiting (allowing GPU VRAM hits +
    /// GPU PCIe RAM hits + CPU workers to run concurrently while NVMe fetches!).
    /// Returns `(expert_id, reserved_ram_slot)` for every submitted NVMe read.
    pub fn start_decode_nvme_reads(
        &mut self,
        pack_layer: usize,
        experts: &[usize],
    ) -> Result<SmallVec<[(usize, u32); 32]>> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;

        let mut protect_ram = SmallVec::<[u32; 96]>::new();
        let mut submitted = SmallVec::<[(usize, u32); 32]>::new();

        for &e in experts {
            let _ = self.bump_freq(pack_layer, e, 1);
            let eid = Self::eid(pack_layer, e);
            match self.locs[eid] {
                ExpertLoc::Vram {
                    vram_slot,
                    ram_slot,
                } => {
                    self.vram_last_use[vram_slot as usize] = now;
                    if let Some(rs) = ram_slot {
                        self.ram_last_use[rs as usize] = now;
                        protect_ram.push(rs);
                    }
                }
                ExpertLoc::Ram(rs) => {
                    self.ram_last_use[rs as usize] = now;
                    protect_ram.push(rs);
                }
                ExpertLoc::NvmeOnly => {
                    if submitted.iter().any(|&(ee, _)| ee == e) {
                        continue;
                    }
                    let slot = self.alloc_ram_slot(&protect_ram);
                    protect_ram.push(slot);
                    self.ram_owner[slot as usize] = Some(eid);
                    self.layer_ram_count[pack_layer] =
                        self.layer_ram_count[pack_layer].saturating_add(1);
                    self.ram_last_use[slot as usize] = now;
                    self.submit_nvme_read_into_slot(pack_layer, e, slot, true)?;
                    submitted.push((e, slot));
                }
            }
        }
        Ok(submitted)
    }

    /// Zero-copy `O(1)` admission of a prefill-streamed expert into the persistent
    /// Zipfian RAM cache by swapping slot indices — **0 bytes copied!**
    /// Enforces a balanced per-layer quota (`cache_ram_slots / n_layers`) so ALL 40
    /// MoE layers keep hot experts resident uniformly instead of L0..L8 starving L9..L39.
    ///
    /// Returns `Some(freed_victim_slot)` if `ring_slot` was promoted into the cache
    /// (`freed_victim_slot` is safe to push straight back into `free_ring` immediately!),
    /// or `None` if `ring_slot` stays in the ring (return `ring_slot` after H2D finishes).
    pub fn admit_prefill_zero_copy(
        &mut self,
        pack_layer: usize,
        expert: usize,
        ring_slot: u32,
        hit_count: u16,
        min_hits_to_admit: u16,
    ) -> Option<u32> {
        let eid = Self::eid(pack_layer, expert);
        let f = self.bump_freq(pack_layer, expert, hit_count.min(64));
        if self.cache_ram_slots == self.ram_slots || !self.is_ring[ring_slot as usize] {
            return None;
        }
        if !matches!(self.locs[eid], ExpertLoc::NvmeOnly) || hit_count < min_hits_to_admit {
            return None;
        }
        let n_layers = self.header.layers.len().max(1);
        let layer_quota = (self.cache_ram_slots / n_layers).max(8) as u16;
        if self.layer_ram_count[pack_layer] >= layer_quota {
            return None;
        }

        let total = self.ram_slots;
        let mut victim: Option<usize> = None;
        for _ in 0..total.min(128) {
            let s = self.ram_clock % total;
            self.ram_clock = (s + 1) % total;
            if !self.is_ring[s] && self.ram_owner[s].is_none() {
                victim = Some(s);
                break;
            }
        }
        if victim.is_none() && f >= 4 {
            let mut best_s = usize::MAX;
            let mut best_f = f;
            for step in 0..64 {
                let s = (self.ram_clock + step * 131) % total;
                if self.is_ring[s] {
                    continue;
                }
                let vf = self.ram_owner[s].map_or(0, |oe| self.freq[oe]);
                let vl = self.ram_owner[s].map_or(0, |oe| oe / NUM_ROUTED_EXPERTS);
                // Prefer evicting an over-quota layer or a strictly colder slot.
                let over_quota = self.layer_ram_count[vl] > layer_quota;
                if over_quota || vf < best_f {
                    best_f = vf;
                    best_s = s;
                    if over_quota && vf <= f {
                        break;
                    }
                }
            }
            if best_s != usize::MAX {
                victim = Some(best_s);
            }
        }
        let vs = victim?;
        if let Some(old_eid) = self.ram_owner[vs].take() {
            let old_l = old_eid / NUM_ROUTED_EXPERTS;
            self.layer_ram_count[old_l] = self.layer_ram_count[old_l].saturating_sub(1);
            self.locs[old_eid] = match self.locs[old_eid] {
                ExpertLoc::Vram { vram_slot, .. } => ExpertLoc::Vram {
                    vram_slot,
                    ram_slot: None,
                },
                _ => ExpertLoc::NvmeOnly,
            };
        }
        // O(1) ownership swap: ring_slot becomes a persistent cache slot (stays untouched until H2D ends),
        // and victim becomes a free ring slot (not currently in DMA -> immediately reusable by io_uring!).
        let rs = ring_slot as usize;
        self.is_ring[rs] = false;
        self.ram_owner[rs] = Some(eid);
        self.ram_last_use[rs] = self.tick;
        self.layer_ram_count[pack_layer] = self.layer_ram_count[pack_layer].saturating_add(1);
        self.locs[eid] = match self.locs[eid] {
            ExpertLoc::Vram { vram_slot, .. } => ExpertLoc::Vram {
                vram_slot,
                ram_slot: Some(ring_slot),
            },
            _ => ExpertLoc::Ram(ring_slot),
        };
        self.is_ring[vs] = true;
        Some(vs as u32)
    }

    /// Ensure all `experts` in `pack_layer` that are not already VRAM-resident are
    /// loaded into pinned DDR5 RAM via batched `io_uring` `O_DIRECT` reads.
    /// Returns the list of `(expert_id, ExpertLoc)` after completion.
    pub fn ensure_resident_batch(
        &mut self,
        pack_layer: usize,
        experts: &[usize],
    ) -> Result<SmallVec<[(usize, ExpertLoc); 32]>> {
        let _ = self.start_decode_nvme_reads(pack_layer, experts)?;
        self.drain_all_nvme()?;
        let mut out = SmallVec::with_capacity(experts.len());
        for &e in experts {
            out.push((e, self.locs[Self::eid(pack_layer, e)]));
        }
        Ok(out)
    }

    /// Frequency-gated Zipfian promotion of a hot RAM-resident expert into a VRAM pool slot
    /// via async H2D DMA on `dma_stream`.
    pub fn promote_ram_to_vram(
        &mut self,
        pack_layer: usize,
        expert: usize,
        protect_vram: &[u32],
        dma_stream: &Stream,
    ) -> Result<Option<u32>> {
        let eid = Self::eid(pack_layer, expert);
        let inc_freq = self.freq[eid];
        match self.locs[eid] {
            ExpertLoc::Vram { vram_slot, .. } => Ok(Some(vram_slot)),
            ExpertLoc::Ram(ram_slot) => {
                let Some(vslot) = self.alloc_vram_slot_lfu(inc_freq, protect_vram) else {
                    return Ok(None);
                };
                let vbase = self.vram_pool_ptr();
                let dst = vbase + (vslot as u64) * (EXPERT_RECORD_BYTES as u64);
                let src = self.ram_slot_slice(ram_slot);
                cuda::memcpy_h2d_async(dst, src.as_ptr(), src.len(), Some(dma_stream))
                    .map_err(|e| ModelError::Invalid(format!("H2D promote failed: {e}")))?;
                self.vram_owner[vslot as usize] = Some(eid);
                self.vram_last_use[vslot as usize] = self.tick;
                self.locs[eid] = ExpertLoc::Vram {
                    vram_slot: vslot,
                    ram_slot: Some(ram_slot),
                };
                Ok(Some(vslot))
            }
            ExpertLoc::NvmeOnly => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn expert_record_is_exact_zero_pad_4k_aligned() {
        assert_eq!(UP_CODES_BYTES, 1_376_256);
        assert_eq!(UP_SCALES_BYTES, 172_032);
        assert_eq!(DOWN_CODES_BYTES, 1_376_256);
        assert_eq!(DOWN_SCALES_BYTES, 172_032);
        assert_eq!(EXPERT_RECORD_BYTES, 3_096_576);
        assert_eq!(EXPERT_RECORD_BYTES % 4096, 0);
        assert_eq!(EXPERT_RECORD_PAGES, 756);
        assert_eq!(std::mem::size_of::<ExpertScalars>(), 16);
        // 40 backbone + 1 MTP L1 = 41 layers -> header fits in single 4096 B page.
        assert_eq!(RpkHeader::aligned_header_bytes(41), 4096);
        // Exact total bytes: 40*512 = 63,417,876,480 B (~59.063 GiB), 41*512 = 65,003,323,392 B (~60.539 GiB).
        assert_eq!(40u64 * 512 * EXPERT_RECORD_BYTES as u64, 63_417_876_480);
        assert_eq!(41u64 * 512 * EXPERT_RECORD_BYTES as u64, 65_003_323_392);
    }

    #[test]
    fn rpk2_and_scales_sidecar_roundtrip() {
        let dir = std::env::temp_dir().join(format!("n35_rpk_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rpk_path = dir.join("test.rpk");

        let mut record_sizes = [0u32; 8];
        record_sizes[0] = EXPERT_RECORD_BYTES as u32;
        let hdr_bytes = RpkHeader::aligned_header_bytes(41) as u32;
        let mut layers = Vec::with_capacity(41);
        let mut off = hdr_bytes as u64;
        for i in 0..41u32 {
            layers.push(RpkLayerEntry {
                raw_layer_idx: if i < 40 { i * 2 + 1 } else { MTP_MOE_RAW_LAYER_IDX },
                num_items: 512,
                class_id: 0,
                format: RecordFormat::Nvfp4Relu2LatentMoe,
                data_offset: off,
                record_bytes: EXPERT_RECORD_BYTES as u32,
                flags: u32::from(i == 40),
                meta: [LATENT_DIM as u64, MOE_INTERMEDIATE as u64],
            });
            assert_eq!(off % 4096, 0);
            off += 512 * EXPERT_RECORD_BYTES as u64;
        }
        let hdr = RpkHeader {
            model_family: NEMOTRON35_RPK2_FAMILY,
            num_classes: 1,
            record_sizes,
            header_bytes: hdr_bytes,
            fingerprint: [0xA5; 32],
            layers,
        };
        let encoded = hdr.encode().unwrap();
        assert_eq!(encoded.len(), 4096);
        let decoded = RpkHeader::read_from(&mut Cursor::new(&encoded)).unwrap();
        assert_eq!(decoded, hdr);

        // Record pack + scales sidecar roundtrip
        let up_c = vec![0x21u8; UP_CODES_BYTES];
        let up_s = vec![0x38u8; UP_SCALES_BYTES];
        let dn_c = vec![0x13u8; DOWN_CODES_BYTES];
        let dn_s = vec![0x38u8; DOWN_SCALES_BYTES];
        let mut rec = vec![0u8; EXPERT_RECORD_BYTES];
        pack_single_expert_record(&up_c, &up_s, &dn_c, &dn_s, &mut rec).unwrap();
        assert_eq!(&rec[UP_CODES_OFFSET..UP_SCALES_OFFSET], &up_c[..]);
        assert_eq!(&rec[DOWN_SCALES_OFFSET..EXPERT_RECORD_BYTES], &dn_s[..]);

        let sc_path = scales_sidecar_path(&rpk_path);
        let sc = vec![
            ExpertScalars {
                up_weight_scale_2: 0.25,
                up_input_scale: 0.5,
                down_weight_scale_2: 0.125,
                down_input_scale: 0.75,
            },
            ExpertScalars {
                up_weight_scale_2: 1.5,
                up_input_scale: 2.0,
                down_weight_scale_2: 0.5,
                down_input_scale: 0.25,
            },
        ];
        write_scales_sidecar(&sc_path, &sc).unwrap();
        let sc_back = read_scales_sidecar(&sc_path).unwrap();
        assert_eq!(sc_back, sc);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn router_sigmoid_bias_unbiased_renorm_and_dynamic_topk() {
        let mut logits = vec![-6.0f32; 512];
        let mut bias = vec![0.0f32; 512];
        // Give expert 10 a large bias boost so it is selected first, even though expert 20 has higher raw sigmoid.
        logits[10] = 0.0; // sig = 0.5
        bias[10] = 5.0; // biased = 5.5
        logits[20] = 2.0; // sig ~ 0.8808
        bias[20] = 1.0; // biased ~ 1.8808
        for i in 0..20 {
            logits[100 + i] = -1.0 - (i as f32) * 0.1;
        }

        // Fixed top-22
        let (ids, weights, active) =
            route_latent_moe_cpu(&logits, &bias, 22, DynamicTopKConfig::default(), 5.0);
        assert_eq!(active, 22);
        assert_eq!(ids[0], 10, "selection uses sigmoid + bias");
        assert_eq!(ids[1], 20);
        // Unbiased weight of expert 20 must exceed expert 10 despite bias!
        assert!(weights[1] > weights[0], "renorm must use unbiased sigmoid");
        let wsum: f32 = weights.iter().sum();
        assert!(
            (wsum - 5.0).abs() < 1e-4,
            "weights must sum to routed_scaling_factor=5.0, got {wsum}"
        );

        // Dynamic top-k (min_k = 4, mass_threshold = 0.75) should prune low-mass tail
        let (d_ids, d_weights, d_active) = route_latent_moe_cpu(
            &logits,
            &bias,
            22,
            DynamicTopKConfig::enabled(4, 0.75),
            5.0,
        );
        assert!((4..22).contains(&d_active), "expected pruning, got {d_active}");
        for r in d_active..22 {
            assert_eq!(d_ids[r], -1);
            assert_eq!(d_weights[r], 0.0);
        }
        let d_sum: f32 = d_weights.iter().sum();
        assert!(
            (d_sum - 5.0).abs() < 1e-4,
            "dynamic-topk kept weights must still sum to 5.0, got {d_sum}"
        );
    }

    #[test]
    fn cpu_vex_avx2_latent_expert_relu2_matches_scalar_reference() {
        use nemochonk_store::nvfp4_cpu::nvfp4_matmul_f32_scalar;

        let m = 3usize;
        let mut x = vec![0.0f32; m * LATENT_DIM];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 17) % 29) as f32 - 14.0) * 0.0625;
        }
        let mut rec = vec![0u8; EXPERT_RECORD_BYTES];
        for (i, b) in rec[UP_CODES_OFFSET..UP_SCALES_OFFSET].iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }
        for (i, b) in rec[UP_SCALES_OFFSET..DOWN_CODES_OFFSET].iter_mut().enumerate() {
            *b = ((i * 19 + 3) % 0x40 + 0x20) as u8; // valid finite positive E4M3
        }
        for (i, b) in rec[DOWN_CODES_OFFSET..DOWN_SCALES_OFFSET].iter_mut().enumerate() {
            *b = ((i * 41 + 11) & 0xFF) as u8;
        }
        for (i, b) in rec[DOWN_SCALES_OFFSET..EXPERT_RECORD_BYTES].iter_mut().enumerate() {
            *b = ((i * 23 + 9) % 0x40 + 0x20) as u8;
        }

        let sc = ExpertScalars {
            up_weight_scale_2: 0.015625,
            up_input_scale: 1.0,
            down_weight_scale_2: 0.03125,
            down_input_scale: 1.0,
        };
        let rw = [0.4f32, 0.7f32, 1.1f32];

        let mut fast_acc = vec![0.0f32; m * LATENT_DIM];
        execute_latent_expert_cpu_f32(&x, &rec, sc, &rw, m, &mut fast_acc);

        // Independent scalar reference
        let mut ref_inter = vec![0.0f32; m * MOE_INTERMEDIATE];
        nvfp4_matmul_f32_scalar(
            &x,
            &rec[UP_CODES_OFFSET..UP_SCALES_OFFSET],
            &rec[UP_SCALES_OFFSET..DOWN_CODES_OFFSET],
            sc.up_weight_scale_2,
            m,
            MOE_INTERMEDIATE,
            LATENT_DIM,
            &mut ref_inter,
        );
        for v in &mut ref_inter {
            *v = if *v > 0.0 { *v * *v } else { 0.0 };
        }
        let mut ref_out = vec![0.0f32; m * LATENT_DIM];
        nvfp4_matmul_f32_scalar(
            &ref_inter,
            &rec[DOWN_CODES_OFFSET..DOWN_SCALES_OFFSET],
            &rec[DOWN_SCALES_OFFSET..EXPERT_RECORD_BYTES],
            sc.down_weight_scale_2,
            m,
            LATENT_DIM,
            MOE_INTERMEDIATE,
            &mut ref_out,
        );
        for tok in 0..m {
            for d in 0..LATENT_DIM {
                let expected = ref_out[tok * LATENT_DIM + d] * rw[tok];
                let got = fast_acc[tok * LATENT_DIM + d];
                let tol = 1e-3 * expected.abs().max(1.0);
                assert!(
                    (got - expected).abs() <= tol,
                    "tok={tok} d={d}: got={got} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn nvme_aware_dynamic_topk_keeps_resident_and_piggybacks_cold() {
        let mut ids = vec![
            0, 1, 2, 3, 4, 5, 6, 7,
            10, 11, 7, 12, 13, 14, 15, 16,
        ];
        let mut weights = vec![
            1.2, 1.0, 0.8, 0.7, 0.5, 0.4, 0.25, 0.15,
            1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.2,
        ];
        let cfg = DynamicTopKConfig::enabled(4, 0.85);
        let dropped = apply_nvme_aware_dynamic_topk(2, 8, &mut ids, &mut weights, cfg, 5.0, |e| {
            e == 5 || e == 6
        });
        assert!(dropped > 0);
        assert_eq!(ids[5], 5);
        assert_eq!(ids[6], 6);
        assert_eq!(ids[7], 7);
        assert_eq!(ids[0], 0);
        assert_eq!(ids[1], 1);
        assert_eq!(ids[8], 10);
        assert_eq!(ids[9], 11);
        assert_eq!(ids[14], -1);
        assert_eq!(ids[15], -1);
        let sum0: f32 = weights[0..8].iter().sum();
        let sum1: f32 = weights[8..16].iter().sum();
        assert!((sum0 - 5.0).abs() < 1e-4, "tok0 sum={sum0}");
        assert!((sum1 - 5.0).abs() < 1e-4, "tok1 sum={sum1}");
    }
}
