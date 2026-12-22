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
    assert_eq!(record.len(), EXPERT_RECORD_BYTES);
    assert_eq!(x_latent_f32.len(), m_rows * LATENT_DIM);
    assert_eq!(route_weights.len(), m_rows);
    assert_eq!(accum_f32.len(), m_rows * LATENT_DIM);

    let up_codes = &record[UP_CODES_OFFSET..UP_CODES_OFFSET + UP_CODES_BYTES];
    let up_scales = &record[UP_SCALES_OFFSET..UP_SCALES_OFFSET + UP_SCALES_BYTES];
    let down_codes = &record[DOWN_CODES_OFFSET..DOWN_CODES_OFFSET + DOWN_CODES_BYTES];
    let down_scales = &record[DOWN_SCALES_OFFSET..DOWN_SCALES_OFFSET + DOWN_SCALES_BYTES];

    let mut inter = vec![0.0f32; m_rows * MOE_INTERMEDIATE];
    nvfp4_matmul_f32(
        x_latent_f32,
        up_codes,
        up_scales,
        scalars.up_weight_scale_2,
        m_rows,
        MOE_INTERMEDIATE,
        LATENT_DIM,
        &mut inter,
    );
    for v in &mut inter {
        *v = if *v > 0.0 { *v * *v } else { 0.0 };
    }

    let mut out = vec![0.0f32; m_rows * LATENT_DIM];
    nvfp4_matmul_f32(
        &inter,
        down_codes,
        down_scales,
        scalars.down_weight_scale_2,
        m_rows,
        LATENT_DIM,
        MOE_INTERMEDIATE,
        &mut out,
    );

    for m in 0..m_rows {
        let w = route_weights[m];
        let src = &out[m * LATENT_DIM..(m + 1) * LATENT_DIM];
        let dst = &mut accum_f32[m * LATENT_DIM..(m + 1) * LATENT_DIM];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += w * s;
        }
    }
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
        // Reserve MIN_AVAILABLE_RAM (4 GiB) + 2.5 GiB headroom so even after 100% of
        // demand-faulted cuMemHostAlloc pinned pages are touched during prefill/decode,
        // MemAvailable stays safely >= 5.0 GiB on 32 GiB desktop hosts.
        let ram_room = avail
            .saturating_sub(cuda::MIN_AVAILABLE_RAM as u64)
            .saturating_sub(2560 << 20);
        let ram_cap = if avail <= (24u64 << 30) {
            7u64 << 30
        } else {
            48u64 << 30
        };
        let ram_budget = ram_room.min(ram_cap);
        let vram_budget = match cuda::mem_get_info() {
            Ok((free, _)) => (free as u64)
                .saturating_sub(cuda::MIN_FREE_VRAM as u64)
                .saturating_sub(256 << 20),
            Err(_) => 0,
        };
        Ok(LatentMoeStoreConfig {
            rpk_path: rpk_path.into(),
            ram_budget_bytes: ram_budget,
            vram_budget_bytes: vram_budget,
            io_queue_depth: 32,
        })
    }
}

/// 3-tier VRAM + Pinned DDR5 + `io_uring` `O_DIRECT` NVMe store for Nemotron-3.5 LatentMoE.
pub struct LatentMoeStore {
    // Drop `uring` BEFORE `ram_arena` so registered buffers are released first!
    uring: IoUringFile,
    header: RpkHeader,
    raw_to_pack_layer: HashMap<u32, usize>,
    scalars: Vec<ExpertScalars>,
    ram_arena: PinnedBuf,
    ram_slots: usize,
    vram_pool: Option<DeviceBuf>,
    vram_slots: usize,
    /// Per-expert residence indexed by `pack_layer * 512 + expert_id`.
    locs: Vec<ExpertLoc>,
    /// Owner eid (`Some(eid)`) occupying each RAM slot.
    ram_owner: Vec<Option<usize>>,
    /// Owner eid (`Some(eid)`) occupying each VRAM slot.
    vram_owner: Vec<Option<usize>>,
    /// Last access tick per RAM/VRAM slot for O(N) clock/LRU eviction.
    ram_last_use: Vec<u64>,
    vram_last_use: Vec<u64>,
    tick: u64,
    ram_clock: usize,
    vram_clock: usize,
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

        Ok(LatentMoeStore {
            uring,
            header,
            raw_to_pack_layer,
            scalars,
            ram_arena,
            ram_slots,
            vram_pool,
            vram_slots,
            locs: vec![ExpertLoc::NvmeOnly; total_experts],
            ram_owner: vec![None; ram_slots],
            vram_owner: vec![None; vram_slots],
            ram_last_use: vec![0; ram_slots],
            vram_last_use: vec![0; vram_slots],
            tick: 1,
            ram_clock: 0,
            vram_clock: 0,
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

    fn alloc_ram_slot(&mut self, protect: &[u32]) -> u32 {
        // First try an empty slot via clock hand.
        for _ in 0..self.ram_slots {
            let s = self.ram_clock;
            self.ram_clock = (self.ram_clock + 1) % self.ram_slots;
            if self.ram_owner[s].is_none() {
                return s as u32;
            }
        }
        // Evict LRU non-protected slot.
        let mut best_s = 0usize;
        let mut best_t = u64::MAX;
        for (s, &last) in self.ram_last_use.iter().enumerate() {
            if protect.contains(&(s as u32)) {
                continue;
            }
            if last < best_t {
                best_t = last;
                best_s = s;
            }
        }
        if let Some(old_eid) = self.ram_owner[best_s].take() {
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

    fn alloc_vram_slot(&mut self, protect: &[u32]) -> Option<u32> {
        if self.vram_slots == 0 {
            return None;
        }
        for _ in 0..self.vram_slots {
            let s = self.vram_clock;
            self.vram_clock = (self.vram_clock + 1) % self.vram_slots;
            if self.vram_owner[s].is_none() {
                return Some(s as u32);
            }
        }
        let mut best_s = 0usize;
        let mut best_t = u64::MAX;
        for (s, &last) in self.vram_last_use.iter().enumerate() {
            if protect.contains(&(s as u32)) {
                continue;
            }
            if last < best_t {
                best_t = last;
                best_s = s;
            }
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

    /// Ensure all `experts` in `pack_layer` that are not already VRAM-resident are
    /// loaded into pinned DDR5 RAM via batched `io_uring` `O_DIRECT` reads.
    /// Returns the list of `(expert_id, ExpertLoc)` after completion.
    pub fn ensure_resident_batch(
        &mut self,
        pack_layer: usize,
        experts: &[usize],
    ) -> Result<SmallVec<[(usize, ExpertLoc); 32]>> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;

        let mut protect_ram = SmallVec::<[u32; 64]>::new();
        let mut to_read = SmallVec::<[(usize, u32); 32]>::new();

        for &e in experts {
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
                    if to_read.iter().any(|&(ee, _)| ee == e) {
                        continue;
                    }
                    let slot = self.alloc_ram_slot(&protect_ram);
                    protect_ram.push(slot);
                    self.ram_owner[slot as usize] = Some(eid);
                    self.ram_last_use[slot as usize] = now;
                    to_read.push((e, slot));
                }
            }
        }

        // Submit io_uring O_DIRECT reads in chunks up to queue depth.
        let qd = self.uring.entries() as usize;
        let mut idx = 0usize;
        while idx < to_read.len() {
            let end = (idx + qd).min(to_read.len());
            let mut reqs = SmallVec::<[ReadReq; 64]>::new();
            for &(e, slot) in &to_read[idx..end] {
                let off = self.expert_file_offset(pack_layer, e);
                reqs.push(ReadReq {
                    offset: off,
                    len: EXPERT_RECORD_BYTES as u32,
                    dst_buf_idx: slot,
                    user_data: ((e as u64) << 32) | (slot as u64),
                });
            }
            let mut submitted = 0usize;
            let mut completed = 0usize;
            while submitted < reqs.len() {
                let n = self
                    .uring
                    .submit_reads(&reqs[submitted..])
                    .map_err(|e| ModelError::Invalid(format!("io_uring submit failed: {e}")))?;
                if n == 0 {
                    let (ud, res) = self
                        .uring
                        .wait_cqe()
                        .map_err(|e| ModelError::Invalid(format!("io_uring wait failed: {e}")))?;
                    if res != EXPERT_RECORD_BYTES as i32 {
                        return Err(ModelError::Invalid(format!(
                            "io_uring short/err read {res} for ud={ud:#x}"
                        )));
                    }
                    let e = (ud >> 32) as usize;
                    let slot = (ud & 0xffff_ffff) as u32;
                    self.locs[Self::eid(pack_layer, e)] = ExpertLoc::Ram(slot);
                    completed += 1;
                } else {
                    submitted += n;
                }
            }
            // Wait ONLY for the remaining un-drained completions in this chunk!
            let mut remaining = (end - idx).saturating_sub(completed);
            while remaining > 0 {
                let (ud, res) = self
                    .uring
                    .wait_cqe()
                    .map_err(|e| ModelError::Invalid(format!("io_uring wait failed: {e}")))?;
                if res != EXPERT_RECORD_BYTES as i32 {
                    return Err(ModelError::Invalid(format!(
                        "io_uring short/err read {res} for ud={ud:#x}"
                    )));
                }
                let e = (ud >> 32) as usize;
                let slot = (ud & 0xffff_ffff) as u32;
                let eid = Self::eid(pack_layer, e);
                self.locs[eid] = ExpertLoc::Ram(slot);
                remaining -= 1;
            }
            idx = end;
        }

        let mut out = SmallVec::with_capacity(experts.len());
        for &e in experts {
            out.push((e, self.locs[Self::eid(pack_layer, e)]));
        }
        Ok(out)
    }

    /// Promote a RAM-resident expert into a VRAM pool slot via async H2D DMA.
    pub fn promote_ram_to_vram(
        &mut self,
        pack_layer: usize,
        expert: usize,
        protect_vram: &[u32],
        dma_stream: &Stream,
    ) -> Result<Option<u32>> {
        let eid = Self::eid(pack_layer, expert);
        match self.locs[eid] {
            ExpertLoc::Vram { vram_slot, .. } => Ok(Some(vram_slot)),
            ExpertLoc::Ram(ram_slot) => {
                let Some(vslot) = self.alloc_vram_slot(protect_vram) else {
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
}
