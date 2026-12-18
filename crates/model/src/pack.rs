//! Pack all 14,336 main routed experts into a single 4K-aligned `.nchk` file and verify it.

use crate::config::{Config, ExpertFormat, MoEBlock};
use crate::safetensors::{Checkpoint, Dtype};
use crate::sha256::{sha256, to_hex};
use crate::{ModelError, Result};
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const NCHK_MAGIC: [u8; 8] = *b"NCHKEXPT";
pub const NCHK_VERSION: u32 = 1;
pub const NCHK_HEADER_BYTES: usize = 4096;
pub const NCHK_RECORD_ALIGN: usize = 4096;
pub const NCHK_PREFIX_BYTES: usize = 120;
pub const NCHK_LAYER_META_BYTES: usize = 136;
pub const NCHK_NUM_LAYERS: usize = 28;
pub const NCHK_NUM_EXPERTS: usize = 512;
pub const FLAG_REAP_SUBSET: u32 = 1;

pub const W1_ROWS: u32 = 4096;
pub const W1_K: u32 = 768;
pub const W2_ROWS: u32 = 768;
pub const W2_K: u32 = 4096;

pub const FULL_MASK: [u8; 64] = [0xff; 64];

/// Reference-fixed overhead floor for hosts during packing (not pinned memory).
const MEM_AVAILABLE_FLOOR: u64 = 4 << 30;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerMeta {
    pub block_index: u32,
    pub raw_layer: u32,
    pub offset: u64,
    pub record_size: u32,
    pub num_experts: u32,
    pub format_w1: u32,
    pub format_w2: u32,
    pub group_shift: u32,
    pub w1_weight_bytes: u32,
    pub w1_scale_bytes: u32,
    pub w2_weight_bytes: u32,
    pub w2_scale_bytes: u32,
    pub w1_rows: u32,
    pub w2_rows: u32,
    pub w1_k: u32,
    pub w2_k: u32,
    pub subset_mask: [u8; 64],
}

impl LayerMeta {
    pub fn format_w1(&self) -> Result<ExpertFormat> {
        ExpertFormat::from_u32(self.format_w1)
    }

    pub fn format_w2(&self) -> Result<ExpertFormat> {
        ExpertFormat::from_u32(self.format_w2)
    }

    pub fn kept_experts(&self) -> usize {
        self.subset_mask.iter().map(|b| b.count_ones() as usize).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NchkHeader {
    pub version: u32,
    pub flags: u32,
    pub num_layers: u32,
    pub num_experts: u32,
    pub record_align: u32,
    pub checkpoint_revision: [u8; 40],
    pub index_sha256: [u8; 32],
    pub total_size: u64,
    pub layers: Vec<LayerMeta>,
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

impl NchkHeader {
    pub fn encode(&self) -> [u8; NCHK_HEADER_BYTES] {
        let mut buf = [0u8; NCHK_HEADER_BYTES];
        buf[0..8].copy_from_slice(&NCHK_MAGIC);
        put_u32(&mut buf, 8, self.version);
        put_u32(&mut buf, 12, NCHK_HEADER_BYTES as u32);
        put_u32(&mut buf, 16, self.flags);
        put_u32(&mut buf, 20, self.num_layers);
        put_u32(&mut buf, 24, self.num_experts);
        put_u32(&mut buf, 28, self.record_align);
        buf[32..72].copy_from_slice(&self.checkpoint_revision);
        buf[72..104].copy_from_slice(&self.index_sha256);
        put_u64(&mut buf, 104, self.total_size);

        let mut off = NCHK_PREFIX_BYTES;
        for layer in &self.layers {
            put_u32(&mut buf, off, layer.block_index);
            put_u32(&mut buf, off + 4, layer.raw_layer);
            put_u64(&mut buf, off + 8, layer.offset);
            put_u32(&mut buf, off + 16, layer.record_size);
            put_u32(&mut buf, off + 20, layer.num_experts);
            put_u32(&mut buf, off + 24, layer.format_w1);
            put_u32(&mut buf, off + 28, layer.format_w2);
            put_u32(&mut buf, off + 32, layer.group_shift);
            put_u32(&mut buf, off + 36, layer.w1_weight_bytes);
            put_u32(&mut buf, off + 40, layer.w1_scale_bytes);
            put_u32(&mut buf, off + 44, layer.w2_weight_bytes);
            put_u32(&mut buf, off + 48, layer.w2_scale_bytes);
            put_u32(&mut buf, off + 52, layer.w1_rows);
            put_u32(&mut buf, off + 56, layer.w2_rows);
            put_u32(&mut buf, off + 60, layer.w1_k);
            put_u32(&mut buf, off + 64, layer.w2_k);
            buf[off + 68..off + 132].copy_from_slice(&layer.subset_mask);
            off += NCHK_LAYER_META_BYTES;
        }
        assert!(off <= NCHK_HEADER_BYTES);
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<NchkHeader> {
        if buf.len() < NCHK_HEADER_BYTES {
            return Err(ModelError::Invalid(format!(
                "nchk header too short: {} < {NCHK_HEADER_BYTES}",
                buf.len()
            )));
        }
        if buf[0..8] != NCHK_MAGIC {
            return Err(ModelError::Invalid("nchk bad magic".into()));
        }
        let version = get_u32(buf, 8);
        if version != NCHK_VERSION {
            return Err(ModelError::Invalid(format!(
                "unsupported nchk version {version}"
            )));
        }
        let header_size = get_u32(buf, 12) as usize;
        if header_size != NCHK_HEADER_BYTES {
            return Err(ModelError::Invalid(format!(
                "nchk header_size {header_size} != {NCHK_HEADER_BYTES}"
            )));
        }
        let flags = get_u32(buf, 16);
        if flags & !FLAG_REAP_SUBSET != 0 {
            return Err(ModelError::Invalid(format!(
                "nchk unknown flags {flags:#x}"
            )));
        }
        let num_layers = get_u32(buf, 20);
        let num_experts = get_u32(buf, 24);
        let record_align = get_u32(buf, 28);
        if record_align as usize != NCHK_RECORD_ALIGN {
            return Err(ModelError::Invalid(format!(
                "nchk record_align {record_align} != {NCHK_RECORD_ALIGN}"
            )));
        }
        if num_layers == 0 {
            return Err(ModelError::Invalid("nchk num_layers is zero".into()));
        }
        if num_experts as usize != NCHK_NUM_EXPERTS {
            return Err(ModelError::Invalid(format!(
                "nchk num_experts {num_experts} != {NCHK_NUM_EXPERTS}"
            )));
        }
        let needed = NCHK_PREFIX_BYTES
            + num_layers as usize * NCHK_LAYER_META_BYTES;
        if needed > NCHK_HEADER_BYTES {
            return Err(ModelError::Invalid("nchk layer table overflows header".into()));
        }
        let checkpoint_revision: [u8; 40] = buf[32..72].try_into().unwrap();
        let index_sha256: [u8; 32] = buf[72..104].try_into().unwrap();
        let total_size = get_u64(buf, 104);

        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut off = NCHK_PREFIX_BYTES;
        for _ in 0..num_layers {
            let offset = get_u64(buf, off + 8);
            let record_size = get_u32(buf, off + 16);
            let layer_num_experts = get_u32(buf, off + 20);
            let w1w = get_u32(buf, off + 36);
            let w1s = get_u32(buf, off + 40);
            let w2w = get_u32(buf, off + 44);
            let w2s = get_u32(buf, off + 48);
            if layer_num_experts != num_experts {
                return Err(ModelError::Invalid(
                    "nchk layer num_experts mismatch".into(),
                ));
            }
            if record_size % NCHK_RECORD_ALIGN as u32 != 0 {
                return Err(ModelError::Invalid(format!(
                    "nchk record_size {record_size} not 4K-aligned"
                )));
            }
            if offset % NCHK_RECORD_ALIGN as u64 != 0 {
                return Err(ModelError::Invalid(format!(
                    "nchk layer offset {offset} not 4K-aligned"
                )));
            }
            let sum = w1w
                .checked_add(w1s)
                .and_then(|v| v.checked_add(w2w))
                .and_then(|v| v.checked_add(w2s))
                .ok_or_else(|| ModelError::Invalid("nchk byte field overflow".into()))?;
            if sum != record_size {
                return Err(ModelError::Invalid(format!(
                    "nchk record_size {record_size} != w1w+w1s+w2w+w2s {sum}"
                )));
            }
            let subset_mask: [u8; 64] = buf[off + 68..off + 132].try_into().unwrap();
            layers.push(LayerMeta {
                block_index: get_u32(buf, off),
                raw_layer: get_u32(buf, off + 4),
                offset,
                record_size,
                num_experts: layer_num_experts,
                format_w1: get_u32(buf, off + 24),
                format_w2: get_u32(buf, off + 28),
                group_shift: get_u32(buf, off + 32),
                w1_weight_bytes: w1w,
                w1_scale_bytes: w1s,
                w2_weight_bytes: w2w,
                w2_scale_bytes: w2s,
                w1_rows: get_u32(buf, off + 52),
                w2_rows: get_u32(buf, off + 56),
                w1_k: get_u32(buf, off + 60),
                w2_k: get_u32(buf, off + 64),
                subset_mask,
            });
            off += NCHK_LAYER_META_BYTES;
        }

        Ok(NchkHeader {
            version,
            flags,
            num_layers,
            num_experts,
            record_align,
            checkpoint_revision,
            index_sha256,
            total_size,
            layers,
        })
    }

    pub fn revision_str(&self) -> String {
        let end = self
            .checkpoint_revision
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.checkpoint_revision.len());
        String::from_utf8_lossy(&self.checkpoint_revision[..end]).into_owned()
    }
}

pub fn mask_contains(mask: &[u8; 64], expert: u32) -> bool {
    if expert as usize >= NCHK_NUM_EXPERTS {
        return false;
    }
    let idx = expert as usize;
    (mask[idx >> 3] >> (idx & 7)) & 1 != 0
}

pub fn popcount_mask_below(mask: &[u8; 64], expert: u32) -> u64 {
    let e = expert as usize;
    let byte_idx = e >> 3;
    let mut count = 0u64;
    for &b in &mask[..byte_idx] {
        count += b.count_ones() as u64;
    }
    let rem = e & 7;
    if rem != 0 {
        count += (mask[byte_idx] & ((1u8 << rem) - 1)).count_ones() as u64;
    }
    count
}

/// Byte offset of `expert` inside the nchk file, or `None` if filtered out by REAP mask.
pub fn expert_offset(layer: &LayerMeta, expert: u32, flags: u32) -> Option<u64> {
    if expert >= layer.num_experts {
        return None;
    }
    if flags & FLAG_REAP_SUBSET == 0 {
        Some(layer.offset + expert as u64 * layer.record_size as u64)
    } else if mask_contains(&layer.subset_mask, expert) {
        let idx = popcount_mask_below(&layer.subset_mask, expert);
        Some(layer.offset + idx * layer.record_size as u64)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub checkpoint_revision: String,
    /// Optional per-layer REAP expert masks in MoE block order. `None` = all 512 experts.
    pub subset_masks: Option<Vec<[u8; 64]>>,
}

impl Default for PackOptions {
    fn default() -> Self {
        PackOptions {
            checkpoint_revision: crate::CHECKPOINT_REVISION.to_string(),
            subset_masks: None,
        }
    }
}

/// Build the `.nchk` header purely from config/quant metadata.
pub fn build_header(
    cfg: &Config,
    index_sha256: [u8; 32],
    total_size: u64,
    revision: &str,
    subset_masks: Option<&[[u8; 64]]>,
) -> Result<(NchkHeader, u64)> {
    let rev_bytes = revision.as_bytes();
    if rev_bytes.len() > 40 {
        return Err(ModelError::Invalid(format!(
            "checkpoint revision too long ({} > 40)",
            rev_bytes.len()
        )));
    }
    let mut checkpoint_revision = [0u8; 40];
    checkpoint_revision[..rev_bytes.len()].copy_from_slice(rev_bytes);

    if let Some(masks) = subset_masks {
        if masks.len() != cfg.moe_blocks.len() {
            return Err(ModelError::Invalid(format!(
                "subset mask count {} != MoE layer count {}",
                masks.len(),
                cfg.moe_blocks.len()
            )));
        }
    }

    let flags = if subset_masks.is_some() {
        FLAG_REAP_SUBSET
    } else {
        0
    };
    let mut layers = Vec::with_capacity(cfg.moe_blocks.len());
    let mut cursor: u64 = NCHK_HEADER_BYTES as u64;
    for (i, moe) in cfg.moe_blocks.iter().enumerate() {
        let (w1w, w1s) = moe.w1.main_w1_layout()?;
        let (w2w, w2s) = moe.w2.main_w2_layout()?;
        let record_size = moe.w1.main_record_size(moe.w2)?;
        if record_size % NCHK_RECORD_ALIGN != 0 {
            return Err(ModelError::Invalid(format!(
                "record size {record_size} not 4K aligned"
            )));
        }
        let subset_mask = match subset_masks {
            Some(masks) => masks[i],
            None => FULL_MASK,
        };
        let kept = subset_mask.iter().map(|b| b.count_ones() as u64).sum::<u64>();
        if kept == 0 {
            return Err(ModelError::Invalid(format!(
                "layer block {} subset mask keeps zero experts",
                moe.block_index
            )));
        }
        layers.push(LayerMeta {
            block_index: moe.block_index,
            raw_layer: moe.raw_layer,
            offset: cursor,
            record_size: record_size as u32,
            num_experts: NCHK_NUM_EXPERTS as u32,
            format_w1: moe.w1.as_u32(),
            format_w2: moe.w2.as_u32(),
            group_shift: moe.group_shift,
            w1_weight_bytes: w1w as u32,
            w1_scale_bytes: w1s as u32,
            w2_weight_bytes: w2w as u32,
            w2_scale_bytes: w2s as u32,
            w1_rows: W1_ROWS,
            w2_rows: W2_ROWS,
            w1_k: W1_K,
            w2_k: W2_K,
            subset_mask,
        });
        cursor = cursor
            .checked_add(kept * record_size as u64)
            .ok_or_else(|| ModelError::Invalid("nchk total size overflow".into()))?;
    }

    let header = NchkHeader {
        version: NCHK_VERSION,
        flags,
        num_layers: layers.len() as u32,
        num_experts: NCHK_NUM_EXPERTS as u32,
        record_align: NCHK_RECORD_ALIGN as u32,
        checkpoint_revision,
        index_sha256,
        total_size,
        layers,
    };
    Ok((header, cursor))
}

fn expect_tensor<'a>(
    ckpt: &'a Checkpoint,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
) -> Result<&'a [u8]> {
    let view = ckpt.tensor(name)?;
    if view.dtype != dtype {
        return Err(ModelError::Invalid(format!(
            "tensor {name}: dtype {} != expected {}",
            view.dtype.name(),
            dtype.name()
        )));
    }
    if view.shape != shape {
        return Err(ModelError::Invalid(format!(
            "tensor {name}: shape {:?} != expected {shape:?}",
            view.shape
        )));
    }
    Ok(view.data)
}

struct LayerSource<'a> {
    block_index: u32,
    raw_layer: u32,
    w1_weight: &'a [u8],
    w1_scale: &'a [u8],
    w2_weight: &'a [u8],
    w2_scale: &'a [u8],
    w1w_stride: usize,
    w1s_stride: usize,
    w2w_stride: usize,
    w2s_stride: usize,
    record_size: usize,
}

impl<'a> LayerSource<'a> {
    fn load(ckpt: &'a Checkpoint, moe: &MoEBlock) -> Result<LayerSource<'a>> {
        let raw = moe.raw_layer;
        let (w1w_exp, w1s_exp) = moe.w1.main_w1_layout()?;
        let (w2w_exp, w2s_exp) = moe.w2.main_w2_layout()?;
        let w1w_shape = [512, 4096, w1w_exp / 4096];
        let w1s_f16 = moe.w1.w1_scale_is_f16()?;
        let w1s_last = if w1s_f16 {
            w1s_exp / 4096 / 2
        } else {
            w1s_exp / 4096
        };
        let w1s_shape = [512, 4096, w1s_last];
        let w1s_dtype = if w1s_f16 { Dtype::F16 } else { Dtype::U8 };
        let w2w_shape = [512, 768, w2w_exp / 768];
        let w2s_shape = [512, 768, w2s_exp / 768 / 2];

        let w1_weight = expect_tensor(
            ckpt,
            &format!("layers.{raw}.experts.w1.weight"),
            Dtype::U8,
            &w1w_shape,
        )?;
        let w1_scale = expect_tensor(
            ckpt,
            &format!("layers.{raw}.experts.w1.scale"),
            w1s_dtype,
            &w1s_shape,
        )?;
        let w2_weight = expect_tensor(
            ckpt,
            &format!("layers.{raw}.experts.w2.weight"),
            Dtype::U8,
            &w2w_shape,
        )?;
        let w2_scale = expect_tensor(
            ckpt,
            &format!("layers.{raw}.experts.w2.scale"),
            Dtype::F16,
            &w2s_shape,
        )?;
        let w1w_stride = w1_weight.len() / 512;
        let w1s_stride = w1_scale.len() / 512;
        let w2w_stride = w2_weight.len() / 512;
        let w2s_stride = w2_scale.len() / 512;
        if w1w_stride != w1w_exp
            || w1s_stride != w1s_exp
            || w2w_stride != w2w_exp
            || w2s_stride != w2s_exp
        {
            return Err(ModelError::Invalid(format!(
                "raw layers.{raw}: unexpected expert strides"
            )));
        }
        let record_size = w1w_stride + w1s_stride + w2w_stride + w2s_stride;
        Ok(LayerSource {
            block_index: moe.block_index,
            raw_layer: raw,
            w1_weight,
            w1_scale,
            w2_weight,
            w2_scale,
            w1w_stride,
            w1s_stride,
            w2w_stride,
            w2s_stride,
            record_size,
        })
    }

    fn write_record(&self, file: &mut File, expert: u32) -> Result<()> {
        let e = expert as usize;
        let segs: [(&[u8], usize); 4] = [
            (self.w1_weight, self.w1w_stride),
            (self.w1_scale, self.w1s_stride),
            (self.w2_weight, self.w2w_stride),
            (self.w2_scale, self.w2s_stride),
        ];
        for (src, stride) in segs {
            file.write_all(&src[e * stride..(e + 1) * stride])?;
        }
        Ok(())
    }
}

fn check_mem_available_floor() -> Result<()> {
    let text = std::fs::read_to_string("/proc/meminfo")?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| ModelError::Invalid("malformed MemAvailable".into()))?;
            let avail = kb * 1024;
            if avail < MEM_AVAILABLE_FLOOR {
                return Err(ModelError::Invalid(format!(
                    "host MemAvailable {avail} B < 4 GiB floor; refusing pack"
                )));
            }
            return Ok(());
        }
    }
    Err(ModelError::Invalid("MemAvailable missing".into()))
}

#[derive(Debug, Clone)]
pub struct PackStats {
    pub path: PathBuf,
    pub layers: usize,
    pub experts: u64,
    pub total_bytes: u64,
    pub write_elapsed: Duration,
    pub sync_elapsed: Duration,
    pub total_elapsed: Duration,
}

impl PackStats {
    pub fn bytes_per_sec(&self) -> f64 {
        self.total_bytes as f64 / self.total_elapsed.as_secs_f64().max(1e-9)
    }
}

/// Pack the main routed expert store (blocks' 28 MoE layers × 512 experts) to `out_path`.
pub fn pack_experts(
    checkpoint_dir: &Path,
    out_path: &Path,
    options: &PackOptions,
) -> Result<PackStats> {
    check_mem_available_floor()?;
    let cfg = Config::load(checkpoint_dir)?;
    let ckpt = Checkpoint::open(checkpoint_dir)?;
    let index_bytes = std::fs::read(checkpoint_dir.join("model.safetensors.index.json"))?;
    let index_sha = sha256(&index_bytes);

    let (header, expected_size) = build_header(
        &cfg,
        index_sha,
        ckpt.metadata_total_size,
        &options.checkpoint_revision,
        options.subset_masks.as_deref(),
    )?;
    let header_bytes = header.encode();

    // Validate all source tensors up front before creating a 26 GB output file.
    let mut sources = Vec::with_capacity(cfg.moe_blocks.len());
    for moe in &cfg.moe_blocks {
        sources.push(LayerSource::load(&ckpt, moe)?);
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(out_path)?;
    file.write_all(&header_bytes)?;

    let start = Instant::now();
    let mut experts: u64 = 0;
    let mut bytes_written: u64 = header_bytes.len() as u64;
    for (layer_meta, src) in header.layers.iter().zip(sources.iter()) {
        if layer_meta.block_index != src.block_index || layer_meta.raw_layer != src.raw_layer {
            return Err(ModelError::Invalid("internal layer order mismatch".into()));
        }
        if layer_meta.record_size as usize != src.record_size {
            return Err(ModelError::Invalid("internal record size mismatch".into()));
        }
        for expert in 0..NCHK_NUM_EXPERTS as u32 {
            if header.flags & FLAG_REAP_SUBSET != 0
                && !mask_contains(&layer_meta.subset_mask, expert)
            {
                continue;
            }
            src.write_record(&mut file, expert)?;
            experts += 1;
            bytes_written += src.record_size as u64;
        }
    }
    if bytes_written != expected_size {
        return Err(ModelError::Invalid(format!(
            "internal size mismatch: wrote {bytes_written}, expected {expected_size}"
        )));
    }
    let write_elapsed = start.elapsed();

    let sync_start = Instant::now();
    file.flush()?;
    file.sync_all()?;
    let sync_elapsed = sync_start.elapsed();
    let total_elapsed = write_elapsed + sync_elapsed;

    Ok(PackStats {
        path: out_path.to_path_buf(),
        layers: cfg.moe_blocks.len(),
        experts,
        total_bytes: bytes_written,
        write_elapsed,
        sync_elapsed,
        total_elapsed,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    Spot,
    Full,
}

#[derive(Debug, Clone)]
pub struct VerifyStats {
    pub flags: u32,
    pub num_layers: usize,
    pub experts_checked: u64,
    pub bytes_verified: u64,
    pub file_bytes: u64,
    pub elapsed: Duration,
}

fn spot_experts(block_index: u32) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for e in [0u32, 1, 127, 255, 256, 384, 510, 511] {
        set.insert(e);
    }
    set.insert((block_index * 73 + 29) % 512);
    set.insert((block_index * 151 + 17) % 512);
    set
}

/// Verify `.nchk` against the safetensors shards byte-for-byte.
pub fn verify_experts(
    checkpoint_dir: &Path,
    nchk_path: &Path,
    mode: VerifyMode,
) -> Result<VerifyStats> {
    let start = Instant::now();
    let cfg = Config::load(checkpoint_dir)?;
    let ckpt = Checkpoint::open(checkpoint_dir)?;
    let index_bytes = std::fs::read(checkpoint_dir.join("model.safetensors.index.json"))?;
    let index_sha = sha256(&index_bytes);

    let mut file = File::open(nchk_path)?;
    let file_len = file.metadata()?.len();
    if file_len < NCHK_HEADER_BYTES as u64 {
        return Err(ModelError::Invalid(format!(
            "nchk file too short: {file_len} bytes"
        )));
    }
    let mut header_buf = [0u8; NCHK_HEADER_BYTES];
    file.read_exact(&mut header_buf)?;
    let header = NchkHeader::decode(&header_buf)?;

    if header.index_sha256 != index_sha {
        return Err(ModelError::Invalid(format!(
            "nchk index_sha256 {} != current checkpoint index sha256 {}",
            to_hex(&header.index_sha256),
            to_hex(&index_sha)
        )));
    }
    if header.total_size != ckpt.metadata_total_size {
        return Err(ModelError::Invalid(format!(
            "nchk checkpoint total_size {} != {}",
            header.total_size, ckpt.metadata_total_size
        )));
    }
    if header.layers.len() != cfg.moe_blocks.len() {
        return Err(ModelError::Invalid(format!(
            "nchk layer count {} != config {}",
            header.layers.len(),
            cfg.moe_blocks.len()
        )));
    }

    let mut cursor = NCHK_HEADER_BYTES as u64;
    let mut sources = Vec::with_capacity(cfg.moe_blocks.len());
    for (layer, moe) in header.layers.iter().zip(cfg.moe_blocks.iter()) {
        if layer.block_index != moe.block_index || layer.raw_layer != moe.raw_layer {
            return Err(ModelError::Invalid(format!(
                "layer block/raw mismatch: header block {} raw {}, config block {} raw {}",
                layer.block_index, layer.raw_layer, moe.block_index, moe.raw_layer
            )));
        }
        if layer.format_w1()? != moe.w1 || layer.format_w2()? != moe.w2 {
            return Err(ModelError::Invalid(format!(
                "block {} format mismatch",
                layer.block_index
            )));
        }
        if layer.group_shift != moe.group_shift {
            return Err(ModelError::Invalid(format!(
                "block {} group_shift mismatch",
                layer.block_index
            )));
        }
        let (w1w, w1s) = moe.w1.main_w1_layout()?;
        let (w2w, w2s) = moe.w2.main_w2_layout()?;
        let record = moe.w1.main_record_size(moe.w2)?;
        if layer.record_size as usize != record
            || layer.w1_weight_bytes as usize != w1w
            || layer.w1_scale_bytes as usize != w1s
            || layer.w2_weight_bytes as usize != w2w
            || layer.w2_scale_bytes as usize != w2s
            || layer.w1_rows != W1_ROWS
            || layer.w2_rows != W2_ROWS
            || layer.w1_k != W1_K
            || layer.w2_k != W2_K
        {
            return Err(ModelError::Invalid(format!(
                "block {} layout metadata mismatch",
                layer.block_index
            )));
        }
        if layer.offset != cursor {
            return Err(ModelError::Invalid(format!(
                "block {} offset {} != expected contiguous offset {cursor}",
                layer.block_index, layer.offset
            )));
        }
        let kept = if header.flags & FLAG_REAP_SUBSET != 0 {
            layer.kept_experts() as u64
        } else {
            layer.num_experts as u64
        };
        if kept == 0 {
            return Err(ModelError::Invalid(format!(
                "block {} keeps zero experts",
                layer.block_index
            )));
        }
        cursor += kept * layer.record_size as u64;
        sources.push(LayerSource::load(&ckpt, moe)?);
    }
    if file_len != cursor {
        return Err(ModelError::Invalid(format!(
            "nchk file size {file_len} != expected {cursor}"
        )));
    }

    let max_record = header
        .layers
        .iter()
        .map(|l| l.record_size as usize)
        .max()
        .unwrap_or(0);
    let mut record_buf = vec![0u8; max_record];
    let mut experts_checked: u64 = 0;
    let mut bytes_verified: u64 = 0;

    for (layer, src) in header.layers.iter().zip(sources.iter()) {
        let selected: Vec<u32> = match mode {
            VerifyMode::Full => (0..NCHK_NUM_EXPERTS as u32)
                .filter(|&e| {
                    header.flags & FLAG_REAP_SUBSET == 0
                        || mask_contains(&layer.subset_mask, e)
                })
                .collect(),
            VerifyMode::Spot => {
                let mut v: Vec<u32> = spot_experts(layer.block_index)
                    .into_iter()
                    .filter(|&e| {
                        header.flags & FLAG_REAP_SUBSET == 0
                            || mask_contains(&layer.subset_mask, e)
                    })
                    .collect();
                if v.is_empty() {
                    // Subset mask kept no spot-checked expert; fall back to first kept one.
                    if let Some(e) = (0..NCHK_NUM_EXPERTS as u32)
                        .find(|&e| mask_contains(&layer.subset_mask, e))
                    {
                        v.push(e);
                    }
                }
                v
            }
        };
        for expert in selected {
            let offset = expert_offset(layer, expert, header.flags).ok_or_else(|| {
                ModelError::Invalid(format!(
                    "block {} expert {expert} missing from subset mask",
                    layer.block_index
                ))
            })?;
            let record_size = layer.record_size as usize;
            if record_size != src.record_size {
                return Err(ModelError::Invalid("record size mismatch".into()));
            }
            let buf = &mut record_buf[..record_size];
            file.read_exact_at(buf, offset)?;

            let e = expert as usize;
            let segs: [(&[u8], usize, &str); 4] = [
                (src.w1_weight, src.w1w_stride, "w1_weight"),
                (src.w1_scale, src.w1s_stride, "w1_scale"),
                (src.w2_weight, src.w2w_stride, "w2_weight"),
                (src.w2_scale, src.w2s_stride, "w2_scale"),
            ];
            let mut pos = 0usize;
            for (source, stride, label) in segs {
                let expected = &source[e * stride..(e + 1) * stride];
                let actual = &buf[pos..pos + stride];
                if actual != expected {
                    let first_diff = actual
                        .iter()
                        .zip(expected)
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    return Err(ModelError::Invalid(format!(
                        "byte mismatch block {} (raw layers.{}) expert {expert} segment {label} at byte {first_diff}: nchk {:#04x} vs safetensors {:#04x}",
                        layer.block_index,
                        layer.raw_layer,
                        actual[first_diff],
                        expected[first_diff]
                    )));
                }
                pos += stride;
            }
            if pos != record_size {
                return Err(ModelError::Invalid(format!(
                    "block {} record segments sum {pos} != record_size {record_size} (unexpected padding)",
                    layer.block_index
                )));
            }
            experts_checked += 1;
            bytes_verified += record_size as u64;
        }
    }

    Ok(VerifyStats {
        flags: header.flags,
        num_layers: header.layers.len(),
        experts_checked,
        bytes_verified,
        file_bytes: file_len,
        elapsed: start.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_layer(offset: u64, mask: [u8; 64]) -> LayerMeta {
        LayerMeta {
            block_index: 13,
            raw_layer: 23,
            offset,
            record_size: 2_285_568,
            num_experts: 512,
            format_w1: ExpertFormat::Mxfp4.as_u32(),
            format_w2: ExpertFormat::AbsVq8d16.as_u32(),
            group_shift: 8,
            w1_weight_bytes: 4096 * 384,
            w1_scale_bytes: 4096 * 24,
            w2_weight_bytes: 768 * 768,
            w2_scale_bytes: 768 * 16 * 2,
            w1_rows: W1_ROWS,
            w2_rows: W2_ROWS,
            w1_k: W1_K,
            w2_k: W2_K,
            subset_mask: mask,
        }
    }

    #[test]
    fn header_roundtrip_and_subset_offsets() {
        let mut mask = [0u8; 64];
        for e in [0u32, 2, 5, 511] {
            mask[(e >> 3) as usize] |= 1 << (e & 7);
        }
        let header = NchkHeader {
            version: NCHK_VERSION,
            flags: FLAG_REAP_SUBSET,
            num_layers: 1,
            num_experts: 512,
            record_align: 4096,
            checkpoint_revision: {
                let mut rev = [0u8; 40];
                rev[..8].copy_from_slice(b"deadbeef");
                rev
            },
            index_sha256: [7u8; 32],
            total_size: 33_229_258_174,
            layers: vec![sample_layer(4096, mask)],
        };
        // decode requires 28 layers only for real files; encode/decode here uses direct struct.
        let bytes = header.encode();
        assert_eq!(bytes.len(), 4096);
        assert_eq!(&bytes[0..8], &NCHK_MAGIC);
        // manual field checks
        assert_eq!(get_u32(&bytes, 16), FLAG_REAP_SUBSET);
        assert_eq!(get_u64(&bytes, NCHK_PREFIX_BYTES + 8), 4096);
        assert_eq!(header.revision_str(), "deadbeef");
        assert_eq!(NchkHeader::decode(&bytes).expect("decode"), header);

        // Expert offset math under subset mask.
        let layer = sample_layer(4096, {
            let mut m = [0u8; 64];
            for e in [0u32, 2, 5, 511] {
                m[(e >> 3) as usize] |= 1 << (e & 7);
            }
            m
        });
        assert_eq!(expert_offset(&layer, 0, FLAG_REAP_SUBSET), Some(4096));
        assert_eq!(expert_offset(&layer, 1, FLAG_REAP_SUBSET), None);
        assert_eq!(expert_offset(&layer, 2, FLAG_REAP_SUBSET), Some(4096 + 2_285_568));
        assert_eq!(expert_offset(&layer, 5, FLAG_REAP_SUBSET), Some(4096 + 2 * 2_285_568));
        assert_eq!(expert_offset(&layer, 511, FLAG_REAP_SUBSET), Some(4096 + 3 * 2_285_568));
        // No subset flag -> direct index regardless of mask.
        assert_eq!(expert_offset(&layer, 7, 0), Some(4096 + 7 * 2_285_568));
        assert_eq!(popcount_mask_below(&layer.subset_mask, 511), 3);
    }

    #[test]
    fn layout_header_matches_checkpoint_constants() {
        let dir: PathBuf = std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| crate::DEFAULT_CHECKPOINT_DIR.to_string())
            .into();
        if !dir.join("params.json").exists() {
            eprintln!("skipping (checkpoint not at {})", dir.display());
            return;
        }
        let cfg = Config::load(&dir).expect("config");
        let (header, total) = build_header(&cfg, [0u8; 32], 33_229_258_174, crate::CHECKPOINT_REVISION, None)
            .expect("header");
        assert_eq!(total, 26_549_948_416);
        assert_eq!(header.layers.len(), 28);
        assert_eq!(header.layers[0].block_index, 3);
        assert_eq!(header.layers[0].raw_layer, 5);
        assert_eq!(header.layers[0].record_size, 1_818_624);
        assert_eq!(header.layers[0].offset, 4096);
        let b13 = header
            .layers
            .iter()
            .find(|l| l.block_index == 13)
            .unwrap();
        assert_eq!(b13.raw_layer, 23);
        assert_eq!(b13.record_size, 2_285_568);
        assert_eq!(b13.format_w1, ExpertFormat::Mxfp4.as_u32());
        let b14 = header
            .layers
            .iter()
            .find(|l| l.block_index == 14)
            .unwrap();
        assert_eq!(b14.raw_layer, 25);
        assert_eq!(b14.record_size, 2_285_568);
        assert_eq!(b14.format_w1, ExpertFormat::Mxfp4.as_u32());
        assert_eq!(b13.offset, 4096 + 8 * 512 * 1_818_624);
        assert_eq!(b14.offset, b13.offset + 512 * 2_285_568);
        // Roundtrip full header through encode/decode.
        let bytes = header.encode();
        let decoded = NchkHeader::decode(&bytes).expect("decode");
        assert_eq!(decoded, header);
    }
}
