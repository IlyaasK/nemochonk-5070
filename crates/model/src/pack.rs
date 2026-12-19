//! Pack all 14,336 main routed experts into a single 4K-aligned `.nchk` file and verify it.

use crate::config::{Config, ExpertFormat, MoEBlock};
use crate::safetensors::{Checkpoint, Dtype};
use crate::sha256::{sha256, to_hex};
use crate::{ModelError, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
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

/// Convert a byte-bitmask `[u8; 64]` into the 16 little-endian `u32` words used
/// by the GPU router mask (`bit e` of word `e >> 5` corresponds to expert `e`).
pub fn subset_mask_to_u32(mask: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for e in 0..NCHK_NUM_EXPERTS as u32 {
        if mask_contains(mask, e) {
            out[(e >> 5) as usize] |= 1u32 << (e & 31);
        }
    }
    out
}

/// Parse `nivvis`'s `reap_pruning_info.json` format against the ordered list of
/// MoE raw layer indices (`layers.<raw_layer>`). `mtp_layers.*` entries are
/// ignored; all other layer keys must match `raw_layers` exactly. Returns masks
/// in `raw_layers` order and rejects layers keeping fewer than 10 experts.
pub fn parse_nivvis_reap_json_layers(
    json: &str,
    raw_layers: &[u32],
) -> Result<Vec<[u8; 64]>> {
    let root: serde_json::Value = serde_json::from_str(json)?;
    let obj = root
        .as_object()
        .ok_or_else(|| ModelError::Invalid("reap json root must be an object".into()))?;
    if let Some(orig) = obj.get("orig_num_experts").and_then(|v| v.as_u64()) {
        if orig != NCHK_NUM_EXPERTS as u64 {
            return Err(ModelError::Invalid(format!(
                "reap json orig_num_experts {orig} != {NCHK_NUM_EXPERTS}"
            )));
        }
    }
    let kept_declared = obj.get("kept_num_experts").and_then(|v| v.as_u64());
    if let Some(k) = kept_declared {
        if !(10..=NCHK_NUM_EXPERTS as u64).contains(&k) {
            return Err(ModelError::Invalid(format!(
                "reap json kept_num_experts {k} outside 10..={NCHK_NUM_EXPERTS}"
            )));
        }
    }
    let per_layer = obj
        .get("kept_experts_per_layer")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            ModelError::Invalid("reap json missing kept_experts_per_layer object".into())
        })?;

    let mut expected_raw: BTreeSet<u32> = BTreeSet::new();
    for &r in raw_layers {
        if !expected_raw.insert(r) {
            return Err(ModelError::Invalid(format!(
                "duplicate raw layer {r} in config MoE list"
            )));
        }
    }
    let mut masks: Vec<Option<[u8; 64]>> = vec![None; raw_layers.len()];
    let mut seen: BTreeMap<u32, ()> = BTreeMap::new();
    for (key, value) in per_layer {
        if key.starts_with("mtp_layers.") {
            // MTP expert weights are dense-load VRAM weights, not part of the
            // 28 main MoE layers; ignore as specified.
            continue;
        }
        let Some(rest) = key.strip_prefix("layers.") else {
            return Err(ModelError::Invalid(format!(
                "unexpected reap json layer key {key:?}"
            )));
        };
        let raw: u32 = rest
            .parse()
            .map_err(|_| ModelError::Invalid(format!("bad reap json layer key {key:?}")))?;
        if !expected_raw.contains(&raw) {
            return Err(ModelError::Invalid(format!(
                "reap json layer {key:?} is not a MoE layer in config ({raw_layers:?})"
            )));
        }
        let idx = raw_layers
            .iter()
            .position(|&r| r == raw)
            .ok_or_else(|| ModelError::Invalid(format!("missing raw layer {raw}")))?;
        if seen.insert(raw, ()).is_some() {
            return Err(ModelError::Invalid(format!("duplicate reap layer {key:?}")));
        }
        let arr = value
            .as_array()
            .ok_or_else(|| ModelError::Invalid(format!("{key}: kept list is not an array")))?;
        let kept = arr.len();
        if kept < 10 {
            return Err(ModelError::Invalid(format!(
                "reap json {key} keeps {kept} experts (< 10 required for top-10 routing)"
            )));
        }
        if kept > NCHK_NUM_EXPERTS {
            return Err(ModelError::Invalid(format!(
                "reap json {key} keeps {kept} > {NCHK_NUM_EXPERTS}"
            )));
        }
        if let Some(k) = kept_declared {
            if k as usize != kept {
                return Err(ModelError::Invalid(format!(
                    "reap json {key} has {kept} kept experts but kept_num_experts={k}"
                )));
            }
        }
        let mut mask = [0u8; 64];
        for v in arr {
            let e = v.as_u64().ok_or_else(|| {
                ModelError::Invalid(format!("{key}: non-integer expert id {v}"))
            })?;
            if e >= NCHK_NUM_EXPERTS as u64 {
                return Err(ModelError::Invalid(format!(
                    "reap json {key}: expert id {e} out of range 0..{NCHK_NUM_EXPERTS}"
                )));
            }
            let e = e as u32;
            let byte = (e >> 3) as usize;
            let bit = 1u8 << (e & 7);
            if mask[byte] & bit != 0 {
                return Err(ModelError::Invalid(format!(
                    "reap json {key}: duplicate expert id {e}"
                )));
            }
            mask[byte] |= bit;
        }
        masks[idx] = Some(mask);
    }
    let mut out = Vec::with_capacity(raw_layers.len());
    for (i, &raw) in raw_layers.iter().enumerate() {
        let mask = masks[i].ok_or_else(|| {
            ModelError::Invalid(format!(
                "reap json missing kept_experts_per_layer[\"layers.{raw}\"]"
            ))
        })?;
        out.push(mask);
    }
    let _ = seen;
    Ok(out)
}

/// Parse a nivvis-style REAP JSON file mapped through `cfg.moe_blocks`.
pub fn parse_nivvis_reap_json(json: &str, cfg: &Config) -> Result<Vec<[u8; 64]>> {
    let raw_layers: Vec<u32> = cfg.moe_blocks.iter().map(|m| m.raw_layer).collect();
    parse_nivvis_reap_json_layers(json, &raw_layers)
}

/// Build 28 REAP `[u8; 64]` masks from `28 * 512` little-endian f32 saliency
/// scores by keeping the top `keep` experts per layer (tie-break lower id).
pub fn masks_from_scores_bytes(bytes: &[u8], keep: usize) -> Result<Vec<[u8; 64]>> {
    if !(10..=NCHK_NUM_EXPERTS).contains(&keep) {
        return Err(ModelError::Invalid(format!(
            "keep {keep} outside allowed range 10..={NCHK_NUM_EXPERTS}"
        )));
    }
    let expected = NCHK_NUM_LAYERS * NCHK_NUM_EXPERTS * 4;
    if bytes.len() != expected {
        return Err(ModelError::Invalid(format!(
            "scores file length {} != expected {expected} (28*512*4)",
            bytes.len()
        )));
    }
    let mut masks = Vec::with_capacity(NCHK_NUM_LAYERS);
    for l in 0..NCHK_NUM_LAYERS {
        let base = l * NCHK_NUM_EXPERTS * 4;
        let mut scores: Vec<(f32, u32)> = Vec::with_capacity(NCHK_NUM_EXPERTS);
        for e in 0..NCHK_NUM_EXPERTS {
            let o = base + e * 4;
            let v = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            // NaNs/non-finite scores never outrank finite ones.
            let s = if v.is_finite() { v } else { f32::NEG_INFINITY };
            scores.push((s, e as u32));
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut mask = [0u8; 64];
        for &(_, e) in scores.iter().take(keep) {
            mask[(e >> 3) as usize] |= 1u8 << (e & 7);
        }
        masks.push(mask);
    }
    Ok(masks)
}

/// Read a `reap_scores.bin` file (`28 * 512` LE f32, 57,344 bytes) and build masks.
pub fn masks_from_scores_file(path: &Path, keep: usize) -> Result<Vec<[u8; 64]>> {
    let bytes = std::fs::read(path)?;
    masks_from_scores_bytes(&bytes, keep)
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

#[derive(Clone, Copy)]
struct CloneRun {
    src: u64,
    dst: u64,
    len: u64,
}

#[cfg(target_os = "linux")]
fn clone_runs_reflink(src: &File, dst: &File, runs: &[CloneRun]) -> bool {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct FileCloneRange {
        src_fd: i64,
        src_offset: u64,
        src_length: u64,
        dest_offset: u64,
    }
    // _IOW(0x94, 13, struct file_clone_range) with a 32-byte payload.
    const FICLONERANGE: libc::c_ulong = 0x4020_940d;
    for run in runs {
        let range = FileCloneRange {
            src_fd: src.as_raw_fd() as i64,
            src_offset: run.src,
            src_length: run.len,
            dest_offset: run.dst,
        };
        let rc = unsafe { libc::ioctl(dst.as_raw_fd(), FICLONERANGE as _, &range) };
        if rc != 0 {
            return false;
        }
    }
    true
}

#[cfg(not(target_os = "linux"))]
fn clone_runs_reflink(_src: &File, _dst: &File, _runs: &[CloneRun]) -> bool {
    false
}

fn copy_runs_buffered(src: &File, dst: &File, runs: &[CloneRun]) -> Result<()> {
    if runs.is_empty() {
        return Ok(());
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 6)
        .min(runs.len());
    let next = AtomicUsize::new(0);
    let mut first_err: Option<std::io::Error> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(scope.spawn(|| -> std::io::Result<()> {
                let mut buf = vec![0u8; 4 << 20];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= runs.len() {
                        break;
                    }
                    let run = &runs[i];
                    let mut src_off = run.src;
                    let mut dst_off = run.dst;
                    let mut remaining = run.len;
                    while remaining > 0 {
                        let n = remaining.min(buf.len() as u64) as usize;
                        src.read_exact_at(&mut buf[..n], src_off)?;
                        dst.write_all_at(&buf[..n], dst_off)?;
                        src_off += n as u64;
                        dst_off += n as u64;
                        remaining -= n as u64;
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(std::io::Error::new(
                            std::io::ErrorKind::Other,
                            "repack copy thread panicked",
                        ));
                    }
                }
            }
        }
    });
    match first_err {
        Some(e) => Err(e.into()),
        None => Ok(()),
    }
}

/// Fast REAP subset repack: copy only kept expert records directly from an
/// existing unpruned `experts.nchk` into `out_path`, building a new header with
/// `subset_masks`. Uses Btrfs/XFS range reflinks when available (near-instant,
/// zero extra blocks) and falls back to parallel buffered record copies.
pub fn repack_experts_subset(
    checkpoint_dir: &Path,
    experts_in: &Path,
    out_path: &Path,
    subset_masks: &[[u8; 64]],
) -> Result<PackStats> {
    check_mem_available_floor()?;
    let cfg = Config::load(checkpoint_dir)?;
    let ckpt = Checkpoint::open(checkpoint_dir)?;
    let index_bytes = std::fs::read(checkpoint_dir.join("model.safetensors.index.json"))?;
    let index_sha = sha256(&index_bytes);

    let mut in_file = File::open(experts_in)?;
    let in_len = in_file.metadata()?.len();
    if in_len < NCHK_HEADER_BYTES as u64 {
        return Err(ModelError::Invalid(format!(
            "input nchk too short: {in_len} bytes"
        )));
    }
    let mut hbuf = [0u8; NCHK_HEADER_BYTES];
    in_file.read_exact(&mut hbuf)?;
    let in_header = NchkHeader::decode(&hbuf)?;
    if in_header.flags & FLAG_REAP_SUBSET != 0 {
        return Err(ModelError::Invalid(
            "--experts-in must be an unpruned nchk file (flags has REAP_SUBSET)".into(),
        ));
    }
    if in_header.index_sha256 != index_sha {
        return Err(ModelError::Invalid(format!(
            "input nchk index_sha256 {} != current checkpoint index sha256 {}",
            to_hex(&in_header.index_sha256),
            to_hex(&index_sha)
        )));
    }
    if in_header.total_size != ckpt.metadata_total_size {
        return Err(ModelError::Invalid(format!(
            "input nchk checkpoint total_size {} != {}",
            in_header.total_size, ckpt.metadata_total_size
        )));
    }
    if in_header.layers.len() != cfg.moe_blocks.len() {
        return Err(ModelError::Invalid(format!(
            "input nchk layer count {} != config {}",
            in_header.layers.len(),
            cfg.moe_blocks.len()
        )));
    }
    let mut expected_in_len = NCHK_HEADER_BYTES as u64;
    for (layer, moe) in in_header.layers.iter().zip(cfg.moe_blocks.iter()) {
        if layer.block_index != moe.block_index || layer.raw_layer != moe.raw_layer {
            return Err(ModelError::Invalid(format!(
                "input nchk layer block/raw mismatch: header block {} raw {}, config block {} raw {}",
                layer.block_index, layer.raw_layer, moe.block_index, moe.raw_layer
            )));
        }
        let record = moe.w1.main_record_size(moe.w2)?;
        if layer.record_size as usize != record
            || layer.num_experts as usize != NCHK_NUM_EXPERTS
        {
            return Err(ModelError::Invalid(format!(
                "input nchk block {} layout mismatch (record {} vs {record})",
                layer.block_index, layer.record_size
            )));
        }
        if layer.offset != expected_in_len {
            return Err(ModelError::Invalid(format!(
                "input nchk block {} offset {} != expected {expected_in_len}",
                layer.block_index, layer.offset
            )));
        }
        expected_in_len = expected_in_len
            .checked_add(layer.record_size as u64 * layer.num_experts as u64)
            .ok_or_else(|| ModelError::Invalid("input nchk size overflow".into()))?;
    }
    if in_len != expected_in_len {
        return Err(ModelError::Invalid(format!(
            "input nchk file size {in_len} != expected {expected_in_len}"
        )));
    }

    let revision = in_header.revision_str();
    let (out_header, expected_size) = build_header(
        &cfg,
        index_sha,
        in_header.total_size,
        &revision,
        Some(subset_masks),
    )?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(out_path)?;
    out.write_all(&out_header.encode())?;
    out.set_len(expected_size)?;

    // Coalesce consecutive kept logical experts into contiguous input+output runs.
    let mut runs: Vec<CloneRun> = Vec::new();
    let mut experts: u64 = 0;
    for (out_layer, in_layer) in out_header.layers.iter().zip(in_header.layers.iter()) {
        let rec = out_layer.record_size as u64;
        let mask = out_layer.subset_mask;
        let mut e = 0u32;
        while e < NCHK_NUM_EXPERTS as u32 {
            if !mask_contains(&mask, e) {
                e += 1;
                continue;
            }
            let src = in_layer.offset + e as u64 * rec;
            let out_idx = popcount_mask_below(&mask, e);
            let dst = out_layer.offset + out_idx * rec;
            let mut len = rec;
            experts += 1;
            e += 1;
            while e < NCHK_NUM_EXPERTS as u32 && mask_contains(&mask, e) {
                len += rec;
                experts += 1;
                e += 1;
            }
            runs.push(CloneRun { src, dst, len });
        }
    }

    let write_start = Instant::now();
    let cloned = clone_runs_reflink(&in_file, &out, &runs);
    if !cloned {
        copy_runs_buffered(&in_file, &out, &runs)?;
    }
    let write_elapsed = write_start.elapsed();
    out.flush()?;
    let sync_start = Instant::now();
    out.sync_all()?;
    let sync_elapsed = sync_start.elapsed();

    let out_len = out.metadata()?.len();
    if out_len != expected_size {
        return Err(ModelError::Invalid(format!(
            "repacked file size {out_len} != expected {expected_size}"
        )));
    }
    let expected_experts: u64 = subset_masks
        .iter()
        .map(|m| m.iter().map(|b| b.count_ones() as u64).sum::<u64>())
        .sum();
    if experts != expected_experts {
        return Err(ModelError::Invalid(format!(
            "repacked expert count {experts} != expected {expected_experts}"
        )));
    }
    Ok(PackStats {
        path: out_path.to_path_buf(),
        layers: cfg.moe_blocks.len(),
        experts,
        total_bytes: expected_size,
        write_elapsed,
        sync_elapsed,
        total_elapsed: write_elapsed + sync_elapsed,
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

    #[test]
    fn subset_mask_to_u32_matches_membership_bits() {
        let mut mask = [0u8; 64];
        for e in [0u32, 1, 31, 32, 33, 63, 64, 511] {
            mask[(e >> 3) as usize] |= 1u8 << (e & 7);
        }
        let words = subset_mask_to_u32(&mask);
        for e in 0..512u32 {
            let bit = (words[(e >> 5) as usize] >> (e & 31)) & 1 != 0;
            assert_eq!(bit, mask_contains(&mask, e), "expert {e}");
        }
        assert_eq!(subset_mask_to_u32(&FULL_MASK), [0xffff_ffffu32; 16]);
    }

    #[test]
    fn reap_json_parsing_maps_and_validates_layers() {
        let mut kept_a = Vec::new();
        for e in 0..12u32 {
            kept_a.push(e);
        }
        let mut kept_b = Vec::new();
        for e in 500..512u32 {
            kept_b.push(e);
        }
        let mut kept_c = Vec::new();
        for e in 100..112u32 {
            kept_c.push(e);
        }
        let json_body = |ka: &Vec<u32>, kb: &Vec<u32>, kc: &Vec<u32>| {
            format!(
                r#"{{
                    "orig_num_experts": 512,
                    "kept_num_experts": 12,
                    "kept_experts_per_layer": {{
                        "layers.5": {ka:?},
                        "layers.7": {kb:?},
                        "layers.9": {kc:?},
                        "mtp_layers.0": [0,1,2,3,4,5,6,7,8,9,10,11]
                    }}
                }}"#
            )
        };
        let json = json_body(&kept_a, &kept_b, &kept_c);
        let masks = parse_nivvis_reap_json_layers(&json, &[5, 7, 9]).expect("parse");
        assert_eq!(masks.len(), 3);
        for (mask, expect) in masks.iter().zip([&kept_a, &kept_b, &kept_c]) {
            assert_eq!(mask.iter().map(|b| b.count_ones() as usize).sum::<usize>(), 12);
            for e in expect {
                assert!(mask_contains(mask, *e), "expert {e}");
            }
        }
        // Mapping follows raw_layers order, not JSON key order.
        let masks_reordered =
            parse_nivvis_reap_json_layers(&json, &[9, 5, 7]).expect("reordered parse");
        assert!(mask_contains(&masks_reordered[0], 100));
        assert!(mask_contains(&masks_reordered[1], 0));
        assert!(mask_contains(&masks_reordered[2], 500));

        // < 10 kept experts must fail.
        let short: Vec<u32> = (0..9).collect();
        let json_short = json_body(&short, &kept_b, &kept_c);
        assert!(parse_nivvis_reap_json_layers(&json_short, &[5, 7, 9]).is_err());
        // Missing layer must fail.
        let json_missing = r#"{"kept_experts_per_layer":{"layers.5":[0,1,2,3,4,5,6,7,8,9]}}"#;
        assert!(parse_nivvis_reap_json_layers(json_missing, &[5, 7]).is_err());
        // Extra `layers.*` not in config must fail (mtp_layers.* ignored).
        let json_extra = r#"{"kept_experts_per_layer":{
            "layers.5":[0,1,2,3,4,5,6,7,8,9],
            "layers.6":[0,1,2,3,4,5,6,7,8,9],
            "mtp_layers.0":[0]}}"#;
        assert!(parse_nivvis_reap_json_layers(json_extra, &[5]).is_err());
        // Out-of-range expert id and duplicate id must fail.
        let mut bad = kept_a.clone();
        bad[0] = 512;
        let json_bad = json_body(&bad, &kept_b, &kept_c);
        assert!(parse_nivvis_reap_json_layers(&json_bad, &[5, 7, 9]).is_err());
        let mut dup = kept_a.clone();
        dup[1] = dup[0];
        let json_dup = json_body(&dup, &kept_b, &kept_c);
        assert!(parse_nivvis_reap_json_layers(&json_dup, &[5, 7, 9]).is_err());
    }

    #[test]
    fn reap_scores_topk_tie_break_and_validation() {
        let mut scores = vec![0f32; NCHK_NUM_LAYERS * NCHK_NUM_EXPERTS];
        // Layer 0: experts 3, 5, 100 tie at 7.0; expert 11 is NaN.
        for e in [3usize, 5, 100] {
            scores[e] = 7.0;
        }
        scores[11] = f32::NAN;
        // Layer 1: strictly increasing with expert id -> top 10 are 502..=511.
        for e in 0..NCHK_NUM_EXPERTS {
            scores[NCHK_NUM_EXPERTS + e] = e as f32;
        }
        let mut bytes = Vec::with_capacity(scores.len() * 4);
        for v in &scores {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let masks = masks_from_scores_bytes(&bytes, 10).expect("masks");
        assert_eq!(masks.len(), NCHK_NUM_LAYERS);
        for e in [3u32, 5, 100, 0, 1, 2, 4, 6, 7, 8] {
            assert!(mask_contains(&masks[0], e), "layer0 expected expert {e}");
        }
        for e in [9u32, 11, 10, 12] {
            assert!(!mask_contains(&masks[0], e), "layer0 unexpected expert {e}");
        }
        for e in 502u32..512 {
            assert!(mask_contains(&masks[1], e), "layer1 expected expert {e}");
        }
        assert!(!mask_contains(&masks[1], 501));
        // Validation errors.
        assert!(masks_from_scores_bytes(&bytes, 9).is_err());
        assert!(masks_from_scores_bytes(&bytes, 513).is_err());
        assert!(masks_from_scores_bytes(&bytes[..bytes.len() - 4], 10).is_err());
    }

    #[test]
    fn reap_json_real_nivvis_384_matches_checkpoint_layers() {
        let dir: PathBuf = std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| crate::DEFAULT_CHECKPOINT_DIR.to_string())
            .into();
        let json_path = dir.join("nivvis_reap_384.json");
        if !dir.join("params.json").exists() || !json_path.exists() {
            eprintln!("skipping (checkpoint/reap json not at {})", dir.display());
            return;
        }
        let cfg = Config::load(&dir).expect("config");
        let json = std::fs::read_to_string(&json_path).expect("read json");
        let masks = parse_nivvis_reap_json(&json, &cfg).expect("parse real json");
        assert_eq!(masks.len(), cfg.moe_blocks.len());
        let expected_raw = [
            5u32, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50,
            52, 54, 57, 59, 61, 64, 66,
        ];
        let raw: Vec<u32> = cfg.moe_blocks.iter().map(|m| m.raw_layer).collect();
        assert_eq!(raw, expected_raw);
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        let per = parsed["kept_experts_per_layer"].as_object().unwrap();
        for (i, &raw) in expected_raw.iter().enumerate() {
            let mask = masks[i];
            assert_eq!(
                mask.iter().map(|b| b.count_ones() as usize).sum::<usize>(),
                384,
                "raw layer {raw}"
            );
            let key = format!("layers.{raw}");
            let list = per.get(key.as_str()).unwrap().as_array().unwrap();
            for v in list {
                let e = v.as_u64().unwrap() as u32;
                assert!(mask_contains(&mask, e), "raw layer {raw} expert {e}");
            }
        }
    }
}
