//! Generic 4 KiB-aligned multi-model pack format (`.rpk` v2) & Blackwell NVFP4 scale swizzle.
//!
//! Eliminates the v1 `.nchk` 4096-byte header cap (max 29 MoE layers) while keeping
//! v1 `.nchk` byte-compatible for NemoChonk-Nano. Supports arbitrary layer counts
//! (e.g. 52 Muse-Glimmer dense layers, 40 Qwen4 MoE layers, 41 Nemotron-3.5 LatentMoE
//! layers, 24 Inkling-2-Mini layers), up to 8 slab classes, and offline Blackwell
//! `128x4` NVFP4 scale tile pre-swizzling.

use crate::{ModelError, Result};
use std::io::{Read, Write};

pub const RPK2_MAGIC: [u8; 8] = *b"RPK2\0\0\0\0";
pub const RPK2_VERSION: u32 = 2;
pub const RPK2_PAGE_BYTES: usize = 4096;
pub const RPK2_MAX_CLASSES: usize = 8;
const PREFIX_BYTES: usize = 96;
const LAYER_ENTRY_BYTES: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RecordFormat {
    Nvfp4Linear = 1,
    Nvfp4SwiGluMoe = 2,
    Nvfp4Relu2LatentMoe = 3,
    Mxfp8SwiGluMoe = 4,
    MuseDenseLayer = 5,
    Exl3Trellis = 6,
    LamqTrellis = 7,
}

impl RecordFormat {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            1 => Ok(Self::Nvfp4Linear),
            2 => Ok(Self::Nvfp4SwiGluMoe),
            3 => Ok(Self::Nvfp4Relu2LatentMoe),
            4 => Ok(Self::Mxfp8SwiGluMoe),
            5 => Ok(Self::MuseDenseLayer),
            6 => Ok(Self::Exl3Trellis),
            7 => Ok(Self::LamqTrellis),
            other => Err(ModelError::Invalid(format!("unknown RPK2 format tag {other}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpkLayerEntry {
    pub raw_layer_idx: u32,
    pub num_items: u32,
    pub class_id: u32,
    pub format: RecordFormat,
    pub data_offset: u64,
    pub record_bytes: u32,
    pub flags: u32,
    pub meta: [u64; 2],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpkHeader {
    pub model_family: u32,
    pub num_classes: u32,
    pub record_sizes: [u32; RPK2_MAX_CLASSES],
    pub header_bytes: u32,
    pub fingerprint: [u8; 32],
    pub layers: Vec<RpkLayerEntry>,
}

impl RpkHeader {
    pub fn aligned_header_bytes(num_layers: usize) -> usize {
        let raw = PREFIX_BYTES + num_layers * LAYER_ENTRY_BYTES;
        raw.next_multiple_of(RPK2_PAGE_BYTES)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.num_classes == 0 || self.num_classes as usize > RPK2_MAX_CLASSES {
            return Err(ModelError::Invalid(format!(
                "invalid RPK2 num_classes {}",
                self.num_classes
            )));
        }
        let needed = Self::aligned_header_bytes(self.layers.len());
        let header_bytes = (self.header_bytes as usize).max(needed);
        if !header_bytes.is_multiple_of(RPK2_PAGE_BYTES) {
            return Err(ModelError::Invalid("RPK2 header_bytes must be 4K-aligned".into()));
        }
        let mut buf = vec![0u8; header_bytes];
        buf[0..8].copy_from_slice(&RPK2_MAGIC);
        buf[8..12].copy_from_slice(&RPK2_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&self.model_family.to_le_bytes());
        buf[16..20].copy_from_slice(&(self.layers.len() as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&self.num_classes.to_le_bytes());
        buf[24..28].copy_from_slice(&(header_bytes as u32).to_le_bytes());
        for (i, &sz) in self.record_sizes.iter().enumerate() {
            let off = 32 + i * 4;
            buf[off..off + 4].copy_from_slice(&sz.to_le_bytes());
        }
        buf[64..96].copy_from_slice(&self.fingerprint);

        for (i, l) in self.layers.iter().enumerate() {
            let off = PREFIX_BYTES + i * LAYER_ENTRY_BYTES;
            buf[off..off + 4].copy_from_slice(&l.raw_layer_idx.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&l.num_items.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&l.class_id.to_le_bytes());
            buf[off + 12..off + 16].copy_from_slice(&(l.format as u32).to_le_bytes());
            buf[off + 16..off + 24].copy_from_slice(&l.data_offset.to_le_bytes());
            buf[off + 24..off + 28].copy_from_slice(&l.record_bytes.to_le_bytes());
            buf[off + 28..off + 32].copy_from_slice(&l.flags.to_le_bytes());
            buf[off + 32..off + 40].copy_from_slice(&l.meta[0].to_le_bytes());
            buf[off + 40..off + 48].copy_from_slice(&l.meta[1].to_le_bytes());
        }
        Ok(buf)
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self> {
        let mut prefix = [0u8; PREFIX_BYTES];
        r.read_exact(&mut prefix)?;
        if prefix[0..8] != RPK2_MAGIC {
            return Err(ModelError::Invalid("bad RPK2 magic".into()));
        }
        let ver = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
        if ver != RPK2_VERSION {
            return Err(ModelError::Invalid(format!("unsupported RPK2 version {ver}")));
        }
        let model_family = u32::from_le_bytes(prefix[12..16].try_into().unwrap());
        let num_layers = u32::from_le_bytes(prefix[16..20].try_into().unwrap()) as usize;
        let num_classes = u32::from_le_bytes(prefix[20..24].try_into().unwrap());
        let header_bytes = u32::from_le_bytes(prefix[24..28].try_into().unwrap());
        if num_classes == 0 || num_classes as usize > RPK2_MAX_CLASSES {
            return Err(ModelError::Invalid(format!("bad RPK2 num_classes {num_classes}")));
        }
        let min_bytes = Self::aligned_header_bytes(num_layers);
        if (header_bytes as usize) < min_bytes || !(header_bytes as usize).is_multiple_of(RPK2_PAGE_BYTES) {
            return Err(ModelError::Invalid(format!("bad RPK2 header_bytes {header_bytes}")));
        }
        let mut record_sizes = [0u32; RPK2_MAX_CLASSES];
        for (i, slot) in record_sizes.iter_mut().enumerate() {
            let off = 32 + i * 4;
            *slot = u32::from_le_bytes(prefix[off..off + 4].try_into().unwrap());
        }
        let mut fingerprint = [0u8; 32];
        fingerprint.copy_from_slice(&prefix[64..96]);

        let mut rest = vec![0u8; header_bytes as usize - PREFIX_BYTES];
        r.read_exact(&mut rest)?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let off = i * LAYER_ENTRY_BYTES;
            let e = &rest[off..off + LAYER_ENTRY_BYTES];
            layers.push(RpkLayerEntry {
                raw_layer_idx: u32::from_le_bytes(e[0..4].try_into().unwrap()),
                num_items: u32::from_le_bytes(e[4..8].try_into().unwrap()),
                class_id: u32::from_le_bytes(e[8..12].try_into().unwrap()),
                format: RecordFormat::from_u32(u32::from_le_bytes(e[12..16].try_into().unwrap()))?,
                data_offset: u64::from_le_bytes(e[16..24].try_into().unwrap()),
                record_bytes: u32::from_le_bytes(e[24..28].try_into().unwrap()),
                flags: u32::from_le_bytes(e[28..32].try_into().unwrap()),
                meta: [
                    u64::from_le_bytes(e[32..40].try_into().unwrap()),
                    u64::from_le_bytes(e[40..48].try_into().unwrap()),
                ],
            });
        }
        Ok(RpkHeader {
            model_family,
            num_classes,
            record_sizes,
            header_bytes,
            fingerprint,
            layers,
        })
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<()> {
        let bytes = self.encode()?;
        w.write_all(&bytes)?;
        Ok(())
    }
}

/// Pre-swizzle row-major FP8 E4M3 NVFP4 scales `[rows_raw, K/16]` into
/// Blackwell `sm_120a` `128x4` 512-byte MMA scale atoms (`[rows_pad/128, K/64, 512]`).
///
/// Exact bijection:
/// `offset(r, g) = ((r / 128) * (K / 64) + (g / 4)) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (g % 4)`
/// Rows `rows_raw..rows_pad` are zero-padded.
pub fn swizzle_nvfp4_scales_128x4(
    src: &[u8],
    rows_raw: usize,
    rows_pad: usize,
    k: usize,
    dst: &mut [u8],
) {
    assert!(rows_pad >= rows_raw && rows_pad.is_multiple_of(128));
    assert!(k.is_multiple_of(64));
    let g_cols = k / 16;
    let k_tiles = k / 64;
    assert_eq!(src.len(), rows_raw * g_cols);
    assert_eq!(dst.len(), rows_pad * g_cols);
    dst.fill(0);

    for r in 0..rows_raw {
        let r_tile = r / 128;
        let r_in = r % 128;
        let lane_row = (r_in % 32) * 16;
        let sub_tile = (r_in / 32) * 4;
        let src_row = &src[r * g_cols..(r + 1) * g_cols];
        for kt in 0..k_tiles {
            let base = (r_tile * k_tiles + kt) * 512 + lane_row + sub_tile;
            let g0 = kt * 4;
            dst[base] = src_row[g0];
            dst[base + 1] = src_row[g0 + 1];
            dst[base + 2] = src_row[g0 + 2];
            dst[base + 3] = src_row[g0 + 3];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rpk2_header_supports_52_and_41_layers_roundtrip() {
        let mut layers = Vec::new();
        let mut off = RpkHeader::aligned_header_bytes(52) as u64;
        for i in 0..52u32 {
            layers.push(RpkLayerEntry {
                raw_layer_idx: i,
                num_items: 1,
                class_id: 0,
                format: RecordFormat::MuseDenseLayer,
                data_offset: off,
                record_bytes: 272 * 1024 * 1024,
                flags: 0,
                meta: [i as u64, 0xdead_beef],
            });
            off += 272 * 1024 * 1024;
        }
        let hdr = RpkHeader {
            model_family: 1,
            num_classes: 1,
            record_sizes: [272 * 1024 * 1024, 0, 0, 0, 0, 0, 0, 0],
            header_bytes: RpkHeader::aligned_header_bytes(52) as u32,
            fingerprint: [0x42; 32],
            layers,
        };
        assert_eq!(hdr.header_bytes, 4096);
        let mut buf = Vec::new();
        hdr.write_to(&mut buf).unwrap();
        let parsed = RpkHeader::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(parsed, hdr);

        // 100 layers must automatically expand header to 8192 B (> 4096 B).
        assert_eq!(RpkHeader::aligned_header_bytes(100), 8192);
    }

    #[test]
    fn swizzle_nvfp4_scales_128x4_exact_bijection() {
        let rows = 256;
        let k = 128;
        let g_cols = k / 16; // 8
        let mut src = vec![0u8; rows * g_cols];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 37 + 11) % 127) as u8;
        }
        let mut dst = vec![0u8; rows * g_cols];
        swizzle_nvfp4_scales_128x4(&src, rows, rows, k, &mut dst);
        for r in 0..rows {
            for g in 0..g_cols {
                let expected_off = ((r / 128) * (k / 64) + (g / 4)) * 512
                    + (r % 32) * 16
                    + ((r % 128) / 32) * 4
                    + (g % 4);
                assert_eq!(dst[expected_off], src[r * g_cols + g], "r={r} g={g}");
            }
        }
    }
}
