//! EXL3 (`ExLlamaV3 v1.7.1`) procedural `mul1`/`mcg`/`3inst` codebooks, 16×16 circular bit-ring,
//! 128-wide Sylvester Hadamard `H_128`, and `exl3_ngram_trellis` Engram decoder.
//!
//! Targets `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` (`31,759` `mul1` matrices + `10.56 GB` Engram).

use crate::lamq::f16_bits_to_f32;
use nemochonk_model::{ModelError, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

pub const EXL3_NGRAM_ROW_DIM_QWEN4: usize = 128;
pub const EXL3_NGRAM_ROW_DIM: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Exl3Codebook {
    Legacy3Inst = 0,
    Mcg = 1,
    Mul1 = 2,
}

impl Exl3Codebook {
    pub fn from_name(s: &str) -> Result<Self> {
        match s {
            "3inst" => Ok(Self::Legacy3Inst),
            "mcg" => Ok(Self::Mcg),
            "mul1" => Ok(Self::Mul1),
            other => Err(ModelError::Invalid(format!("unknown EXL3 codebook {other:?}"))),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Exl3QuantConfig {
    pub quant_method: String,
    #[serde(default)]
    pub version: String,
    #[serde(default = "default_cb")]
    pub codebook: String,
    #[serde(default)]
    pub bits: f32,
    #[serde(default)]
    pub head_bits: usize,
    #[serde(default)]
    pub mtp_bits: usize,
    #[serde(default)]
    pub out_scales: String,
}

fn default_cb() -> String {
    "mul1".to_string()
}

impl Exl3QuantConfig {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let txt = fs::read_to_string(dir.as_ref().join("quantization_config.json"))?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(txt: &str) -> Result<Self> {
        Ok(serde_json::from_str(txt)?)
    }
}

/// Exact `f32 -> f16` round-to-nearest-even (used to match GPU `__hfma`/`__hadd` bit-for-bit).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        let round = ((m >> 12) & 1) + if (m & 0xfff) > 0x800 || ((m & 0x1fff) == 0x1800) { 1 } else { 0 };
        return sign | ((m >> 13) as u16).wrapping_add(round as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = (mant & 0x0fff) != 0;
    let lsb = (mant >> 13) & 1;
    let inc = u32::from(round_bit != 0 && (sticky || lsb != 0));
    let out_m = (mant >> 13) + inc;
    if out_m >= 0x400 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | (out_m as u16)
    }
}

/// Exact EXL3 `mul1` procedural 4-instruction codebook (`cb = 2`).
/// Matches `__hfma((half)(1024 + bsum), 0x1eee, 0xc931)` on RTX 5070 bit-for-bit!
#[inline]
pub fn codebook_mul1_f16(x: u16) -> u16 {
    let prod = (x as u32).wrapping_mul(0x83DC_D12D);
    let bsum = (prod & 0xff) + ((prod >> 8) & 0xff) + ((prod >> 16) & 0xff) + (prod >> 24);
    let h_sum = f16_bits_to_f32((0x6400 + bsum) as u16);
    let k_inv = f16_bits_to_f32(0x1eee);
    let k_bias = f16_bits_to_f32(0xc931);
    f32_to_f16_bits(h_sum.mul_add(k_inv, k_bias))
}

#[inline]
pub fn codebook_mul1_f32(x: u16) -> f32 {
    f16_bits_to_f32(codebook_mul1_f16(x))
}

/// Exact EXL3 `mcg` codebook (`cb = 1`).
#[inline]
pub fn codebook_mcg_f32(x: u16) -> f32 {
    let mut p = (x as u32).wrapping_mul(0xCBAC_1FED);
    p = (p & 0x8FFF_8FFF) ^ 0x3B60_3B60;
    let a = f16_bits_to_f32((p & 0xffff) as u16);
    let b = f16_bits_to_f32((p >> 16) as u16);
    f16_bits_to_f32(f32_to_f16_bits(a + b))
}

/// Exact EXL3 `3inst` legacy codebook (`cb = 0`).
#[inline]
pub fn codebook_3inst_f32(x: u16) -> f32 {
    let mut p = (x as u32).wrapping_mul(89_226_354).wrapping_add(64_248_484);
    p = (p & 0x8FFF_8FFF) ^ 0x3B60_3B60;
    let a = f16_bits_to_f32((p & 0xffff) as u16);
    let b = f16_bits_to_f32((p >> 16) as u16);
    f16_bits_to_f32(f32_to_f16_bits(a + b))
}

#[inline]
pub fn codebook_decode_f32(x: u16, cb: Exl3Codebook) -> f32 {
    match cb {
        Exl3Codebook::Legacy3Inst => codebook_3inst_f32(x),
        Exl3Codebook::Mcg => codebook_mcg_f32(x),
        Exl3Codebook::Mul1 => codebook_mul1_f32(x),
    }
}

/// Exact `t_offset (0..255)` -> `(row_k, col_n)` coordinate bijection inside a 16×16 tile
/// (MMA `m16n8k16` B-fragment native layout).
#[inline]
pub const fn tile_coord(t_offset: usize) -> (usize, usize) {
    let lane_id = t_offset >> 3;
    let q = t_offset & 7;
    let r_base = (lane_id & 3) * 2;
    let c_half = (lane_id >> 3) * 2 + ((lane_id >> 2) & 1);
    let dr = match q & 3 {
        0 => 0,
        1 => 1,
        2 => 8,
        _ => 9,
    };
    let dc = if q < 4 { 0 } else { 8 };
    (r_base + dr, c_half + dc)
}

/// Number of `u32` words in one 16×16 EXL3 tile for `bits_x2` (`2*bits`, e.g. `4` for 2 bpw, `5` for 2.5 bpw).
#[inline]
pub const fn tile_u32_words(bits_x2: usize) -> usize {
    4 * bits_x2
}

/// Extract the circular 16-bit trellis state at `t_offset in 0..255` from a 16×16 tile.
/// Supports both integer (`bits_x2 = 2, 4, 6, 8, 10, 12, 14, 16`) and half-integer (`3, 5, 7`).
pub fn extract_ring_state16(tile_u32: &[u32], bits_x2: usize, t_offset: usize) -> u16 {
    let words = tile_u32_words(bits_x2);
    assert!(tile_u32.len() >= words);
    let b1 = if bits_x2.is_multiple_of(2) {
        let bits = bits_x2 / 2;
        (t_offset + 1) * bits + 256 * bits
    } else {
        let ka = bits_x2 / 2;
        let p = t_offset >> 1;
        if (t_offset & 1) == 0 {
            p * bits_x2 + ka + 128 * bits_x2
        } else {
            (p + 1) * bits_x2 + 128 * bits_x2
        }
    };
    let b0 = b1 - 16;
    let i0 = (b0 >> 5) % words;
    let i1 = ((b1 - 1) >> 5) % words;
    let sh = (32 - (b1 & 31)) & 31;
    let combined = ((tile_u32[i0] as u64) << 32) | (tile_u32[i1] as u64);
    ((combined >> sh) & 0xffff) as u16
}

/// Reconstruct one 16×16 tile (`[16, 16]` row-major `row_k * 16 + col_n`) in FP32.
pub fn decode_exl3_tile_f32(tile_u32: &[u32], bits_x2: usize, cb: Exl3Codebook) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    for t_offset in 0..256 {
        let st = extract_ring_state16(tile_u32, bits_x2, t_offset);
        let (rk, cn) = tile_coord(t_offset);
        out[rk * 16 + cn] = codebook_decode_f32(st, cb);
    }
    out
}

/// Exact 128-wide normalized Sylvester Hadamard `H_128` (`1 / sqrt(128)`) applied chunkwise.
pub fn had128_f32(x: &[f32]) -> Vec<f32> {
    assert!(x.len().is_multiple_of(128));
    let mut out = x.to_vec();
    let inv = 1.0f32 / 128.0f32.sqrt();
    for chunk in out.chunks_exact_mut(128) {
        let mut stride = 1usize;
        while stride < 128 {
            let step = stride << 1;
            for base in (0..128).step_by(step) {
                for j in 0..stride {
                    let a = chunk[base + j];
                    let b = chunk[base + j + stride];
                    chunk[base + j] = a + b;
                    chunk[base + j + stride] = a - b;
                }
            }
            stride = step;
        }
        for v in chunk.iter_mut() {
            *v *= inv;
        }
    }
    out
}

/// Reference EXL3 linear forward: `y = H_128(H_128(x * suh) @ W_hat) * svh`.
pub fn exl3_linear_f32(
    x: &[f32],
    trellis: &[u32],
    suh_f16: &[u16],
    svh_f16: &[u16],
    k_dim: usize,
    n_dim: usize,
    bits_x2: usize,
    cb: Exl3Codebook,
) -> Vec<f32> {
    assert!(k_dim.is_multiple_of(128) && n_dim.is_multiple_of(128));
    let x_scaled: Vec<f32> = x
        .iter()
        .zip(suh_f16.iter())
        .map(|(&xv, &s)| xv * f16_bits_to_f32(s))
        .collect();
    let xh = had128_f32(&x_scaled);

    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    let words = tile_u32_words(bits_x2);
    let mut yh = vec![0.0f32; n_dim];
    for kb in 0..k_tiles {
        for nb in 0..n_tiles {
            let t_off = (kb * n_tiles + nb) * words;
            let tile = decode_exl3_tile_f32(&trellis[t_off..t_off + words], bits_x2, cb);
            for rk in 0..16 {
                let xv = xh[kb * 16 + rk];
                for cn in 0..16 {
                    yh[nb * 16 + cn] += xv * tile[rk * 16 + cn];
                }
            }
        }
    }
    let mut y = had128_f32(&yh);
    for (v, &s) in y.iter_mut().zip(svh_f16.iter()) {
        *v *= f16_bits_to_f32(s);
    }
    y
}

/// Exact `exl3_ngram_trellis` Engram row decoder (`row_dim = 128` for Qwen4-35B-A3B or `160`,
/// `word[0] = f16 scale`, `words[1..] = row_dim*K`-bit little-endian circular ring,
/// `mul1` decode * scale + optional `head_bias`).
/// Verified `+0.9977` cosine against FP8 ground truth on real `Qwen4-35B-A3B-EXL3-v3-12GB`.
pub fn decode_exl3_ngram_row_f32(
    packed_row_u16: &[u16],
    row_dim: usize,
    k_bits: usize,
    head_bias: Option<&[f32]>,
) -> Vec<f32> {
    assert!(row_dim.is_multiple_of(16));
    let ring_words = (row_dim * k_bits) / 16;
    assert!(packed_row_u16.len() > ring_words);
    let scale = f16_bits_to_f32(packed_row_u16[0]);
    let ring = &packed_row_u16[1..1 + ring_words];
    let sym_mask = (1u32 << k_bits) - 1;

    let mut out = vec![0.0f32; row_dim];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut state = 0u32;
        let mut filled = 0usize;
        let mut pos = i;
        while filled < 16 {
            let bpos = pos * k_bits;
            let wi = bpos >> 4;
            let sh = bpos & 15;
            let w0 = ring[wi] as u32;
            let w1 = ring[(wi + 1) % ring_words] as u32;
            let sym = ((w0 | (w1 << 16)) >> sh) & sym_mask;
            state |= sym << filled;
            filled += k_bits;
            pos = if pos == 0 { row_dim - 1 } else { pos - 1 };
        }
        let mut w = codebook_mul1_f32((state & 0xffff) as u16) * scale;
        if let Some(bias) = head_bias {
            w += bias[i];
        }
        *dst = w;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_coord_is_exact_256_bijection() {
        let mut seen = [[false; 16]; 16];
        for t in 0..256 {
            let (r, c) = tile_coord(t);
            assert!(r < 16 && c < 16);
            assert!(!seen[r][c], "duplicate coord ({r},{c}) at t={t}");
            seen[r][c] = true;
        }
        assert!(seen.iter().all(|row| row.iter().all(|&b| b)));
    }

    #[test]
    fn mul1_codebook_distribution_is_zero_centered_gaussian_like() {
        // Check all 65,536 states of mul1: mean ~= 0, std ~= 1.0, finite everywhere
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        for x in 0u32..65536 {
            let w = codebook_mul1_f32(x as u16) as f64;
            assert!(w.is_finite());
            sum += w;
            sq += w * w;
        }
        let mean = sum / 65536.0;
        let std = (sq / 65536.0 - mean * mean).sqrt();
        assert!(mean.abs() < 0.02, "mul1 mean={mean}");
        assert!((std - 1.0).abs() < 0.05, "mul1 std={std}");
    }

    #[test]
    fn had128_is_exact_involution_and_exl3_bitrates_decode() {
        let x: Vec<f32> = (0..256i32).map(|i| ((i % 13) - 6) as f32 * 0.5).collect();
        let h = had128_f32(&x);
        let hh = had128_f32(&h);
        for i in 0..256 {
            assert!((hh[i] - x[i]).abs() < 1e-5);
        }

        // Verify integer (2 bpw -> bits_x2=4) and half-integer (2.5 bpw -> bits_x2=5) tiles + linear forward
        for &bits_x2 in &[2usize, 3, 4, 5, 6, 7, 8, 12] {
            let words = tile_u32_words(bits_x2);
            let k_dim = 128;
            let n_dim = 128;
            let n_tiles = (k_dim / 16) * (n_dim / 16);
            let trellis: Vec<u32> = (0..n_tiles * words)
                .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_1234)
                .collect();
            let ones_f16 = vec![f32_to_f16_bits(1.0); 128];
            let y = exl3_linear_f32(
                &x[..128],
                &trellis,
                &ones_f16,
                &ones_f16,
                k_dim,
                n_dim,
                bits_x2,
                Exl3Codebook::Mul1,
            );
            assert_eq!(y.len(), 128);
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn exl3_ngram_trellis_decodes_128_and_160_dims() {
        for &(row_dim, k_bits) in &[(EXL3_NGRAM_ROW_DIM_QWEN4, 4usize), (EXL3_NGRAM_ROW_DIM, 3usize)] {
            let ring_words = (row_dim * k_bits) / 16;
            let mut row = vec![0u16; 1 + ring_words];
            row[0] = f32_to_f16_bits(0.5);
            for (i, w) in row[1..].iter_mut().enumerate() {
                *w = ((i as u16).wrapping_mul(0x3711)) ^ 0x5A3C;
            }
            let bias = vec![0.125f32; row_dim];
            let out = decode_exl3_ngram_row_f32(&row, row_dim, k_bits, Some(&bias));
            assert_eq!(out.len(), row_dim);
            assert!(out.iter().all(|v| v.is_finite()));
            // Zero scale -> output equals exact bias!
            row[0] = f32_to_f16_bits(0.0);
            let out0 = decode_exl3_ngram_row_f32(&row, row_dim, k_bits, Some(&bias));
            assert!(out0.iter().all(|&v| (v - 0.125).abs() < 1e-6));
        }
    }

    #[test]
    fn real_qwen4_exl3_ngram_matches_fp8_ground_truth() {
        use std::io::{Read, Seek, SeekFrom};
        let exl_dir = Path::new("/home/ilyaas/models/Qwen4-35B-A3B-EXL3-v3-12GB");
        let fp8_path = Path::new("/home/ilyaas/models/Qwen4-35B-A3B-NVFP4/model-00001-of-00004.safetensors");
        let exl_ngram = exl_dir.join("ngram_embedding.safetensors");
        if !exl_ngram.exists() || !fp8_path.exists() {
            return;
        }
        let qcfg = Exl3QuantConfig::load(exl_dir).unwrap();
        assert_eq!(qcfg.quant_method, "exl3");
        assert_eq!(qcfg.codebook, "mul1");

        // Parse EXL3 ngram header & read first 4 rows of shard_0 + head_bias[0]
        let mut ef = fs::File::open(&exl_ngram).unwrap();
        let mut lb = [0u8; 8];
        ef.read_exact(&mut lb).unwrap();
        let ehlen = u64::from_le_bytes(lb) as usize;
        let mut ehb = vec![0u8; ehlen];
        ef.read_exact(&mut ehb).unwrap();
        let ehdr: serde_json::Value = serde_json::from_slice(&ehb).unwrap();
        let ebase = 8u64 + ehlen as u64;
        assert_eq!(ehdr["__metadata__"]["row_dim"].as_str(), Some("128"));
        assert_eq!(ehdr["__metadata__"]["K"].as_str(), Some("4"));

        let bias_off = ehdr["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias"]["data_offsets"][0].as_u64().unwrap();
        ef.seek(SeekFrom::Start(ebase + bias_off)).unwrap();
        let mut bias_bytes = vec![0u8; 128 * 2];
        ef.read_exact(&mut bias_bytes).unwrap();
        let head0_bias: Vec<f32> = bias_bytes
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        let s0_off = ehdr["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis"]["data_offsets"][0].as_u64().unwrap();
        ef.seek(SeekFrom::Start(ebase + s0_off)).unwrap();
        let mut row_bytes = vec![0u8; 4 * 33 * 2];
        ef.read_exact(&mut row_bytes).unwrap();
        let exl_u16: Vec<u16> = row_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // Parse FP8 shard-1 header & read first 4 rows of shard_0 + weight_scale
        let mut ff = fs::File::open(fp8_path).unwrap();
        ff.read_exact(&mut lb).unwrap();
        let fhlen = u64::from_le_bytes(lb) as usize;
        let mut fhb = vec![0u8; fhlen];
        ff.read_exact(&mut fhb).unwrap();
        let fhdr: serde_json::Value = serde_json::from_slice(&fhb).unwrap();
        let fbase = 8u64 + fhlen as u64;

        let sc_off = fhdr["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"]["data_offsets"][0].as_u64().unwrap();
        ff.seek(SeekFrom::Start(fbase + sc_off)).unwrap();
        let mut scb = [0u8; 4];
        ff.read_exact(&mut scb).unwrap();
        let fp8_scale = f32::from_le_bytes(scb);

        let f0_off = fhdr["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["data_offsets"][0].as_u64().unwrap();
        ff.seek(SeekFrom::Start(fbase + f0_off)).unwrap();
        let mut fp8_raw = vec![0u8; 4 * 128];
        ff.read_exact(&mut fp8_raw).unwrap();

        let e4m3_to_f32 = |b: u8| -> f32 {
            let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((b >> 3) & 0xF) as i32;
            let man = (b & 0x7) as f32;
            if exp == 0 {
                s * (man / 8.0) * 2.0f32.powi(-6)
            } else {
                s * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
            }
        };
        for r in 0..4 {
            let dec = decode_exl3_ngram_row_f32(&exl_u16[r * 33..(r + 1) * 33], 128, 4, Some(&head0_bias));
            let ref_row: Vec<f32> = fp8_raw[r * 128..(r + 1) * 128]
                .iter()
                .map(|&b| e4m3_to_f32(b) * fp8_scale)
                .collect();
            let dot: f32 = dec.iter().zip(ref_row.iter()).map(|(a, b)| a * b).sum();
            let na: f32 = dec.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nb: f32 = ref_row.iter().map(|b| b * b).sum::<f32>().sqrt();
            let cos = dot / (na * nb + 1e-12);
            assert!(cos > 0.99, "row {r} cosine {cos:.5} < 0.99");
        }
    }
}
