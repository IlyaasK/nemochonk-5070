//! AbsVQ codebooks (base64 from docs/SPEC.md), exact CPU FP32 reference dequantizers,
//! Hadamard-256, activation and numeric conversions.

use crate::codebooks_b64::{
    ABSVQ4D_U8_K256_B64, ABSVQ8D_U8_K16_B64, ABSVQ8D_U8_K256_B64,
};
use crate::{ModelError, Result};

pub const ABSVQ4D_U8_K256_LEN: usize = 1024;
pub const ABSVQ8D_U8_K16_LEN: usize = 128;
pub const ABSVQ8D_U8_K256_LEN: usize = 2048;

pub const ABSVQ4D_SHA256: &str = "f5b1c4ff9a7b26020f5f17eb9b6d924b17fae229c1947f9a9beba8b9a6539866";
pub const ABSVQ8D_K16_SHA256: &str = "a9ac7eb95f76c764bc769aecb352f4482461d1829684433170d6b5251cf46c95";
pub const ABSVQ8D_K256_SHA256: &str = "ddc8c85466fb7c2459cd48a414053f584987854af563b5d64231a30def305e32";

const fn b64_val(c: u8) -> u32 {
    match c {
        b'A'..=b'Z' => (c - b'A') as u32,
        b'a'..=b'z' => (c - b'a') as u32 + 26,
        b'0'..=b'9' => (c - b'0') as u32 + 52,
        b'+' => 62,
        b'/' => 63,
        _ => 0,
    }
}

const fn decode_b64<const N: usize>(src: &str) -> [u8; N] {
    let bytes = src.as_bytes();
    assert!(bytes.len().is_multiple_of(4));
    let mut out = [0u8; N];
    let mut i = 0usize;
    let mut o = 0usize;
    while i < bytes.len() {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        let b2 = bytes[i + 2];
        let b3 = bytes[i + 3];
        let v = (b64_val(b0) << 18) | (b64_val(b1) << 12) | (b64_val(b2) << 6) | b64_val(b3);
        if o < N {
            out[o] = (v >> 16) as u8;
            o += 1;
        }
        if b2 != b'='
            && o < N {
                out[o] = (v >> 8) as u8;
                o += 1;
            }
        if b3 != b'='
            && o < N {
                out[o] = v as u8;
                o += 1;
            }
        i += 4;
    }
    assert!(o == N);
    out
}

pub static ABSVQ4D_U8_K256: [u8; ABSVQ4D_U8_K256_LEN] = decode_b64(ABSVQ4D_U8_K256_B64);
pub static ABSVQ8D_U8_K16: [u8; ABSVQ8D_U8_K16_LEN] = decode_b64(ABSVQ8D_U8_K16_B64);
pub static ABSVQ8D_U8_K256: [u8; ABSVQ8D_U8_K256_LEN] = decode_b64(ABSVQ8D_U8_K256_B64);

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

#[inline]
pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_bits(x))
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * 2f32.powi(-24)
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            return f32::NAN;
        }
    } else {
        (1.0 + (mant as f32) / 1024.0) * 2f32.powi(exp - 15)
    };
    if sign != 0 {
        -out
    } else {
        out
    }
}

pub fn f16_from_le_bytes(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let nan_mant = ((mant >> 13) as u16).max(1);
        return sign | 0x7c00 | nan_mant | 0x0200;
    }

    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let q = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut h_mant = q as u16;
        if rem > half || (rem == half && (q & 1) == 1) {
            h_mant += 1;
        }
        if h_mant >= 0x400 {
            return sign | 0x0400;
        }
        return sign | h_mant;
    }

    // Normal: round 23-bit mantissa to 10 bits, ties to even.
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + lsb;
    let mut h_mant = (rounded >> 13) as u16;
    let mut h_exp = e;
    if h_mant >= 0x400 {
        h_mant = 0;
        h_exp += 1;
        if h_exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((h_exp as u16) << 10) | h_mant
}

/// E2M1 nibble -> value (bit 3 = sign, bits 2..0 = magnitude table).
#[inline]
pub fn e2m1_decode_nibble(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0xf) as usize]
}

/// E2M1 encode rule from SPEC §2.4 (`e2m1_encode_nibble`).
#[inline]
pub fn e2m1_encode_nibble(u: f32) -> u8 {
    let sgn = if u < 0.0 { 8 } else { 0 };
    let a = u.abs();
    let mag = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a < 5.00 {
        6
    } else {
        7
    };
    sgn | mag
}

/// UE8M0 scale byte -> F32 (`s==0 ? 0 : f32::from_bits(s << 23)`).
#[inline]
pub fn e8m0_to_f32(s: u8) -> f32 {
    if s == 0 {
        0.0
    } else {
        f32::from_bits((s as u32) << 23)
    }
}

/// FP8 E4M3FN decode (0x7F/0xFF are NaN; 0x7E = 448, 0xFE = -448).
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = byte & 0x80;
    let exp = (byte >> 3) & 0x0f;
    let mant = byte & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    let v = if exp == 0 {
        (mant as f32) * 2f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2f32.powi(exp as i32 - 7)
    };
    if sign != 0 {
        -v
    } else {
        v
    }
}

/// FP8 E4M3FN encode: clamp ±448, RNE mantissa, subnormal if exp < -6, saturate 0x7E.
pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let ax = x.abs();
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    if ax < 2f32.powi(-6) {
        let q = (ax * 512.0).round_ties_even() as u32;
        if q >= 8 {
            return sign | 0x08;
        }
        return sign | (q as u8);
    }
    let exp_unbiased = ((ax.to_bits() >> 23) & 0xff) as i32 - 127;
    let sig = ax / 2f32.powi(exp_unbiased); // [1, 2)
    let mut m = ((sig - 1.0) * 8.0).round_ties_even() as i32;
    let mut ef = exp_unbiased + 7;
    if m >= 8 {
        m = 0;
        ef += 1;
    }
    if ef > 15 || (ef == 15 && m > 6) {
        return sign | 0x7e;
    }
    sign | ((ef as u8) << 3) | (m as u8)
}

/// `clamped_relu2(x) = bf16(max(0, bf16(16*tanh(clamp(x/16, -10, 10))))^2)`.
#[inline]
pub fn clamped_relu2(x: f32) -> f32 {
    let clamped = (x / 16.0).clamp(-10.0, 10.0);
    let c = round_bf16(16.0 * clamped.tanh());
    let r = c.max(0.0);
    round_bf16(r * r)
}

// ---------------------------------------------------------------------------
// H_256
// ---------------------------------------------------------------------------

/// In-place `H_256 = (1/16) * H_2^{⊗8}` on every contiguous 256-element chunk.
pub fn fwht_256_inplace(v: &mut [f32]) {
    assert!(!v.is_empty() && v.len().is_multiple_of(256));
    for chunk in v.chunks_exact_mut(256) {
        let mut stride = 1usize;
        while stride < 256 {
            let step = stride * 2;
            let mut base = 0usize;
            while base < 256 {
                for idx in base..base + stride {
                    let lo = chunk[idx];
                    let hi = chunk[idx + stride];
                    chunk[idx] = lo + hi;
                    chunk[idx + stride] = lo - hi;
                }
                base += step;
            }
            stride = step;
        }
        for x in chunk.iter_mut() {
            *x *= 0.0625;
        }
    }
}

// ---------------------------------------------------------------------------
// Reference dequantizers
// ---------------------------------------------------------------------------

fn scale_for_lane(scales_f16: &[u8], global_elem: usize, group_shift: u32) -> Result<f32> {
    if !(3..=20).contains(&group_shift) {
        return Err(ModelError::Invalid(format!(
            "invalid group_shift {group_shift}"
        )));
    }
    let s_idx = global_elem >> group_shift;
    let off = s_idx * 2;
    let pair = scales_f16.get(off..off + 2).ok_or_else(|| {
        ModelError::Invalid(format!(
            "AbsVQ scale buffer too short: need {} bytes, got {}",
            off + 2,
            scales_f16.len()
        ))
    })?;
    Ok(f16_from_le_bytes(pair))
}

fn validate_absvq(
    name: &str,
    payload: &[u8],
    scales_f16: &[u8],
    group_shift: u32,
    out_len: usize,
    chunk_bytes: usize,
) -> Result<usize> {
    if out_len == 0 || !out_len.is_multiple_of(256) {
        return Err(ModelError::Invalid(format!(
            "{name}: out length {out_len} must be a positive multiple of 256"
        )));
    }
    let chunks = out_len / 256;
    let expected_payload = chunks * chunk_bytes;
    if payload.len() != expected_payload {
        return Err(ModelError::Invalid(format!(
            "{name}: payload length {} != expected {expected_payload}",
            payload.len()
        )));
    }
    if !(3..=20).contains(&group_shift) {
        return Err(ModelError::Invalid(format!(
            "{name}: invalid group_shift {group_shift}"
        )));
    }
    let group = 1usize << group_shift;
    if !out_len.is_multiple_of(group) {
        return Err(ModelError::Invalid(format!(
            "{name}: out length {out_len} not divisible by group {group}"
        )));
    }
    let expected_scales = (out_len >> group_shift) * 2;
    if scales_f16.len() < expected_scales {
        return Err(ModelError::Invalid(format!(
            "{name}: scale bytes {} < expected {expected_scales}",
            scales_f16.len()
        )));
    }
    Ok(chunks)
}

/// AbsVQ-4D-256: 96 payload bytes + one F16 scale per 256-group (g256 with group_shift=8).
pub fn dequant_absvq4d256(
    payload: &[u8],
    scales_f16: &[u8],
    group_shift: u32,
    out: &mut [f32],
) -> Result<()> {
    let chunks = validate_absvq(
        "absvq4d256",
        payload,
        scales_f16,
        group_shift,
        out.len(),
        96,
    )?;
    for c in 0..chunks {
        let chunk = &payload[c * 96..(c + 1) * 96];
        let mut rot = [0f32; 256];
        for lane in 0..32usize {
            let idx0 = chunk[2 * lane] as usize;
            let idx1 = chunk[2 * lane + 1] as usize;
            let sgn = chunk[64 + lane];
            let scale = scale_for_lane(scales_f16, c * 256 + lane * 8, group_shift)?;
            let c0 = &ABSVQ4D_U8_K256[idx0 * 4..idx0 * 4 + 4];
            let c1 = &ABSVQ4D_U8_K256[idx1 * 4..idx1 * 4 + 4];
            for j in 0..4 {
                let v0 = (c0[j] as f32 / 64.0) * if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                let v1 =
                    (c1[j] as f32 / 64.0) * if (sgn >> (j + 4)) & 1 != 0 { -1.0 } else { 1.0 };
                rot[lane * 8 + j] = v0 * scale;
                rot[lane * 8 + 4 + j] = v1 * scale;
            }
        }
        fwht_256_inplace(&mut rot);
        out[c * 256..(c + 1) * 256].copy_from_slice(&rot);
    }
    Ok(())
}

/// AbsVQ-8D-16: 48 payload bytes + one F16 scale per 256-group.
pub fn dequant_absvq8d16(
    payload: &[u8],
    scales_f16: &[u8],
    group_shift: u32,
    out: &mut [f32],
) -> Result<()> {
    let chunks = validate_absvq(
        "absvq8d16",
        payload,
        scales_f16,
        group_shift,
        out.len(),
        48,
    )?;
    for c in 0..chunks {
        let chunk = &payload[c * 48..(c + 1) * 48];
        let mut rot = [0f32; 256];
        for lane in 0..32usize {
            let nib = chunk[lane >> 1];
            let idx = if lane % 2 == 0 { nib & 0xf } else { nib >> 4 } as usize;
            let sgn = chunk[16 + lane];
            let scale = scale_for_lane(scales_f16, c * 256 + lane * 8, group_shift)?;
            let cb = &ABSVQ8D_U8_K16[idx * 8..idx * 8 + 8];
            for j in 0..8 {
                let v = (cb[j] as f32 / 64.0) * if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                rot[lane * 8 + j] = v * scale;
            }
        }
        fwht_256_inplace(&mut rot);
        out[c * 256..(c + 1) * 256].copy_from_slice(&rot);
    }
    Ok(())
}

/// AbsVQ-8D-256 (MTP W1): 64 payload bytes (32 LE u16 codes) + one F16 scale per 256-group.
pub fn dequant_absvq8d256(
    payload: &[u8],
    scales_f16: &[u8],
    group_shift: u32,
    out: &mut [f32],
) -> Result<()> {
    let chunks = validate_absvq(
        "absvq8d256",
        payload,
        scales_f16,
        group_shift,
        out.len(),
        64,
    )?;
    for c in 0..chunks {
        let chunk = &payload[c * 64..(c + 1) * 64];
        let mut rot = [0f32; 256];
        for lane in 0..32usize {
            let code = u16::from_le_bytes([chunk[lane * 2], chunk[lane * 2 + 1]]);
            let idx = (code & 0xff) as usize;
            let sgn = (code >> 8) as u8;
            let scale = scale_for_lane(scales_f16, c * 256 + lane * 8, group_shift)?;
            let cb = &ABSVQ8D_U8_K256[idx * 8..idx * 8 + 8];
            for j in 0..8 {
                let sign = if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                rot[lane * 8 + j] = (cb[j] as f32 / 64.0) * sign * scale;
            }
        }
        fwht_256_inplace(&mut rot);
        out[c * 256..(c + 1) * 256].copy_from_slice(&rot);
    }
    Ok(())
}

/// OCP MXFP4: payload bytes pack two E2M1 nibbles (low = even element); one UE8M0 byte per 32.
pub fn dequant_mxfp4(payload: &[u8], scales: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != payload.len() * 2 {
        return Err(ModelError::Invalid(format!(
            "mxfp4: out length {} != payload*2 ({})",
            out.len(),
            payload.len() * 2
        )));
    }
    if !out.len().is_multiple_of(32) {
        return Err(ModelError::Invalid(format!(
            "mxfp4: out length {} not a multiple of 32",
            out.len()
        )));
    }
    let expected_scales = out.len() / 32;
    if scales.len() != expected_scales {
        return Err(ModelError::Invalid(format!(
            "mxfp4: scale bytes {} != {expected_scales}",
            scales.len()
        )));
    }
    for (i, &byte) in payload.iter().enumerate() {
        let scale = e8m0_to_f32(scales[i / 16]);
        out[i * 2] = e2m1_decode_nibble(byte & 0x0f) * scale;
        out[i * 2 + 1] = e2m1_decode_nibble(byte >> 4) * scale;
    }
    Ok(())
}

/// Symmetric per-row INT8 dequantization: `out[i] = q[i] as f32 * scale`.
pub fn dequant_int8(q: &[i8], scale: f32, out: &mut [f32]) -> Result<()> {
    if out.len() != q.len() {
        return Err(ModelError::Invalid(format!(
            "int8: out length {} != q length {}",
            out.len(),
            q.len()
        )));
    }
    for (o, &v) in out.iter_mut().zip(q) {
        *o = (v as f32) * scale;
    }
    Ok(())
}

/// Same as [`dequant_int8`] but reads raw safetensors `I8` bytes as signed.
pub fn dequant_int8_bytes(q: &[u8], scale: f32, out: &mut [f32]) -> Result<()> {
    if out.len() != q.len() {
        return Err(ModelError::Invalid(format!(
            "int8: out length {} != q length {}",
            out.len(),
            q.len()
        )));
    }
    for (o, &b) in out.iter_mut().zip(q) {
        *o = ((b as i8) as f32) * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::{sha256, to_hex};

    #[test]
    fn codebook_lengths_and_sha256() {
        assert_eq!(ABSVQ4D_U8_K256.len(), ABSVQ4D_U8_K256_LEN);
        assert_eq!(ABSVQ8D_U8_K16.len(), ABSVQ8D_U8_K16_LEN);
        assert_eq!(ABSVQ8D_U8_K256.len(), ABSVQ8D_U8_K256_LEN);
        assert_eq!(
            to_hex(&sha256(&ABSVQ4D_U8_K256)),
            ABSVQ4D_SHA256,
            "absvq4d_u8_k256.bin"
        );
        assert_eq!(
            to_hex(&sha256(&ABSVQ8D_U8_K16)),
            ABSVQ8D_K16_SHA256,
            "absvq8d_u8_k16.bin"
        );
        assert_eq!(
            to_hex(&sha256(&ABSVQ8D_U8_K256)),
            ABSVQ8D_K256_SHA256,
            "absvq8d_u8_k256.bin"
        );
    }

    #[test]
    fn h256_involution() {
        let orig: Vec<f32> = (0..256)
            .map(|i| (((i * 37) % 101) as f32) - 50.0)
            .collect();
        let mut v = orig.clone();
        fwht_256_inplace(&mut v);
        fwht_256_inplace(&mut v);
        for (a, b) in orig.iter().zip(&v) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        // Multi-chunk row.
        let mut row: Vec<f32> = orig.iter().chain(orig.iter()).copied().collect();
        fwht_256_inplace(&mut row);
        fwht_256_inplace(&mut row);
        for (a, b) in orig.iter().cycle().take(512).zip(&row) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn conversion_tests() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f808000)), 0x3f80);
        let tie_up = f32::from_bits(0x3f818000);
        assert_eq!(f32_to_bf16_bits(tie_up), 0x3f82);

        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(2f32.powi(-14)), 0x0400);
        assert_eq!(f32_to_f16_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);

        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xfe), -448.0);
        assert_eq!(fp8_e4m3_to_f32(0x08), 2f32.powi(-6));
        assert_eq!(fp8_e4m3_to_f32(0x01), 2f32.powi(-9));
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
        assert_eq!(f32_to_fp8_e4m3(1.0), 0x38);
        assert_eq!(f32_to_fp8_e4m3(448.0), 0x7e);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7e);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xfe);
        assert_eq!(f32_to_fp8_e4m3(0.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3(0.5), 0x30);
        assert_eq!(f32_to_fp8_e4m3(2f32.powi(-6)), 0x08);
        assert_eq!(f32_to_fp8_e4m3(2f32.powi(-9)), 0x01);
        for b in 0u16..=0xfe {
            let b = b as u8;
            let v = fp8_e4m3_to_f32(b);
            if !v.is_nan() {
                assert_eq!(f32_to_fp8_e4m3(v), b, "roundtrip byte {b:#04x}");
            }
        }

        assert_eq!(e2m1_decode_nibble(0), 0.0);
        assert_eq!(e2m1_decode_nibble(1), 0.5);
        assert_eq!(e2m1_decode_nibble(2), 1.0);
        assert_eq!(e2m1_decode_nibble(7), 6.0);
        assert_eq!(e2m1_decode_nibble(9), -0.5);
        assert_eq!(e2m1_decode_nibble(15), -6.0);
        assert_eq!(e2m1_encode_nibble(0.24), 0);
        assert_eq!(e2m1_encode_nibble(0.26), 1);
        assert_eq!(e2m1_encode_nibble(0.8), 2);
        assert_eq!(e2m1_encode_nibble(1.3), 3);
        assert_eq!(e2m1_encode_nibble(1.8), 4);
        assert_eq!(e2m1_encode_nibble(2.6), 5);
        assert_eq!(e2m1_encode_nibble(3.6), 6);
        assert_eq!(e2m1_encode_nibble(5.1), 7);
        assert_eq!(e2m1_encode_nibble(-1.1), 2 | 8);
        assert_eq!(e8m0_to_f32(0), 0.0);
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
    }

    #[test]
    fn clamped_relu2_tests() {
        assert_eq!(clamped_relu2(0.0), 0.0);
        assert_eq!(clamped_relu2(-5.0), 0.0);
        assert_eq!(clamped_relu2(1e9), 256.0);
        let x = 16.0f32;
        let clamped = (x / 16.0).clamp(-10.0, 10.0);
        let expected = round_bf16(round_bf16(16.0 * clamped.tanh()).powi(2));
        assert_eq!(clamped_relu2(x), expected);
        assert!(clamped_relu2(x) > 100.0 && clamped_relu2(x) < 200.0);
    }

    #[test]
    fn dequant_absvq4d256_reference() {
        // One 256-group, scale = 1.0, codes 0, signs 0.
        let mut payload = vec![0u8; 96];
        payload[0] = 0;
        let scales = [0x00u8, 0x3c]; // f16 1.0 LE
        let mut out = vec![0f32; 256];
        dequant_absvq4d256(&payload, &scales, 8, &mut out).unwrap();
        let mut expected_rot = [0f32; 256];
        for lane in 0..32 {
            for j in 0..4 {
                // idx0 = idx1 = 0 -> both centroids are cb4d[0*4 + j].
                expected_rot[lane * 8 + j] = ABSVQ4D_U8_K256[j] as f32 / 64.0;
                expected_rot[lane * 8 + 4 + j] = ABSVQ4D_U8_K256[j] as f32 / 64.0;
            }
        }
        fwht_256_inplace(&mut expected_rot);
        for (a, b) in out.iter().zip(&expected_rot) {
            assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
        }

        // Sign bits on lane 0 and nonzero indices.
        let mut payload2 = vec![0u8; 96];
        payload2[0] = 1; // idx0 = 1
        payload2[1] = 2; // idx1 = 2
        payload2[64] = 0b0001_0001; // negate j=0 and j=4
        let scales2 = f32_to_f16_bits(0.5).to_le_bytes();
        let mut out2 = vec![0f32; 256];
        dequant_absvq4d256(&payload2, &scales2, 8, &mut out2).unwrap();
        let mut expected_rot2 = [0f32; 256];
        for lane in 0..32 {
            let (i0, i1) = if lane == 0 { (1, 2) } else { (0, 0) };
            let sgn = if lane == 0 { 0b0001_0001u8 } else { 0 };
            for j in 0..4 {
                let s = if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                expected_rot2[lane * 8 + j] = s * (ABSVQ4D_U8_K256[i0 * 4 + j] as f32 / 64.0) * 0.5;
                let s2 = if (sgn >> (j + 4)) & 1 != 0 { -1.0 } else { 1.0 };
                expected_rot2[lane * 8 + 4 + j] =
                    s2 * (ABSVQ4D_U8_K256[i1 * 4 + j] as f32 / 64.0) * 0.5;
            }
        }
        fwht_256_inplace(&mut expected_rot2);
        for (a, b) in out2.iter().zip(&expected_rot2) {
            assert!((a - b).abs() <= 1e-6);
        }
    }

    #[test]
    fn dequant_absvq8d16_reference() {
        let mut payload = vec![0u8; 48];
        payload[0] = 0x10; // lane 0 low nibble 0, lane 1 high nibble 1
        payload[16] = 0x80; // lane 0 sign bit 7
        let scales = f32_to_f16_bits(1.0).to_le_bytes();
        let mut out = vec![0f32; 256];
        dequant_absvq8d16(&payload, &scales, 8, &mut out).unwrap();
        let mut expected_rot = [0f32; 256];
        for lane in 0..32 {
            let idx = match lane {
                0 => 0,
                1 => 1,
                _ => 0,
            };
            let sgn = if lane == 0 { 0x80u8 } else { 0 };
            for j in 0..8 {
                let s = if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                expected_rot[lane * 8 + j] =
                    s * (ABSVQ8D_U8_K16[idx * 8 + j] as f32 / 64.0);
            }
        }
        fwht_256_inplace(&mut expected_rot);
        for (a, b) in out.iter().zip(&expected_rot) {
            assert!((a - b).abs() <= 1e-6);
        }
        // Wrong payload size rejected.
        assert!(dequant_absvq8d16(&payload[..47], &scales, 8, &mut out).is_err());
    }

    #[test]
    fn dequant_absvq8d256_reference() {
        let mut payload = vec![0u8; 64];
        // lane 0: idx=5, sign bits 0b0000_0011 negate j=0,1.
        let code: u16 = 5 | (0x03u16 << 8);
        payload[0..2].copy_from_slice(&code.to_le_bytes());
        let scales = f32_to_f16_bits(2.0).to_le_bytes();
        let mut out = vec![0f32; 256];
        dequant_absvq8d256(&payload, &scales, 8, &mut out).unwrap();
        let mut expected_rot = [0f32; 256];
        for lane in 0..32 {
            let (idx, sgn) = if lane == 0 { (5, 0x03u8) } else { (0, 0) };
            for j in 0..8 {
                let s = if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                expected_rot[lane * 8 + j] =
                    s * (ABSVQ8D_U8_K256[idx * 8 + j] as f32 / 64.0) * 2.0;
            }
        }
        fwht_256_inplace(&mut expected_rot);
        for (a, b) in out.iter().zip(&expected_rot) {
            assert!((a - b).abs() <= 1e-6);
        }
    }

    #[test]
    fn dequant_mxfp4_reference() {
        // 64 elements = 32 payload bytes, 2 scale bytes.
        let mut payload = vec![0x22u8; 32]; // all nibbles 2 -> 1.0
        payload[0] = 0xa0; // elem0 = 0.0 (nib 0), elem1 = -1.0 (nib 10)
        let scales = [127u8, 126u8]; // 1.0 then 0.5
        let mut out = vec![0f32; 64];
        dequant_mxfp4(&payload, &scales, &mut out).unwrap();
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[2], 1.0);
        assert_eq!(out[31], 1.0);
        assert_eq!(out[32], 0.5);
        assert_eq!(out[63], 0.5);
        // scale 0 -> all zeros
        let zero_scales = [0u8; 2];
        dequant_mxfp4(&payload, &zero_scales, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn dequant_int8_reference() {
        let q = [-127i8, -1, 0, 1, 127];
        let mut out = [0f32; 5];
        dequant_int8(&q, 0.5, &mut out).unwrap();
        assert_eq!(out, [-63.5, -0.5, 0.0, 0.5, 63.5]);
        let bytes: [u8; 5] = [0x81, 0xff, 0x00, 0x01, 0x7f];
        dequant_int8_bytes(&bytes, 2.0, &mut out).unwrap();
        assert_eq!(out, [-254.0, -2.0, 0.0, 2.0, 254.0]);
    }
}
