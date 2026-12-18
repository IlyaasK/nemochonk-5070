//! Multi-threaded AVX2 CPU expert forward lane operating directly on pinned RAM
//! expert records (`w1_weight | w1_scale | w2_weight | w2_scale`).
//!
//! Host-side math per SPEC §3.4:
//!   h = clamped_relu2(W1 @ z)   (K=768 -> 4096; AbsVQ-4D-256 or MXFP4)
//!   y = W2 @ h                  (K=4096 -> 768; AbsVQ-8D-16)
//! Using `H_256^2 = I` and `H_256` orthogonal, AbsVQ rows are dotted in the
//! rotated domain against `H_256`-transformed activations (exact math, F32
//! accumulation order differs slightly from per-row reference dequant).

use crate::StoreError;
use nemochonk_model::codebooks::{
    clamped_relu2, e2m1_decode_nibble, e8m0_to_f32, f16_from_le_bytes, fwht_256_inplace,
    ABSVQ4D_U8_K256, ABSVQ8D_U8_K16,
};
use nemochonk_model::config::ExpertFormat;
use nemochonk_model::pack::{LayerMeta, W1_K, W1_ROWS, W2_K, W2_ROWS};
use rayon::prelude::*;
use std::sync::LazyLock;

pub const W1_CHUNKS: usize = (W1_K / 256) as usize;
pub const W2_CHUNKS: usize = (W2_K / 256) as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLayout {
    pub format_w1: ExpertFormat,
    pub format_w2: ExpertFormat,
    pub group_shift: u32,
    pub w1_weight_bytes: usize,
    pub w1_scale_bytes: usize,
    pub w2_weight_bytes: usize,
    pub w2_scale_bytes: usize,
    pub record_size: usize,
}

impl ExpertLayout {
    pub fn from_layer_meta(meta: &LayerMeta) -> Result<Self, StoreError> {
        let format_w1 = meta.format_w1()?;
        let format_w2 = meta.format_w2()?;
        if !matches!(format_w1, ExpertFormat::AbsVq4d256 | ExpertFormat::Mxfp4) {
            return Err(StoreError::Invalid(format!(
                "unsupported W1 format {}",
                format_w1.as_str()
            )));
        }
        if format_w2 != ExpertFormat::AbsVq8d16 {
            return Err(StoreError::Invalid(format!(
                "unsupported W2 format {}",
                format_w2.as_str()
            )));
        }
        if meta.w1_rows != W1_ROWS
            || meta.w1_k != W1_K
            || meta.w2_rows != W2_ROWS
            || meta.w2_k != W2_K
        {
            return Err(StoreError::Invalid(format!(
                "unexpected expert dims w1 {}x{} w2 {}x{}",
                meta.w1_rows, meta.w1_k, meta.w2_rows, meta.w2_k
            )));
        }
        let (w1w, w1s) = format_w1.main_w1_layout()?;
        let (w2w, w2s) = format_w2.main_w2_layout()?;
        if meta.w1_weight_bytes as usize != w1w
            || meta.w1_scale_bytes as usize != w1s
            || meta.w2_weight_bytes as usize != w2w
            || meta.w2_scale_bytes as usize != w2s
            || meta.record_size as usize != w1w + w1s + w2w + w2s
        {
            return Err(StoreError::Invalid(
                "expert layout bytes inconsistent with format".into(),
            ));
        }
        Ok(ExpertLayout {
            format_w1,
            format_w2,
            group_shift: meta.group_shift,
            w1_weight_bytes: w1w,
            w1_scale_bytes: w1s,
            w2_weight_bytes: w2w,
            w2_scale_bytes: w2s,
            record_size: meta.record_size as usize,
        })
    }
}

struct ExpertSlices<'a> {
    w1_weight: &'a [u8],
    w1_scale: &'a [u8],
    w2_weight: &'a [u8],
    w2_scale: &'a [u8],
}

fn split_record<'a>(record: &'a [u8], layout: &ExpertLayout) -> Result<ExpertSlices<'a>, StoreError> {
    if record.len() < layout.record_size {
        return Err(StoreError::Invalid(format!(
            "expert record len {} < expected {}",
            record.len(),
            layout.record_size
        )));
    }
    let mut off = 0;
    let w1_weight = &record[off..off + layout.w1_weight_bytes];
    off += layout.w1_weight_bytes;
    let w1_scale = &record[off..off + layout.w1_scale_bytes];
    off += layout.w1_scale_bytes;
    let w2_weight = &record[off..off + layout.w2_weight_bytes];
    off += layout.w2_weight_bytes;
    let w2_scale = &record[off..off + layout.w2_scale_bytes];
    Ok(ExpertSlices {
        w1_weight,
        w1_scale,
        w2_weight,
        w2_scale,
    })
}

static SIGN_TABLE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let mut t = vec![0f32; 256 * 8];
    for s in 0..256usize {
        for j in 0..8 {
            t[s * 8 + j] = if (s >> j) & 1 != 0 { -1.0 } else { 1.0 };
        }
    }
    t
});

static E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
fn f16_at(scales: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    f16_from_le_bytes(&scales[off..off + 2])
}

#[inline]
fn scale_for_elem(scales: &[u8], global_elem: usize, group_shift: u32) -> f32 {
    f16_at(scales, global_elem >> group_shift)
}

// ---------------------------------------------------------------------------
// Scalar fallbacks
// ---------------------------------------------------------------------------

fn dot_absvq4d_scalar(
    row_payload: &[u8],
    row_scales: &[u8],
    hx: &[f32],
    group_shift: u32,
) -> f32 {
    let mut acc = 0.0f32;
    for c in 0..W1_CHUNKS {
        let chunk = &row_payload[c * 96..(c + 1) * 96];
        for lane in 0..32usize {
            let idx0 = chunk[2 * lane] as usize;
            let idx1 = chunk[2 * lane + 1] as usize;
            let sgn = chunk[64 + lane];
            let c0 = &ABSVQ4D_U8_K256[idx0 * 4..idx0 * 4 + 4];
            let c1 = &ABSVQ4D_U8_K256[idx1 * 4..idx1 * 4 + 4];
            let base = c * 256 + lane * 8;
            let scale = scale_for_elem(row_scales, base, group_shift);
            let hv = &hx[base..base + 8];
            let mut dot = 0.0f32;
            for j in 0..4 {
                let v0 = (c0[j] as f32 / 64.0) * if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                let v1 =
                    (c1[j] as f32 / 64.0) * if (sgn >> (j + 4)) & 1 != 0 { -1.0 } else { 1.0 };
                dot += v0 * hv[j] + v1 * hv[4 + j];
            }
            acc += dot * scale;
        }
    }
    acc
}

fn dot_absvq8d16_scalar(
    row_payload: &[u8],
    row_scales: &[u8],
    hx: &[f32],
    group_shift: u32,
) -> f32 {
    let mut acc = 0.0f32;
    for c in 0..W2_CHUNKS {
        let chunk = &row_payload[c * 48..(c + 1) * 48];
        for lane in 0..32usize {
            let nib = chunk[lane >> 1];
            let idx = if lane % 2 == 0 { nib & 0xf } else { nib >> 4 } as usize;
            let sgn = chunk[16 + lane];
            let cb = &ABSVQ8D_U8_K16[idx * 8..idx * 8 + 8];
            let base = c * 256 + lane * 8;
            let scale = scale_for_elem(row_scales, base, group_shift);
            let hv = &hx[base..base + 8];
            let mut dot = 0.0f32;
            for j in 0..8 {
                let v = (cb[j] as f32 / 64.0) * if (sgn >> j) & 1 != 0 { -1.0 } else { 1.0 };
                dot += v * hv[j];
            }
            acc += dot * scale;
        }
    }
    acc
}

fn dot_mxfp4_scalar(row_payload: &[u8], row_scales: &[u8], z: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    // K=768 = 24 groups of 32 (16 payload bytes + 1 scale byte each).
    for g in 0..(W1_K as usize / 32) {
        let scale = e8m0_to_f32(row_scales[g]);
        let bytes = &row_payload[g * 16..g * 16 + 16];
        let mut group = 0.0f32;
        for (j, &byte) in bytes.iter().enumerate() {
            let e0 = e2m1_decode_nibble(byte & 0x0f);
            let e1 = e2m1_decode_nibble(byte >> 4);
            group += e0 * z[g * 32 + 2 * j] + e1 * z[g * 32 + 2 * j + 1];
        }
        acc += group * scale;
    }
    acc
}

// ---------------------------------------------------------------------------
// AVX2 kernels (x86_64 only)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_absvq4d(
        row_payload: &[u8],
        row_scales: &[u8],
        hx: &[f32],
        group_shift: u32,
    ) -> f32 {
        if group_shift != 8 {
            return dot_absvq4d_scalar(row_payload, row_scales, hx, group_shift);
        }
        let inv64 = _mm256_set1_ps(1.0 / 64.0);
        let sign_tbl = SIGN_TABLE.as_ptr();
        let mut acc = _mm256_setzero_ps();
        for c in 0..W1_CHUNKS {
            let chunk = &row_payload[c * 96..c * 96 + 96];
            let scale = _mm256_set1_ps(f16_at(row_scales, c));
            for lane in 0..32usize {
                let idx0 = chunk[2 * lane] as usize * 4;
                let idx1 = chunk[2 * lane + 1] as usize * 4;
                let p0 = u32::from_le_bytes([
                    ABSVQ4D_U8_K256[idx0],
                    ABSVQ4D_U8_K256[idx0 + 1],
                    ABSVQ4D_U8_K256[idx0 + 2],
                    ABSVQ4D_U8_K256[idx0 + 3],
                ]) as u64;
                let p1 = u32::from_le_bytes([
                    ABSVQ4D_U8_K256[idx1],
                    ABSVQ4D_U8_K256[idx1 + 1],
                    ABSVQ4D_U8_K256[idx1 + 2],
                    ABSVQ4D_U8_K256[idx1 + 3],
                ]) as u64;
                let packed = p0 | (p1 << 32);
                let bytes = _mm_cvtsi64_si128(packed as i64);
                let vals = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                let vals = _mm256_mul_ps(vals, inv64);
                let sgn = chunk[64 + lane] as usize;
                let signs = _mm256_loadu_ps(sign_tbl.add(sgn * 8));
                let vals = _mm256_mul_ps(_mm256_mul_ps(vals, signs), scale);
                let hv = _mm256_loadu_ps(hx.as_ptr().add(c * 256 + lane * 8));
                acc = _mm256_fmadd_ps(vals, hv, acc);
            }
        }
        let mut tmp = [0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        tmp.iter().sum()
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_absvq8d16(
        row_payload: &[u8],
        row_scales: &[u8],
        hx: &[f32],
        group_shift: u32,
    ) -> f32 {
        if group_shift != 8 {
            return dot_absvq8d16_scalar(row_payload, row_scales, hx, group_shift);
        }
        let inv64 = _mm256_set1_ps(1.0 / 64.0);
        let sign_tbl = SIGN_TABLE.as_ptr();
        let mut acc = _mm256_setzero_ps();
        for c in 0..W2_CHUNKS {
            let chunk = &row_payload[c * 48..c * 48 + 48];
            let scale = _mm256_set1_ps(f16_at(row_scales, c));
            for lane in 0..32usize {
                let nib = chunk[lane >> 1];
                let idx = if lane % 2 == 0 { nib & 0xf } else { nib >> 4 } as usize * 8;
                let packed = u64::from_le_bytes(
                    ABSVQ8D_U8_K16[idx..idx + 8].try_into().unwrap(),
                );
                let bytes = _mm_cvtsi64_si128(packed as i64);
                let vals = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                let vals = _mm256_mul_ps(vals, inv64);
                let sgn = chunk[16 + lane] as usize;
                let signs = _mm256_loadu_ps(sign_tbl.add(sgn * 8));
                let vals = _mm256_mul_ps(_mm256_mul_ps(vals, signs), scale);
                let hv = _mm256_loadu_ps(hx.as_ptr().add(c * 256 + lane * 8));
                acc = _mm256_fmadd_ps(vals, hv, acc);
            }
        }
        let mut tmp = [0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        tmp.iter().sum()
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_mxfp4(row_payload: &[u8], row_scales: &[u8], z: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for g in 0..(W1_K as usize / 32) {
            let scale = e8m0_to_f32(row_scales[g]);
            let bytes = &row_payload[g * 16..g * 16 + 16];
            let mut acc = _mm256_setzero_ps();
            for blk in 0..4usize {
                let mut vals = [0f32; 8];
                let base = blk * 4;
                for j in 0..4 {
                    let byte = bytes[base + j];
                    vals[2 * j] = E2M1_LUT[(byte & 0x0f) as usize];
                    vals[2 * j + 1] = E2M1_LUT[(byte >> 4) as usize];
                }
                let v = _mm256_loadu_ps(vals.as_ptr());
                let zv = _mm256_loadu_ps(z.as_ptr().add(g * 32 + blk * 8));
                acc = _mm256_fmadd_ps(v, zv, acc);
            }
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let dot: f32 = tmp.iter().sum();
            total += dot * scale;
        }
        total
    }
}

#[inline]
fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn dot_w1_row(
    format: ExpertFormat,
    row_payload: &[u8],
    row_scales: &[u8],
    x: &[f32],
    group_shift: u32,
    avx2: bool,
) -> f32 {
    match format {
        ExpertFormat::AbsVq4d256 => {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                return unsafe { avx2::dot_absvq4d(row_payload, row_scales, x, group_shift) };
            }
            dot_absvq4d_scalar(row_payload, row_scales, x, group_shift)
        }
        ExpertFormat::Mxfp4 => {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                return unsafe { avx2::dot_mxfp4(row_payload, row_scales, x) };
            }
            dot_mxfp4_scalar(row_payload, row_scales, x)
        }
        _ => unreachable!("validated layout"),
    }
}

#[inline]
fn dot_w2_row(row_payload: &[u8], row_scales: &[u8], hx: &[f32], group_shift: u32, avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { avx2::dot_absvq8d16(row_payload, row_scales, hx, group_shift) };
    }
    dot_absvq8d16_scalar(row_payload, row_scales, hx, group_shift)
}

/// One expert forward: `out = W2 @ clamped_relu2(W1 @ z)`.
///
/// `record` is the raw `.nchk` expert record (e.g. a pinned RAM slot slice).
/// `scratch_h` must be `W1_ROWS` floats (4096) reused between W1/W2.
pub fn expert_forward(
    record: &[u8],
    layout: &ExpertLayout,
    z: &[f32],
    out: &mut [f32],
    scratch_h: &mut [f32],
) -> Result<(), StoreError> {
    if z.len() != W1_K as usize {
        return Err(StoreError::Invalid(format!(
            "cpu_lane z length {} != {}",
            z.len(),
            W1_K
        )));
    }
    if out.len() != W2_ROWS as usize {
        return Err(StoreError::Invalid(format!(
            "cpu_lane out length {} != {}",
            out.len(),
            W2_ROWS
        )));
    }
    if scratch_h.len() < W1_ROWS as usize {
        return Err(StoreError::Invalid(
            "cpu_lane scratch_h shorter than 4096".into(),
        ));
    }
    let rec = split_record(record, layout)?;
    let avx2 = use_avx2();

    // Pre-transform the activation for rotated AbsVQ-4D rows.
    let rotated_z = if layout.format_w1 == ExpertFormat::AbsVq4d256 {
        let mut v = z.to_vec();
        fwht_256_inplace(&mut v);
        Some(v)
    } else {
        None
    };
    let x1: &[f32] = rotated_z.as_deref().unwrap_or(z);

    let w1_row_w = layout.w1_weight_bytes / W1_ROWS as usize;
    let w1_row_s = layout.w1_scale_bytes / W1_ROWS as usize;
    let h = &mut scratch_h[..W1_ROWS as usize];
    h.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let payload = &rec.w1_weight[r * w1_row_w..(r + 1) * w1_row_w];
        let scales = &rec.w1_scale[r * w1_row_s..(r + 1) * w1_row_s];
        let dot = dot_w1_row(
            layout.format_w1,
            payload,
            scales,
            x1,
            layout.group_shift,
            avx2,
        );
        *slot = clamped_relu2(dot);
    });

    // Pre-transform hidden activations for AbsVQ-8D-16 W2 rows.
    let mut hx2 = h.to_vec();
    fwht_256_inplace(&mut hx2);

    let w2_row_w = layout.w2_weight_bytes / W2_ROWS as usize;
    let w2_row_s = layout.w2_scale_bytes / W2_ROWS as usize;
    out[..W2_ROWS as usize]
        .par_iter_mut()
        .enumerate()
        .for_each(|(r, slot)| {
            let payload = &rec.w2_weight[r * w2_row_w..(r + 1) * w2_row_w];
            let scales = &rec.w2_scale[r * w2_row_s..(r + 1) * w2_row_s];
            *slot = dot_w2_row(payload, scales, &hx2, layout.group_shift, avx2);
        });
    Ok(())
}

/// Multi-expert forward with weighted combination (parallel across experts and
/// rows via rayon): `out = sum_i weights[i] * expert_i(z)`.
pub fn expert_batch_forward(
    layout: &ExpertLayout,
    records: &[&[u8]],
    z: &[f32],
    weights: &[f32],
    out: &mut [f32],
) -> Result<(), StoreError> {
    if records.len() != weights.len() {
        return Err(StoreError::Invalid(
            "expert_batch_forward records/weights length mismatch".into(),
        ));
    }
    if out.len() != W2_ROWS as usize {
        return Err(StoreError::Invalid("expert_batch_forward out != 768".into()));
    }
    let ys: Result<Vec<Vec<f32>>, StoreError> = records
        .par_iter()
        .map(|rec| {
            let mut h = vec![0f32; W1_ROWS as usize];
            let mut y = vec![0f32; W2_ROWS as usize];
            expert_forward(rec, layout, z, &mut y, &mut h)?;
            Ok(y)
        })
        .collect();
    let ys = ys?;
    out.fill(0.0);
    for (y, &w) in ys.iter().zip(weights) {
        for (o, &v) in out.iter_mut().zip(y.iter()) {
            *o += w * v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{CLASS_ABSVQ, CLASS_MXFP4, RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4};
    use nemochonk_model::codebooks::{
        dequant_absvq4d256, dequant_absvq8d16, dequant_mxfp4, f32_to_f16_bits,
    };

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn make_absvq_record(seed: u64) -> Vec<u8> {
        let layout_w1w = 4096usize * 288;
        let layout_w1s = 4096usize * 6;
        let layout_w2w = 768usize * 768;
        let layout_w2s = 768usize * 32;
        let mut rec = vec![0u8; RECORD_SIZE_ABSVQ];
        let mut st = seed;
        for b in &mut rec[..layout_w1w] {
            *b = xorshift(&mut st) as u8;
        }
        let scales1 = &mut rec[layout_w1w..layout_w1w + layout_w1s];
        for (i, s) in scales1.chunks_exact_mut(2).enumerate() {
            let v = 0.005 + ((i % 13) as f32) * 0.0005;
            s.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let w2start = layout_w1w + layout_w1s;
        for b in &mut rec[w2start..w2start + layout_w2w] {
            *b = xorshift(&mut st) as u8;
        }
        let scales2 = &mut rec[w2start + layout_w2w..w2start + layout_w2w + layout_w2s];
        for (i, s) in scales2.chunks_exact_mut(2).enumerate() {
            let v = 0.004 + ((i % 11) as f32) * 0.0004;
            s.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        rec
    }

    fn make_mxfp4_record(seed: u64) -> Vec<u8> {
        let w1w = 4096usize * 384;
        let w1s = 4096usize * 24;
        let w2w = 768usize * 768;
        let w2s = 768usize * 32;
        let mut rec = vec![0u8; RECORD_SIZE_MXFP4];
        let mut st = seed;
        for b in &mut rec[..w1w] {
            *b = xorshift(&mut st) as u8;
        }
        for b in &mut rec[w1w..w1w + w1s] {
            // Finite exponents ~2^-8 .. 2^-1.
            *b = 118 + (xorshift(&mut st) % 7) as u8;
        }
        let w2start = w1w + w1s;
        for b in &mut rec[w2start..w2start + w2w] {
            *b = xorshift(&mut st) as u8;
        }
        let scales2 = &mut rec[w2start + w2w..w2start + w2w + w2s];
        for (i, s) in scales2.chunks_exact_mut(2).enumerate() {
            let v = 0.004 + ((i % 11) as f32) * 0.0004;
            s.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        rec
    }

    fn reference_forward(
        record: &[u8],
        layout: &ExpertLayout,
        z: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let rec = split_record(record, layout).unwrap();
        let mut w1 = vec![0f32; 4096 * 768];
        match layout.format_w1 {
            ExpertFormat::AbsVq4d256 => dequant_absvq4d256(
                rec.w1_weight,
                rec.w1_scale,
                layout.group_shift,
                &mut w1,
            )
            .unwrap(),
            ExpertFormat::Mxfp4 => {
                dequant_mxfp4(rec.w1_weight, rec.w1_scale, &mut w1).unwrap()
            }
            _ => unreachable!(),
        }
        let mut h = vec![0f32; 4096];
        for r in 0..4096 {
            let row = &w1[r * 768..(r + 1) * 768];
            let mut dot = 0f32;
            for (w, x) in row.iter().zip(z) {
                dot += w * x;
            }
            h[r] = clamped_relu2(dot);
        }
        let mut w2 = vec![0f32; 768 * 4096];
        dequant_absvq8d16(rec.w2_weight, rec.w2_scale, layout.group_shift, &mut w2).unwrap();
        let mut y = vec![0f32; 768];
        for r in 0..768 {
            let row = &w2[r * 4096..(r + 1) * 4096];
            let mut dot = 0f32;
            for (w, hv) in row.iter().zip(&h) {
                dot += w * hv;
            }
            y[r] = dot;
        }
        (h, y)
    }

    fn test_layout_mxfp4() -> ExpertLayout {
        ExpertLayout {
            format_w1: ExpertFormat::Mxfp4,
            format_w2: ExpertFormat::AbsVq8d16,
            group_shift: 8,
            w1_weight_bytes: 4096 * 384,
            w1_scale_bytes: 4096 * 24,
            w2_weight_bytes: 768 * 768,
            w2_scale_bytes: 768 * 32,
            record_size: RECORD_SIZE_MXFP4,
        }
    }

    fn test_layout_absvq() -> ExpertLayout {
        ExpertLayout {
            format_w1: ExpertFormat::AbsVq4d256,
            format_w2: ExpertFormat::AbsVq8d16,
            group_shift: 8,
            w1_weight_bytes: 4096 * 288,
            w1_scale_bytes: 4096 * 6,
            w2_weight_bytes: 768 * 768,
            w2_scale_bytes: 768 * 32,
            record_size: RECORD_SIZE_ABSVQ,
        }
    }

    #[test]
    fn avx2_absvq4d_matches_model_reference() {
        let layout = test_layout_absvq();
        let rec = make_absvq_record(0x1234_5678_9abc_def0);
        let z: Vec<f32> = (0..768)
            .map(|i| (((i as f32) * 0.017).sin() * 0.02) as f32)
            .collect();
        let (ref_h, ref_y) = reference_forward(&rec, &layout, &z);
        let mut h = vec![0f32; 4096];
        let mut y = vec![0f32; 768];
        expert_forward(&rec, &layout, &z, &mut y, &mut h).unwrap();
        let mut max_h_err = 0f32;
        let mut max_y_err = 0f32;
        for (a, b) in h.iter().zip(&ref_h) {
            max_h_err = max_h_err.max((a - b).abs());
        }
        for (a, b) in y.iter().zip(&ref_y) {
            max_y_err = max_y_err.max((a - b).abs());
        }
        assert!(
            max_h_err <= 1e-4,
            "AbsVQ-4D h mismatch {max_h_err}"
        );
        assert!(
            max_y_err <= 2e-4,
            "AbsVQ-4D y mismatch {max_y_err}"
        );
        let _ = (CLASS_ABSVQ, CLASS_MXFP4);
    }

    #[test]
    fn avx2_mxfp4_matches_model_reference() {
        let layout = test_layout_mxfp4();
        let rec = make_mxfp4_record(0x0fed_cba9_8765_4321);
        let z: Vec<f32> = (0..768)
            .map(|i| (((i as f32) * 0.011).cos() * 0.02) as f32)
            .collect();
        let (ref_h, ref_y) = reference_forward(&rec, &layout, &z);
        let mut h = vec![0f32; 4096];
        let mut y = vec![0f32; 768];
        expert_forward(&rec, &layout, &z, &mut y, &mut h).unwrap();
        let mut max_h_err = 0f32;
        let mut max_y_err = 0f32;
        for (a, b) in h.iter().zip(&ref_h) {
            max_h_err = max_h_err.max((a - b).abs());
        }
        for (a, b) in y.iter().zip(&ref_y) {
            max_y_err = max_y_err.max((a - b).abs());
        }
        assert!(max_h_err <= 1e-4, "MXFP4 h mismatch {max_h_err}");
        assert!(max_y_err <= 2e-4, "MXFP4 y mismatch {max_y_err}");
    }

    #[test]
    fn batch_forward_matches_individual() {
        let layout = test_layout_mxfp4();
        let rec0 = make_mxfp4_record(1);
        let rec1 = make_mxfp4_record(2);
        let z = vec![0.01f32; 768];
        let mut y0 = vec![0f32; 768];
        let mut y1 = vec![0f32; 768];
        let mut h = vec![0f32; 4096];
        expert_forward(&rec0, &layout, &z, &mut y0, &mut h).unwrap();
        expert_forward(&rec1, &layout, &z, &mut y1, &mut h).unwrap();
        let mut out = vec![0f32; 768];
        expert_batch_forward(
            &layout,
            &[rec0.as_slice(), rec1.as_slice()],
            &z,
            &[0.25, 0.75],
            &mut out,
        )
        .unwrap();
        for r in 0..768 {
            let expect = 0.25 * y0[r] + 0.75 * y1[r];
            assert!((out[r] - expect).abs() <= 1e-5);
        }
    }
}
