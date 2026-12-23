//! Multi-threaded VEX-only AVX2+FMA+F16C CPU expert forward lane operating
//! directly on pinned RAM expert records (`w1_weight | w1_scale | w2_weight | w2_scale`).
//!
//! Strictly VEX-encoded (`avx2,fma,f16c`) — NEVER EVEX `vpdpbusd` (which traps
//! `SIGILL` on Arrow Lake). Pre-baked L1-resident f32 centroid & XOR sign-bit
//! tables, hoisted chunk scales, software prefetching, and multi-token weight
//! reuse (`K = 1..=4` tokens sharing one expert weight read during MTP verify).

use crate::StoreError;
use nemochonk_model::codebooks::{
    clamped_relu2, e2m1_decode_nibble, e8m0_to_f32, f16_from_le_bytes, fwht_256_inplace,
    ABSVQ4D_U8_K256, ABSVQ8D_U8_K16, ABSVQ8D_U8_K256,
};
use nemochonk_model::config::ExpertFormat;
use nemochonk_model::pack::{LayerMeta, W1_K, W1_ROWS, W2_K, W2_ROWS};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};
use std::thread;

pub const W1_CHUNKS: usize = (W1_K / 256) as usize;
pub const W2_CHUNKS: usize = (W2_K / 256) as usize;
pub const MAX_CPU_EXPERT_TOKENS: usize = 8;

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
        if !matches!(
            format_w1,
            ExpertFormat::AbsVq4d256 | ExpertFormat::Mxfp4 | ExpertFormat::AbsVq8d256
        ) {
            return Err(StoreError::Invalid(format!(
                "unsupported W1 format {}",
                format_w1.as_str()
            )));
        }
        if !matches!(format_w2, ExpertFormat::AbsVq8d16 | ExpertFormat::AbsVq8d256) {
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

/// One unique RAM-resident expert shared across `1..=count` tokens in a decode step.
#[derive(Clone, Copy)]
pub struct CpuExpertTask<'a> {
    pub record: &'a [u8],
    pub tokens: [(u8, f32); MAX_CPU_EXPERT_TOKENS],
    pub count: usize,
}

#[derive(Clone, Copy)]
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

#[repr(C, align(32))]
struct Aligned4D([[f32; 4]; 256]);

#[repr(C, align(32))]
struct Aligned8D([[f32; 8]; 16]);

#[repr(C, align(32))]
struct Aligned8D256([[f32; 8]; 256]);

#[repr(C, align(32))]
struct AlignedSign([[u32; 8]; 256]);

#[repr(C, align(32))]
struct AlignedE2M1([[f32; 2]; 256]);

static ABSVQ4D_F32: LazyLock<Aligned4D> = LazyLock::new(|| {
    let mut t = [[0f32; 4]; 256];
    for i in 0..256 {
        for j in 0..4 {
            t[i][j] = ABSVQ4D_U8_K256[i * 4 + j] as f32 * (1.0 / 64.0);
        }
    }
    Aligned4D(t)
});

static ABSVQ8D_F32: LazyLock<Aligned8D> = LazyLock::new(|| {
    let mut t = [[0f32; 8]; 16];
    for i in 0..16 {
        for j in 0..8 {
            t[i][j] = ABSVQ8D_U8_K16[i * 8 + j] as f32 * (1.0 / 64.0);
        }
    }
    Aligned8D(t)
});

static ABSVQ8D256_F32: LazyLock<Aligned8D256> = LazyLock::new(|| {
    let mut t = [[0f32; 8]; 256];
    for (i, row) in t.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = ABSVQ8D_U8_K256[i * 8 + j] as f32 * (1.0 / 64.0);
        }
    }
    Aligned8D256(t)
});

static SIGN_XOR_U32: LazyLock<AlignedSign> = LazyLock::new(|| {
    let mut t = [[0u32; 8]; 256];
    for (s, row) in t.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = if (s >> j) & 1 != 0 { 0x8000_0000 } else { 0 };
        }
    }
    AlignedSign(t)
});

static E2M1_BYTE_F32: LazyLock<AlignedE2M1> = LazyLock::new(|| {
    let lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut t = [[0f32; 2]; 256];
    for b in 0..256usize {
        t[b][0] = lut[b & 0x0f];
        t[b][1] = lut[b >> 4];
    }
    AlignedE2M1(t)
});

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

fn dot_absvq8d256_scalar<const CHUNKS: usize>(
    row_payload: &[u8],
    row_scales: &[u8],
    hx: &[f32],
    group_shift: u32,
) -> f32 {
    let mut acc = 0.0f32;
    for c in 0..CHUNKS {
        let chunk = &row_payload[c * 64..(c + 1) * 64];
        for lane in 0..32usize {
            let idx = chunk[lane * 2] as usize;
            let sgn = chunk[lane * 2 + 1];
            let cb = &ABSVQ8D_U8_K256[idx * 8..idx * 8 + 8];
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
// Strictly VEX-encoded AVX2+FMA+F16C kernels (x86_64 only, ZERO EVEX)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let shuf2 = _mm_movehl_ps(sum2, sum2);
        _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn f16_fast(ptr: *const u8) -> f32 {
        let bits = std::ptr::read_unaligned(ptr as *const u16);
        let v = _mm_cvtsi32_si128(bits as i32);
        _mm_cvtss_f32(_mm_cvtph_ps(v))
    }

    /// Multi-token (`K` in 1..=4) AbsVQ-4D-256 W1 row dot reusing each decoded
    /// weight vector across all `K` tokens with hoisted chunk scales, XOR signs,
    /// and 2-lane unrolling to saturate Arrow Lake dual-FMA ports.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_absvq4d_k<const K: usize>(
        row_payload: &[u8],
        row_scales: &[u8],
        xs: &[*const f32; K],
        group_shift: u32,
        out: &mut [f32; K],
    ) {
        if group_shift != 8 {
            for t in 0..K {
                let x = std::slice::from_raw_parts(xs[t], W1_K as usize);
                out[t] = dot_absvq4d_scalar(row_payload, row_scales, x, group_shift);
            }
            return;
        }
        let cb4 = ABSVQ4D_F32.0.as_ptr();
        let sgn_tbl = SIGN_XOR_U32.0.as_ptr();
        let p_base = row_payload.as_ptr();
        let s_base = row_scales.as_ptr();
        let mut total = [_mm256_setzero_ps(); K];
        for c in 0..W1_CHUNKS {
            let chunk = p_base.add(c * 96);
            let scale = _mm256_set1_ps(f16_fast(s_base.add(c * 2)));
            let mut acc0 = [_mm256_setzero_ps(); K];
            let mut acc1 = [_mm256_setzero_ps(); K];
            let x_off = c * 256;
            for pair in 0..16usize {
                let l0 = pair * 2;
                let l1 = l0 + 1;
                let lo0 = _mm_load_ps(cb4.add(*chunk.add(2 * l0) as usize) as *const f32);
                let hi0 = _mm_load_ps(cb4.add(*chunk.add(2 * l0 + 1) as usize) as *const f32);
                let v0 = _mm256_xor_ps(
                    _mm256_insertf128_ps(_mm256_castps128_ps256(lo0), hi0, 1),
                    _mm256_load_ps(sgn_tbl.add(*chunk.add(64 + l0) as usize) as *const f32),
                );
                let lo1 = _mm_load_ps(cb4.add(*chunk.add(2 * l1) as usize) as *const f32);
                let hi1 = _mm_load_ps(cb4.add(*chunk.add(2 * l1 + 1) as usize) as *const f32);
                let v1 = _mm256_xor_ps(
                    _mm256_insertf128_ps(_mm256_castps128_ps256(lo1), hi1, 1),
                    _mm256_load_ps(sgn_tbl.add(*chunk.add(64 + l1) as usize) as *const f32),
                );
                let off0 = x_off + l0 * 8;
                let off1 = off0 + 8;
                for t in 0..K {
                    acc0[t] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xs[t].add(off0)), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xs[t].add(off1)), acc1[t]);
                }
            }
            for t in 0..K {
                total[t] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t], acc1[t]), scale, total[t]);
            }
        }
        for t in 0..K {
            out[t] = hsum256(total[t]);
        }
    }

    /// Multi-token (`K` in 1..=4) AbsVQ-8D-16 W2 row dot reusing each decoded
    /// 8-float centroid across all `K` tokens with 2-way accumulator unrolling.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_absvq8d16_k<const K: usize>(
        row_payload: &[u8],
        row_scales: &[u8],
        xs: &[*const f32; K],
        group_shift: u32,
        out: &mut [f32; K],
    ) {
        if group_shift != 8 {
            for t in 0..K {
                let x = std::slice::from_raw_parts(xs[t], W2_K as usize);
                out[t] = dot_absvq8d16_scalar(row_payload, row_scales, x, group_shift);
            }
            return;
        }
        let cb8 = ABSVQ8D_F32.0.as_ptr();
        let sgn_tbl = SIGN_XOR_U32.0.as_ptr();
        let p_base = row_payload.as_ptr();
        let s_base = row_scales.as_ptr();
        let mut total = [_mm256_setzero_ps(); K];
        for c in 0..W2_CHUNKS {
            let chunk = p_base.add(c * 48);
            let scale = _mm256_set1_ps(f16_fast(s_base.add(c * 2)));
            let mut acc0 = [_mm256_setzero_ps(); K];
            let mut acc1 = [_mm256_setzero_ps(); K];
            let x_off = c * 256;
            for pair in 0..16usize {
                let nib = *chunk.add(pair);
                let m0 = _mm256_load_ps(cb8.add((nib & 0x0f) as usize) as *const f32);
                let v0 = _mm256_xor_ps(m0, _mm256_load_ps(sgn_tbl.add(*chunk.add(16 + 2 * pair) as usize) as *const f32));
                let m1 = _mm256_load_ps(cb8.add((nib >> 4) as usize) as *const f32);
                let v1 = _mm256_xor_ps(m1, _mm256_load_ps(sgn_tbl.add(*chunk.add(16 + 2 * pair + 1) as usize) as *const f32));
                let off0 = x_off + (2 * pair) * 8;
                let off1 = off0 + 8;
                for t in 0..K {
                    acc0[t] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xs[t].add(off0)), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xs[t].add(off1)), acc1[t]);
                }
            }
            for t in 0..K {
                total[t] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t], acc1[t]), scale, total[t]);
            }
        }
        for t in 0..K {
            out[t] = hsum256(total[t]);
        }
    }

    /// Multi-token (`K` in 1..=4) MXFP4 W1 row dot with pre-baked byte->f32x2 LUT.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4_k<const K: usize>(
        row_payload: &[u8],
        row_scales: &[u8],
        xs: &[*const f32; K],
        out: &mut [f32; K],
    ) {
        let e2m1 = E2M1_BYTE_F32.0.as_ptr();
        let p_base = row_payload.as_ptr();
        let s_base = row_scales.as_ptr();
        let mut total = [_mm256_setzero_ps(); K];
        for g in 0..(W1_K as usize / 32) {
            let scale = _mm256_set1_ps(e8m0_to_f32(*s_base.add(g)));
            let bytes = p_base.add(g * 16);
            let mut acc = [_mm256_setzero_ps(); K];
            let x_off = g * 32;
            for blk in 0..4usize {
                let b0 = *bytes.add(blk * 4) as usize;
                let b1 = *bytes.add(blk * 4 + 1) as usize;
                let b2 = *bytes.add(blk * 4 + 2) as usize;
                let b3 = *bytes.add(blk * 4 + 3) as usize;
                let p0 = *e2m1.add(b0);
                let p1 = *e2m1.add(b1);
                let p2 = *e2m1.add(b2);
                let p3 = *e2m1.add(b3);
                let vals = _mm256_setr_ps(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
                let off = x_off + blk * 8;
                for t in 0..K {
                    let zv = _mm256_loadu_ps(xs[t].add(off));
                    acc[t] = _mm256_fmadd_ps(vals, zv, acc[t]);
                }
            }
            for t in 0..K {
                total[t] = _mm256_fmadd_ps(acc[t], scale, total[t]);
            }
        }
        for t in 0..K {
            out[t] = hsum256(total[t]);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_absvq4d(
        row_payload: &[u8],
        row_scales: &[u8],
        hx: &[f32],
        group_shift: u32,
    ) -> f32 {
        let mut out = [0f32; 1];
        dot_absvq4d_k::<1>(row_payload, row_scales, &[hx.as_ptr()], group_shift, &mut out);
        out[0]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_absvq8d16(
        row_payload: &[u8],
        row_scales: &[u8],
        hx: &[f32],
        group_shift: u32,
    ) -> f32 {
        let mut out = [0f32; 1];
        dot_absvq8d16_k::<1>(row_payload, row_scales, &[hx.as_ptr()], group_shift, &mut out);
        out[0]
    }

    /// Multi-token (`K` in 1..=4) AbsVQ-8D-256 row dot (shared by W1 CHUNKS=3
    /// and W2 CHUNKS=16) using 8 KiB L1-resident centroid table and VEX AVX2+FMA.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_absvq8d256_k<const K: usize, const CHUNKS: usize>(
        row_payload: &[u8],
        row_scales: &[u8],
        xs: &[*const f32; K],
        group_shift: u32,
        out: &mut [f32; K],
    ) {
        if group_shift != 8 {
            for t in 0..K {
                let x = std::slice::from_raw_parts(xs[t], CHUNKS * 256);
                out[t] = dot_absvq8d256_scalar::<CHUNKS>(row_payload, row_scales, x, group_shift);
            }
            return;
        }
        let cb8 = ABSVQ8D256_F32.0.as_ptr();
        let sgn_tbl = SIGN_XOR_U32.0.as_ptr();
        let p_base = row_payload.as_ptr();
        let s_base = row_scales.as_ptr();
        let mut total = [_mm256_setzero_ps(); K];
        for c in 0..CHUNKS {
            let chunk = p_base.add(c * 64);
            let scale = _mm256_set1_ps(f16_fast(s_base.add(c * 2)));
            let mut acc0 = [_mm256_setzero_ps(); K];
            let mut acc1 = [_mm256_setzero_ps(); K];
            let x_off = c * 256;
            for pair in 0..16usize {
                let l0 = pair * 2;
                let l1 = l0 + 1;
                let idx0 = *chunk.add(l0 * 2) as usize;
                let sgn0 = *chunk.add(l0 * 2 + 1) as usize;
                let idx1 = *chunk.add(l1 * 2) as usize;
                let sgn1 = *chunk.add(l1 * 2 + 1) as usize;
                let v0 = _mm256_xor_ps(
                    _mm256_load_ps(cb8.add(idx0) as *const f32),
                    _mm256_load_ps(sgn_tbl.add(sgn0) as *const f32),
                );
                let v1 = _mm256_xor_ps(
                    _mm256_load_ps(cb8.add(idx1) as *const f32),
                    _mm256_load_ps(sgn_tbl.add(sgn1) as *const f32),
                );
                let off0 = x_off + l0 * 8;
                let off1 = off0 + 8;
                for t in 0..K {
                    acc0[t] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xs[t].add(off0)), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xs[t].add(off1)), acc1[t]);
                }
            }
            for t in 0..K {
                total[t] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t], acc1[t]), scale, total[t]);
            }
        }
        for t in 0..K {
            out[t] = hsum256(total[t]);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4(row_payload: &[u8], row_scales: &[u8], z: &[f32]) -> f32 {
        let mut out = [0f32; 1];
        dot_mxfp4_k::<1>(row_payload, row_scales, &[z.as_ptr()], &mut out);
        out[0]
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn w1_range_k<const K: usize>(
        format: ExpertFormat,
        w1_weight: &[u8],
        w1_scale: &[u8],
        w1_row_w: usize,
        w1_row_s: usize,
        xs: &[*const f32; K],
        group_shift: u32,
        r0: usize,
        r1: usize,
        h_ptrs: &[*mut f32; K],
    ) {
        let mut dots = [0f32; K];
        for r in r0..r1 {
            if r + 2 < r1 {
                let pf = w1_weight.as_ptr().add((r + 2) * w1_row_w) as *const i8;
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf.add(64), _MM_HINT_T0);
                _mm_prefetch(pf.add(128), _MM_HINT_T0);
                if w1_row_w > 192 {
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                }
                _mm_prefetch(
                    w1_scale.as_ptr().add((r + 2) * w1_row_s) as *const i8,
                    _MM_HINT_T0,
                );
            }
            let payload = &w1_weight[r * w1_row_w..(r + 1) * w1_row_w];
            let scales = &w1_scale[r * w1_row_s..(r + 1) * w1_row_s];
            match format {
                ExpertFormat::AbsVq4d256 => {
                    dot_absvq4d_k::<K>(payload, scales, xs, group_shift, &mut dots);
                }
                ExpertFormat::AbsVq8d256 => {
                    dot_absvq8d256_k::<K, W1_CHUNKS>(payload, scales, xs, group_shift, &mut dots);
                }
                ExpertFormat::Mxfp4 => {
                    dot_mxfp4_k::<K>(payload, scales, xs, &mut dots);
                }
                _ => unreachable!(),
            }
            for t in 0..K {
                *h_ptrs[t].add(r) = clamped_relu2(dots[t]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn w2_range_k<const K: usize>(
        format: ExpertFormat,
        w2_weight: &[u8],
        w2_scale: &[u8],
        w2_row_w: usize,
        w2_row_s: usize,
        xs: &[*const f32; K],
        group_shift: u32,
        r0: usize,
        r1: usize,
        y_ptrs: &[*mut f32; K],
    ) {
        let mut dots = [0f32; K];
        for r in r0..r1 {
            if r + 1 < r1 {
                let pf = w2_weight.as_ptr().add((r + 1) * w2_row_w) as *const i8;
                let mut off = 0usize;
                while off < w2_row_w {
                    _mm_prefetch(pf.add(off), _MM_HINT_T0);
                    off += 128;
                }
                _mm_prefetch(
                    w2_scale.as_ptr().add((r + 1) * w2_row_s) as *const i8,
                    _MM_HINT_T0,
                );
            }
            let payload = &w2_weight[r * w2_row_w..(r + 1) * w2_row_w];
            let scales = &w2_scale[r * w2_row_s..(r + 1) * w2_row_s];
            match format {
                ExpertFormat::AbsVq8d16 => {
                    dot_absvq8d16_k::<K>(payload, scales, xs, group_shift, &mut dots);
                }
                ExpertFormat::AbsVq8d256 => {
                    dot_absvq8d256_k::<K, W2_CHUNKS>(payload, scales, xs, group_shift, &mut dots);
                }
                _ => unreachable!(),
            }
            for t in 0..K {
                *y_ptrs[t].add(r) = dots[t];
            }
        }
    }
}

#[inline]
fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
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
        ExpertFormat::AbsVq8d256 => {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                let mut out = [0f32; 1];
                unsafe {
                    avx2::dot_absvq8d256_k::<1, W1_CHUNKS>(
                        row_payload,
                        row_scales,
                        &[x.as_ptr()],
                        group_shift,
                        &mut out,
                    );
                }
                return out[0];
            }
            dot_absvq8d256_scalar::<W1_CHUNKS>(row_payload, row_scales, x, group_shift)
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
fn dot_w2_row(
    format: ExpertFormat,
    row_payload: &[u8],
    row_scales: &[u8],
    hx: &[f32],
    group_shift: u32,
    avx2: bool,
) -> f32 {
    match format {
        ExpertFormat::AbsVq8d16 => {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                return unsafe { avx2::dot_absvq8d16(row_payload, row_scales, hx, group_shift) };
            }
            dot_absvq8d16_scalar(row_payload, row_scales, hx, group_shift)
        }
        ExpertFormat::AbsVq8d256 => {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                let mut out = [0f32; 1];
                unsafe {
                    avx2::dot_absvq8d256_k::<1, W2_CHUNKS>(
                        row_payload,
                        row_scales,
                        &[hx.as_ptr()],
                        group_shift,
                        &mut out,
                    );
                }
                return out[0];
            }
            dot_absvq8d256_scalar::<W2_CHUNKS>(row_payload, row_scales, hx, group_shift)
        }
        _ => unreachable!("validated layout"),
    }
}

#[inline]
fn run_w1_chunk(
    layout: &ExpertLayout,
    rec: &ExpertSlices<'_>,
    xs: &[*const f32],
    h_ptrs: &[*mut f32],
    r0: usize,
    r1: usize,
    avx2: bool,
) {
    let w1_row_w = layout.w1_weight_bytes / W1_ROWS as usize;
    let w1_row_s = layout.w1_scale_bytes / W1_ROWS as usize;
    let mut off = 0usize;
    let k_tot = xs.len();
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        while off < k_tot {
            let rem = k_tot - off;
            unsafe {
                if rem >= 4 {
                    let xp = [xs[off], xs[off + 1], xs[off + 2], xs[off + 3]];
                    let hp = [h_ptrs[off], h_ptrs[off + 1], h_ptrs[off + 2], h_ptrs[off + 3]];
                    avx2::w1_range_k::<4>(
                        layout.format_w1, rec.w1_weight, rec.w1_scale, w1_row_w, w1_row_s,
                        &xp, layout.group_shift, r0, r1, &hp,
                    );
                    off += 4;
                } else if rem == 3 {
                    let xp = [xs[off], xs[off + 1], xs[off + 2]];
                    let hp = [h_ptrs[off], h_ptrs[off + 1], h_ptrs[off + 2]];
                    avx2::w1_range_k::<3>(
                        layout.format_w1, rec.w1_weight, rec.w1_scale, w1_row_w, w1_row_s,
                        &xp, layout.group_shift, r0, r1, &hp,
                    );
                    off += 3;
                } else if rem == 2 {
                    let xp = [xs[off], xs[off + 1]];
                    let hp = [h_ptrs[off], h_ptrs[off + 1]];
                    avx2::w1_range_k::<2>(
                        layout.format_w1, rec.w1_weight, rec.w1_scale, w1_row_w, w1_row_s,
                        &xp, layout.group_shift, r0, r1, &hp,
                    );
                    off += 2;
                } else {
                    let xp = [xs[off]];
                    let hp = [h_ptrs[off]];
                    avx2::w1_range_k::<1>(
                        layout.format_w1, rec.w1_weight, rec.w1_scale, w1_row_w, w1_row_s,
                        &xp, layout.group_shift, r0, r1, &hp,
                    );
                    off += 1;
                }
            }
        }
        return;
    }
    for t in 0..k_tot {
        let x = unsafe { std::slice::from_raw_parts(xs[t], W1_K as usize) };
        for r in r0..r1 {
            let payload = &rec.w1_weight[r * w1_row_w..(r + 1) * w1_row_w];
            let scales = &rec.w1_scale[r * w1_row_s..(r + 1) * w1_row_s];
            let dot = dot_w1_row(layout.format_w1, payload, scales, x, layout.group_shift, false);
            unsafe { *h_ptrs[t].add(r) = clamped_relu2(dot) };
        }
    }
}

#[inline]
fn run_w2_chunk(
    layout: &ExpertLayout,
    rec: &ExpertSlices<'_>,
    xs: &[*const f32],
    y_ptrs: &[*mut f32],
    r0: usize,
    r1: usize,
    avx2: bool,
) {
    let w2_row_w = layout.w2_weight_bytes / W2_ROWS as usize;
    let w2_row_s = layout.w2_scale_bytes / W2_ROWS as usize;
    let mut off = 0usize;
    let k_tot = xs.len();
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        while off < k_tot {
            let rem = k_tot - off;
            unsafe {
                if rem >= 4 {
                    let xp = [xs[off], xs[off + 1], xs[off + 2], xs[off + 3]];
                    let yp = [y_ptrs[off], y_ptrs[off + 1], y_ptrs[off + 2], y_ptrs[off + 3]];
                    avx2::w2_range_k::<4>(
                        layout.format_w2, rec.w2_weight, rec.w2_scale, w2_row_w, w2_row_s,
                        &xp, layout.group_shift, r0, r1, &yp,
                    );
                    off += 4;
                } else if rem == 3 {
                    let xp = [xs[off], xs[off + 1], xs[off + 2]];
                    let yp = [y_ptrs[off], y_ptrs[off + 1], y_ptrs[off + 2]];
                    avx2::w2_range_k::<3>(
                        layout.format_w2, rec.w2_weight, rec.w2_scale, w2_row_w, w2_row_s,
                        &xp, layout.group_shift, r0, r1, &yp,
                    );
                    off += 3;
                } else if rem == 2 {
                    let xp = [xs[off], xs[off + 1]];
                    let yp = [y_ptrs[off], y_ptrs[off + 1]];
                    avx2::w2_range_k::<2>(
                        layout.format_w2, rec.w2_weight, rec.w2_scale, w2_row_w, w2_row_s,
                        &xp, layout.group_shift, r0, r1, &yp,
                    );
                    off += 2;
                } else {
                    let xp = [xs[off]];
                    let yp = [y_ptrs[off]];
                    avx2::w2_range_k::<1>(
                        layout.format_w2, rec.w2_weight, rec.w2_scale, w2_row_w, w2_row_s,
                        &xp, layout.group_shift, r0, r1, &yp,
                    );
                    off += 1;
                }
            }
        }
        return;
    }
    for t in 0..k_tot {
        let x = unsafe { std::slice::from_raw_parts(xs[t], W2_K as usize) };
        for r in r0..r1 {
            let payload = &rec.w2_weight[r * w2_row_w..(r + 1) * w2_row_w];
            let scales = &rec.w2_scale[r * w2_row_s..(r + 1) * w2_row_s];
            unsafe {
                *y_ptrs[t].add(r) = dot_w2_row(layout.format_w2, payload, scales, x, layout.group_shift, false);
            }
        }
    }
}

/// One expert forward: `out = W2 @ clamped_relu2(W1 @ z)`.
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

    let rotated_z = if layout.format_w1 != ExpertFormat::Mxfp4 {
        let mut v = z.to_vec();
        fwht_256_inplace(&mut v);
        Some(v)
    } else {
        None
    };
    let x1: &[f32] = rotated_z.as_deref().unwrap_or(z);
    let xs = [x1.as_ptr()];
    let hp = [scratch_h.as_mut_ptr()];
    run_w1_chunk(layout, &rec, &xs, &hp, 0, W1_ROWS as usize, avx2);

    fwht_256_inplace(&mut scratch_h[..W1_ROWS as usize]);
    let hx2 = [scratch_h.as_ptr()];
    let yp = [out.as_mut_ptr()];
    run_w2_chunk(layout, &rec, &hx2, &yp, 0, W2_ROWS as usize, avx2);
    Ok(())
}

/// Multi-expert forward with weighted combination on the persistent CPU pool:
/// `out = sum_i weights[i] * expert_i(z)`.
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
    let mut tasks = Vec::with_capacity(records.len());
    for (&rec, &w) in records.iter().zip(weights) {
        let mut tokens = [(0u8, 0f32); MAX_CPU_EXPERT_TOKENS];
        tokens[0] = (0, w);
        tasks.push(CpuExpertTask {
            record: rec,
            tokens,
            count: 1,
        });
    }
    execute_cpu_experts_multi(layout, &tasks, z, 1, out)
}

/// Persistent lock-free dynamic-work-stealing pool tuned for Arrow Lake
/// (8 P-cores + 16 E-cores): spins briefly during active decode (<2 us wakeup)
/// then parks cleanly on a condvar (0% idle CPU). Zero per-call heap allocs,
/// dynamic atomic tile claiming (zero P/E straggler imbalance), and fused
/// W1 + in-L1 FWHT_256 (1 single barrier between W1+FWHT and W2!).
#[derive(Clone, Copy)]
struct RawSlices {
    w1_weight: *const u8,
    w1_scale: *const u8,
    w2_weight: *const u8,
    w2_scale: *const u8,
}
unsafe impl Send for RawSlices {}
unsafe impl Sync for RawSlices {}

#[derive(Clone, Copy)]
struct TaskMeta {
    tokens: [(u8, f32); MAX_CPU_EXPERT_TOKENS],
    count: usize,
}

struct PoolJob {
    layout: ExpertLayout,
    avx2: bool,
    n_tasks: usize,
    slices_ptr: usize,
    tasks_ptr: usize,
    pair_offs_ptr: usize,
    x1_addr: usize,
    h_addr: usize,
    y_addr: usize,
}

impl Default for PoolJob {
    fn default() -> Self {
        Self {
            layout: ExpertLayout {
                format_w1: ExpertFormat::AbsVq4d256,
                format_w2: ExpertFormat::AbsVq8d16,
                group_shift: 8,
                w1_weight_bytes: 0,
                w1_scale_bytes: 0,
                w2_weight_bytes: 0,
                w2_scale_bytes: 0,
                record_size: 0,
            },
            avx2: false,
            n_tasks: 0,
            slices_ptr: 0,
            tasks_ptr: 0,
            pair_offs_ptr: 0,
            x1_addr: 0,
            h_addr: 0,
            y_addr: 0,
        }
    }
}

struct PoolShared {
    epoch: AtomicU64,
    job: AtomicPtr<PoolJob>,
    // Packed `(epoch32 << 32) | (total16 << 16) | next_tile16` cursors:
    // immune to OS preemption convoys, ABA, and data races! Workers NEVER
    // dereference `job` or scratch unless CAS succeeds for `cur_epoch`, which
    // guarantees `finish()` cannot mutate scratch until `tiles_done` increments.
    w1_cursor: AtomicU64,
    w1_tiles_done: AtomicUsize,
    w2_cursor: AtomicU64,
    w2_tiles_done: AtomicUsize,
    parked: AtomicUsize,
    mu: Mutex<u64>,
    cv: Condvar,
}

impl PoolShared {
    #[inline]
    fn pack_cursor(epoch: u64, total: usize) -> u64 {
        ((epoch & 0xFFFF_FFFF) << 32) | (((total as u64) & 0xFFFF) << 16)
    }

    #[inline]
    fn claim_tile(cursor: &AtomicU64, cur_epoch: u64) -> Option<usize> {
        let want_epoch = cur_epoch & 0xFFFF_FFFF;
        let mut v = cursor.load(Ordering::Relaxed);
        loop {
            if (v >> 32) != want_epoch {
                return None;
            }
            let total = ((v >> 16) & 0xFFFF) as usize;
            let tile = (v & 0xFFFF) as usize;
            if tile >= total {
                return None;
            }
            match cursor.compare_exchange_weak(
                v,
                v + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(tile),
                Err(actual) => v = actual,
            }
        }
    }

    #[inline]
    fn run_w1_work(&self, cur_epoch: u64) {
        const W1_TILE: usize = 256;
        let w1_tiles = W1_ROWS as usize / W1_TILE;
        while let Some(idx) = Self::claim_tile(&self.w1_cursor, cur_epoch) {
            let job = unsafe { &*self.job.load(Ordering::Acquire) };
            let slices = unsafe {
                std::slice::from_raw_parts(job.slices_ptr as *const RawSlices, job.n_tasks)
            };
            let tasks = unsafe {
                std::slice::from_raw_parts(job.tasks_ptr as *const TaskMeta, job.n_tasks)
            };
            let pair_offs = unsafe {
                std::slice::from_raw_parts(job.pair_offs_ptr as *const usize, job.n_tasks)
            };
            let w1w = job.layout.w1_weight_bytes;
            let w1s = job.layout.w1_scale_bytes;
            let w2w = job.layout.w2_weight_bytes;
            let w2s = job.layout.w2_scale_bytes;
            let ei = idx / w1_tiles;
            let ti = idx % w1_tiles;
            let r0 = ti * W1_TILE;
            let task = &tasks[ei];
            let p0 = pair_offs[ei];
            let rs = &slices[ei];
            let rec = unsafe {
                ExpertSlices {
                    w1_weight: std::slice::from_raw_parts(rs.w1_weight, w1w),
                    w1_scale: std::slice::from_raw_parts(rs.w1_scale, w1s),
                    w2_weight: std::slice::from_raw_parts(rs.w2_weight, w2w),
                    w2_scale: std::slice::from_raw_parts(rs.w2_scale, w2s),
                }
            };
            let mut xs = [std::ptr::null::<f32>(); MAX_CPU_EXPERT_TOKENS];
            let mut hp = [std::ptr::null_mut::<f32>(); MAX_CPU_EXPERT_TOKENS];
            for j in 0..task.count {
                let m = task.tokens[j].0 as usize;
                xs[j] = (job.x1_addr as *const f32).wrapping_add(m * W1_K as usize);
                hp[j] = (job.h_addr as *mut f32).wrapping_add((p0 + j) * W1_ROWS as usize);
            }
            run_w1_chunk(
                &job.layout,
                &rec,
                &xs[..task.count],
                &hp[..task.count],
                r0,
                r0 + W1_TILE,
                job.avx2,
            );
            // Fused in-L1 FWHT_256: W1_TILE == 256 is one exact Hadamard block!
            for &ptr in hp.iter().take(task.count) {
                let blk = unsafe { std::slice::from_raw_parts_mut(ptr.add(r0), W1_TILE) };
                fwht_256_inplace(blk);
            }
            self.w1_tiles_done.fetch_add(1, Ordering::Release);
        }
    }

    #[inline]
    fn run_w2_work(&self, cur_epoch: u64) {
        const W2_TILE: usize = 32;
        let w2_tiles = W2_ROWS as usize / W2_TILE;
        while let Some(idx) = Self::claim_tile(&self.w2_cursor, cur_epoch) {
            let job = unsafe { &*self.job.load(Ordering::Acquire) };
            let slices = unsafe {
                std::slice::from_raw_parts(job.slices_ptr as *const RawSlices, job.n_tasks)
            };
            let tasks = unsafe {
                std::slice::from_raw_parts(job.tasks_ptr as *const TaskMeta, job.n_tasks)
            };
            let pair_offs = unsafe {
                std::slice::from_raw_parts(job.pair_offs_ptr as *const usize, job.n_tasks)
            };
            let w1w = job.layout.w1_weight_bytes;
            let w1s = job.layout.w1_scale_bytes;
            let w2w = job.layout.w2_weight_bytes;
            let w2s = job.layout.w2_scale_bytes;
            let ei = idx / w2_tiles;
            let ti = idx % w2_tiles;
            let r0 = ti * W2_TILE;
            let task = &tasks[ei];
            let p0 = pair_offs[ei];
            let rs = &slices[ei];
            let rec = unsafe {
                ExpertSlices {
                    w1_weight: std::slice::from_raw_parts(rs.w1_weight, w1w),
                    w1_scale: std::slice::from_raw_parts(rs.w1_scale, w1s),
                    w2_weight: std::slice::from_raw_parts(rs.w2_weight, w2w),
                    w2_scale: std::slice::from_raw_parts(rs.w2_scale, w2s),
                }
            };
            let mut xs = [std::ptr::null::<f32>(); MAX_CPU_EXPERT_TOKENS];
            let mut yp = [std::ptr::null_mut::<f32>(); MAX_CPU_EXPERT_TOKENS];
            for j in 0..task.count {
                xs[j] = (job.h_addr as *const f32).wrapping_add((p0 + j) * W1_ROWS as usize);
                yp[j] = (job.y_addr as *mut f32).wrapping_add((p0 + j) * W2_ROWS as usize);
            }
            run_w2_chunk(
                &job.layout,
                &rec,
                &xs[..task.count],
                &yp[..task.count],
                r0,
                r0 + W2_TILE,
                job.avx2,
            );
            self.w2_tiles_done.fetch_add(1, Ordering::Release);
        }
    }
}

struct CpuExpertPool {
    shared: std::sync::Arc<PoolShared>,
    scratch: Mutex<CpuPoolScratch>,
}

struct CpuPoolScratch {
    x1: Vec<f32>,
    h: Vec<f32>,
    y: Vec<f32>,
    pair_offs: Vec<usize>,
    slices: Vec<RawSlices>,
    tasks: Vec<TaskMeta>,
    job_box: Box<PoolJob>,
}

#[cfg(target_os = "linux")]
fn select_worker_cores(n_workers: usize) -> Vec<usize> {
    let mut freqs: Vec<(usize, u64)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(id) = name
                .to_str()
                .and_then(|s| s.strip_prefix("cpu"))
                .and_then(|s| s.parse::<usize>().ok())
            else {
                continue;
            };
            let path = entry.path().join("cpufreq/cpuinfo_max_freq");
            if let Some(khz) = std::fs::read_to_string(path)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
            {
                freqs.push((id, khz));
            }
        }
    }
    if freqs.is_empty() {
        return Vec::new();
    }
    let peak = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
    // Reserve the 2 fastest P-cores for main thread (CUDA submit + io_uring)
    // and kernel NVMe IRQs so workers NEVER preempt main thread or NVMe!
    let mut p_cores: Vec<(usize, u64)> = freqs
        .iter()
        .copied()
        .filter(|&(_, f)| f * 100 >= peak * 95)
        .collect();
    // Sort P-cores by (freq ASC, id ASC) so highest-boosted cores are at the end (reserved).
    p_cores.sort_unstable_by_key(|&(id, f)| (f, id));
    let reserve_p = if p_cores.len() >= 4 { 2 } else { 1 };
    let usable_p: Vec<usize> = p_cores[..p_cores.len().saturating_sub(reserve_p)]
        .iter()
        .map(|&(id, _)| id)
        .collect();
    let mut e_cores: Vec<usize> = freqs
        .iter()
        .copied()
        .filter(|&(_, f)| f * 100 < peak * 95)
        .map(|(id, _)| id)
        .collect();
    e_cores.sort_unstable();
    // Spread E-cores round-robin across 4-core L2 clusters (offset 0, then 1, then 2, then 3)
    // to maximize aggregate L2 cache and DDR5 memory-level parallelism!
    let mut spread_e = Vec::with_capacity(e_cores.len());
    for rem in 0..4 {
        for (idx, &cid) in e_cores.iter().enumerate() {
            if idx % 4 == rem {
                spread_e.push(cid);
            }
        }
    }
    let mut chosen = Vec::with_capacity(n_workers);
    chosen.extend(usable_p.into_iter().take(n_workers));
    if chosen.len() < n_workers {
        chosen.extend(spread_e.into_iter().take(n_workers - chosen.len()));
    }
    chosen
}

#[cfg(target_os = "linux")]
fn set_worker_mask(allowed: &[usize], cpus: usize) {
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        if !allowed.is_empty() {
            for &cid in allowed {
                if cid < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(cid, &mut mask);
                }
            }
            let _ = libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &mask);
            return;
        }
        let limit = cpus.min(libc::CPU_SETSIZE as usize);
        for id in 0..limit {
            libc::CPU_SET(id, &mut mask);
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &mask);
    }
}

#[cfg(not(target_os = "linux"))]
fn select_worker_cores(_n_workers: usize) -> Vec<usize> {
    Vec::new()
}

#[cfg(not(target_os = "linux"))]
fn set_worker_mask(_allowed: &[usize], _cpus: usize) {}

const CPU_POOL_MAX_SPINS: u32 = 350_000;

static CPU_POOL: LazyLock<CpuExpertPool> = LazyLock::new(|| {
    let cpus = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    // Default: 14 workers spanning 6 P-cores + 8 spread E-cores on 24-core
    // Arrow Lake, leaving the 2 fastest 5.6 GHz P-cores + 8 E-cores free
    // for main thread, CUDA driver, io_uring/NVMe IRQs, and desktop!
    let n_workers = if cpus >= 20 {
        14
    } else if cpus >= 12 {
        cpus.saturating_sub(4).max(4)
    } else {
        cpus.saturating_sub(2).max(1)
    };
    let max_spins = CPU_POOL_MAX_SPINS;
    let allowed_cores = select_worker_cores(cpus);
    let shared = std::sync::Arc::new(PoolShared {
        epoch: AtomicU64::new(0),
        job: AtomicPtr::new(std::ptr::null_mut()),
        w1_cursor: AtomicU64::new(0),
        w1_tiles_done: AtomicUsize::new(0),
        w2_cursor: AtomicU64::new(0),
        w2_tiles_done: AtomicUsize::new(0),
        parked: AtomicUsize::new(0),
        mu: Mutex::new(0),
        cv: Condvar::new(),
    });
    for _ in 0..n_workers {
        let s = shared.clone();
        let allowed = allowed_cores.clone();
        thread::Builder::new()
            .name("cpu-expert".into())
            .spawn(move || {
                // Span all non-reserved P-cores + E-cores freely so the OS
                // avoids busy desktop cores while keeping the 2 fastest P-cores
                // free for main-thread CUDA submit & io_uring/NVMe!
                set_worker_mask(&allowed, cpus);
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    let mut cur = s.epoch.load(Ordering::Acquire);
                    while cur == seen && spins < max_spins {
                        std::hint::spin_loop();
                        cur = s.epoch.load(Ordering::Acquire);
                        spins += 1;
                    }
                    if cur == seen {
                        s.parked.fetch_add(1, Ordering::SeqCst);
                        let mut g = s.mu.lock().unwrap();
                        while s.epoch.load(Ordering::Acquire) == seen {
                            g = s.cv.wait(g).unwrap();
                        }
                        cur = s.epoch.load(Ordering::Acquire);
                        drop(g);
                        s.parked.fetch_sub(1, Ordering::Relaxed);
                    }
                    seen = cur;
                    let w1_v = s.w1_cursor.load(Ordering::Acquire);
                    if (w1_v >> 32) != (cur & 0xFFFF_FFFF) {
                        continue;
                    }
                    let w1_tot = ((w1_v >> 16) & 0xFFFF) as usize;
                    s.run_w1_work(cur);
                    while s.w1_tiles_done.load(Ordering::Acquire) < w1_tot {
                        if (s.w2_cursor.load(Ordering::Acquire) >> 32) != (cur & 0xFFFF_FFFF) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    s.run_w2_work(cur);
                }
            })
            .expect("spawn cpu-expert worker");
    }
    CpuExpertPool {
        shared,
        scratch: Mutex::new(CpuPoolScratch {
            x1: Vec::with_capacity(MAX_CPU_EXPERT_TOKENS * W1_K as usize),
            h: Vec::with_capacity(64 * W1_ROWS as usize),
            y: Vec::with_capacity(64 * W2_ROWS as usize),
            pair_offs: Vec::with_capacity(64),
            slices: Vec::with_capacity(64),
            tasks: Vec::with_capacity(64),
            job_box: Box::new(PoolJob::default()),
        }),
    }
});

/// Pre-initialize the persistent CPU expert pool and L1 LUTs.
pub fn warm_cpu_pool() {
    let _ = (&*ABSVQ4D_F32, &*ABSVQ8D_F32, &*SIGN_XOR_U32, &*E2M1_BYTE_F32, &*CPU_POOL);
}

/// Handle to an in-flight asynchronous CPU expert batch.
/// Dropping before `finish()` safely drains all tiles before releasing scratch.
pub struct CpuExpertJob {
    guard: MutexGuard<'static, CpuPoolScratch>,
    cur_epoch: u64,
    total_w1: usize,
    total_w2: usize,
    rows: usize,
    active: bool,
}

impl CpuExpertJob {
    /// Help finish any remaining tiles, wait for all tiles (preemption-immune!),
    /// and deterministically reduce weighted outputs into `out[..rows * 768]`.
    pub fn finish(mut self, out: &mut [f32]) -> Result<(), StoreError> {
        let out_len = self.rows * W2_ROWS as usize;
        if out.len() < out_len {
            return Err(StoreError::Invalid("CpuExpertJob::finish out buffer too small".into()));
        }
        if !self.active {
            out[..out_len].fill(0.0);
            return Ok(());
        }
        let s = &CPU_POOL.shared;
        if s.w1_tiles_done.load(Ordering::Acquire) < self.total_w1 {
            s.run_w1_work(self.cur_epoch);
            while s.w1_tiles_done.load(Ordering::Acquire) < self.total_w1 {
                std::hint::spin_loop();
            }
        }
        if s.w2_tiles_done.load(Ordering::Acquire) < self.total_w2 {
            s.run_w2_work(self.cur_epoch);
            while s.w2_tiles_done.load(Ordering::Acquire) < self.total_w2 {
                std::hint::spin_loop();
            }
        }
        // Invalidate cursors before mutating scratch/releasing guard.
        s.w1_cursor.store(0, Ordering::Release);
        s.w2_cursor.store(0, Ordering::Release);
        s.job.store(std::ptr::null_mut(), Ordering::Release);
        self.active = false;

        out[..out_len].fill(0.0);
        let sc = &*self.guard;
        for (ei, task) in sc.tasks.iter().enumerate() {
            let p0 = sc.pair_offs[ei];
            for j in 0..task.count {
                let m = task.tokens[j].0 as usize;
                let w = task.tokens[j].1;
                let y_slice = &sc.y[(p0 + j) * W2_ROWS as usize..(p0 + j + 1) * W2_ROWS as usize];
                let dst = &mut out[m * W2_ROWS as usize..(m + 1) * W2_ROWS as usize];
                for (d, &v) in dst.iter_mut().zip(y_slice) {
                    *d += w * v;
                }
            }
        }
        Ok(())
    }
}

impl Drop for CpuExpertJob {
    fn drop(&mut self) {
        if self.active {
            let s = &CPU_POOL.shared;
            if s.w1_tiles_done.load(Ordering::Acquire) < self.total_w1 {
                s.run_w1_work(self.cur_epoch);
                while s.w1_tiles_done.load(Ordering::Acquire) < self.total_w1 {
                    std::hint::spin_loop();
                }
            }
            if s.w2_tiles_done.load(Ordering::Acquire) < self.total_w2 {
                s.run_w2_work(self.cur_epoch);
                while s.w2_tiles_done.load(Ordering::Acquire) < self.total_w2 {
                    std::hint::spin_loop();
                }
            }
            s.w1_cursor.store(0, Ordering::Release);
            s.w2_cursor.store(0, Ordering::Release);
            s.job.store(std::ptr::null_mut(), Ordering::Release);
            self.active = false;
        }
    }
}

/// Launch a non-blocking CPU expert batch over pinned RAM records.
/// If `pre_rotated` is true for AbsVQ, `z_rows` already holds FWHT-256 rotated
/// `moe_z_rot` downloaded directly from GPU (saving CPU rotation).
///
/// Safety invariant for callers: all RAM slab records referenced by `tasks`
/// MUST remain pinned until the returned `CpuExpertJob` is finished or dropped.
pub fn start_cpu_experts_async(
    layout: &ExpertLayout,
    tasks: &[CpuExpertTask<'_>],
    z_rows: &[f32],
    pre_rotated: bool,
    rows: usize,
) -> Result<CpuExpertJob, StoreError> {
    let pool = &*CPU_POOL;
    let mut sc = pool.scratch.lock().unwrap();
    if rows == 0 || tasks.is_empty() {
        return Ok(CpuExpertJob {
            guard: sc,
            cur_epoch: 0,
            total_w1: 0,
            total_w2: 0,
            rows,
            active: false,
        });
    }
    if z_rows.len() < rows * W1_K as usize {
        return Err(StoreError::Invalid("start_cpu_experts_async: z_rows too small".into()));
    }
    sc.slices.clear();
    sc.tasks.clear();
    sc.pair_offs.clear();
    let mut total_pairs = 0usize;
    for t in tasks {
        let sl = split_record(t.record, layout)?;
        sc.slices.push(RawSlices {
            w1_weight: sl.w1_weight.as_ptr(),
            w1_scale: sl.w1_scale.as_ptr(),
            w2_weight: sl.w2_weight.as_ptr(),
            w2_scale: sl.w2_scale.as_ptr(),
        });
        sc.tasks.push(TaskMeta {
            tokens: t.tokens,
            count: t.count,
        });
        sc.pair_offs.push(total_pairs);
        total_pairs += t.count;
    }
    let avx2 = use_avx2();
    let _ = (&*ABSVQ4D_F32, &*ABSVQ8D_F32, &*ABSVQ8D256_F32, &*SIGN_XOR_U32, &*E2M1_BYTE_F32);

    sc.x1.resize(rows * W1_K as usize, 0.0);
    sc.x1.copy_from_slice(&z_rows[..rows * W1_K as usize]);
    if layout.format_w1 != ExpertFormat::Mxfp4 && !pre_rotated {
        for m in 0..rows {
            fwht_256_inplace(&mut sc.x1[m * W1_K as usize..(m + 1) * W1_K as usize]);
        }
    }
    let h_len = total_pairs * W1_ROWS as usize;
    let y_len = total_pairs * W2_ROWS as usize;
    if sc.h.len() < h_len {
        sc.h.resize(h_len, 0.0);
    }
    if sc.y.len() < y_len {
        sc.y.resize(y_len, 0.0);
    }

    const W1_TILE: usize = 256;
    const W2_TILE: usize = 32;
    let total_w1 = tasks.len() * (W1_ROWS as usize / W1_TILE);
    let total_w2 = tasks.len() * (W2_ROWS as usize / W2_TILE);
    *sc.job_box = PoolJob {
        layout: *layout,
        avx2,
        n_tasks: tasks.len(),
        slices_ptr: sc.slices.as_ptr() as usize,
        tasks_ptr: sc.tasks.as_ptr() as usize,
        pair_offs_ptr: sc.pair_offs.as_ptr() as usize,
        x1_addr: sc.x1.as_ptr() as usize,
        h_addr: sc.h.as_mut_ptr() as usize,
        y_addr: sc.y.as_mut_ptr() as usize,
    };

    let job_ptr = (&mut *sc.job_box) as *mut PoolJob;
    let s = &pool.shared;
    let mut next_epoch = s.epoch.load(Ordering::Relaxed) + 1;
    if (next_epoch & 0xFFFF_FFFF) == 0 {
        next_epoch += 1;
    }
    s.w1_tiles_done.store(0, Ordering::Relaxed);
    s.w2_tiles_done.store(0, Ordering::Relaxed);
    s.job.store(job_ptr, Ordering::Release);
    s.w1_cursor.store(PoolShared::pack_cursor(next_epoch, total_w1), Ordering::Release);
    s.w2_cursor.store(PoolShared::pack_cursor(next_epoch, total_w2), Ordering::Release);
    s.epoch.store(next_epoch, Ordering::SeqCst);
    // Zero-syscall fast path when all workers are actively spinning!
    if s.parked.load(Ordering::SeqCst) > 0 {
        let mut g = s.mu.lock().unwrap();
        *g = next_epoch;
        s.cv.notify_all();
    }
    Ok(CpuExpertJob {
        guard: sc,
        cur_epoch: next_epoch,
        total_w1,
        total_w2,
        rows,
        active: true,
    })
}

/// Simultaneous 24-core multi-token batched execution over unique RAM-hit
/// experts using the persistent lock-free dynamic-stealing pool.
pub fn execute_cpu_experts_multi(
    layout: &ExpertLayout,
    tasks: &[CpuExpertTask<'_>],
    z_rows: &[f32],
    rows: usize,
    out: &mut [f32],
) -> Result<(), StoreError> {
    start_cpu_experts_async(layout, tasks, z_rows, false, rows)?.finish(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{CLASS_ABSVQ, CLASS_MXFP4, RECORD_SIZE_ABSVQ, RECORD_SIZE_MXFP4};
    use nemochonk_model::codebooks::{
        dequant_absvq4d256, dequant_absvq8d16, dequant_absvq8d256, dequant_mxfp4, f32_to_f16_bits,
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
            ExpertFormat::AbsVq8d256 => dequant_absvq8d256(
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
        match layout.format_w2 {
            ExpertFormat::AbsVq8d16 => {
                dequant_absvq8d16(rec.w2_weight, rec.w2_scale, layout.group_shift, &mut w2).unwrap()
            }
            ExpertFormat::AbsVq8d256 => {
                dequant_absvq8d256(rec.w2_weight, rec.w2_scale, layout.group_shift, &mut w2)
                    .unwrap()
            }
            _ => unreachable!(),
        }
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
    fn avx2_absvq8d256_matches_model_reference() {
        let w1w = 4096usize * 192;
        let w1s = 4096usize * 6;
        let w2w = 768usize * 1024;
        let w2s = 768usize * 32;
        let rec_len = w1w + w1s + w2w + w2s;
        let layout = ExpertLayout {
            format_w1: ExpertFormat::AbsVq8d256,
            format_w2: ExpertFormat::AbsVq8d256,
            group_shift: 8,
            w1_weight_bytes: w1w,
            w1_scale_bytes: w1s,
            w2_weight_bytes: w2w,
            w2_scale_bytes: w2s,
            record_size: rec_len,
        };
        let mut rec = vec![0u8; rec_len];
        let mut st = 0x55aa_33cc_9966_11eeu64;
        for b in &mut rec[..w1w] {
            *b = xorshift(&mut st) as u8;
        }
        for (i, s) in rec[w1w..w1w + w1s].chunks_exact_mut(2).enumerate() {
            let v = 0.005 + ((i % 11) as f32) * 0.0004;
            s.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let w2o = w1w + w1s;
        for b in &mut rec[w2o..w2o + w2w] {
            *b = xorshift(&mut st) as u8;
        }
        for (i, s) in rec[w2o + w2w..].chunks_exact_mut(2).enumerate() {
            let v = 0.004 + ((i % 13) as f32) * 0.0003;
            s.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let z: Vec<f32> = (0..768)
            .map(|i| ((i as f32) * 0.019).sin() * 0.025)
            .collect();
        let (_ref_h, ref_y) = reference_forward(&rec, &layout, &z);
        let mut h = vec![0f32; 4096];
        let mut y = vec![0f32; 768];
        expert_forward(&rec, &layout, &z, &mut y, &mut h).unwrap();
        let mut max_err = 0f32;
        for (a, b) in y.iter().zip(&ref_y) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err <= 2e-4, "AbsVQ-8D-256 W1+W2 mismatch {max_err}");
    }

    #[test]
    fn avx2_absvq4d_matches_model_reference() {
        let layout = test_layout_absvq();
        let rec = make_absvq_record(0x1234_5678_9abc_def0);
        let z: Vec<f32> = (0..768)
            .map(|i| ((i as f32) * 0.017).sin() * 0.02)
            .collect();
        let (ref_h, ref_y) = reference_forward(&rec, &layout, &z);
        let mut h = vec![0f32; 4096];
        let mut y = vec![0f32; 768];
        expert_forward(&rec, &layout, &z, &mut y, &mut h).unwrap();
        let mut max_h_err = 0f32;
        let mut max_y_err = 0f32;
        // Note: expert_forward rotates scratch_h in-place for W2, so check y!
        for (a, b) in y.iter().zip(&ref_y) {
            max_y_err = max_y_err.max((a - b).abs());
        }
        let _ = (&ref_h, &mut max_h_err);
        assert!(max_y_err <= 2e-4, "AbsVQ-4D y mismatch {max_y_err}");
        let _ = (CLASS_ABSVQ, CLASS_MXFP4);
    }

    #[test]
    fn avx2_mxfp4_matches_model_reference() {
        let layout = test_layout_mxfp4();
        let rec = make_mxfp4_record(0x0fed_cba9_8765_4321);
        let z: Vec<f32> = (0..768)
            .map(|i| ((i as f32) * 0.011).cos() * 0.02)
            .collect();
        let (_ref_h, ref_y) = reference_forward(&rec, &layout, &z);
        let mut h = vec![0f32; 4096];
        let mut y = vec![0f32; 768];
        expert_forward(&rec, &layout, &z, &mut y, &mut h).unwrap();
        let mut max_y_err = 0f32;
        for (a, b) in y.iter().zip(&ref_y) {
            max_y_err = max_y_err.max((a - b).abs());
        }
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

    #[test]
    fn multi_token_batched_matches_individual_and_benchmarks_ddr5() {
        let layout = test_layout_absvq();
        let recs: Vec<Vec<u8>> = (0..8).map(|i| make_absvq_record(100 + i)).collect();
        let rows = 4usize;
        let z_rows: Vec<f32> = (0..rows * 768)
            .map(|i| ((i as f32) * 0.013).sin() * 0.02)
            .collect();
        // Mix of 1, 2, 3, 4 tokens sharing experts.
        let mut tasks = Vec::new();
        for (ei, rec) in recs.iter().enumerate() {
            let mut tokens = [(0u8, 0f32); MAX_CPU_EXPERT_TOKENS];
            let k = (ei % 4) + 1;
            for (j, slot) in tokens.iter_mut().enumerate().take(k) {
                *slot = (((ei + j) % rows) as u8, 0.1 + 0.05 * (j as f32));
            }
            tasks.push(CpuExpertTask {
                record: rec.as_slice(),
                tokens,
                count: k,
            });
        }
        let mut got = vec![0f32; rows * 768];
        execute_cpu_experts_multi(&layout, &tasks, &z_rows, rows, &mut got).unwrap();

        let mut expect = vec![0f32; rows * 768];
        let mut h = vec![0f32; 4096];
        let mut y = vec![0f32; 768];
        for task in &tasks {
            for j in 0..task.count {
                let (m, w) = task.tokens[j];
                let m = m as usize;
                expert_forward(task.record, &layout, &z_rows[m * 768..(m + 1) * 768], &mut y, &mut h).unwrap();
                for r in 0..768 {
                    expect[m * 768 + r] += w * y[r];
                }
            }
        }
        let max_err = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_err <= 1e-5, "multi-token mismatch {max_err}");

        // Verify async pre_rotated=true path matches execute_cpu_experts_multi bit-for-bit.
        let mut z_rot = z_rows.clone();
        for m in 0..rows {
            fwht_256_inplace(&mut z_rot[m * 768..(m + 1) * 768]);
        }
        let mut got_async = vec![0f32; rows * 768];
        start_cpu_experts_async(&layout, &tasks, &z_rot, true, rows)
            .unwrap()
            .finish(&mut got_async)
            .unwrap();
        assert_eq!(got, got_async, "async pre_rotated mismatch");

        // Measure 24-core DDR5 throughput over large cold-ish pool (64 unique experts = 116 MB > 36 MB L3!)
        let pool: Vec<Vec<u8>> = (0..64).map(|i| make_absvq_record(900 + i)).collect();
        for n_exp in [2usize, 4, 6, 8] {
            let t0 = std::time::Instant::now();
            let iters = 16;
            for it in 0..iters {
                let mut ts = Vec::with_capacity(n_exp);
                for k in 0..n_exp {
                    let mut tokens = [(0u8, 0f32); MAX_CPU_EXPERT_TOKENS];
                    tokens[0] = ((k % 4) as u8, 0.15);
                    tokens[1] = (((k + 1) % 4) as u8, 0.10);
                    ts.push(CpuExpertTask {
                        record: pool[(it * n_exp + k) % pool.len()].as_slice(),
                        tokens,
                        count: 2,
                    });
                }
                execute_cpu_experts_multi(&layout, &ts, &z_rows, 4, &mut got).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes = (n_exp * RECORD_SIZE_ABSVQ) as f64;
            let gbps = bytes / (us * 1e3);
            eprintln!("CPU_BENCH AbsVQ 2tok/exp n_exp={n_exp}: {us:.1} us ({:.1} us/exp, {gbps:.1} GB/s DDR5)", us / n_exp as f64);
        }
    }
}
