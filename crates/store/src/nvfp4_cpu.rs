//! Strictly VEX-encoded AVX2+FMA NVFP4 CPU GEMM/GEMV kernel for Arrow Lake hybrid execution.
//!
//! Computes `Y[m, n] = alpha * sum_{k=0..K} X[m, k] * (e2m1(codes[n, k]) * e4m3(scales[n, k/16]))`
//! across `M = 1..=16` tokens simultaneously, amortizing each 16-weight dequantization
//! across all `M` tokens in YMM registers.
//!
//! HARD SAFETY INVARIANT (Arrow Lake Core Ultra 9 285):
//! NEVER enable `avx512*` or `avxvnni` (EVEX causes SIGILL exit 132). Only VEX `avx2` + `fma`.

use std::sync::LazyLock;

/// Exact FP32 lookup table for all 256 FP8 E4M3FN byte codes (unsigned finite `0..=0x7E`,
/// negative `0x80..=0xFE`, NaN `0x7F`/`0xFF` mapped to 0.0).
pub static E4M3_TO_F32: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for code in 0u16..256 {
        let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        let val = if exp == 15 && mant == 7 {
            0.0f32
        } else if exp == 0 {
            (mant as f32) * 2.0f32.powi(-9)
        } else {
            (1.0f32 + (mant as f32) * 0.125f32) * 2.0f32.powi((exp as i32) - 7)
        };
        lut[code as usize] = sign * val;
    }
    lut
});

/// Exact FP32 lookup table for 4-bit FP4 E2M1 codes (`0..16`).
pub const E2M1_TO_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact 2x integer representation of E2M1 (`[-12..=12]`) for 1-cycle `vpshufb` LUT!
#[cfg(target_arch = "x86_64")]
const E2M1_I8_X2: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

/// Scalar reference NVFP4 matmul: `x_f32 [m_rows, k]`, `w_codes [n_rows, k/2]`,
/// row-major `w_scales [n_rows, k/16]`, writing FP32 `out [m_rows, n_rows]`.
pub fn nvfp4_matmul_f32_scalar(
    x_f32: &[f32],
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    m_rows: usize,
    n_rows: usize,
    k: usize,
    out_f32: &mut [f32],
) {
    assert!(k.is_multiple_of(16));
    let k_half = k / 2;
    let k_groups = k / 16;
    let e4m3 = &*E4M3_TO_F32;

    for n in 0..n_rows {
        let wc = &w_codes[n * k_half..(n + 1) * k_half];
        let ws = &w_scales[n * k_groups..(n + 1) * k_groups];
        for m in 0..m_rows {
            let xr = &x_f32[m * k..(m + 1) * k];
            let mut sum = 0.0f32;
            for g in 0..k_groups {
                let s = e4m3[ws[g] as usize];
                let mut gsum = 0.0f32;
                let cb = &wc[g * 8..(g + 1) * 8];
                let xb = &xr[g * 16..(g + 1) * 16];
                for j in 0..8 {
                    let byte = cb[j];
                    let w0 = E2M1_TO_F32[(byte & 0x0F) as usize];
                    let w1 = E2M1_TO_F32[(byte >> 4) as usize];
                    gsum = w0.mul_add(xb[2 * j], gsum);
                    gsum = w1.mul_add(xb[2 * j + 1], gsum);
                }
                sum = gsum.mul_add(s, sum);
            }
            out_f32[m * n_rows + n] = sum * alpha;
        }
    }
}

/// Fast VEX-only AVX2+FMA NVFP4 matmul for `1 <= m_rows <= 16` over a row range `n_start..n_end`.
/// Processes up to 4 tokens per pass in YMM registers so every 16-weight `vpshufb` dequant
/// is reused across 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nvfp4_matmul_range_avx2(
    x_f32: &[f32],
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    m_rows: usize,
    n_start: usize,
    n_end: usize,
    n_stride: usize,
    k: usize,
    out_f32: &mut [f32],
) {
    use std::arch::x86_64::*;

    let k_half = k / 2;
    let k_groups = k / 16;
    let e4m3 = &*E4M3_TO_F32;

    let lut = _mm_loadu_si128(E2M1_I8_X2.as_ptr().cast());
    let mask_lo = _mm_set1_epi8(0x0F);
    let half_alpha_v = _mm256_set1_ps(0.5f32 * alpha);

    // Process tokens in blocks of 4 so accumulators fit cleanly in 8 YMM registers (zero spills!).
    let mut m0 = 0usize;
    while m0 < m_rows {
        let mb = (m_rows - m0).min(4);
        let x0 = x_f32.as_ptr().add(m0 * k);
        let x1 = if mb > 1 { x_f32.as_ptr().add((m0 + 1) * k) } else { x0 };
        let x2 = if mb > 2 { x_f32.as_ptr().add((m0 + 2) * k) } else { x0 };
        let x3 = if mb > 3 { x_f32.as_ptr().add((m0 + 3) * k) } else { x0 };

        for n in n_start..n_end {
            let wc = w_codes.as_ptr().add(n * k_half);
            let ws = w_scales.as_ptr().add(n * k_groups);
            if n + 2 < n_end {
                _mm_prefetch(w_codes.as_ptr().add((n + 2) * k_half).cast(), _MM_HINT_T0);
                _mm_prefetch(w_scales.as_ptr().add((n + 2) * k_groups).cast(), _MM_HINT_T0);
            }

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            for g in 0..k_groups {
                // Load 8 bytes (16 nibbles) -> deinterleave even/odd into 16 bytes
                let packed = _mm_loadl_epi64(wc.add(g * 8).cast());
                let lo = _mm_and_si128(packed, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                let idx16 = _mm_unpacklo_epi8(lo, hi); // [e0,o0,e1,o1,...,e7,o7]
                let w_i8 = _mm_shuffle_epi8(lut, idx16);

                let s = _mm256_mul_ps(
                    _mm256_set1_ps(*e4m3.get_unchecked(*ws.add(g) as usize)),
                    half_alpha_v,
                );
                let w_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8)), s);
                let w_hi = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8))),
                    s,
                );

                let off = g * 16;
                a0 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x0.add(off)), a0);
                a0 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x0.add(off + 8)), a0);
                if mb > 1 {
                    a1 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x1.add(off)), a1);
                    a1 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x1.add(off + 8)), a1);
                }
                if mb > 2 {
                    a2 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x2.add(off)), a2);
                    a2 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x2.add(off + 8)), a2);
                }
                if mb > 3 {
                    a3 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(x3.add(off)), a3);
                    a3 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(x3.add(off + 8)), a3);
                }
            }

            let hsum = |v: __m256| -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s4 = _mm_add_ps(lo, hi);
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                _mm_cvtss_f32(s1)
            };

            *out_f32.get_unchecked_mut(m0 * n_stride + n) = hsum(a0);
            if mb > 1 {
                *out_f32.get_unchecked_mut((m0 + 1) * n_stride + n) = hsum(a1);
            }
            if mb > 2 {
                *out_f32.get_unchecked_mut((m0 + 2) * n_stride + n) = hsum(a2);
            }
            if mb > 3 {
                *out_f32.get_unchecked_mut((m0 + 3) * n_stride + n) = hsum(a3);
            }
        }
        m0 += mb;
    }
}

/// Dispatched NVFP4 CPU matmul (uses VEX-only AVX2+FMA when available, else scalar).
pub fn nvfp4_matmul_f32(
    x_f32: &[f32],
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    m_rows: usize,
    n_rows: usize,
    k: usize,
    out_f32: &mut [f32],
) {
    assert!(k.is_multiple_of(16));
    assert_eq!(x_f32.len(), m_rows * k);
    assert_eq!(w_codes.len(), n_rows * (k / 2));
    assert_eq!(w_scales.len(), n_rows * (k / 16));
    assert_eq!(out_f32.len(), m_rows * n_rows);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe {
            nvfp4_matmul_range_avx2(
                x_f32, w_codes, w_scales, alpha, m_rows, 0, n_rows, n_rows, k, out_f32,
            );
        }
        return;
    }
    nvfp4_matmul_f32_scalar(x_f32, w_codes, w_scales, alpha, m_rows, n_rows, k, out_f32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_nvfp4_matmul_matches_scalar_exact() {
        let m = 7;
        let n = 64;
        let k = 256;
        let mut x = vec![0.0f32; m * k];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as i32 * 19 % 41) - 20) as f32 * 0.125;
        }
        let mut codes = vec![0u8; n * (k / 2)];
        for (i, b) in codes.iter_mut().enumerate() {
            *b = ((i * 73 + 17) & 0xFF) as u8;
        }
        let mut scales = vec![0u8; n * (k / 16)];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = ((i * 29 + 5) % 0x70 + 0x10) as u8; // valid nonnegative finite E4M3FN
        }
        let alpha = 0.00125f32;
        let mut ref_out = vec![0.0f32; m * n];
        let mut fast_out = vec![0.0f32; m * n];
        nvfp4_matmul_f32_scalar(&x, &codes, &scales, alpha, m, n, k, &mut ref_out);
        nvfp4_matmul_f32(&x, &codes, &scales, alpha, m, n, k, &mut fast_out);

        for i in 0..ref_out.len() {
            let diff = (ref_out[i] - fast_out[i]).abs();
            let tol = 1e-4 * ref_out[i].abs().max(1.0);
            assert!(
                diff <= tol,
                "idx {i}: scalar={} avx2={} diff={diff}",
                ref_out[i],
                fast_out[i]
            );
        }
    }
}
