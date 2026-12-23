//! Dual-P-cluster tiled Apple AMX GEMM kernels (`FP16->FP16`, `FP16->FP32`, `FP32->FP32`).
//!
//! Supports both standard `C[M,N] = A[M,K] @ B[K,N]` and LLM-native transposed-weight
//! `C[M,N] = A[M,K] @ B[N,K]^T` (`gemm_nt_*`), plus arbitrary non-multiple dimensions via
//! zero-padded edge tiles. On non-`aarch64` targets (e.g. `x86_64`), provides an exact
//! portable fallback so unit tests and workspace builds work everywhere.

use crate::f16::{f16_to_f32, f32_to_f16};
use crate::pool::AmxExecutor;
use crate::raw::AlignedBuf;

#[cfg(target_arch = "aarch64")]
use crate::pool::{with_tls_buf_a, with_tls_buf_b, with_tls_buf_c};
#[cfg(target_arch = "aarch64")]
use crate::raw::{
    amx_clr, amx_kernel_f16_f16_32x64, amx_kernel_f16_f32_32x32, amx_kernel_f32_f32_32x32,
    amx_load_z_all, amx_set, amx_store_z_all, is_amx_available,
};

/// Fast NEON 8x8 transpose of `u16` (`src` stride `src_stride` u16s -> `dst` stride `dst_stride` u16s).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_transpose_8x8_u16(
    src: *const u16,
    src_stride: usize,
    dst: *mut u16,
    dst_stride: usize,
) {
    let s0 = src;
    let s1 = src.add(src_stride);
    let s2 = src.add(2 * src_stride);
    let s3 = src.add(3 * src_stride);
    let s4 = src.add(4 * src_stride);
    let s5 = src.add(5 * src_stride);
    let s6 = src.add(6 * src_stride);
    let s7 = src.add(7 * src_stride);
    let d0 = dst;
    let d1 = dst.add(dst_stride);
    let d2 = dst.add(2 * dst_stride);
    let d3 = dst.add(3 * dst_stride);
    let d4 = dst.add(4 * dst_stride);
    let d5 = dst.add(5 * dst_stride);
    let d6 = dst.add(6 * dst_stride);
    let d7 = dst.add(7 * dst_stride);

    core::arch::asm!(
        "ldr q0, [{s0}]",
        "ldr q1, [{s1}]",
        "ldr q2, [{s2}]",
        "ldr q3, [{s3}]",
        "ldr q4, [{s4}]",
        "ldr q5, [{s5}]",
        "ldr q6, [{s6}]",
        "ldr q7, [{s7}]",
        // Stage 1: 16-bit transpose (pairs of rows)
        "trn1 v8.8h, v0.8h, v1.8h",
        "trn2 v9.8h, v0.8h, v1.8h",
        "trn1 v10.8h, v2.8h, v3.8h",
        "trn2 v11.8h, v2.8h, v3.8h",
        "trn1 v12.8h, v4.8h, v5.8h",
        "trn2 v13.8h, v4.8h, v5.8h",
        "trn1 v14.8h, v6.8h, v7.8h",
        "trn2 v15.8h, v6.8h, v7.8h",
        // Stage 2: 32-bit transpose
        "trn1 v0.4s, v8.4s, v10.4s",
        "trn2 v2.4s, v8.4s, v10.4s",
        "trn1 v1.4s, v9.4s, v11.4s",
        "trn2 v3.4s, v9.4s, v11.4s",
        "trn1 v4.4s, v12.4s, v14.4s",
        "trn2 v6.4s, v12.4s, v14.4s",
        "trn1 v5.4s, v13.4s, v15.4s",
        "trn2 v7.4s, v13.4s, v15.4s",
        // Stage 3: 64-bit transpose
        "trn1 v8.2d, v0.2d, v4.2d",
        "trn2 v12.2d, v0.2d, v4.2d",
        "trn1 v9.2d, v1.2d, v5.2d",
        "trn2 v13.2d, v1.2d, v5.2d",
        "trn1 v10.2d, v2.2d, v6.2d",
        "trn2 v14.2d, v2.2d, v6.2d",
        "trn1 v11.2d, v3.2d, v7.2d",
        "trn2 v15.2d, v3.2d, v7.2d",
        "str q8, [{d0}]",
        "str q9, [{d1}]",
        "str q10, [{d2}]",
        "str q11, [{d3}]",
        "str q12, [{d4}]",
        "str q13, [{d5}]",
        "str q14, [{d6}]",
        "str q15, [{d7}]",
        s0 = in(reg) s0, s1 = in(reg) s1, s2 = in(reg) s2, s3 = in(reg) s3,
        s4 = in(reg) s4, s5 = in(reg) s5, s6 = in(reg) s6, s7 = in(reg) s7,
        d0 = in(reg) d0, d1 = in(reg) d1, d2 = in(reg) d2, d3 = in(reg) d3,
        d4 = in(reg) d4, d5 = in(reg) d5, d6 = in(reg) d6, d7 = in(reg) d7,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        options(nostack),
    );
}

/// Fast NEON 4x4 transpose of `f32`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_transpose_4x4_f32(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    let s0 = src;
    let s1 = src.add(src_stride);
    let s2 = src.add(2 * src_stride);
    let s3 = src.add(3 * src_stride);
    let d0 = dst;
    let d1 = dst.add(dst_stride);
    let d2 = dst.add(2 * dst_stride);
    let d3 = dst.add(3 * dst_stride);

    core::arch::asm!(
        "ldr q0, [{s0}]",
        "ldr q1, [{s1}]",
        "ldr q2, [{s2}]",
        "ldr q3, [{s3}]",
        "trn1 v4.4s, v0.4s, v1.4s",
        "trn2 v5.4s, v0.4s, v1.4s",
        "trn1 v6.4s, v2.4s, v3.4s",
        "trn2 v7.4s, v2.4s, v3.4s",
        "trn1 v0.2d, v4.2d, v6.2d",
        "trn2 v2.2d, v4.2d, v6.2d",
        "trn1 v1.2d, v5.2d, v7.2d",
        "trn2 v3.2d, v5.2d, v7.2d",
        "str q0, [{d0}]",
        "str q1, [{d1}]",
        "str q2, [{d2}]",
        "str q3, [{d3}]",
        s0 = in(reg) s0, s1 = in(reg) s1, s2 = in(reg) s2, s3 = in(reg) s3,
        d0 = in(reg) d0, d1 = in(reg) d1, d2 = in(reg) d2, d3 = in(reg) d3,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        options(nostack),
    );
}

/// Round `x` up to a multiple of `align` (power of 2).
#[inline(always)]
pub(crate) const fn round_up(x: usize, align: usize) -> usize {
    (x + align - 1) & !(align - 1)
}

/// Pack a `32`-row strip of row-major `A[M, K]` (f16 bits) into 128-byte-aligned `[k_pad, 32]`
/// layout for AMX `LDY`. Rows `>= m_valid` and cols `>= k_valid` are zero-padded.
#[cfg(target_arch = "aarch64")]
pub(crate) fn pack_a_strip_f16(
    a: &[u16],
    lda: usize,
    m_start: usize,
    m_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    debug_assert!(m_valid <= 32 && k_valid <= k_pad);
    debug_assert!(dst.len() >= k_pad * 32);

    // NEON 8x8 block transpose fast path for full rows (8x faster than scalar!)
    let mut k = 0usize;
    let m_full = m_valid & !7;
    while k + 8 <= k_valid {
        let mut m = 0usize;
        while m < m_full {
            unsafe {
                neon_transpose_8x8_u16(
                    a.as_ptr().add((m_start + m) * lda + k_start + k),
                    lda,
                    dst.as_mut_ptr().add(k * 32 + m),
                    32,
                );
            }
            m += 8;
        }
        while m < m_valid {
            let row_ptr = (m_start + m) * lda + k_start + k;
            for j in 0..8 {
                dst[(k + j) * 32 + m] = a[row_ptr + j];
            }
            m += 1;
        }
        if m_valid < 32 {
            for kk in k..k + 8 {
                dst[kk * 32 + m_valid..kk * 32 + 32].fill(0);
            }
        }
        k += 8;
    }
    while k < k_valid {
        for m in 0..m_valid {
            dst[k * 32 + m] = a[(m_start + m) * lda + k_start + k];
        }
        if m_valid < 32 {
            dst[k * 32 + m_valid..k * 32 + 32].fill(0);
        }
        k += 1;
    }
    if k_valid < k_pad {
        dst[k_valid * 32..k_pad * 32].fill(0);
    }
}

/// Pack a `32`-row strip of row-major `A[M, K]` (f32) into 128-byte-aligned `[k_pad, 32]` f16
/// layout for AMX `LDY`, converting `f32 -> f16` via NEON `fcvtn` (8x faster than scalar!).
#[cfg(target_arch = "aarch64")]
pub(crate) fn pack_a_strip_f32_to_f16(
    a: &[f32],
    lda: usize,
    m_start: usize,
    m_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    debug_assert!(m_valid <= 32 && k_valid <= k_pad);
    debug_assert!(dst.len() >= k_pad * 32);

    // Convert 8 f32 -> 8 f16 with NEON fcvtn per row, then scatter 8 k-slices into [k_valid, 32]!
    let mut row_tmp = [0u16; 8];
    let mut k = 0usize;
    while k + 8 <= k_valid {
        for m in 0..m_valid {
            let sp = unsafe { a.as_ptr().add((m_start + m) * lda + k_start + k) };
            unsafe {
                core::arch::asm!(
                    "ldp q0, q1, [{s}]",
                    "fcvtn v2.4h, v0.4s",
                    "fcvtn2 v2.8h, v1.4s",
                    "str q2, [{d}]",
                    s = in(reg) sp,
                    d = in(reg) row_tmp.as_mut_ptr(),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    options(nostack),
                );
                let dp = dst.as_mut_ptr().add(k * 32 + m);
                *dp = row_tmp[0];
                *dp.add(32) = row_tmp[1];
                *dp.add(64) = row_tmp[2];
                *dp.add(96) = row_tmp[3];
                *dp.add(128) = row_tmp[4];
                *dp.add(160) = row_tmp[5];
                *dp.add(192) = row_tmp[6];
                *dp.add(224) = row_tmp[7];
            }
        }
        if m_valid < 32 {
            for kk in k..k + 8 {
                dst[kk * 32 + m_valid..kk * 32 + 32].fill(0);
            }
        }
        k += 8;
    }
    while k < k_valid {
        let base = k * 32;
        for m in 0..m_valid {
            dst[base + m] = f32_to_f16(a[(m_start + m) * lda + k_start + k]);
        }
        if m_valid < 32 {
            dst[base + m_valid..base + 32].fill(0);
        }
        k += 1;
    }
    if k_valid < k_pad {
        dst[k_valid * 32..k_pad * 32].fill(0);
    }
}

/// Pack a `32`-row strip of row-major `A[M, K]` (f32) into 128-byte-aligned `[k_pad, 32]` f32.
#[cfg(target_arch = "aarch64")]
fn pack_a_strip_f32(
    a: &[f32],
    lda: usize,
    m_start: usize,
    m_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [f32],
) {
    let mut k = 0usize;
    let m_full = m_valid & !3;
    while k + 4 <= k_valid {
        let mut m = 0usize;
        while m < m_full {
            unsafe {
                neon_transpose_4x4_f32(
                    a.as_ptr().add((m_start + m) * lda + k_start + k),
                    lda,
                    dst.as_mut_ptr().add(k * 32 + m),
                    32,
                );
            }
            m += 4;
        }
        while m < m_valid {
            let p = (m_start + m) * lda + k_start + k;
            dst[k * 32 + m] = a[p];
            dst[(k + 1) * 32 + m] = a[p + 1];
            dst[(k + 2) * 32 + m] = a[p + 2];
            dst[(k + 3) * 32 + m] = a[p + 3];
            m += 1;
        }
        if m_valid < 32 {
            for kk in k..k + 4 {
                dst[kk * 32 + m_valid..kk * 32 + 32].fill(0.0);
            }
        }
        k += 4;
    }
    while k < k_valid {
        for m in 0..m_valid {
            dst[k * 32 + m] = a[(m_start + m) * lda + k_start + k];
        }
        if m_valid < 32 {
            dst[k * 32 + m_valid..k * 32 + 32].fill(0.0);
        }
        k += 1;
    }
    if k_valid < k_pad {
        dst[k_valid * 32..k_pad * 32].fill(0.0);
    }
}

/// Pack a `NR`-col strip (`NR = 64` or `32`) of row-major `B[K, N]` (f16) into `[k_pad, NR]`.
fn pack_b_nn_strip_f16<const NR: usize>(
    b: &[u16],
    ldb: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    for k in 0..k_valid {
        let src_off = (k_start + k) * ldb + n_start;
        let dst_off = k * NR;
        dst[dst_off..dst_off + n_valid].copy_from_slice(&b[src_off..src_off + n_valid]);
        if n_valid < NR {
            dst[dst_off + n_valid..dst_off + NR].fill(0);
        }
    }
    if k_valid < k_pad {
        dst[k_valid * NR..k_pad * NR].fill(0);
    }
}

/// Pack a `NR`-row strip (`NR = 64` or `32`) of row-major `B_t[N, K]` (f16) into `[k_pad, NR]`.
fn pack_b_nt_strip_f16<const NR: usize>(
    bt: &[u16],
    ldbt: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    let mut k = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        let n_full = n_valid & !7;
        while k + 8 <= k_valid {
            let mut n = 0usize;
            while n < n_full {
                unsafe {
                    neon_transpose_8x8_u16(
                        bt.as_ptr().add((n_start + n) * ldbt + k_start + k),
                        ldbt,
                        dst.as_mut_ptr().add(k * NR + n),
                        NR,
                    );
                }
                n += 8;
            }
            while n < n_valid {
                let p = (n_start + n) * ldbt + k_start + k;
                for j in 0..8 {
                    dst[(k + j) * NR + n] = bt[p + j];
                }
                n += 1;
            }
            if n_valid < NR {
                for kk in k..k + 8 {
                    dst[kk * NR + n_valid..kk * NR + NR].fill(0);
                }
            }
            k += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    while k + 8 <= k_valid {
        for n in 0..n_valid {
            let p = (n_start + n) * ldbt + k_start + k;
            dst[k * NR + n] = bt[p];
            dst[(k + 1) * NR + n] = bt[p + 1];
            dst[(k + 2) * NR + n] = bt[p + 2];
            dst[(k + 3) * NR + n] = bt[p + 3];
            dst[(k + 4) * NR + n] = bt[p + 4];
            dst[(k + 5) * NR + n] = bt[p + 5];
            dst[(k + 6) * NR + n] = bt[p + 6];
            dst[(k + 7) * NR + n] = bt[p + 7];
        }
        if n_valid < NR {
            for kk in k..k + 8 {
                dst[kk * NR + n_valid..kk * NR + NR].fill(0);
            }
        }
        k += 8;
    }
    while k < k_valid {
        for n in 0..n_valid {
            dst[k * NR + n] = bt[(n_start + n) * ldbt + k_start + k];
        }
        if n_valid < NR {
            dst[k * NR + n_valid..k * NR + NR].fill(0);
        }
        k += 1;
    }
    if k_valid < k_pad {
        dst[k_valid * NR..k_pad * NR].fill(0);
    }
}

/// Pack a `32`-col strip of row-major `B[K, N]` (f32) into `[k_pad, 32]`.
#[cfg(target_arch = "aarch64")]
fn pack_b_nn_strip_f32(
    b: &[f32],
    ldb: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [f32],
) {
    for k in 0..k_valid {
        let src_off = (k_start + k) * ldb + n_start;
        let dst_off = k * 32;
        dst[dst_off..dst_off + n_valid].copy_from_slice(&b[src_off..src_off + n_valid]);
        if n_valid < 32 {
            dst[dst_off + n_valid..dst_off + 32].fill(0.0);
        }
    }
    if k_valid < k_pad {
        dst[k_valid * 32..k_pad * 32].fill(0.0);
    }
}

/// Pack a `32`-row strip of row-major `B_t[N, K]` (f32) into `[k_pad, 32]`.
#[cfg(target_arch = "aarch64")]
fn pack_b_nt_strip_f32(
    bt: &[f32],
    ldbt: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [f32],
) {
    let mut k = 0usize;
    let n_full = n_valid & !3;
    while k + 4 <= k_valid {
        let mut n = 0usize;
        while n < n_full {
            unsafe {
                neon_transpose_4x4_f32(
                    bt.as_ptr().add((n_start + n) * ldbt + k_start + k),
                    ldbt,
                    dst.as_mut_ptr().add(k * 32 + n),
                    32,
                );
            }
            n += 4;
        }
        while n < n_valid {
            let p = (n_start + n) * ldbt + k_start + k;
            dst[k * 32 + n] = bt[p];
            dst[(k + 1) * 32 + n] = bt[p + 1];
            dst[(k + 2) * 32 + n] = bt[p + 2];
            dst[(k + 3) * 32 + n] = bt[p + 3];
            n += 1;
        }
        if n_valid < 32 {
            for kk in k..k + 4 {
                dst[kk * 32 + n_valid..kk * 32 + 32].fill(0.0);
            }
        }
        k += 4;
    }
    while k < k_valid {
        for n in 0..n_valid {
            dst[k * 32 + n] = bt[(n_start + n) * ldbt + k_start + k];
        }
        if n_valid < 32 {
            dst[k * 32 + n_valid..k * 32 + 32].fill(0.0);
        }
        k += 1;
    }
    if k_valid < k_pad {
        dst[k_valid * 32..k_pad * 32].fill(0.0);
    }
}

/// Scatter `32x64` FP16 Z-register dump (even rows `Z[2*r]` = cols `0..32`, odd rows `Z[2*r+1]` = cols `32..64`)
/// into row-major `C[M, N]`, accumulating if `accumulate` is true.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn scatter_z_f16_32x64(
    z_raw: &[u16; 2048],
    c_ptr: *mut u16,
    ldc: usize,
    m_start: usize,
    m_valid: usize,
    n_start: usize,
    n_valid: usize,
    accumulate: bool,
) {
    let n_lo = n_valid.min(32);
    let n_hi = n_valid.saturating_sub(32);
    for r in 0..m_valid {
        let row_dst = c_ptr.add((m_start + r) * ldc + n_start);
        let z_even = z_raw.as_ptr().add((2 * r) * 32);
        let z_odd = z_raw.as_ptr().add((2 * r + 1) * 32);
        if !accumulate {
            std::ptr::copy_nonoverlapping(z_even, row_dst, n_lo);
            if n_hi > 0 {
                std::ptr::copy_nonoverlapping(z_odd, row_dst.add(32), n_hi);
            }
        } else {
            // NEON fcvtl -> fadd.4s -> fcvtn (baseline AArch64 NEON, zero target-feature flags, FP32 cross-KC accuracy!)
            let mut c = 0usize;
            while c + 8 <= n_lo {
                core::arch::asm!(
                    "ldr q0, [{dst}]",
                    "ldr q1, [{src}]",
                    "fcvtl v2.4s, v0.4h",
                    "fcvtl2 v3.4s, v0.8h",
                    "fcvtl v4.4s, v1.4h",
                    "fcvtl2 v5.4s, v1.8h",
                    "fadd v2.4s, v2.4s, v4.4s",
                    "fadd v3.4s, v3.4s, v5.4s",
                    "fcvtn v0.4h, v2.4s",
                    "fcvtn2 v0.8h, v3.4s",
                    "str q0, [{dst}]",
                    dst = in(reg) row_dst.add(c),
                    src = in(reg) z_even.add(c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    out("v5") _,
                    options(nostack),
                );
                c += 8;
            }
            while c < n_lo {
                let v = f16_to_f32(*row_dst.add(c)) + f16_to_f32(*z_even.add(c));
                *row_dst.add(c) = f32_to_f16(v);
                c += 1;
            }
            let mut c = 0usize;
            while c + 8 <= n_hi {
                core::arch::asm!(
                    "ldr q0, [{dst}]",
                    "ldr q1, [{src}]",
                    "fcvtl v2.4s, v0.4h",
                    "fcvtl2 v3.4s, v0.8h",
                    "fcvtl v4.4s, v1.4h",
                    "fcvtl2 v5.4s, v1.8h",
                    "fadd v2.4s, v2.4s, v4.4s",
                    "fadd v3.4s, v3.4s, v5.4s",
                    "fcvtn v0.4h, v2.4s",
                    "fcvtn2 v0.8h, v3.4s",
                    "str q0, [{dst}]",
                    dst = in(reg) row_dst.add(32 + c),
                    src = in(reg) z_odd.add(c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    out("v5") _,
                    options(nostack),
                );
                c += 8;
            }
            while c < n_hi {
                let v = f16_to_f32(*row_dst.add(32 + c)) + f16_to_f32(*z_odd.add(c));
                *row_dst.add(32 + c) = f32_to_f16(v);
                c += 1;
            }
        }
    }
}

/// Scatter `32x32` FP16->FP32 (`f32z`) Z-register dump (`Z[2*r][c] = even col 2c`,
/// `Z[2*r+1][c] = odd col 2c+1`) into row-major `C[M, N]`, using NEON `zip1/zip2` deinterleaving.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn scatter_z_f16_f32_32x32(
    z_raw: &[f32; 1024],
    c_ptr: *mut f32,
    ldc: usize,
    m_start: usize,
    m_valid: usize,
    n_start: usize,
    n_valid: usize,
    accumulate: bool,
    scale: f32,
) {
    let full_32 = n_valid == 32;
    let unit_scale = scale == 1.0;

    for r in 0..m_valid {
        let row_dst = c_ptr.add((m_start + r) * ldc + n_start);
        let ze = z_raw.as_ptr().add((2 * r) * 16);
        let zo = z_raw.as_ptr().add((2 * r + 1) * 16);

        if full_32 && unit_scale {
            // 4 chunks of 4 even + 4 odd = 8 contiguous floats via NEON zip1/zip2!
            let mut g = 0usize;
            while g < 16 {
                let dst = row_dst.add(g * 2);
                if !accumulate {
                    core::arch::asm!(
                        "ldr q0, [{ze}]",
                        "ldr q1, [{zo}]",
                        "zip1 v2.4s, v0.4s, v1.4s",
                        "zip2 v3.4s, v0.4s, v1.4s",
                        "stp q2, q3, [{dst}]",
                        ze = in(reg) ze.add(g),
                        zo = in(reg) zo.add(g),
                        dst = in(reg) dst,
                        out("v0") _,
                        out("v1") _,
                        out("v2") _,
                        out("v3") _,
                        options(nostack),
                    );
                } else {
                    core::arch::asm!(
                        "ldr q0, [{ze}]",
                        "ldr q1, [{zo}]",
                        "zip1 v2.4s, v0.4s, v1.4s",
                        "zip2 v3.4s, v0.4s, v1.4s",
                        "ldp q4, q5, [{dst}]",
                        "fadd v2.4s, v2.4s, v4.4s",
                        "fadd v3.4s, v3.4s, v5.4s",
                        "stp q2, q3, [{dst}]",
                        ze = in(reg) ze.add(g),
                        zo = in(reg) zo.add(g),
                        dst = in(reg) dst,
                        out("v0") _,
                        out("v1") _,
                        out("v2") _,
                        out("v3") _,
                        out("v4") _,
                        out("v5") _,
                        options(nostack),
                    );
                }
                g += 4;
            }
        } else {
            for c in 0..n_valid {
                let val = if (c & 1) == 0 {
                    *ze.add(c >> 1)
                } else {
                    *zo.add(c >> 1)
                } * scale;
                if accumulate {
                    *row_dst.add(c) += val;
                } else {
                    *row_dst.add(c) = val;
                }
            }
        }
    }
}

/// Scatter `32x64` FP16 Z-register dump directly into row-major **FP32** `C[M, N]` with row stride `ldc`,
/// widening FP16 -> FP32 via NEON `fcvtl`/`fcvtl2` in one zero-copy pass!
/// Supports optional `accum` (`C += Z`) and optional per-column FP16 `scales_f16` (length >= `n_start + n_valid`)!
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn scatter_z_f16_to_f32_32x64_ex(
    z_raw: &[u16; 2048],
    c_ptr: *mut f32,
    ldc: usize,
    m_start: usize,
    m_valid: usize,
    n_start: usize,
    n_valid: usize,
    accum: bool,
    scales_f16: Option<*const u16>,
) {
    let n_lo = n_valid.min(32);
    let n_hi = n_valid.saturating_sub(32);
    let mut s_f32 = [1.0f32; 64];
    let has_scale = scales_f16.is_some();
    if let Some(sp) = scales_f16 {
        for (c, slot) in s_f32.iter_mut().enumerate().take(n_valid) {
            *slot = f16_to_f32(*sp.add(n_start + c));
        }
    }
    for r in 0..m_valid {
        let row_dst = c_ptr.add((m_start + r) * ldc + n_start);
        let z_even = z_raw.as_ptr().add((2 * r) * 32);
        let z_odd = z_raw.as_ptr().add((2 * r + 1) * 32);
        let mut c = 0usize;
        while c + 8 <= n_lo {
            if !accum && !has_scale {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "stp q1, q2, [{dst}]",
                    src = in(reg) z_even.add(c),
                    dst = in(reg) row_dst.add(c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    options(nostack),
                );
            } else if accum && !has_scale {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "ldp q3, q4, [{dst}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "fadd v1.4s, v1.4s, v3.4s",
                    "fadd v2.4s, v2.4s, v4.4s",
                    "stp q1, q2, [{dst}]",
                    src = in(reg) z_even.add(c),
                    dst = in(reg) row_dst.add(c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    options(nostack),
                );
            } else if !accum {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "ldp q3, q4, [{sc}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "fmul v1.4s, v1.4s, v3.4s",
                    "fmul v2.4s, v2.4s, v4.4s",
                    "stp q1, q2, [{dst}]",
                    src = in(reg) z_even.add(c),
                    sc = in(reg) s_f32.as_ptr().add(c),
                    dst = in(reg) row_dst.add(c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    options(nostack),
                );
            } else {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "ldp q3, q4, [{sc}]",
                    "ldp q5, q6, [{dst}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "fmla v5.4s, v1.4s, v3.4s",
                    "fmla v6.4s, v2.4s, v4.4s",
                    "stp q5, q6, [{dst}]",
                    src = in(reg) z_even.add(c),
                    sc = in(reg) s_f32.as_ptr().add(c),
                    dst = in(reg) row_dst.add(c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    options(nostack),
                );
            }
            c += 8;
        }
        while c < n_lo {
            let v = f16_to_f32(*z_even.add(c)) * s_f32[c];
            if accum {
                *row_dst.add(c) += v;
            } else {
                *row_dst.add(c) = v;
            }
            c += 1;
        }
        let mut c = 0usize;
        while c + 8 <= n_hi {
            if !accum && !has_scale {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "stp q1, q2, [{dst}]",
                    src = in(reg) z_odd.add(c),
                    dst = in(reg) row_dst.add(32 + c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    options(nostack),
                );
            } else if accum && !has_scale {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "ldp q3, q4, [{dst}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "fadd v1.4s, v1.4s, v3.4s",
                    "fadd v2.4s, v2.4s, v4.4s",
                    "stp q1, q2, [{dst}]",
                    src = in(reg) z_odd.add(c),
                    dst = in(reg) row_dst.add(32 + c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    options(nostack),
                );
            } else if !accum {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "ldp q3, q4, [{sc}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "fmul v1.4s, v1.4s, v3.4s",
                    "fmul v2.4s, v2.4s, v4.4s",
                    "stp q1, q2, [{dst}]",
                    src = in(reg) z_odd.add(c),
                    sc = in(reg) s_f32.as_ptr().add(32 + c),
                    dst = in(reg) row_dst.add(32 + c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    options(nostack),
                );
            } else {
                core::arch::asm!(
                    "ldr q0, [{src}]",
                    "ldp q3, q4, [{sc}]",
                    "ldp q5, q6, [{dst}]",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "fmla v5.4s, v1.4s, v3.4s",
                    "fmla v6.4s, v2.4s, v4.4s",
                    "stp q5, q6, [{dst}]",
                    src = in(reg) z_odd.add(c),
                    sc = in(reg) s_f32.as_ptr().add(32 + c),
                    dst = in(reg) row_dst.add(32 + c),
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    options(nostack),
                );
            }
            c += 8;
        }
        while c < n_hi {
            let v = f16_to_f32(*z_odd.add(c)) * s_f32[32 + c];
            if accum {
                *row_dst.add(32 + c) += v;
            } else {
                *row_dst.add(32 + c) = v;
            }
            c += 1;
        }
    }
}

/// Scatter `32x64` FP16 Z-register dump directly into row-major **FP32** `C[M, N]` with row stride `ldc`,
/// widening FP16 -> FP32 via NEON `fcvtl`/`fcvtl2` in one zero-copy pass!
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn scatter_z_f16_to_f32_32x64(
    z_raw: &[u16; 2048],
    c_ptr: *mut f32,
    ldc: usize,
    m_start: usize,
    m_valid: usize,
    n_start: usize,
    n_valid: usize,
) {
    scatter_z_f16_to_f32_32x64_ex(z_raw, c_ptr, ldc, m_start, m_valid, n_start, n_valid, false, None);
}

/// Scatter `32x32` FP16->FP32 (`f32z`) Z-register dump directly into row-major **FP16** `C[M, N]`
/// with row stride `ldc`, using NEON `zip1/zip2` deinterleaving + `fcvtn/fcvtn2` rounding on store!
/// Gives full FP32 internal accumulation precision with zero-copy FP16 strided output.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn scatter_z_f16_f32_to_f16_32x32(
    z_raw: &[f32; 1024],
    c_ptr: *mut u16,
    ldc: usize,
    m_start: usize,
    m_valid: usize,
    n_start: usize,
    n_valid: usize,
    scale: f32,
) {
    let full_32 = n_valid == 32;
    let unit_scale = scale == 1.0;

    for r in 0..m_valid {
        let row_dst = c_ptr.add((m_start + r) * ldc + n_start);
        let ze = z_raw.as_ptr().add((2 * r) * 16);
        let zo = z_raw.as_ptr().add((2 * r + 1) * 16);

        if full_32 && unit_scale {
            let mut g = 0usize;
            while g < 16 {
                let dst = row_dst.add(g * 2);
                core::arch::asm!(
                    "ldr q0, [{ze}]",
                    "ldr q1, [{zo}]",
                    "zip1 v2.4s, v0.4s, v1.4s",
                    "zip2 v3.4s, v0.4s, v1.4s",
                    "fcvtn v4.4h, v2.4s",
                    "fcvtn2 v4.8h, v3.4s",
                    "str q4, [{dst}]",
                    ze = in(reg) ze.add(g),
                    zo = in(reg) zo.add(g),
                    dst = in(reg) dst,
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    options(nostack),
                );
                g += 4;
            }
        } else {
            for c in 0..n_valid {
                let val = if (c & 1) == 0 {
                    *ze.add(c >> 1)
                } else {
                    *zo.add(c >> 1)
                } * scale;
                *row_dst.add(c) = f32_to_f16(val);
            }
        }
    }
}

/// Scatter `32x32` FP32 (`FMA32` 4 sub-tiles `Z[4*r + 0..3]`) into row-major `C[M, N]`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn scatter_z_f32_32x32(
    z_raw: &[f32; 1024],
    c_ptr: *mut f32,
    ldc: usize,
    m_start: usize,
    m_valid: usize,
    n_start: usize,
    n_valid: usize,
    accumulate: bool,
) {
    let m_lo = m_valid.min(16);
    let m_hi = m_valid.saturating_sub(16);
    let n_lo = n_valid.min(16);
    let n_hi = n_valid.saturating_sub(16);

    let add_or_copy = |src: *const f32, dst: *mut f32, len: usize| {
        if !accumulate {
            std::ptr::copy_nonoverlapping(src, dst, len);
        } else {
            let mut c = 0usize;
            while c + 4 <= len {
                core::arch::asm!(
                    "ldr q0, [{dst}]",
                    "ldr q1, [{src}]",
                    "fadd v0.4s, v0.4s, v1.4s",
                    "str q0, [{dst}]",
                    dst = in(reg) dst.add(c),
                    src = in(reg) src.add(c),
                    out("v0") _,
                    out("v1") _,
                    options(nostack),
                );
                c += 4;
            }
            while c < len {
                *dst.add(c) += *src.add(c);
                c += 1;
            }
        }
    };

    for r in 0..m_lo {
        let row_dst = c_ptr.add((m_start + r) * ldc + n_start);
        add_or_copy(z_raw.as_ptr().add((4 * r) * 16), row_dst, n_lo);
        if n_hi > 0 {
            add_or_copy(z_raw.as_ptr().add((4 * r + 1) * 16), row_dst.add(16), n_hi);
        }
    }
    for r in 0..m_hi {
        let row_dst = c_ptr.add((m_start + 16 + r) * ldc + n_start);
        add_or_copy(z_raw.as_ptr().add((4 * r + 2) * 16), row_dst, n_lo);
        if n_hi > 0 {
            add_or_copy(z_raw.as_ptr().add((4 * r + 3) * 16), row_dst.add(16), n_hi);
        }
    }
}

/// Helper wrapper to share a raw mutable pointer across disjoint cluster shards.
#[derive(Copy, Clone)]
pub(crate) struct SyncMutPtr<T>(pub *mut T);
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    pub(crate) fn ptr(self) -> *mut T {
        self.0
    }
}
// SAFETY: Callers guarantee each worker writes strictly disjoint column/row slices.
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

/// Pre-packed FP16 weight panel in AMX `[N_tiles, K_pad, 64]` layout for repeated `FP16->FP16` GEMM calls.
pub struct PackedB16x64 {
    pub n: usize,
    pub k: usize,
    pub k_pad: usize,
    pub n_tiles: usize,
    pub data: AlignedBuf<u16>,
}

impl PackedB16x64 {
    /// Pre-pack row-major `B[K, N]` (f16) for zero-packing-overhead repeated AMX FP16->FP16 GEMM.
    pub fn from_nn(b: &[u16], k: usize, n: usize) -> Self {
        assert_eq!(b.len(), k * n);
        let k_pad = round_up(k, 4);
        let n_tiles = n.div_ceil(64);
        let mut data = AlignedBuf::zeroed(n_tiles * k_pad * 64);
        let dst = data.as_mut_slice();
        for nt in 0..n_tiles {
            let n0 = nt * 64;
            let nv = (n - n0).min(64);
            pack_b_nn_strip_f16::<64>(b, n, n0, nv, 0, k, k_pad, &mut dst[nt * k_pad * 64..]);
        }
        Self { n, k, k_pad, n_tiles, data }
    }

    /// Pre-pack row-major `B_t[N, K]` (f16) for LLM linear `A @ B_t^T`.
    pub fn from_nt(bt: &[u16], n: usize, k: usize) -> Self {
        assert_eq!(bt.len(), n * k);
        let k_pad = round_up(k, 4);
        let n_tiles = n.div_ceil(64);
        let mut data = AlignedBuf::zeroed(n_tiles * k_pad * 64);
        let dst = data.as_mut_slice();
        for nt in 0..n_tiles {
            let n0 = nt * 64;
            let nv = (n - n0).min(64);
            pack_b_nt_strip_f16::<64>(bt, k, n0, nv, 0, k, k_pad, &mut dst[nt * k_pad * 64..]);
        }
        Self { n, k, k_pad, n_tiles, data }
    }
}

/// Pre-packed FP16 weight panel in AMX `[N_tiles, K_pad, 32]` layout for repeated `FP16->FP32` GEMM calls.
pub struct PackedB16x32 {
    pub n: usize,
    pub k: usize,
    pub k_pad: usize,
    pub n_tiles: usize,
    pub data: AlignedBuf<u16>,
}

impl PackedB16x32 {
    /// Pre-pack row-major `B[K, N]` (f16) for zero-packing-overhead repeated AMX FP16->FP32 GEMM.
    pub fn from_nn(b: &[u16], k: usize, n: usize) -> Self {
        assert_eq!(b.len(), k * n);
        let k_pad = round_up(k, 8);
        let n_tiles = n.div_ceil(32);
        let mut data = AlignedBuf::zeroed(n_tiles * k_pad * 32);
        let dst = data.as_mut_slice();
        for nt in 0..n_tiles {
            let n0 = nt * 32;
            let nv = (n - n0).min(32);
            pack_b_nn_strip_f16::<32>(b, n, n0, nv, 0, k, k_pad, &mut dst[nt * k_pad * 32..]);
        }
        Self { n, k, k_pad, n_tiles, data }
    }

    /// Pre-pack row-major `B_t[N, K]` (f16) for LLM linear `A @ B_t^T`.
    pub fn from_nt(bt: &[u16], n: usize, k: usize) -> Self {
        assert_eq!(bt.len(), n * k);
        let k_pad = round_up(k, 8);
        let n_tiles = n.div_ceil(32);
        let mut data = AlignedBuf::zeroed(n_tiles * k_pad * 32);
        let dst = data.as_mut_slice();
        for nt in 0..n_tiles {
            let n0 = nt * 32;
            let nv = (n - n0).min(32);
            pack_b_nt_strip_f16::<32>(bt, k, n0, nv, 0, k, k_pad, &mut dst[nt * k_pad * 32..]);
        }
        Self { n, k, k_pad, n_tiles, data }
    }
}

/// Dual-P-cluster AMX `FP16 -> FP16` GEMM with arbitrary row strides (`lda`, `ldb`, `ldc`).
///
/// Reads FP16 `a` (`m` rows, stride `lda >= k`) directly from unified GPU-visible memory and
/// writes FP16 `c` (`m` rows, stride `ldc >= n`) directly with ZERO intermediate copies!
/// When `b_transposed` is true, computes `A[M, K] @ B[N, K]^T` (`ldb >= k`); otherwise
/// `A[M, K] @ B[K, N]` (`ldb >= n`).
pub fn gemm_f16_f16_strided(
    exec: &AmxExecutor,
    a: &[u16],
    lda: usize,
    b: &[u16],
    ldb: usize,
    b_transposed: bool,
    c: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(lda >= k && ldc >= n);
    if b_transposed {
        assert!(ldb >= k);
    } else {
        assert!(ldb >= n);
    }
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            c[r * ldc..r * ldc + n].fill(0);
        }
        return;
    }
    assert!(a.len() >= (m - 1) * lda + k);
    if b_transposed {
        assert!(b.len() >= (n - 1) * ldb + k);
    } else {
        assert!(b.len() >= (k - 1) * ldb + n);
    }
    assert!(c.len() >= (m - 1) * ldc + n);

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 512;
        const MC_TILES: usize = 4;
        let k_pad = round_up(k, 4);
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(64);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, lda, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(k_pad * 64, |b_strip| {
                    with_tls_buf_c::<u16, _>(MC_TILES * 2048, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            if b_transposed {
                                pack_b_nt_strip_f16::<64>(b, ldb, n0, nv, 0, k, k_pad, b_strip);
                            } else {
                                pack_b_nn_strip_f16::<64>(b, ldb, n0, nv, 0, k, k_pad, b_strip);
                            }
                            let mut mc = 0usize;
                            while mc < m_tiles {
                                let mc_cnt = (m_tiles - mc).min(MC_TILES);
                                let mut k0 = 0usize;
                                while k0 < k_pad {
                                    let kv = (k_pad - k0).min(KC);
                                    let bp = b_strip.as_ptr().add(k0 * 64);
                                    for ms in 0..mc_cnt {
                                        let mt = mc + ms;
                                        let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                        let zp = z_tiles.as_mut_ptr().add(ms * 2048).cast::<u8>();
                                        if k0 > 0 {
                                            amx_load_z_all(zp);
                                        }
                                        amx_kernel_f16_f16_32x64(ap, bp, kv, k0 == 0);
                                        amx_store_z_all(zp);
                                    }
                                    k0 += kv;
                                }
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let m0 = mt * 32;
                                    let mv = (m - m0).min(32);
                                    let z_arr: &[u16; 2048] =
                                        &*(z_tiles.as_ptr().add(ms * 2048).cast());
                                    scatter_z_f16_32x64(
                                        z_arr,
                                        c_ptr.ptr(),
                                        ldc,
                                        m0,
                                        mv,
                                        n0,
                                        nv,
                                        false,
                                    );
                                }
                                mc += mc_cnt;
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let _ = exec;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let av = f16_to_f32(a[mi * lda + ki]);
                let bv = if b_transposed {
                    f16_to_f32(b[ni * ldb + ki])
                } else {
                    f16_to_f32(b[ki * ldb + ni])
                };
                acc += av * bv;
            }
            c[mi * ldc + ni] = f32_to_f16(acc);
        }
    }
}

/// Dual-P-cluster AMX `FP16 -> FP32` GEMM with arbitrary row strides (`lda`, `ldb`, `ldc`).
pub fn gemm_f16_f32_strided(
    exec: &AmxExecutor,
    a: &[u16],
    lda: usize,
    b: &[u16],
    ldb: usize,
    b_transposed: bool,
    c: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(lda >= k && ldc >= n);
    if b_transposed {
        assert!(ldb >= k);
    } else {
        assert!(ldb >= n);
    }
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            c[r * ldc..r * ldc + n].fill(0.0);
        }
        return;
    }
    assert!(a.len() >= (m - 1) * lda + k);
    if b_transposed {
        assert!(b.len() >= (n - 1) * ldb + k);
    } else {
        assert!(b.len() >= (k - 1) * ldb + n);
    }
    assert!(c.len() >= (m - 1) * ldc + n);

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 1024;
        const MC_TILES: usize = 4;
        let k_pad = round_up(k, 8);
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, lda, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(k_pad * 32, |b_strip| {
                    with_tls_buf_c::<f32, _>(MC_TILES * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            if b_transposed {
                                pack_b_nt_strip_f16::<32>(b, ldb, n0, nv, 0, k, k_pad, b_strip);
                            } else {
                                pack_b_nn_strip_f16::<32>(b, ldb, n0, nv, 0, k, k_pad, b_strip);
                            }
                            let mut mc = 0usize;
                            while mc < m_tiles {
                                let mc_cnt = (m_tiles - mc).min(MC_TILES);
                                let mut k0 = 0usize;
                                while k0 < k_pad {
                                    let kv = (k_pad - k0).min(KC);
                                    let bp = b_strip.as_ptr().add(k0 * 32);
                                    for ms in 0..mc_cnt {
                                        let mt = mc + ms;
                                        let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                        let zp = z_tiles.as_mut_ptr().add(ms * 1024).cast::<u8>();
                                        if k0 > 0 {
                                            amx_load_z_all(zp);
                                        }
                                        amx_kernel_f16_f32_32x32(ap, bp, kv, k0 == 0);
                                        amx_store_z_all(zp);
                                    }
                                    k0 += kv;
                                }
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let m0 = mt * 32;
                                    let mv = (m - m0).min(32);
                                    let z_arr: &[f32; 1024] =
                                        &*(z_tiles.as_ptr().add(ms * 1024).cast());
                                    scatter_z_f16_f32_32x32(
                                        z_arr,
                                        c_ptr.ptr(),
                                        ldc,
                                        m0,
                                        mv,
                                        n0,
                                        nv,
                                        false,
                                        1.0,
                                    );
                                }
                                mc += mc_cnt;
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let _ = exec;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let av = f16_to_f32(a[mi * lda + ki]);
                let bv = if b_transposed {
                    f16_to_f32(b[ni * ldb + ki])
                } else {
                    f16_to_f32(b[ki * ldb + ni])
                };
                acc += av * bv;
            }
            c[mi * ldc + ni] = acc;
        }
    }
}

/// Dual-P-cluster AMX `FP16 -> FP32 accum -> FP16` strided GEMM (`f32z` internal accuracy + zero-copy FP16 output!).
pub fn gemm_f16_f32_to_f16_strided(
    exec: &AmxExecutor,
    a: &[u16],
    lda: usize,
    b: &[u16],
    ldb: usize,
    b_transposed: bool,
    c: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(lda >= k && ldc >= n);
    if b_transposed {
        assert!(ldb >= k);
    } else {
        assert!(ldb >= n);
    }
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            c[r * ldc..r * ldc + n].fill(0);
        }
        return;
    }
    assert!(a.len() >= (m - 1) * lda + k);
    if b_transposed {
        assert!(b.len() >= (n - 1) * ldb + k);
    } else {
        assert!(b.len() >= (k - 1) * ldb + n);
    }
    assert!(c.len() >= (m - 1) * ldc + n);

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 1024;
        const MC_TILES: usize = 4;
        let k_pad = round_up(k, 8);
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, lda, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(k_pad * 32, |b_strip| {
                    with_tls_buf_c::<f32, _>(MC_TILES * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            if b_transposed {
                                pack_b_nt_strip_f16::<32>(b, ldb, n0, nv, 0, k, k_pad, b_strip);
                            } else {
                                pack_b_nn_strip_f16::<32>(b, ldb, n0, nv, 0, k, k_pad, b_strip);
                            }
                            let mut mc = 0usize;
                            while mc < m_tiles {
                                let mc_cnt = (m_tiles - mc).min(MC_TILES);
                                let mut k0 = 0usize;
                                while k0 < k_pad {
                                    let kv = (k_pad - k0).min(KC);
                                    let bp = b_strip.as_ptr().add(k0 * 32);
                                    for ms in 0..mc_cnt {
                                        let mt = mc + ms;
                                        let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                        let zp = z_tiles.as_mut_ptr().add(ms * 1024).cast::<u8>();
                                        if k0 > 0 {
                                            amx_load_z_all(zp);
                                        }
                                        amx_kernel_f16_f32_32x32(ap, bp, kv, k0 == 0);
                                        amx_store_z_all(zp);
                                    }
                                    k0 += kv;
                                }
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let m0 = mt * 32;
                                    let mv = (m - m0).min(32);
                                    let z_arr: &[f32; 1024] =
                                        &*(z_tiles.as_ptr().add(ms * 1024).cast());
                                    scatter_z_f16_f32_to_f16_32x32(
                                        z_arr,
                                        c_ptr.ptr(),
                                        ldc,
                                        m0,
                                        mv,
                                        n0,
                                        nv,
                                        1.0,
                                    );
                                }
                                mc += mc_cnt;
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let _ = exec;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let av = f16_to_f32(a[mi * lda + ki]);
                let bv = if b_transposed {
                    f16_to_f32(b[ni * ldb + ki])
                } else {
                    f16_to_f32(b[ki * ldb + ni])
                };
                acc += av * bv;
            }
            c[mi * ldc + ni] = f32_to_f16(acc);
        }
    }
}

/// Dual-P-cluster AMX `FP16 -> FP16` GEMM: `C[M, N] = A[M, K] @ B[K, N]`.
pub fn gemm_f16_f16(
    exec: &AmxExecutor,
    a: &[u16],
    b: &[u16],
    c: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0);
        return;
    }
    gemm_f16_f16_impl(exec, a, b, c, m, n, k, false);
}

/// Dual-P-cluster AMX `FP16 -> FP16` linear GEMM: `C[M, N] = A[M, K] @ B_t[N, K]^T`.
pub fn gemm_nt_f16_f16(
    exec: &AmxExecutor,
    a: &[u16],
    bt: &[u16],
    c: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(bt.len(), n * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0);
        return;
    }
    gemm_f16_f16_impl(exec, a, bt, c, m, n, k, true);
}

/// Dual-P-cluster AMX `FP16 -> FP16` GEMM using a pre-packed `PackedB16x64` weight matrix.
pub fn gemm_f16_f16_packed(
    exec: &AmxExecutor,
    a: &[u16],
    b_packed: &PackedB16x64,
    c: &mut [u16],
    m: usize,
) {
    let n = b_packed.n;
    let k = b_packed.k;
    assert_eq!(a.len(), m * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        // KC=512: B_slice [512,64]=64 KiB (L1d), A_slice [512,32]=32 KiB (L1d) -> 96 KiB < 128 KiB L1d!
        // Zero-alloc reusable TLS scratch -> ZERO mmap/page-faults!
        const KC: usize = 512;
        const MC_TILES: usize = 4;
        let k_pad = b_packed.k_pad;
        let m_tiles = m.div_ceil(32);
        let b_ref = b_packed.data.as_slice();
        let n_tiles = b_packed.n_tiles;
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, k, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_c::<u16, _>(MC_TILES * 2048, |z_tiles| unsafe {
                    amx_set();
                    let mut mc = 0usize;
                    while mc < m_tiles {
                        let mc_cnt = (m_tiles - mc).min(MC_TILES);
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            let mut k0 = 0usize;
                            while k0 < k_pad {
                                let kv = (k_pad - k0).min(KC);
                                let bp = b_ref.as_ptr().add((nt * k_pad + k0) * 64);
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(ms * 2048).cast::<u8>();
                                    if k0 > 0 {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f16_32x64(ap, bp, kv, k0 == 0);
                                    amx_store_z_all(zp);
                                }
                                k0 += kv;
                            }
                            for ms in 0..mc_cnt {
                                let mt = mc + ms;
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[u16; 2048] = &*(z_tiles.as_ptr().add(ms * 2048).cast());
                                scatter_z_f16_32x64(z_arr, c_ptr.ptr(), n, m0, mv, n0, nv, false);
                            }
                        }
                        mc += mc_cnt;
                    }
                    amx_clr();
                });
            });
        });
        return;
    }

    let _ = exec;
    // Portable fallback: unpack B from packed layout and compute scalar.
    let k_pad = b_packed.k_pad;
    let b_ref = b_packed.data.as_slice();
    for mi in 0..m {
        for ni in 0..n {
            let nt = ni / 64;
            let nl = ni % 64;
            let mut acc = 0.0f32;
            for ki in 0..k {
                let av = f16_to_f32(a[mi * k + ki]);
                let bv = f16_to_f32(b_ref[nt * k_pad * 64 + ki * 64 + nl]);
                acc += av * bv;
            }
            c[mi * n + ni] = f32_to_f16(acc);
        }
    }
}

fn gemm_f16_f16_impl(
    exec: &AmxExecutor,
    a: &[u16],
    b: &[u16],
    c: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
    b_transposed: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        // Pack full A once (parallel across both P-clusters) + pack each worker's B strip once per nt
        // + KC=512 L1d blocking + AMX_LDZ/STZ -> SINGLE scatter to C!
        const KC: usize = 512;
        const MC_TILES: usize = 4;
        let k_pad = round_up(k, 4);
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(64);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, k, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(k_pad * 64, |b_strip| {
                    with_tls_buf_c::<u16, _>(MC_TILES * 2048, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            if b_transposed {
                                pack_b_nt_strip_f16::<64>(b, k, n0, nv, 0, k, k_pad, b_strip);
                            } else {
                                pack_b_nn_strip_f16::<64>(b, n, n0, nv, 0, k, k_pad, b_strip);
                            }
                            let mut mc = 0usize;
                            while mc < m_tiles {
                                let mc_cnt = (m_tiles - mc).min(MC_TILES);
                                let mut k0 = 0usize;
                                while k0 < k_pad {
                                    let kv = (k_pad - k0).min(KC);
                                    let bp = b_strip.as_ptr().add(k0 * 64);
                                    for ms in 0..mc_cnt {
                                        let mt = mc + ms;
                                        let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                        let zp = z_tiles.as_mut_ptr().add(ms * 2048).cast::<u8>();
                                        if k0 > 0 {
                                            amx_load_z_all(zp);
                                        }
                                        amx_kernel_f16_f16_32x64(ap, bp, kv, k0 == 0);
                                        amx_store_z_all(zp);
                                    }
                                    k0 += kv;
                                }
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let m0 = mt * 32;
                                    let mv = (m - m0).min(32);
                                    let z_arr: &[u16; 2048] =
                                        &*(z_tiles.as_ptr().add(ms * 2048).cast());
                                    scatter_z_f16_32x64(z_arr, c_ptr.ptr(), n, m0, mv, n0, nv, false);
                                }
                                mc += mc_cnt;
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    // Portable scalar fallback (x86_64 or non-AMX)
    let _ = exec;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let av = f16_to_f32(a[mi * k + ki]);
                let bv = if b_transposed {
                    f16_to_f32(b[ni * k + ki])
                } else {
                    f16_to_f32(b[ki * n + ni])
                };
                acc += av * bv;
            }
            c[mi * n + ni] = f32_to_f16(acc);
        }
    }
}

/// Dual-P-cluster AMX `FP16 -> FP32` GEMM: `C[M, N] = A[M, K] @ B[K, N]` (FP32 accumulation!).
pub fn gemm_f16_f32(
    exec: &AmxExecutor,
    a: &[u16],
    b: &[u16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    gemm_f16_f32_impl(exec, a, b, c, m, n, k, false);
}

/// Dual-P-cluster AMX `FP16 -> FP32` linear GEMM: `C[M, N] = A[M, K] @ B_t[N, K]^T`.
pub fn gemm_nt_f16_f32(
    exec: &AmxExecutor,
    a: &[u16],
    bt: &[u16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(bt.len(), n * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    gemm_f16_f32_impl(exec, a, bt, c, m, n, k, true);
}

/// Dual-P-cluster AMX `FP16 -> FP32` GEMM using a pre-packed `PackedB16x32` weight matrix.
pub fn gemm_f16_f32_packed(
    exec: &AmxExecutor,
    a: &[u16],
    b_packed: &PackedB16x32,
    c: &mut [f32],
    m: usize,
) {
    let n = b_packed.n;
    let k = b_packed.k;
    assert_eq!(a.len(), m * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        // KC=1024: B_slice [1024,32]=64 KiB (L1d), A_slice [1024,32]=64 KiB (L1d), LDZ/STZ only every 1024 steps (<2%!)
        const KC: usize = 1024;
        const MC_TILES: usize = 4;
        let k_pad = b_packed.k_pad;
        let m_tiles = m.div_ceil(32);
        let b_ref = b_packed.data.as_slice();
        let n_tiles = b_packed.n_tiles;
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, k, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_c::<f32, _>(MC_TILES * 1024, |z_tiles| unsafe {
                    amx_set();
                    let mut mc = 0usize;
                    while mc < m_tiles {
                        let mc_cnt = (m_tiles - mc).min(MC_TILES);
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut k0 = 0usize;
                            while k0 < k_pad {
                                let kv = (k_pad - k0).min(KC);
                                let bp = b_ref.as_ptr().add((nt * k_pad + k0) * 32);
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(ms * 1024).cast::<u8>();
                                    if k0 > 0 {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, kv, k0 == 0);
                                    amx_store_z_all(zp);
                                }
                                k0 += kv;
                            }
                            for ms in 0..mc_cnt {
                                let mt = mc + ms;
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[f32; 1024] = &*(z_tiles.as_ptr().add(ms * 1024).cast());
                                scatter_z_f16_f32_32x32(
                                    z_arr, c_ptr.ptr(), n, m0, mv, n0, nv, false, 1.0,
                                );
                            }
                        }
                        mc += mc_cnt;
                    }
                    amx_clr();
                });
            });
        });
        return;
    }

    let _ = exec;
    let k_pad = b_packed.k_pad;
    let b_ref = b_packed.data.as_slice();
    for mi in 0..m {
        for ni in 0..n {
            let nt = ni / 32;
            let nl = ni % 32;
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += f16_to_f32(a[mi * k + ki]) * f16_to_f32(b_ref[nt * k_pad * 32 + ki * 32 + nl]);
            }
            c[mi * n + ni] = acc;
        }
    }
}

fn gemm_f16_f32_impl(
    exec: &AmxExecutor,
    a: &[u16],
    b: &[u16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    b_transposed: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 1024;
        const MC_TILES: usize = 4;
        let k_pad = round_up(k, 8);
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<u16, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f16(a, k, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(k_pad * 32, |b_strip| {
                    with_tls_buf_c::<f32, _>(MC_TILES * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            if b_transposed {
                                pack_b_nt_strip_f16::<32>(b, k, n0, nv, 0, k, k_pad, b_strip);
                            } else {
                                pack_b_nn_strip_f16::<32>(b, n, n0, nv, 0, k, k_pad, b_strip);
                            }
                            let mut mc = 0usize;
                            while mc < m_tiles {
                                let mc_cnt = (m_tiles - mc).min(MC_TILES);
                                let mut k0 = 0usize;
                                while k0 < k_pad {
                                    let kv = (k_pad - k0).min(KC);
                                    let bp = b_strip.as_ptr().add(k0 * 32);
                                    for ms in 0..mc_cnt {
                                        let mt = mc + ms;
                                        let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                        let zp = z_tiles.as_mut_ptr().add(ms * 1024).cast::<u8>();
                                        if k0 > 0 {
                                            amx_load_z_all(zp);
                                        }
                                        amx_kernel_f16_f32_32x32(ap, bp, kv, k0 == 0);
                                        amx_store_z_all(zp);
                                    }
                                    k0 += kv;
                                }
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let m0 = mt * 32;
                                    let mv = (m - m0).min(32);
                                    let z_arr: &[f32; 1024] =
                                        &*(z_tiles.as_ptr().add(ms * 1024).cast());
                                    scatter_z_f16_f32_32x32(
                                        z_arr, c_ptr.ptr(), n, m0, mv, n0, nv, false, 1.0,
                                    );
                                }
                                mc += mc_cnt;
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let _ = exec;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let av = f16_to_f32(a[mi * k + ki]);
                let bv = if b_transposed {
                    f16_to_f32(b[ni * k + ki])
                } else {
                    f16_to_f32(b[ki * n + ni])
                };
                acc += av * bv;
            }
            c[mi * n + ni] = acc;
        }
    }
}

/// Dual-P-cluster AMX `FP32 -> FP32` GEMM: `C[M, N] = A[M, K] @ B[K, N]`.
pub fn gemm_f32_f32(
    exec: &AmxExecutor,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    gemm_f32_f32_impl(exec, a, b, c, m, n, k, false);
}

/// Dual-P-cluster AMX `FP32 -> FP32` linear GEMM: `C[M, N] = A[M, K] @ B_t[N, K]^T`.
pub fn gemm_nt_f32_f32(
    exec: &AmxExecutor,
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(bt.len(), n * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    gemm_f32_f32_impl(exec, a, bt, c, m, n, k, true);
}

fn gemm_f32_f32_impl(
    exec: &AmxExecutor,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    b_transposed: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        // Pack full A once + pack B strip once per nt + KC=512 L1d blocking + AMX_LDZ/STZ -> SINGLE scatter to C!
        const KC: usize = 512;
        const MC_TILES: usize = 4;
        let k_pad = round_up(k, 4);
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());

        with_tls_buf_a::<f32, _>(m_tiles * k_pad * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad * 32),
                            k_pad * 32,
                        )
                    };
                    pack_a_strip_f32(a, k, m0, mv, 0, k, k_pad, dst);
                }
            });

            let a_ref: &[f32] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<f32, _>(k_pad * 32, |b_strip| {
                    with_tls_buf_c::<f32, _>(MC_TILES * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            if b_transposed {
                                pack_b_nt_strip_f32(b, k, n0, nv, 0, k, k_pad, b_strip);
                            } else {
                                pack_b_nn_strip_f32(b, n, n0, nv, 0, k, k_pad, b_strip);
                            }
                            let mut mc = 0usize;
                            while mc < m_tiles {
                                let mc_cnt = (m_tiles - mc).min(MC_TILES);
                                let mut k0 = 0usize;
                                while k0 < k_pad {
                                    let kv = (k_pad - k0).min(KC);
                                    let bp = b_strip.as_ptr().add(k0 * 32);
                                    for ms in 0..mc_cnt {
                                        let mt = mc + ms;
                                        let ap = a_ref.as_ptr().add((mt * k_pad + k0) * 32);
                                        let zp = z_tiles.as_mut_ptr().add(ms * 1024).cast::<u8>();
                                        if k0 > 0 {
                                            amx_load_z_all(zp);
                                        }
                                        amx_kernel_f32_f32_32x32(ap, bp, kv, k0 == 0);
                                        amx_store_z_all(zp);
                                    }
                                    k0 += kv;
                                }
                                for ms in 0..mc_cnt {
                                    let mt = mc + ms;
                                    let m0 = mt * 32;
                                    let mv = (m - m0).min(32);
                                    let z_arr: &[f32; 1024] =
                                        &*(z_tiles.as_ptr().add(ms * 1024).cast());
                                    scatter_z_f32_32x32(z_arr, c_ptr.ptr(), n, m0, mv, n0, nv, false);
                                }
                                mc += mc_cnt;
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let _ = exec;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let bv = if b_transposed {
                    b[ni * k + ki]
                } else {
                    b[ki * n + ni]
                };
                acc = a[mi * k + ki].mul_add(bv, acc);
            }
            c[mi * n + ni] = acc;
        }
    }
}
