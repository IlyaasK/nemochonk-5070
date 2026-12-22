//! Fused on-the-fly NVFP4 (`E2M1` + `E4M3FN` block-16 scales + global `alpha`) -> Apple AMX FP16 GEMM.
//!
//! Matches `crates/store/src/nvfp4_cpu.rs` layout bit-for-bit:
//! - `w_codes`: `[N, K / 2]` packed nibbles (low nibble = even `k`, high nibble = odd `k`).
//! - `w_scales`: `[N, K / 16]` FP8 E4M3FN scales (1 scale per 16 weights).
//! - `alpha`: global FP32 tensor scale.
//!
//! ## Zero-FP-Math 4 KiB L1-Hot LUT Unpacker
//! Since FP4 `E2M1` has only 8 magnitudes (`[0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`) plus 1 sign bit,
//! we precompute `NVFP4_F16_LUT[e4m3_code: 0..256][mag: 0..8] -> u16` (**4 KiB**, 100% L1d-resident!).
//! Unpacking any `(nibble, e4m3_scale)` pair straight into an AMX FP16 micro-tile is a single L1 LUT
//! lookup plus one sign-bit XOR: `lut[scale][nib & 7] ^ (((nib & 8) as u16) << 12)` — **ZERO FP
//! multiplies and ZERO `f32->f16` conversions!**

use std::sync::LazyLock;

use crate::f16::f32_to_f16;
use crate::pool::AmxExecutor;

#[cfg(target_arch = "aarch64")]
use crate::gemm::{
    pack_a_strip_f16, pack_a_strip_f32_to_f16, round_up, scatter_z_f16_32x64,
    scatter_z_f16_f32_32x32, scatter_z_f16_f32_to_f16_32x32, SyncMutPtr,
};
#[cfg(target_arch = "aarch64")]
use crate::pool::{with_tls_buf_a, with_tls_buf_b, with_tls_buf_c};
#[cfg(target_arch = "aarch64")]
use crate::raw::{
    amx_clr, amx_kernel_f16_f16_32x64, amx_kernel_f16_f32_32x32, amx_load_z_all, amx_set,
    amx_store_z_all, is_amx_available,
};

/// Exact FP32 lookup table for 4-bit FP4 E2M1 codes (`0..16`).
pub const E2M1_TO_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact FP32 lookup table for all 256 FP8 E4M3FN byte codes (`0x7F`/`0xFF` NaN -> `0.0`).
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

/// 4 KiB L1-hot LUT: `NVFP4_F16_LUT[e4m3_byte][e2m1_mag_0_to_7] = f32_to_f16(e4m3 * e2m1_mag)`.
/// Applying the E2M1 sign bit (`nibble & 8`) is just `^ (((nibble & 8) as u16) << 12)`!
pub static NVFP4_F16_LUT: LazyLock<[[u16; 8]; 256]> = LazyLock::new(|| {
    let e4m3 = &*E4M3_TO_F32;
    let mut lut = [[0u16; 8]; 256];
    for s in 0..256 {
        let sc = e4m3[s];
        for m in 0..8 {
            lut[s][m] = f32_to_f16(sc * E2M1_TO_F32[m]);
        }
    }
    lut
});

/// Unpack `n_valid` rows (`<= NR`) and `k_valid` columns (`k_start..k_start+k_valid`, multiple of 16)
/// of NVFP4 (`w_codes`, `w_scales`) directly into an AMX-ready `[k_pad, NR]` FP16 micro-tile.
#[inline]
pub fn unpack_nvfp4_microtile_f16<const NR: usize>(
    w_codes: &[u8],
    w_scales: &[u8],
    k: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    debug_assert!(k.is_multiple_of(16) && k_start.is_multiple_of(16) && k_valid.is_multiple_of(16));
    debug_assert!(n_valid <= NR && k_valid <= k_pad && dst.len() >= k_pad * NR);

    let lut = &*NVFP4_F16_LUT;
    let k_half = k / 2;
    let k_groups = k / 16;
    let g_start = k_start / 16;
    let g_count = k_valid / 16;

    if n_valid < NR || k_valid < k_pad {
        dst[..k_pad * NR].fill(0);
    }

    for nl in 0..n_valid {
        let row = n_start + nl;
        let wc_row = &w_codes[row * k_half..(row + 1) * k_half];
        let ws_row = &w_scales[row * k_groups..(row + 1) * k_groups];

        // SAFETY: all indices strictly bounded by `g_count * 16 == k_valid <= k_pad` and `nl < NR`.
        unsafe {
            let dp_col = dst.as_mut_ptr().add(nl);
            for g in 0..g_count {
                let sc_row = lut.get_unchecked(*ws_row.get_unchecked(g_start + g) as usize);
                let c_base = (g_start + g) * 8;
                let k_base = g * 16;
                for j in 0..8 {
                    let byte = *wc_row.get_unchecked(c_base + j);
                    let lo = byte & 0x0F;
                    let hi = byte >> 4;
                    let w0 = *sc_row.get_unchecked((lo & 7) as usize) ^ (((lo & 8) as u16) << 12);
                    let w1 = *sc_row.get_unchecked((hi & 7) as usize) ^ (((hi & 8) as u16) << 12);
                    *dp_col.add((k_base + 2 * j) * NR) = w0;
                    *dp_col.add((k_base + 2 * j + 1) * NR) = w1;
                }
            }
        }
    }
}

/// Fused NVFP4 (`E2M1 + E4M3FN + alpha`) -> Dual-P-cluster AMX `FP16->FP32` GEMM.
///
/// Computes `Y[M, N] = alpha * X[M, K] @ dequant(w_codes[N, K/2], w_scales[N, K/16])^T`.
pub fn nvfp4_gemm_f32(
    exec: &AmxExecutor,
    x_f32: &[f32],
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    out_f32: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(16), "K must be a multiple of 16 for NVFP4");
    assert_eq!(x_f32.len(), m * k);
    assert_eq!(w_codes.len(), n * (k / 2));
    assert_eq!(w_scales.len(), n * (k / 16));
    assert_eq!(out_f32.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        out_f32.fill(0.0);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 512;
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());
        let k_pad_total = round_up(k, 16);

        with_tls_buf_a::<u16, _>(m_tiles * k_pad_total * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad_total * 32),
                            k_pad_total * 32,
                        )
                    };
                    pack_a_strip_f32_to_f16(x_f32, k, m0, mv, 0, k, k_pad_total, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KC * 32, |b_tile| {
                    with_tls_buf_c::<f32, _>(m_tiles * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut k0 = 0usize;
                            while k0 < k {
                                let kv = (k - k0).min(KC);
                                let k_pad = round_up(kv, 8);
                                let first = k0 == 0;
                                unpack_nvfp4_microtile_f16::<32>(
                                    w_codes, w_scales, k, n0, nv, k0, kv, k_pad, b_tile,
                                );
                                let bp = b_tile.as_ptr();
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k_pad_total + k0) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 1024).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, k_pad, first);
                                    amx_store_z_all(zp);
                                }
                                k0 += kv;
                            }
                            for mt in 0..m_tiles {
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[f32; 1024] = &*(z_tiles.as_ptr().add(mt * 1024).cast());
                                scatter_z_f16_f32_32x32(
                                    z_arr, out_ptr.ptr(), n, m0, mv, n0, nv, false, alpha,
                                );
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    // Portable scalar reference fallback (x86_64)
    let _ = exec;
    let e4m3 = &*E4M3_TO_F32;
    let k_half = k / 2;
    let k_groups = k / 16;
    for ni in 0..n {
        let wc = &w_codes[ni * k_half..(ni + 1) * k_half];
        let ws = &w_scales[ni * k_groups..(ni + 1) * k_groups];
        for mi in 0..m {
            let xr = &x_f32[mi * k..(mi + 1) * k];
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
            out_f32[mi * n + ni] = sum * alpha;
        }
    }
}

/// Fused NVFP4 (`E2M1 + E4M3FN + alpha`) -> Dual-P-cluster AMX `FP16->FP16` GEMM (`32x64` FMA16).
///
/// Folds `alpha` directly into the `X -> FP16` packing step for peak `~4.5+ TF` AMX throughput!
pub fn nvfp4_gemm_f16(
    exec: &AmxExecutor,
    x_f32: &[f32],
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    out_f16: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(16));
    assert_eq!(x_f32.len(), m * k);
    assert_eq!(w_codes.len(), n * (k / 2));
    assert_eq!(w_scales.len(), n * (k / 16));
    assert_eq!(out_f16.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        out_f16.fill(0);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 512;
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(64);
        let out_ptr = SyncMutPtr(out_f16.as_mut_ptr());
        let k_pad_total = round_up(k, 16);

        with_tls_buf_a::<u16, _>(m_tiles * k_pad_total * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad_total * 32),
                            k_pad_total * 32,
                        )
                    };
                    if alpha == 1.0 {
                        pack_a_strip_f32_to_f16(x_f32, k, m0, mv, 0, k, k_pad_total, dst);
                    } else {
                        for kk in 0..k {
                            let base = kk * 32;
                            for mm in 0..mv {
                                dst[base + mm] = f32_to_f16(x_f32[(m0 + mm) * k + kk] * alpha);
                            }
                            if mv < 32 {
                                dst[base + mv..base + 32].fill(0);
                            }
                        }
                        if k < k_pad_total {
                            dst[k * 32..k_pad_total * 32].fill(0);
                        }
                    }
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KC * 64, |b_tile| {
                    with_tls_buf_c::<u16, _>(m_tiles * 2048, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            let mut k0 = 0usize;
                            while k0 < k {
                                let kv = (k - k0).min(KC);
                                let k_pad = round_up(kv, 4);
                                let first = k0 == 0;
                                unpack_nvfp4_microtile_f16::<64>(
                                    w_codes, w_scales, k, n0, nv, k0, kv, k_pad, b_tile,
                                );
                                let bp = b_tile.as_ptr();
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k_pad_total + k0) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 2048).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f16_32x64(ap, bp, k_pad, first);
                                    amx_store_z_all(zp);
                                }
                                k0 += kv;
                            }
                            for mt in 0..m_tiles {
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[u16; 2048] = &*(z_tiles.as_ptr().add(mt * 2048).cast());
                                scatter_z_f16_32x64(z_arr, out_ptr.ptr(), n, m0, mv, n0, nv, false);
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let mut tmp = vec![0.0f32; m * n];
    nvfp4_gemm_f32(exec, x_f32, w_codes, w_scales, alpha, &mut tmp, m, n, k);
    crate::f16::f32_slice_to_f16(&tmp, out_f16);
}

/// Zero-copy strided **FP16 in -> AMX FP32-accum (`32x32 f32z`) -> strided FP32 out** NVFP4 GEMM.
pub fn nvfp4_gemm_f16_f32_strided(
    exec: &AmxExecutor,
    x_f16: &[u16],
    lda: usize,
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(16), "K must be a multiple of 16 for NVFP4");
    assert!(lda >= k && ldc >= n);
    assert_eq!(w_codes.len(), n * (k / 2));
    assert_eq!(w_scales.len(), n * (k / 16));
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            out_f32[r * ldc..r * ldc + n].fill(0.0);
        }
        return;
    }
    assert!(x_f16.len() >= (m - 1) * lda + k);
    assert!(out_f32.len() >= (m - 1) * ldc + n);

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 512;
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());
        let k_pad_total = round_up(k, 16);

        with_tls_buf_a::<u16, _>(m_tiles * k_pad_total * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad_total * 32),
                            k_pad_total * 32,
                        )
                    };
                    pack_a_strip_f16(x_f16, lda, m0, mv, 0, k, k_pad_total, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KC * 32, |b_tile| {
                    with_tls_buf_c::<f32, _>(m_tiles * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut k0 = 0usize;
                            while k0 < k {
                                let kv = (k - k0).min(KC);
                                let k_pad = round_up(kv, 8);
                                let first = k0 == 0;
                                unpack_nvfp4_microtile_f16::<32>(
                                    w_codes, w_scales, k, n0, nv, k0, kv, k_pad, b_tile,
                                );
                                let bp = b_tile.as_ptr();
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k_pad_total + k0) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 1024).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, k_pad, first);
                                    amx_store_z_all(zp);
                                }
                                k0 += kv;
                            }
                            for mt in 0..m_tiles {
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[f32; 1024] = &*(z_tiles.as_ptr().add(mt * 1024).cast());
                                scatter_z_f16_f32_32x32(
                                    z_arr,
                                    out_ptr.ptr(),
                                    ldc,
                                    m0,
                                    mv,
                                    n0,
                                    nv,
                                    false,
                                    alpha,
                                );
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
    let e4m3 = &*E4M3_TO_F32;
    let k_half = k / 2;
    let k_groups = k / 16;
    for ni in 0..n {
        let wc = &w_codes[ni * k_half..(ni + 1) * k_half];
        let ws = &w_scales[ni * k_groups..(ni + 1) * k_groups];
        for mi in 0..m {
            let mut sum = 0.0f32;
            for g in 0..k_groups {
                let s = e4m3[ws[g] as usize];
                let mut gsum = 0.0f32;
                let cb = &wc[g * 8..(g + 1) * 8];
                for j in 0..8 {
                    let byte = cb[j];
                    let w0 = E2M1_TO_F32[(byte & 0x0F) as usize];
                    let w1 = E2M1_TO_F32[(byte >> 4) as usize];
                    gsum = w0.mul_add(crate::f16::f16_to_f32(x_f16[mi * lda + g * 16 + 2 * j]), gsum);
                    gsum = w1.mul_add(
                        crate::f16::f16_to_f32(x_f16[mi * lda + g * 16 + 2 * j + 1]),
                        gsum,
                    );
                }
                sum = gsum.mul_add(s, sum);
            }
            out_f32[mi * ldc + ni] = sum * alpha;
        }
    }
}

/// Zero-copy strided **FP16 in -> AMX FP32-accum (`32x32 f32z`) -> NEON `fcvtn` strided FP16 out** NVFP4 GEMM.
pub fn nvfp4_gemm_f16_f32_to_f16_strided(
    exec: &AmxExecutor,
    x_f16: &[u16],
    lda: usize,
    w_codes: &[u8],
    w_scales: &[u8],
    alpha: f32,
    out_f16: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(16), "K must be a multiple of 16 for NVFP4");
    assert!(lda >= k && ldc >= n);
    assert_eq!(w_codes.len(), n * (k / 2));
    assert_eq!(w_scales.len(), n * (k / 16));
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            out_f16[r * ldc..r * ldc + n].fill(0);
        }
        return;
    }
    assert!(x_f16.len() >= (m - 1) * lda + k);
    assert!(out_f16.len() >= (m - 1) * ldc + n);

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 512;
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let out_ptr = SyncMutPtr(out_f16.as_mut_ptr());
        let k_pad_total = round_up(k, 16);

        with_tls_buf_a::<u16, _>(m_tiles * k_pad_total * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_pack_ptr.ptr().add(mt * k_pad_total * 32),
                            k_pad_total * 32,
                        )
                    };
                    pack_a_strip_f16(x_f16, lda, m0, mv, 0, k, k_pad_total, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KC * 32, |b_tile| {
                    with_tls_buf_c::<f32, _>(m_tiles * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut k0 = 0usize;
                            while k0 < k {
                                let kv = (k - k0).min(KC);
                                let k_pad = round_up(kv, 8);
                                let first = k0 == 0;
                                unpack_nvfp4_microtile_f16::<32>(
                                    w_codes, w_scales, k, n0, nv, k0, kv, k_pad, b_tile,
                                );
                                let bp = b_tile.as_ptr();
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k_pad_total + k0) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 1024).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, k_pad, first);
                                    amx_store_z_all(zp);
                                }
                                k0 += kv;
                            }
                            for mt in 0..m_tiles {
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[f32; 1024] = &*(z_tiles.as_ptr().add(mt * 1024).cast());
                                scatter_z_f16_f32_to_f16_32x32(
                                    z_arr,
                                    out_ptr.ptr(),
                                    ldc,
                                    m0,
                                    mv,
                                    n0,
                                    nv,
                                    alpha,
                                );
                            }
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    let mut tmp = vec![0.0f32; m * n];
    nvfp4_gemm_f16_f32_strided(exec, x_f16, lda, w_codes, w_scales, alpha, &mut tmp, n, m, n, k);
    for r in 0..m {
        crate::f16::f32_slice_to_f16(&tmp[r * n..(r + 1) * n], &mut out_f16[r * ldc..r * ldc + n]);
    }
}
