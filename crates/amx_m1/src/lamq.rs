//! Fused on-the-fly `LookAtMyQuant` (`lamq_trellis` `rtr1..rtr5` periodic scalar Row Trellis) -> Apple AMX GEMM.
//!
//! Matches `Inkling-2-Mini-LookAtMyQuant-8.9GB` and `crates/vk_agx/src/models/inkling2_lamq.rs`
//! bit-for-bit:
//! - `codes`: `u32` row-major `[N, wpr]` little-endian bit-stream per output row (`wpr = ceil(total_bits / 32)`).
//! - `scales_f16`: `u16` (`[N]` IEEE FP16 per-row scale).
//! - `lut_f32`: `f32` (`[4096]` 12-bit codebook, 16 KiB — 100% L1d-resident!).
//!
//! Unpacks each `KC=512` slice of `32` (FP32-accum) or `64` (FP16-accum) rows directly into an
//! L1d-resident AMX FP16 micro-tile using NEON `fmul.4s` + `fcvtn` with zero full-matrix FP16
//! materialization and zero-copy strided FP16 input / FP16 or FP32 output!

use crate::f16::{f16_to_f32, f32_to_f16};
use crate::pool::AmxExecutor;

#[cfg(target_arch = "aarch64")]
use crate::gemm::{
    pack_a_strip_f16, round_up, scatter_z_f16_32x64, scatter_z_f16_f32_32x32,
    scatter_z_f16_f32_to_f16_32x32, scatter_z_f16_to_f32_32x64, SyncMutPtr,
};
#[cfg(target_arch = "aarch64")]
use crate::pool::{with_tls_buf_a, with_tls_buf_b, with_tls_buf_c};
#[cfg(target_arch = "aarch64")]
use crate::raw::{
    amx_clr, amx_kernel_f16_f16_32x64, amx_kernel_f16_f32_32x32, amx_load_z_all, amx_set,
    amx_store_z_all, is_amx_available,
};

/// Periodic scalar Row Trellis (`rtr*`) format selector (`L = 12`, 4096-entry LUT).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RtrFormat {
    Rtr1,
    Rtr1p25,
    Rtr1p5,
    Rtr1p75,
    Rtr2,
    Rtr2p25,
    Rtr2p5,
    Rtr2p75,
    Rtr3,
    Rtr3p5,
    Rtr4,
    Rtr5,
}

/// Bit-packing schedule for a [`RtrFormat`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RtrSpec {
    pub period_len: usize,
    pub bits_per_period: usize,
    pub period_offs: [u8; 4],
}

impl RtrFormat {
    /// Exact bit-packing parameters matching `lookatmyquant` v4 and `inkling2_lamq.rs`.
    #[inline]
    pub const fn spec(self) -> RtrSpec {
        match self {
            Self::Rtr1 => RtrSpec { period_len: 1, bits_per_period: 1, period_offs: [0, 0, 0, 0] },
            Self::Rtr1p25 => RtrSpec { period_len: 4, bits_per_period: 5, period_offs: [4, 3, 2, 0] },
            Self::Rtr1p5 => RtrSpec { period_len: 2, bits_per_period: 3, period_offs: [2, 0, 0, 0] },
            Self::Rtr1p75 => RtrSpec { period_len: 4, bits_per_period: 7, period_offs: [6, 4, 2, 0] },
            Self::Rtr2 => RtrSpec { period_len: 1, bits_per_period: 2, period_offs: [0, 0, 0, 0] },
            Self::Rtr2p25 => RtrSpec { period_len: 4, bits_per_period: 9, period_offs: [7, 5, 3, 0] },
            Self::Rtr2p5 => RtrSpec { period_len: 2, bits_per_period: 5, period_offs: [3, 0, 0, 0] },
            Self::Rtr2p75 => RtrSpec { period_len: 4, bits_per_period: 11, period_offs: [9, 6, 3, 0] },
            Self::Rtr3 => RtrSpec { period_len: 1, bits_per_period: 3, period_offs: [0, 0, 0, 0] },
            Self::Rtr3p5 => RtrSpec { period_len: 2, bits_per_period: 7, period_offs: [4, 0, 0, 0] },
            Self::Rtr4 => RtrSpec { period_len: 1, bits_per_period: 4, period_offs: [0, 0, 0, 0] },
            Self::Rtr5 => RtrSpec { period_len: 1, bits_per_period: 5, period_offs: [0, 0, 0, 0] },
        }
    }

    /// Required `u32` words per row for `k` columns.
    #[inline]
    pub const fn words_per_row(self, k: usize) -> usize {
        let s = self.spec();
        let total_bits = (k / s.period_len) * s.bits_per_period;
        total_bits.div_ceil(32)
    }
}

/// Extract 12-bit trellis state at bit position `bp` from a row slice `words` (with tail masking).
#[inline(always)]
fn extract_state12(words: &[u32], wpr: usize, tail_mask: u32, bp: usize) -> usize {
    let wi = bp >> 5;
    let off = bp & 31;
    let mut w0 = if wi < wpr {
        // SAFETY: `wi < wpr <= words.len()`.
        unsafe { *words.get_unchecked(wi) }
    } else {
        0
    };
    if wi + 1 == wpr {
        w0 &= tail_mask;
    }
    if off <= 20 {
        ((w0 >> off) & 0xFFF) as usize
    } else {
        let mut w1 = if wi + 1 < wpr {
            // SAFETY: `wi + 1 < wpr <= words.len()`.
            unsafe { *words.get_unchecked(wi + 1) }
        } else {
            0
        };
        if wi + 2 == wpr {
            w1 &= tail_mask;
        }
        (((w0 >> off) | (w1 << (32 - off))) & 0xFFF) as usize
    }
}

/// Exact FP32 row decode reference for `rtr*` (matches `inkling2_lamq.rs::decode_rtr_row_f32`).
pub fn decode_rtr_row_f32(
    fmt: RtrFormat,
    words: &[u32],
    scale_f16: u16,
    lut_f32: &[f32],
    k: usize,
    out: &mut [f32],
) {
    let spec = fmt.spec();
    assert!(k.is_multiple_of(spec.period_len));
    assert!(lut_f32.len() >= 4096);
    assert_eq!(out.len(), k);

    let n_periods = k / spec.period_len;
    let total_bits = n_periods * spec.bits_per_period;
    let rem_bits = total_bits & 31;
    let tail_mask = if rem_bits == 0 { u32::MAX } else { (1u32 << rem_bits) - 1 };
    let wpr = words.len();
    let scale = f16_to_f32(scale_f16);

    for (c, slot) in out.iter_mut().enumerate() {
        let p = c / spec.period_len;
        let r = c % spec.period_len;
        let bp = (n_periods - 1 - p) * spec.bits_per_period + spec.period_offs[r] as usize;
        let st = extract_state12(words, wpr, tail_mask, bp);
        *slot = lut_f32[st] * scale;
    }
}

/// Unpack `n_valid` rows (`<= NR`) and `k_valid` columns (`k_start..k_start+k_valid`) of `rtr*`
/// directly into an AMX-ready 128-byte-aligned `[k_pad, NR]` FP16 micro-tile!
#[inline]
pub fn unpack_rtr_microtile_f16<const NR: usize>(
    fmt: RtrFormat,
    codes: &[u32],
    wpr: usize,
    scales_f16: &[u16],
    lut_f32: &[f32],
    k: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    let spec = fmt.spec();
    debug_assert!(k.is_multiple_of(spec.period_len));
    debug_assert!(k_start.is_multiple_of(spec.period_len));
    debug_assert!(n_valid <= NR && k_valid <= k_pad && dst.len() >= k_pad * NR);
    debug_assert!(lut_f32.len() >= 4096);

    let n_periods = k / spec.period_len;
    let total_bits = n_periods * spec.bits_per_period;
    let rem_bits = total_bits & 31;
    let tail_mask = if rem_bits == 0 { u32::MAX } else { (1u32 << rem_bits) - 1 };

    if n_valid < NR || k_valid < k_pad {
        dst[..k_pad * NR].fill(0);
    }

    let plen = spec.period_len;
    let bpp = spec.bits_per_period;
    let poffs = spec.period_offs;

    for nl in 0..n_valid {
        let row = n_start + nl;
        let words = &codes[row * wpr..(row + 1) * wpr];
        let scale = f16_to_f32(scales_f16[row]);

        // Unpack 4 columns at a time (NEON fmul.4s + fcvtn on aarch64!)
        let mut kc = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            let mut tmp_f32 = [0.0f32; 4];
            let mut tmp_f16 = [0u16; 4];
            let scale_v = [scale; 4];
            while kc + 4 <= k_valid {
                for (j, slot) in tmp_f32.iter_mut().enumerate() {
                    let c = k_start + kc + j;
                    let p = c / plen;
                    let r = c % plen;
                    let bp = (n_periods - 1 - p) * bpp + poffs[r] as usize;
                    let st = extract_state12(words, wpr, tail_mask, bp);
                    // SAFETY: `st < 4096 <= lut_f32.len()`.
                    *slot = unsafe { *lut_f32.get_unchecked(st) };
                }
                unsafe {
                    core::arch::asm!(
                        "ldr q0, [{v}]",
                        "ldr q1, [{s}]",
                        "fmul v0.4s, v0.4s, v1.4s",
                        "fcvtn v0.4h, v0.4s",
                        "str d0, [{out}]",
                        v = in(reg) tmp_f32.as_ptr(),
                        s = in(reg) scale_v.as_ptr(),
                        out = in(reg) tmp_f16.as_mut_ptr(),
                        out("v0") _,
                        out("v1") _,
                        options(nostack),
                    );
                    let dp = dst.as_mut_ptr().add(nl);
                    *dp.add(kc * NR) = tmp_f16[0];
                    *dp.add((kc + 1) * NR) = tmp_f16[1];
                    *dp.add((kc + 2) * NR) = tmp_f16[2];
                    *dp.add((kc + 3) * NR) = tmp_f16[3];
                }
                kc += 4;
            }
        }
        while kc < k_valid {
            let c = k_start + kc;
            let p = c / plen;
            let r = c % plen;
            let bp = (n_periods - 1 - p) * bpp + poffs[r] as usize;
            let st = extract_state12(words, wpr, tail_mask, bp);
            dst[kc * NR + nl] = f32_to_f16(lut_f32[st] * scale);
            kc += 1;
        }
    }
}

/// Zero-copy strided **FP16 in -> AMX FP32-accum (`32x32 f32z`) -> strided FP32 out** `lamq_rtr` GEMM.
///
/// Computes `Y[M, N] = X_rot_f16[M, K] @ dequant_rtr(codes[N, wpr], scales_f16[N], lut_f32[4096])^T`.
pub fn lamq_rtr_gemm_f16_f32_strided(
    exec: &AmxExecutor,
    fmt: RtrFormat,
    x_f16: &[u16],
    lda: usize,
    codes: &[u32],
    wpr: usize,
    scales_f16: &[u16],
    lut_f32: &[f32],
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(fmt.spec().period_len));
    assert!(lda >= k && ldc >= n && wpr >= fmt.words_per_row(k));
    assert!(lut_f32.len() >= 4096);
    assert_eq!(codes.len(), n * wpr);
    assert_eq!(scales_f16.len(), n);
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
        let k_pad_total = round_up(k, 8);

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
                                unpack_rtr_microtile_f16::<32>(
                                    fmt, codes, wpr, scales_f16, lut_f32, k, n0, nv, k0, kv,
                                    k_pad, b_tile,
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
                                    1.0,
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
    let mut w_row = vec![0.0f32; k];
    for ni in 0..n {
        decode_rtr_row_f32(
            fmt,
            &codes[ni * wpr..(ni + 1) * wpr],
            scales_f16[ni],
            lut_f32,
            k,
            &mut w_row,
        );
        for mi in 0..m {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc = w_row[ki].mul_add(f16_to_f32(x_f16[mi * lda + ki]), acc);
            }
            out_f32[mi * ldc + ni] = acc;
        }
    }
}

/// Zero-copy strided **FP16 in -> AMX FP32-accum (`32x32 f32z`) -> NEON `fcvtn` strided FP16 out** `lamq_rtr` GEMM.
pub fn lamq_rtr_gemm_f16_f32_to_f16_strided(
    exec: &AmxExecutor,
    fmt: RtrFormat,
    x_f16: &[u16],
    lda: usize,
    codes: &[u32],
    wpr: usize,
    scales_f16: &[u16],
    lut_f32: &[f32],
    out_f16: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(fmt.spec().period_len));
    assert!(lda >= k && ldc >= n && wpr >= fmt.words_per_row(k));
    assert!(lut_f32.len() >= 4096);
    assert_eq!(codes.len(), n * wpr);
    assert_eq!(scales_f16.len(), n);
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
        let k_pad_total = round_up(k, 8);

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
                                unpack_rtr_microtile_f16::<32>(
                                    fmt, codes, wpr, scales_f16, lut_f32, k, n0, nv, k0, kv,
                                    k_pad, b_tile,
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
                                    1.0,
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
    lamq_rtr_gemm_f16_f32_strided(
        exec, fmt, x_f16, lda, codes, wpr, scales_f16, lut_f32, &mut tmp, n, m, n, k,
    );
    for r in 0..m {
        crate::f16::f32_slice_to_f16(&tmp[r * n..(r + 1) * n], &mut out_f16[r * ldc..r * ldc + n]);
    }
}

/// Zero-copy strided **FP16 in -> AMX FP16 (`32x64`, 2x faster!) -> strided FP32 out** `lamq_rtr` GEMM.
pub fn lamq_rtr_gemm_f16_to_f32_strided(
    exec: &AmxExecutor,
    fmt: RtrFormat,
    x_f16: &[u16],
    lda: usize,
    codes: &[u32],
    wpr: usize,
    scales_f16: &[u16],
    lut_f32: &[f32],
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(fmt.spec().period_len));
    assert!(lda >= k && ldc >= n && wpr >= fmt.words_per_row(k));
    assert!(lut_f32.len() >= 4096);
    assert_eq!(codes.len(), n * wpr);
    assert_eq!(scales_f16.len(), n);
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
        let n_tiles = n.div_ceil(64);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());
        let k_pad_total = round_up(k, 4);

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
                                unpack_rtr_microtile_f16::<64>(
                                    fmt, codes, wpr, scales_f16, lut_f32, k, n0, nv, k0, kv,
                                    k_pad, b_tile,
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
                                scatter_z_f16_to_f32_32x64(
                                    z_arr,
                                    out_ptr.ptr(),
                                    ldc,
                                    m0,
                                    mv,
                                    n0,
                                    nv,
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

    lamq_rtr_gemm_f16_f32_strided(
        exec, fmt, x_f16, lda, codes, wpr, scales_f16, lut_f32, out_f32, ldc, m, n, k,
    );
}

/// Zero-copy strided **FP16 in -> AMX FP16 (`32x64`, 2x faster!) -> strided FP16 out** `lamq_rtr` GEMM.
pub fn lamq_rtr_gemm_f16_strided(
    exec: &AmxExecutor,
    fmt: RtrFormat,
    x_f16: &[u16],
    lda: usize,
    codes: &[u32],
    wpr: usize,
    scales_f16: &[u16],
    lut_f32: &[f32],
    out_f16: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(fmt.spec().period_len));
    assert!(lda >= k && ldc >= n && wpr >= fmt.words_per_row(k));
    assert!(lut_f32.len() >= 4096);
    assert_eq!(codes.len(), n * wpr);
    assert_eq!(scales_f16.len(), n);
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
        let n_tiles = n.div_ceil(64);
        let out_ptr = SyncMutPtr(out_f16.as_mut_ptr());
        let k_pad_total = round_up(k, 4);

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
                                unpack_rtr_microtile_f16::<64>(
                                    fmt, codes, wpr, scales_f16, lut_f32, k, n0, nv, k0, kv,
                                    k_pad, b_tile,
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
                                scatter_z_f16_32x64(
                                    z_arr,
                                    out_ptr.ptr(),
                                    ldc,
                                    m0,
                                    mv,
                                    n0,
                                    nv,
                                    false,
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

    lamq_rtr_gemm_f16_f32_to_f16_strided(
        exec, fmt, x_f16, lda, codes, wpr, scales_f16, lut_f32, out_f16, ldc, m, n, k,
    );
}
