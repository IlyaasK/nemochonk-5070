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
    pack_a_strip_f16, pack_a_strip_f32_to_f16, round_up, scatter_z_f16_32x64,
    scatter_z_f16_f32_32x32, scatter_z_f16_f32_to_f16_32x32, scatter_z_f16_to_f32_32x64,
    scatter_z_f16_to_f32_32x64_ex, SyncMutPtr,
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

    /// Pack 4-column bit offsets `(o1, o2, o3, step4)` matching `vk_agx`'s `RtrSpec::pack4`.
    #[inline]
    pub const fn pack4(self) -> (u32, u32, u32, u32) {
        match self {
            Self::Rtr1 => (1, 2, 3, 4),
            Self::Rtr1p25 => (2, 3, 4, 5),
            Self::Rtr1p5 => (2, 3, 5, 6),
            Self::Rtr1p75 => (2, 4, 6, 7),
            Self::Rtr2 => (2, 4, 6, 8),
            Self::Rtr2p25 => (3, 5, 7, 9),
            Self::Rtr2p5 => (3, 5, 8, 10),
            Self::Rtr2p75 => (3, 6, 9, 11),
            Self::Rtr3 => (3, 6, 9, 12),
            Self::Rtr3p5 => (4, 7, 11, 14),
            Self::Rtr4 => (4, 8, 12, 16),
            Self::Rtr5 => (5, 10, 15, 20),
        }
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

/// Zero-FP-math Row-Tiled-32 (`[N/32, wpr_pad, 32] u32`) LAMQ RTR -> AMX `[k_pad, 64]` FP16 micro-tile unpacker!
///
/// Unpacks `lut_f16[state]` DIRECTLY with ZERO floating-point math (`scales_f16` is applied ONCE in the
/// epilogue!). Uses constant-shift fast paths for `Rtr2`/`Rtr3`/`Rtr4` and branchless `pack4` for all formats!
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn unpack_rtr_tiled32_microtile_f16_64(
    fmt: RtrFormat,
    codes_tiled32: &[u32],
    wpr_pad: usize,
    lut_f16: &[u16],
    k: usize,
    tile32_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    debug_assert!(k.is_multiple_of(4) && k_start.is_multiple_of(4) && k_valid.is_multiple_of(4));
    debug_assert!(n_valid <= 64 && k_valid <= k_pad && dst.len() >= k_pad * 64);
    debug_assert!(lut_f16.len() >= 4096);

    if n_valid < 64 || k_valid < k_pad {
        dst[..k_pad * 64].fill(0);
    }

    let n4 = k / 4;
    let q_start = k_start / 4;
    let q_cnt = k_valid / 4;
    let it_start = n4 - (q_start + q_cnt); // smallest `it` (highest `q` in `[k_start..k_start+k_valid]`)
    let (o1, o2, o3, step4) = fmt.pack4();
    let tile_stride = wpr_pad * 32;
    let sub_tiles = n_valid.div_ceil(32); // 1 or 2

    unsafe {
        let lut_p = lut_f16.as_ptr();
        let codes_p = codes_tiled32.as_ptr();
        let dst_p = dst.as_mut_ptr();

        for st in 0..sub_tiles {
            let t32 = tile32_start + st;
            let col_base = st * 32;
            let lane_cnt = (n_valid - col_base).min(32);
            let t_base = codes_p.add(t32 * tile_stride);

            if fmt == RtrFormat::Rtr2 && it_start.is_multiple_of(4) && q_cnt.is_multiple_of(4) {
                // Constant-shift Rtr2 fast path: 1 word load per 16 weights across 32 contiguous lanes!
                let mut wi = it_start >> 2;
                let mut kc_hi = k_valid;
                let mut rem = q_cnt >> 2;
                while rem > 0 {
                    let p0 = t_base.add(wi * 32);
                    let p1 = t_base.add((wi + 1) * 32);
                    let d_base = dst_p.add((kc_hi - 16) * 64 + col_base);
                    for lane in 0..lane_cnt {
                        let w0 = *p0.add(lane);
                        let w1 = *p1.add(lane);
                        // q0 = kc_hi - 4..kc_hi (offset +12..+15)
                        *d_base.add(15 * 64 + lane) = *lut_p.add((w0 & 0xFFF) as usize);
                        *d_base.add(14 * 64 + lane) = *lut_p.add(((w0 >> 2) & 0xFFF) as usize);
                        *d_base.add(13 * 64 + lane) = *lut_p.add(((w0 >> 4) & 0xFFF) as usize);
                        *d_base.add(12 * 64 + lane) = *lut_p.add(((w0 >> 6) & 0xFFF) as usize);
                        // q1 = kc_hi - 8..kc_hi - 4 (offset +8..+11)
                        let u1 = w0 >> 8;
                        *d_base.add(11 * 64 + lane) = *lut_p.add((u1 & 0xFFF) as usize);
                        *d_base.add(10 * 64 + lane) = *lut_p.add(((u1 >> 2) & 0xFFF) as usize);
                        *d_base.add(9 * 64 + lane) = *lut_p.add(((u1 >> 4) & 0xFFF) as usize);
                        *d_base.add(8 * 64 + lane) = *lut_p.add(((u1 >> 6) & 0xFFF) as usize);
                        // q2 = kc_hi - 12..kc_hi - 8 (offset +4..+7)
                        let u2 = (w0 >> 16) | (w1 << 16);
                        *d_base.add(7 * 64 + lane) = *lut_p.add((u2 & 0xFFF) as usize);
                        *d_base.add(6 * 64 + lane) = *lut_p.add(((u2 >> 2) & 0xFFF) as usize);
                        *d_base.add(5 * 64 + lane) = *lut_p.add(((u2 >> 4) & 0xFFF) as usize);
                        *d_base.add(4 * 64 + lane) = *lut_p.add(((u2 >> 6) & 0xFFF) as usize);
                        // q3 = kc_hi - 16..kc_hi - 12 (offset +0..+3)
                        let u3 = (w0 >> 24) | (w1 << 8);
                        *d_base.add(3 * 64 + lane) = *lut_p.add((u3 & 0xFFF) as usize);
                        *d_base.add(2 * 64 + lane) = *lut_p.add(((u3 >> 2) & 0xFFF) as usize);
                        *d_base.add(64 + lane) = *lut_p.add(((u3 >> 4) & 0xFFF) as usize);
                        *d_base.add(lane) = *lut_p.add(((u3 >> 6) & 0xFFF) as usize);
                    }
                    wi += 1;
                    kc_hi -= 16;
                    rem -= 1;
                }
            } else if fmt == RtrFormat::Rtr4 && it_start.is_multiple_of(2) && q_cnt.is_multiple_of(2)
            {
                // Constant-shift Rtr4 fast path: 1 word load per 8 weights across 32 contiguous lanes!
                let mut wi = it_start >> 1;
                let mut kc_hi = k_valid;
                let mut rem = q_cnt >> 1;
                while rem > 0 {
                    let p0 = t_base.add(wi * 32);
                    let p1 = t_base.add((wi + 1) * 32);
                    let d_base = dst_p.add((kc_hi - 8) * 64 + col_base);
                    for lane in 0..lane_cnt {
                        let w0 = *p0.add(lane);
                        let w1 = *p1.add(lane);
                        *d_base.add(7 * 64 + lane) = *lut_p.add((w0 & 0xFFF) as usize);
                        *d_base.add(6 * 64 + lane) = *lut_p.add(((w0 >> 4) & 0xFFF) as usize);
                        *d_base.add(5 * 64 + lane) = *lut_p.add(((w0 >> 8) & 0xFFF) as usize);
                        *d_base.add(4 * 64 + lane) = *lut_p.add(((w0 >> 12) & 0xFFF) as usize);
                        let u1 = (w0 >> 16) | (w1 << 16);
                        *d_base.add(3 * 64 + lane) = *lut_p.add((u1 & 0xFFF) as usize);
                        *d_base.add(2 * 64 + lane) = *lut_p.add(((u1 >> 4) & 0xFFF) as usize);
                        *d_base.add(64 + lane) = *lut_p.add(((u1 >> 8) & 0xFFF) as usize);
                        *d_base.add(lane) = *lut_p.add(((u1 >> 12) & 0xFFF) as usize);
                    }
                    wi += 1;
                    kc_hi -= 8;
                    rem -= 1;
                }
            } else {
                // Branchless pack4 window across all 32 contiguous lanes for EVERY RTR format!
                let b0_init = (it_start as u64) * (step4 as u64);
                let mut wi = (b0_init >> 5) as usize;
                let mut bp = (b0_init & 31) as u32;
                let mut kc_hi = k_valid;
                for _ in 0..q_cnt {
                    let p0 = t_base.add(wi * 32);
                    let p1 = t_base.add((wi + 1) * 32);
                    let d_base = dst_p.add((kc_hi - 4) * 64 + col_base);
                    let rsh = 31 - bp;
                    for lane in 0..lane_cnt {
                        let w0 = *p0.add(lane);
                        let w1 = *p1.add(lane);
                        let win = (w0 >> bp) | ((w1 << 1) << rsh);
                        *d_base.add(3 * 64 + lane) = *lut_p.add((win & 0xFFF) as usize);
                        *d_base.add(2 * 64 + lane) = *lut_p.add(((win >> o1) & 0xFFF) as usize);
                        *d_base.add(64 + lane) = *lut_p.add(((win >> o2) & 0xFFF) as usize);
                        *d_base.add(lane) = *lut_p.add(((win >> o3) & 0xFFF) as usize);
                    }
                    bp += step4;
                    if bp >= 32 {
                        bp -= 32;
                        wi += 1;
                    }
                    kc_hi -= 4;
                }
            }
        }
    }
}

/// Zero-copy strided **FP32 X -> Row-Tiled-32 LAMQ RTR -> Dual-AMX FP16 (`32x64`) -> strided FP32 out**!
///
/// Reads directly from `vk_agx`'s unified-memory Row-Tiled-32 pre-masked `codes_tiled32`
/// (`[n_total/32, wpr_pad, 32] u32`, starting at `tile32_offset = n_offset / 32`), `scales_f16`
/// (starting at `n_offset`), and `lut_f16[4096]` (8 KiB L1d-hot) with **ZERO FP math in weight unpack**!
#[allow(clippy::too_many_arguments)]
pub fn lamq_rtr_tiled32_gemm_f32_to_f32_strided(
    exec: &AmxExecutor,
    fmt: RtrFormat,
    x_f32: &[f32],
    lda: usize,
    codes_tiled32: &[u32],
    wpr_pad: usize,
    tile32_offset: usize,
    scales_f16: &[u16],
    lut_f16: &[u16],
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(4), "LAMQ RTR tiled32 requires K % 4 == 0");
    assert!(lda >= k && ldc >= n);
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            out_f32[r * ldc..r * ldc + n].fill(0.0);
        }
        return;
    }
    assert!(x_f32.len() >= (m - 1) * lda + k);
    assert!(scales_f16.len() >= n);
    assert!(lut_f16.len() >= 4096);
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
                    pack_a_strip_f32_to_f16(x_f32, lda, m0, mv, 0, k, k_pad_total, dst);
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
                                unpack_rtr_tiled32_microtile_f16_64(
                                    fmt,
                                    codes_tiled32,
                                    wpr_pad,
                                    lut_f16,
                                    k,
                                    tile32_offset + nt * 2,
                                    nv,
                                    k0,
                                    kv,
                                    k_pad,
                                    b_tile,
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
                                scatter_z_f16_to_f32_32x64_ex(
                                    z_arr,
                                    out_ptr.ptr(),
                                    ldc,
                                    m0,
                                    mv,
                                    n0,
                                    nv,
                                    false,
                                    Some(scales_f16.as_ptr()),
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

    // Portable fallback (x86_64)
    let _ = exec;
    let mut b_tile = vec![0u16; k * 64];
    let n_tiles = n.div_ceil(64);
    for nt in 0..n_tiles {
        let n0 = nt * 64;
        let nv = (n - n0).min(64);
        unpack_rtr_tiled32_microtile_f16_64(
            fmt,
            codes_tiled32,
            wpr_pad,
            lut_f16,
            k,
            tile32_offset + nt * 2,
            nv,
            0,
            k,
            k,
            &mut b_tile,
        );
        for nl in 0..nv {
            let sc = f16_to_f32(scales_f16[n0 + nl]);
            for mi in 0..m {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x_f32[mi * lda + ki] * f16_to_f32(b_tile[ki * 64 + nl]);
                }
                out_f32[mi * ldc + n0 + nl] = acc * sc;
            }
        }
    }
}

/// Zero-FP-math Lloyd-Max (`bits in {4, 5, 6, 8}`) -> AMX `[k_pad, 64]` FP16 micro-tile unpacker!
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn unpack_lm_microtile_f16_64(
    bits: usize,
    codes_u32: &[u32],
    levels_f16: &[u16],
    k: usize,
    n_start: usize,
    n_valid: usize,
    k_start: usize,
    k_valid: usize,
    k_pad: usize,
    dst: &mut [u16],
) {
    debug_assert!(k.is_multiple_of(32) && k_start.is_multiple_of(32) && k_valid.is_multiple_of(32));
    debug_assert!(n_valid <= 64 && k_valid <= k_pad && dst.len() >= k_pad * 64);

    if n_valid < 64 || k_valid < k_pad {
        dst[..k_pad * 64].fill(0);
    }

    unsafe {
        let lvl = levels_f16.as_ptr();
        let cp = codes_u32.as_ptr();
        let dp = dst.as_mut_ptr();

        match bits {
            8 => {
                let row_u32 = k >> 2;
                for nl in 0..n_valid {
                    let rp = cp.add((n_start + nl) * row_u32 + (k_start >> 2));
                    let mut d = dp.add(nl);
                    for i in 0..(k_valid >> 2) {
                        let u = *rp.add(i);
                        *d = *lvl.add((u & 0xFF) as usize);
                        *d.add(64) = *lvl.add(((u >> 8) & 0xFF) as usize);
                        *d.add(128) = *lvl.add(((u >> 16) & 0xFF) as usize);
                        *d.add(192) = *lvl.add((u >> 24) as usize);
                        d = d.add(256);
                    }
                }
            }
            6 => {
                let row_u32 = (k >> 4) * 3;
                for nl in 0..n_valid {
                    let rp = cp.add((n_start + nl) * row_u32 + (k_start >> 4) * 3);
                    let mut d = dp.add(nl);
                    for g in 0..(k_valid >> 4) {
                        let u0 = *rp.add(g * 3);
                        let u1 = *rp.add(g * 3 + 1);
                        let u2 = *rp.add(g * 3 + 2);
                        *d = *lvl.add((u0 & 0x3F) as usize);
                        *d.add(64) = *lvl.add(((u0 >> 6) & 0x3F) as usize);
                        *d.add(128) = *lvl.add(((u0 >> 12) & 0x3F) as usize);
                        *d.add(192) = *lvl.add(((u0 >> 18) & 0x3F) as usize);
                        *d.add(256) = *lvl.add(((u0 >> 24) & 0x3F) as usize);
                        *d.add(320) = *lvl.add((((u0 >> 30) | (u1 << 2)) & 0x3F) as usize);
                        *d.add(384) = *lvl.add(((u1 >> 4) & 0x3F) as usize);
                        *d.add(448) = *lvl.add(((u1 >> 10) & 0x3F) as usize);
                        *d.add(512) = *lvl.add(((u1 >> 16) & 0x3F) as usize);
                        *d.add(576) = *lvl.add(((u1 >> 22) & 0x3F) as usize);
                        *d.add(640) = *lvl.add((((u1 >> 28) | (u2 << 4)) & 0x3F) as usize);
                        *d.add(704) = *lvl.add(((u2 >> 2) & 0x3F) as usize);
                        *d.add(768) = *lvl.add(((u2 >> 8) & 0x3F) as usize);
                        *d.add(832) = *lvl.add(((u2 >> 14) & 0x3F) as usize);
                        *d.add(896) = *lvl.add(((u2 >> 20) & 0x3F) as usize);
                        *d.add(960) = *lvl.add(((u2 >> 26) & 0x3F) as usize);
                        d = d.add(1024);
                    }
                }
            }
            5 => {
                let row_u32 = (k >> 5) * 5;
                for nl in 0..n_valid {
                    let rp = cp.add((n_start + nl) * row_u32 + (k_start >> 5) * 5);
                    let mut d = dp.add(nl);
                    for g in 0..(k_valid >> 5) {
                        let u0 = *rp.add(g * 5);
                        let u1 = *rp.add(g * 5 + 1);
                        let u2 = *rp.add(g * 5 + 2);
                        let u3 = *rp.add(g * 5 + 3);
                        let u4 = *rp.add(g * 5 + 4);
                        *d = *lvl.add((u0 & 0x1F) as usize);
                        *d.add(64) = *lvl.add(((u0 >> 5) & 0x1F) as usize);
                        *d.add(128) = *lvl.add(((u0 >> 10) & 0x1F) as usize);
                        *d.add(192) = *lvl.add(((u0 >> 15) & 0x1F) as usize);
                        *d.add(256) = *lvl.add(((u0 >> 20) & 0x1F) as usize);
                        *d.add(320) = *lvl.add(((u0 >> 25) & 0x1F) as usize);
                        *d.add(384) = *lvl.add((((u0 >> 30) | (u1 << 2)) & 0x1F) as usize);
                        *d.add(448) = *lvl.add(((u1 >> 3) & 0x1F) as usize);
                        *d.add(512) = *lvl.add(((u1 >> 8) & 0x1F) as usize);
                        *d.add(576) = *lvl.add(((u1 >> 13) & 0x1F) as usize);
                        *d.add(640) = *lvl.add(((u1 >> 18) & 0x1F) as usize);
                        *d.add(704) = *lvl.add(((u1 >> 23) & 0x1F) as usize);
                        *d.add(768) = *lvl.add((((u1 >> 28) | (u2 << 4)) & 0x1F) as usize);
                        *d.add(832) = *lvl.add(((u2 >> 1) & 0x1F) as usize);
                        *d.add(896) = *lvl.add(((u2 >> 6) & 0x1F) as usize);
                        *d.add(960) = *lvl.add(((u2 >> 11) & 0x1F) as usize);
                        *d.add(1024) = *lvl.add(((u2 >> 16) & 0x1F) as usize);
                        *d.add(1088) = *lvl.add(((u2 >> 21) & 0x1F) as usize);
                        *d.add(1152) = *lvl.add(((u2 >> 26) & 0x1F) as usize);
                        *d.add(1216) = *lvl.add((((u2 >> 31) | (u3 << 1)) & 0x1F) as usize);
                        *d.add(1280) = *lvl.add(((u3 >> 4) & 0x1F) as usize);
                        *d.add(1344) = *lvl.add(((u3 >> 9) & 0x1F) as usize);
                        *d.add(1408) = *lvl.add(((u3 >> 14) & 0x1F) as usize);
                        *d.add(1472) = *lvl.add(((u3 >> 19) & 0x1F) as usize);
                        *d.add(1536) = *lvl.add(((u3 >> 24) & 0x1F) as usize);
                        *d.add(1600) = *lvl.add((((u3 >> 29) | (u4 << 3)) & 0x1F) as usize);
                        *d.add(1664) = *lvl.add(((u4 >> 2) & 0x1F) as usize);
                        *d.add(1728) = *lvl.add(((u4 >> 7) & 0x1F) as usize);
                        *d.add(1792) = *lvl.add(((u4 >> 12) & 0x1F) as usize);
                        *d.add(1856) = *lvl.add(((u4 >> 17) & 0x1F) as usize);
                        *d.add(1920) = *lvl.add(((u4 >> 22) & 0x1F) as usize);
                        *d.add(1984) = *lvl.add(((u4 >> 27) & 0x1F) as usize);
                        d = d.add(2048);
                    }
                }
            }
            4 => {
                let row_u32 = k >> 3;
                for nl in 0..n_valid {
                    let rp = cp.add((n_start + nl) * row_u32 + (k_start >> 3));
                    let mut d = dp.add(nl);
                    for i in 0..(k_valid >> 3) {
                        let u = *rp.add(i);
                        for s in 0..8 {
                            *d.add(s * 64) = *lvl.add(((u >> (s * 4)) & 0xF) as usize);
                        }
                        d = d.add(512);
                    }
                }
            }
            _ => panic!("unsupported Lloyd-Max bit width: {bits}"),
        }
    }
}

/// Zero-copy strided **FP32 X -> LAMQ Lloyd-Max (`lm4/5/6/8`) -> Dual-AMX FP16 (`32x64`) -> strided FP32 out**!
#[allow(clippy::too_many_arguments)]
pub fn lamq_lm_gemm_f32_to_f32_strided(
    exec: &AmxExecutor,
    bits: usize,
    x_f32: &[f32],
    lda: usize,
    codes_u32: &[u32],
    row_offset: usize,
    scales_f16: &[u16],
    levels_f32: &[f32],
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(32), "LAMQ LM AMX requires K % 32 == 0");
    assert!(lda >= k && ldc >= n);
    if m == 0 || n == 0 || k == 0 {
        for r in 0..m {
            out_f32[r * ldc..r * ldc + n].fill(0.0);
        }
        return;
    }
    let n_lvl = 1usize << bits;
    let mut levels_f16 = [0u16; 256];
    for i in 0..n_lvl {
        levels_f16[i] = f32_to_f16(levels_f32[i]);
    }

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
                    pack_a_strip_f32_to_f16(x_f32, lda, m0, mv, 0, k, k_pad_total, dst);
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
                                unpack_lm_microtile_f16_64(
                                    bits,
                                    codes_u32,
                                    &levels_f16[..n_lvl],
                                    k,
                                    row_offset + n0,
                                    nv,
                                    k0,
                                    kv,
                                    k_pad,
                                    b_tile,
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
                                scatter_z_f16_to_f32_32x64_ex(
                                    z_arr,
                                    out_ptr.ptr(),
                                    ldc,
                                    m0,
                                    mv,
                                    n0,
                                    nv,
                                    false,
                                    Some(scales_f16.as_ptr()),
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
    let mut b_tile = vec![0u16; k * 64];
    let n_tiles = n.div_ceil(64);
    for nt in 0..n_tiles {
        let n0 = nt * 64;
        let nv = (n - n0).min(64);
        unpack_lm_microtile_f16_64(
            bits,
            codes_u32,
            &levels_f16[..n_lvl],
            k,
            row_offset + n0,
            nv,
            0,
            k,
            k,
            &mut b_tile,
        );
        for nl in 0..nv {
            let sc = f16_to_f32(scales_f16[n0 + nl]);
            for mi in 0..m {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x_f32[mi * lda + ki] * f16_to_f32(b_tile[ki * 64 + nl]);
                }
                out_f32[mi * ldc + n0 + nl] = acc * sc;
            }
        }
    }
}

/// One grouped MoE RTR tile (up to 32 routed tokens sharing one expert weight matrix) for batched Dual-AMX!
#[derive(Copy, Clone)]
pub struct MoeAmxTile {
    pub fmt: RtrFormat,
    pub codes_ptr: *const u32,
    pub codes_len: usize,
    pub scales_ptr: *const u16,
    pub lut_f16_ptr: *const u16,
    pub wpr_pad: usize,
    pub cnt: usize,
    pub routes: [u32; 32],
}

// SAFETY: pointers inside `MoeAmxTile` point to immutable unified-memory weight buffers alive for the duration of the call.
unsafe impl Send for MoeAmxTile {}
unsafe impl Sync for MoeAmxTile {}

/// Batched Dual-P-cluster AMX execution of grouped LAMQ RTR MoE tiles (`cnt <= 32` tokens per tile)!
///
/// Runs ONE `exec.run_parallel` across all tiles: each P-cluster calls `amx_set()` once, keeps `Z`
/// permanently in AMX registers across the entire `K` (`m_tiles == 1`), gathers `x_f32` directly into
/// L2-hot `[K, 32]` FP16, and scatters scaled FP32 directly into `out_f32[route * n + col]`!
#[allow(clippy::too_many_arguments)]
pub fn lamq_rtr_tiled32_moe_batch_f32(
    exec: &AmxExecutor,
    tiles: &[MoeAmxTile],
    x_f32: &[f32],
    x_is_per_route: bool,
    out_f32: &mut [f32],
    n: usize,
    k: usize,
) {
    if tiles.is_empty() || n == 0 || k == 0 {
        return;
    }
    assert!(k.is_multiple_of(4));

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        const KC: usize = 512;
        let n_tiles = n.div_ceil(64);
        let k_pad_total = round_up(k, 4);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());
        let x_ptr = x_f32.as_ptr() as usize;

        exec.run_parallel(|wid, nw| {
            // Interleaved assignment balances variable-`cnt` tiles across both P-clusters!
            with_tls_buf_a::<u16, _>(k_pad_total * 32, |a_pack| {
                with_tls_buf_b::<u16, _>(KC * 64, |b_tile| {
                    with_tls_buf_c::<u16, _>(2048, |z_buf| unsafe {
                        let x_base = x_ptr as *const f32;
                        let out_base = out_ptr.ptr();
                        amx_set();
                        let mut idx = wid;
                        while idx < tiles.len() {
                            let tile = &tiles[idx];
                            let mv = tile.cnt.min(32);
                            if mv > 0 {
                                // Pack gathered `mv` rows of `x_f32` straight into `[k_pad_total, 32]` FP16!
                                let mut row_tmp = [0u16; 8];
                                let mut kc = 0usize;
                                while kc + 8 <= k {
                                    for (r, &route_u32) in tile.routes.iter().enumerate().take(mv) {
                                        let route = route_u32 as usize;
                                        let x_row = if x_is_per_route { route } else { route >> 3 };
                                        let sp = x_base.add(x_row * k + kc);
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
                                        let dp = a_pack.as_mut_ptr().add(kc * 32 + r);
                                        *dp = row_tmp[0];
                                        *dp.add(32) = row_tmp[1];
                                        *dp.add(64) = row_tmp[2];
                                        *dp.add(96) = row_tmp[3];
                                        *dp.add(128) = row_tmp[4];
                                        *dp.add(160) = row_tmp[5];
                                        *dp.add(192) = row_tmp[6];
                                        *dp.add(224) = row_tmp[7];
                                    }
                                    if mv < 32 {
                                        for kk in kc..kc + 8 {
                                            a_pack[kk * 32 + mv..kk * 32 + 32].fill(0);
                                        }
                                    }
                                    kc += 8;
                                }
                                while kc < k {
                                    for (r, &route_u32) in tile.routes.iter().enumerate().take(mv) {
                                        let route = route_u32 as usize;
                                        let x_row = if x_is_per_route { route } else { route >> 3 };
                                        a_pack[kc * 32 + r] = f32_to_f16(*x_base.add(x_row * k + kc));
                                    }
                                    if mv < 32 {
                                        a_pack[kc * 32 + mv..kc * 32 + 32].fill(0);
                                    }
                                    kc += 1;
                                }
                                if k < k_pad_total {
                                    a_pack[k * 32..k_pad_total * 32].fill(0);
                                }

                                let codes = std::slice::from_raw_parts(tile.codes_ptr, tile.codes_len);
                                let lut_f16 = std::slice::from_raw_parts(tile.lut_f16_ptr, 4096);
                                let scales_p = tile.scales_ptr;
                                let zp = z_buf.as_mut_ptr().cast::<u8>();

                                for nt in 0..n_tiles {
                                    let n0 = nt * 64;
                                    let nv = (n - n0).min(64);
                                    let mut k0 = 0usize;
                                    while k0 < k {
                                        let kv = (k - k0).min(KC);
                                        let k_pad = round_up(kv, 4);
                                        let first = k0 == 0;
                                        unpack_rtr_tiled32_microtile_f16_64(
                                            tile.fmt,
                                            codes,
                                            tile.wpr_pad,
                                            lut_f16,
                                            k,
                                            nt * 2,
                                            nv,
                                            k0,
                                            kv,
                                            k_pad,
                                            b_tile,
                                        );
                                        let ap = a_pack.as_ptr().add(k0 * 32);
                                        let bp = b_tile.as_ptr();
                                        amx_kernel_f16_f16_32x64(ap, bp, k_pad, first);
                                        k0 += kv;
                                    }
                                    amx_store_z_all(zp);

                                    // Scatter scaled FP32 directly to `out_f32[routes[r] * n + n0..n0+nv]`!
                                    let mut s_f32 = [1.0f32; 64];
                                    for (c, slot) in s_f32.iter_mut().enumerate().take(nv) {
                                        *slot = f16_to_f32(*scales_p.add(n0 + c));
                                    }
                                    let n_lo = nv.min(32);
                                    let n_hi = nv.saturating_sub(32);
                                    let z_raw: &[u16; 2048] = &*(z_buf.as_ptr().cast());
                                    for (r, &route_u32) in tile.routes.iter().enumerate().take(mv) {
                                        let route = route_u32 as usize;
                                        let row_dst = out_base.add(route * n + n0);
                                        let z_even = z_raw.as_ptr().add((2 * r) * 32);
                                        let z_odd = z_raw.as_ptr().add((2 * r + 1) * 32);
                                        let mut c = 0usize;
                                        while c + 8 <= n_lo {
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
                                            c += 8;
                                        }
                                        while c < n_lo {
                                            *row_dst.add(c) = f16_to_f32(*z_even.add(c)) * s_f32[c];
                                            c += 1;
                                        }
                                        let mut c = 0usize;
                                        while c + 8 <= n_hi {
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
                                            c += 8;
                                        }
                                        while c < n_hi {
                                            *row_dst.add(32 + c) =
                                                f16_to_f32(*z_odd.add(c)) * s_f32[32 + c];
                                            c += 1;
                                        }
                                    }
                                }
                            }
                            idx += nw;
                        }
                        amx_clr();
                    });
                });
            });
        });
        return;
    }

    // Portable fallback (x86_64)
    let _ = exec;
    let mut b_tile = vec![0u16; k * 64];
    let n_tiles = n.div_ceil(64);
    for tile in tiles {
        let mv = tile.cnt.min(32);
        let codes = unsafe { std::slice::from_raw_parts(tile.codes_ptr, tile.codes_len) };
        let lut_f16 = unsafe { std::slice::from_raw_parts(tile.lut_f16_ptr, 4096) };
        let scales = unsafe { std::slice::from_raw_parts(tile.scales_ptr, n) };
        for nt in 0..n_tiles {
            let n0 = nt * 64;
            let nv = (n - n0).min(64);
            unpack_rtr_tiled32_microtile_f16_64(
                tile.fmt, codes, tile.wpr_pad, lut_f16, k, nt * 2, nv, 0, k, k, &mut b_tile,
            );
            for &route_u32 in tile.routes.iter().take(mv) {
                let route = route_u32 as usize;
                let x_row = if x_is_per_route { route } else { route >> 3 };
                for nl in 0..nv {
                    let sc = f16_to_f32(scales[n0 + nl]);
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += x_f32[x_row * k + ki] * f16_to_f32(b_tile[ki * 64 + nl]);
                    }
                    out_f32[route * n + n0 + nl] = acc * sc;
                }
            }
        }
    }
}
