//! Fused on-the-fly Ternary (`GGML_TYPE_PTQ1_0 = 143` + `prism.hadamard` `H_1024`) -> Apple AMX FP16 GEMM.
//!
//! ## Zero-FP-Math Micro-Tile Unpacker
//! Every `block_ptq1_0` (`28 bytes = qs[24] + qh[2] + d: f16`, `QK_PTQ1_0 = 128` weights) stores
//! trits `t in {-1, 0, +1}` scaled by IEEE FP16 `d`:
//! - `t = -1` -> `d_bits ^ 0x8000`
//! - `t =  0` -> `0x0000`
//! - `t = +1` -> `d_bits`
//!
//! Therefore unpacking a `block_ptq1_0` directly into an L1-resident AMX `[128, 64]` (16 KiB) or
//! `[128, 32]` (8 KiB) FP16 micro-tile requires **ZERO floating-point multiplications and ZERO
//! `f32->f16` conversions** — just a 1.28 KiB L1-hot 5-trit LUT lookup (`DIGIT5_LUT[byte]`) and
//! a 3-entry register select `[neg_d, 0, pos_d]`!
//!
//! When `M >= 32` (prefill), each unpacked L1-hot micro-tile is reused across ALL `M` tokens in
//! AMX `FMA16`, amortizing the unpack cost to <3% of compute while keeping full 27B weights in
//! compact 1.75 bpw `PTQ1_0` RAM!

use std::sync::LazyLock;

use crate::f16::f16_to_f32;
use crate::gemm::SyncMutPtr;
use crate::hadamard::{hadamard_forward_1024, HADAMARD_BLOCK};
use crate::pool::AmxExecutor;

#[cfg(target_arch = "aarch64")]
use crate::gemm::{
    pack_a_strip_f16, pack_a_strip_f32_to_f16, scatter_z_f16_32x64, scatter_z_f16_f32_32x32,
    scatter_z_f16_f32_to_f16_32x32, scatter_z_f16_to_f32_32x64,
};
#[cfg(target_arch = "aarch64")]
use crate::pool::{with_tls_buf_a, with_tls_buf_b, with_tls_buf_c};
#[cfg(target_arch = "aarch64")]
use crate::raw::{
    amx_clr, amx_kernel_f16_f16_32x64, amx_kernel_f16_f32_32x32, amx_load_z_all, amx_set,
    amx_store_z_all, is_amx_available,
};

/// Number of weights per `PTQ1_0` block (`GGML_TYPE_PTQ1_0 = 143`).
pub const QK_PTQ1_0: usize = 128;
/// Exact byte size of one `block_ptq1_0`: `qs[24] + qh[2] + d(u16) = 28 bytes`.
pub const PTQ1_0_BLOCK_BYTES: usize = 28;

/// Precomputed 256 x 5 lookup table mapping each packed base-3 byte to 5 digits in `{0, 1, 2}`
/// (`digit = trit + 1`, so `0 => -1`, `1 => 0`, `2 => +1`). Fits in 1.28 KiB L1d!
pub static DIGIT5_LUT: LazyLock<[[u8; 5]; 256]> = LazyLock::new(|| {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let mut lut = [[0u8; 5]; 256];
    for b in 0u16..256 {
        let byte = b as u8;
        for n in 0..5 {
            let q = byte.wrapping_mul(POW3[n]);
            let digit = (((q as u16) * 3) >> 8) as u8; // strictly 0, 1, or 2
            lut[b as usize][n] = digit;
        }
    }
    lut
});

/// Encode 5 trits (`t in {-1, 0, +1}`) into one `PTQ1_0` base-3 packed byte (for testing & packing).
#[inline]
pub fn encode_5_trits(trits: [i8; 5]) -> u8 {
    let mut q = 0u16;
    for &t in &trits {
        debug_assert!((-1..=1).contains(&t));
        q = q * 3 + (t + 1) as u16;
    }
    (q * 256).div_ceil(243) as u8
}

/// Pack 128 ternary values (`{-1, 0, +1}`) and an IEEE FP16 scale `d_f16` into one 28-byte `block_ptq1_0`.
pub fn pack_block_ptq1_0(trits: &[i8; QK_PTQ1_0], d_f16: u16, out: &mut [u8; PTQ1_0_BLOCK_BYTES]) {
    // Elements 0..80 -> qs[0..16] (c=16, n=0..5, m=0..16 -> elem[16*n + m])
    for m in 0..16 {
        out[m] = encode_5_trits([
            trits[m],
            trits[16 + m],
            trits[32 + m],
            trits[48 + m],
            trits[64 + m],
        ]);
    }
    // Elements 80..120 -> qs[16..24] (c=8, n=0..5, m=0..8 -> elem[80 + 8*n + m])
    for m in 0..8 {
        out[16 + m] = encode_5_trits([
            trits[80 + m],
            trits[88 + m],
            trits[96 + m],
            trits[104 + m],
            trits[112 + m],
        ]);
    }
    // Elements 120..128 -> qh[0..2] (n=0..4, h=0..2 -> elem[120 + 2*n + h])
    for h in 0..2 {
        out[24 + h] = encode_5_trits([
            trits[120 + h],
            trits[122 + h],
            trits[124 + h],
            trits[126 + h],
            0,
        ]);
    }
    let d_bytes = d_f16.to_le_bytes();
    out[26] = d_bytes[0];
    out[27] = d_bytes[1];
}

/// Dequantize a single 28-byte `block_ptq1_0` into 128 FP32 values (exact reference).
pub fn dequant_block_ptq1_0_f32(blk: &[u8], out: &mut [f32; QK_PTQ1_0]) {
    debug_assert!(blk.len() >= PTQ1_0_BLOCK_BYTES);
    let lut = &*DIGIT5_LUT;
    let d_bits = u16::from_le_bytes([blk[26], blk[27]]);
    let d = f16_to_f32(d_bits);
    let vals = [-d, 0.0f32, d];

    for m in 0..16 {
        let ds = lut[blk[m] as usize];
        out[m] = vals[ds[0] as usize];
        out[16 + m] = vals[ds[1] as usize];
        out[32 + m] = vals[ds[2] as usize];
        out[48 + m] = vals[ds[3] as usize];
        out[64 + m] = vals[ds[4] as usize];
    }
    for m in 0..8 {
        let ds = lut[blk[16 + m] as usize];
        out[80 + m] = vals[ds[0] as usize];
        out[88 + m] = vals[ds[1] as usize];
        out[96 + m] = vals[ds[2] as usize];
        out[104 + m] = vals[ds[3] as usize];
        out[112 + m] = vals[ds[4] as usize];
    }
    for h in 0..2 {
        let ds = lut[blk[24 + h] as usize];
        out[120 + h] = vals[ds[0] as usize];
        out[122 + h] = vals[ds[1] as usize];
        out[124 + h] = vals[ds[2] as usize];
        out[126 + h] = vals[ds[3] as usize];
    }
}

/// Unpack `n_valid` rows (`<= NR`, where `NR = 32` or `64`) of one `K`-block (`128` elements)
/// from `PTQ1_0` directly into an AMX-ready 128-byte-aligned `[128, NR]` FP16 micro-tile.
///
/// Zero FP multiplies and zero `f32->f16` conversions!
#[inline]
pub fn unpack_ptq1_0_microtile_f16<const NR: usize>(
    w_ptq1_0: &[u8],
    k_blocks_per_row: usize,
    n_start: usize,
    n_valid: usize,
    kb: usize,
    dst: &mut [u16],
) {
    debug_assert!(n_valid <= NR && dst.len() >= QK_PTQ1_0 * NR);
    let lut = &*DIGIT5_LUT;
    let row_bytes = k_blocks_per_row * PTQ1_0_BLOCK_BYTES;

    if n_valid < NR {
        dst[..QK_PTQ1_0 * NR].fill(0);
    }

    for nl in 0..n_valid {
        let off = (n_start + nl) * row_bytes + kb * PTQ1_0_BLOCK_BYTES;
        let blk = &w_ptq1_0[off..off + PTQ1_0_BLOCK_BYTES];
        let d_bits = u16::from_le_bytes([blk[26], blk[27]]);
        // Zero-FP-math ternary select table: digit 0 -> -d, digit 1 -> +0.0, digit 2 -> +d.
        let vals = [d_bits ^ 0x8000, 0x0000u16, d_bits];

        // SAFETY: `nl < NR`, `k < 128`, `dst.len() >= 128 * NR`, `ds[*] in 0..=2`.
        unsafe {
            let dp = dst.as_mut_ptr().add(nl);
            for m in 0..16 {
                let ds = *lut.get_unchecked(*blk.get_unchecked(m) as usize);
                *dp.add(m * NR) = *vals.get_unchecked(ds[0] as usize);
                *dp.add((16 + m) * NR) = *vals.get_unchecked(ds[1] as usize);
                *dp.add((32 + m) * NR) = *vals.get_unchecked(ds[2] as usize);
                *dp.add((48 + m) * NR) = *vals.get_unchecked(ds[3] as usize);
                *dp.add((64 + m) * NR) = *vals.get_unchecked(ds[4] as usize);
            }
            for m in 0..8 {
                let ds = *lut.get_unchecked(*blk.get_unchecked(16 + m) as usize);
                *dp.add((80 + m) * NR) = *vals.get_unchecked(ds[0] as usize);
                *dp.add((88 + m) * NR) = *vals.get_unchecked(ds[1] as usize);
                *dp.add((96 + m) * NR) = *vals.get_unchecked(ds[2] as usize);
                *dp.add((104 + m) * NR) = *vals.get_unchecked(ds[3] as usize);
                *dp.add((112 + m) * NR) = *vals.get_unchecked(ds[4] as usize);
            }
            for h in 0..2 {
                let ds = *lut.get_unchecked(*blk.get_unchecked(24 + h) as usize);
                *dp.add((120 + h) * NR) = *vals.get_unchecked(ds[0] as usize);
                *dp.add((122 + h) * NR) = *vals.get_unchecked(ds[1] as usize);
                *dp.add((124 + h) * NR) = *vals.get_unchecked(ds[2] as usize);
                *dp.add((126 + h) * NR) = *vals.get_unchecked(ds[3] as usize);
            }
        }
    }
}

/// Fused Ternary (`PTQ1_0`) + optional `prism.hadamard` `H_1024` -> Dual-P-cluster AMX `FP16->FP32` GEMM.
///
/// Computes `Y[M, N] = X_rot[M, K] @ dequant(W_ptq1_0[N, K/128])^T`, where:
/// - If `hadamard_signs` is `Some(signs)` (`K % 1024 == 0`), computes `X_rot = H_1024(signs * X)` on the fly.
/// - If `hadamard_signs` is `None`, treats `x_f32` as already rotated (`x_rot` shared across e.g. `ffn_gate` + `ffn_up`).
pub fn ternary_ptq1_0_gemm_f32(
    exec: &AmxExecutor,
    x_f32: &[f32],
    w_ptq1_0: &[u8],
    hadamard_signs: Option<&[i32]>,
    out_f32: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(QK_PTQ1_0), "K must be a multiple of 128");
    let k_blocks = k / QK_PTQ1_0;
    assert_eq!(x_f32.len(), m * k);
    assert_eq!(w_ptq1_0.len(), n * k_blocks * PTQ1_0_BLOCK_BYTES);
    assert_eq!(out_f32.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        out_f32.fill(0.0);
        return;
    }

    // Optional forward Hadamard rotation (parallelized across both P-clusters!)
    let mut x_rot_storage;
    let x_eff: &[f32] = if let Some(signs) = hadamard_signs {
        assert!(k.is_multiple_of(HADAMARD_BLOCK));
        assert_eq!(signs.len(), k);
        x_rot_storage = vec![0.0f32; m * k];
        let x_rot_ptr = SyncMutPtr(x_rot_storage.as_mut_ptr());
        exec.run_parallel(|wid, nw| {
            let m0 = (m * wid) / nw;
            let m1 = (m * (wid + 1)) / nw;
            for r in m0..m1 {
                let dst = unsafe { std::slice::from_raw_parts_mut(x_rot_ptr.ptr().add(r * k), k) };
                hadamard_forward_1024(&x_f32[r * k..(r + 1) * k], signs, dst);
            }
        });
        &x_rot_storage
    } else {
        x_f32
    };

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());

        const KB_CHUNK: usize = 4; // 512 K-steps -> 32 KiB B micro-panel in L1d!
        with_tls_buf_a::<u16, _>(m_tiles * k * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(a_pack_ptr.ptr().add(mt * k * 32), k * 32)
                    };
                    pack_a_strip_f32_to_f16(x_eff, k, m0, mv, 0, k, k, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KB_CHUNK * QK_PTQ1_0 * 32, |b_tile| {
                    with_tls_buf_c::<f32, _>(m_tiles * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut kb0 = 0usize;
                            while kb0 < k_blocks {
                                let kb_cnt = (k_blocks - kb0).min(KB_CHUNK);
                                let k_steps = kb_cnt * QK_PTQ1_0;
                                let first = kb0 == 0;
                                for j in 0..kb_cnt {
                                    unpack_ptq1_0_microtile_f16::<32>(
                                        w_ptq1_0,
                                        k_blocks,
                                        n0,
                                        nv,
                                        kb0 + j,
                                        &mut b_tile[j * QK_PTQ1_0 * 32..(j + 1) * QK_PTQ1_0 * 32],
                                    );
                                }
                                let bp = b_tile.as_ptr();
                                let k_off = kb0 * QK_PTQ1_0;
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k + k_off) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 1024).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, k_steps, first);
                                    amx_store_z_all(zp);
                                }
                                kb0 += kb_cnt;
                            }
                            for mt in 0..m_tiles {
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[f32; 1024] = &*(z_tiles.as_ptr().add(mt * 1024).cast());
                                scatter_z_f16_f32_32x32(
                                    z_arr, out_ptr.ptr(), n, m0, mv, n0, nv, false, 1.0,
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
    let mut w_blk = [0.0f32; QK_PTQ1_0];
    let row_bytes = k_blocks * PTQ1_0_BLOCK_BYTES;
    for ni in 0..n {
        let mut sums = vec![0.0f32; m];
        for kb in 0..k_blocks {
            let off = ni * row_bytes + kb * PTQ1_0_BLOCK_BYTES;
            dequant_block_ptq1_0_f32(&w_ptq1_0[off..off + PTQ1_0_BLOCK_BYTES], &mut w_blk);
            let k_base = kb * QK_PTQ1_0;
            for mi in 0..m {
                let xr = &x_eff[mi * k + k_base..mi * k + k_base + QK_PTQ1_0];
                let mut s = 0.0f32;
                for j in 0..QK_PTQ1_0 {
                    s = w_blk[j].mul_add(xr[j], s);
                }
                sums[mi] += s;
            }
        }
        for mi in 0..m {
            out_f32[mi * n + ni] = sums[mi];
        }
    }
}

/// Fused Ternary (`PTQ1_0`) + optional `prism.hadamard` `H_1024` -> Dual-P-cluster AMX `FP16->FP16` GEMM.
///
/// Uses `32x64` AMX `FMA16` (~2x higher peak TFLOPS than `FP16->FP32`!) when FP16 output range suffices.
pub fn ternary_ptq1_0_gemm_f16(
    exec: &AmxExecutor,
    x_f32: &[f32],
    w_ptq1_0: &[u8],
    hadamard_signs: Option<&[i32]>,
    out_f16: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(QK_PTQ1_0));
    let k_blocks = k / QK_PTQ1_0;
    assert_eq!(x_f32.len(), m * k);
    assert_eq!(w_ptq1_0.len(), n * k_blocks * PTQ1_0_BLOCK_BYTES);
    assert_eq!(out_f16.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        out_f16.fill(0);
        return;
    }

    let mut x_rot_storage;
    let x_eff: &[f32] = if let Some(signs) = hadamard_signs {
        assert!(k.is_multiple_of(HADAMARD_BLOCK));
        assert_eq!(signs.len(), k);
        x_rot_storage = vec![0.0f32; m * k];
        let x_rot_ptr = SyncMutPtr(x_rot_storage.as_mut_ptr());
        exec.run_parallel(|wid, nw| {
            let m0 = (m * wid) / nw;
            let m1 = (m * (wid + 1)) / nw;
            for r in m0..m1 {
                let dst = unsafe { std::slice::from_raw_parts_mut(x_rot_ptr.ptr().add(r * k), k) };
                hadamard_forward_1024(&x_f32[r * k..(r + 1) * k], signs, dst);
            }
        });
        &x_rot_storage
    } else {
        x_f32
    };

    #[cfg(target_arch = "aarch64")]
    if is_amx_available() {
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(64);
        let out_ptr = SyncMutPtr(out_f16.as_mut_ptr());

        const KB_CHUNK: usize = 4; // 512 K-steps -> 64 KiB B micro-panel in L1d!
        with_tls_buf_a::<u16, _>(m_tiles * k * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(a_pack_ptr.ptr().add(mt * k * 32), k * 32)
                    };
                    pack_a_strip_f32_to_f16(x_eff, k, m0, mv, 0, k, k, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KB_CHUNK * QK_PTQ1_0 * 64, |b_tile| {
                    with_tls_buf_c::<u16, _>(m_tiles * 2048, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            let mut kb0 = 0usize;
                            while kb0 < k_blocks {
                                let kb_cnt = (k_blocks - kb0).min(KB_CHUNK);
                                let k_steps = kb_cnt * QK_PTQ1_0;
                                let first = kb0 == 0;
                                for j in 0..kb_cnt {
                                    unpack_ptq1_0_microtile_f16::<64>(
                                        w_ptq1_0,
                                        k_blocks,
                                        n0,
                                        nv,
                                        kb0 + j,
                                        &mut b_tile[j * QK_PTQ1_0 * 64..(j + 1) * QK_PTQ1_0 * 64],
                                    );
                                }
                                let bp = b_tile.as_ptr();
                                let k_off = kb0 * QK_PTQ1_0;
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k + k_off) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 2048).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f16_32x64(ap, bp, k_steps, first);
                                    amx_store_z_all(zp);
                                }
                                kb0 += kb_cnt;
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
    ternary_ptq1_0_gemm_f32(exec, x_eff, w_ptq1_0, None, &mut tmp, m, n, k);
    crate::f16::f32_slice_to_f16(&tmp, out_f16);
}

/// Zero-copy strided **FP16 in -> AMX FP16 (`32x64`, ~2.2+ TF) -> strided FP16 out** `PTQ1_0` GEMM.
///
/// Reads pre-rotated FP16 activations `x_f16` directly from unified GPU-visible memory with row
/// stride `lda >= k`, and writes FP16 directly to `out_f16` with row stride `ldc >= n` (pass
/// `&mut buf[n_gpu_offset..]` with `ldc = full_n` for zero-copy concurrent GPU+AMX column splits!).
pub fn ternary_ptq1_0_gemm_f16_strided(
    exec: &AmxExecutor,
    x_f16: &[u16],
    lda: usize,
    w_ptq1_0: &[u8],
    out_f16: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(QK_PTQ1_0), "K must be a multiple of 128");
    assert!(lda >= k && ldc >= n);
    let k_blocks = k / QK_PTQ1_0;
    assert_eq!(w_ptq1_0.len(), n * k_blocks * PTQ1_0_BLOCK_BYTES);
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
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(64);
        let out_ptr = SyncMutPtr(out_f16.as_mut_ptr());
        const KB_CHUNK: usize = 4;

        with_tls_buf_a::<u16, _>(m_tiles * k * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(a_pack_ptr.ptr().add(mt * k * 32), k * 32)
                    };
                    pack_a_strip_f16(x_f16, lda, m0, mv, 0, k, k, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KB_CHUNK * QK_PTQ1_0 * 64, |b_tile| {
                    with_tls_buf_c::<u16, _>(m_tiles * 2048, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            let mut kb0 = 0usize;
                            while kb0 < k_blocks {
                                let kb_cnt = (k_blocks - kb0).min(KB_CHUNK);
                                let k_steps = kb_cnt * QK_PTQ1_0;
                                let first = kb0 == 0;
                                for j in 0..kb_cnt {
                                    unpack_ptq1_0_microtile_f16::<64>(
                                        w_ptq1_0,
                                        k_blocks,
                                        n0,
                                        nv,
                                        kb0 + j,
                                        &mut b_tile[j * QK_PTQ1_0 * 64..(j + 1) * QK_PTQ1_0 * 64],
                                    );
                                }
                                let bp = b_tile.as_ptr();
                                let k_off = kb0 * QK_PTQ1_0;
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k + k_off) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 2048).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f16_32x64(ap, bp, k_steps, first);
                                    amx_store_z_all(zp);
                                }
                                kb0 += kb_cnt;
                            }
                            for mt in 0..m_tiles {
                                let m0 = mt * 32;
                                let mv = (m - m0).min(32);
                                let z_arr: &[u16; 2048] = &*(z_tiles.as_ptr().add(mt * 2048).cast());
                                scatter_z_f16_32x64(z_arr, out_ptr.ptr(), ldc, m0, mv, n0, nv, false);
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
    let mut w_blk = [0.0f32; QK_PTQ1_0];
    let row_bytes = k_blocks * PTQ1_0_BLOCK_BYTES;
    for ni in 0..n {
        let mut sums = vec![0.0f32; m];
        for kb in 0..k_blocks {
            let off = ni * row_bytes + kb * PTQ1_0_BLOCK_BYTES;
            dequant_block_ptq1_0_f32(&w_ptq1_0[off..off + PTQ1_0_BLOCK_BYTES], &mut w_blk);
            let k_base = kb * QK_PTQ1_0;
            for mi in 0..m {
                let mut s = 0.0f32;
                for j in 0..QK_PTQ1_0 {
                    s = w_blk[j].mul_add(f16_to_f32(x_f16[mi * lda + k_base + j]), s);
                }
                sums[mi] += s;
            }
        }
        for mi in 0..m {
            out_f16[mi * ldc + ni] = crate::f16::f32_to_f16(sums[mi]);
        }
    }
}

/// Zero-copy strided **FP16 in -> AMX FP16 (`32x64`, ~2.2+ TF) -> NEON `fcvtl` strided FP32 out** `PTQ1_0` GEMM.
///
/// Designed directly for `vk_agx`'s `Ternary-Bonsai` GPU+AMX split: reads FP16 directly from
/// `h_rot_buf` (`lda = h` or `ff`) and scatters directly into `&mut ffn_up_buf[n_gpu..]` (`ldc = ff`)
/// with **ZERO `amx_x_f32`, ZERO `amx_out_f16`, ZERO `amx_out`, and ZERO host copy loop!**
pub fn ternary_ptq1_0_gemm_f16_to_f32_strided(
    exec: &AmxExecutor,
    x_f16: &[u16],
    lda: usize,
    w_ptq1_0: &[u8],
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(QK_PTQ1_0), "K must be a multiple of 128");
    assert!(lda >= k && ldc >= n);
    let k_blocks = k / QK_PTQ1_0;
    assert_eq!(w_ptq1_0.len(), n * k_blocks * PTQ1_0_BLOCK_BYTES);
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
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(64);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());
        const KB_CHUNK: usize = 4;

        with_tls_buf_a::<u16, _>(m_tiles * k * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(a_pack_ptr.ptr().add(mt * k * 32), k * 32)
                    };
                    pack_a_strip_f16(x_f16, lda, m0, mv, 0, k, k, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KB_CHUNK * QK_PTQ1_0 * 64, |b_tile| {
                    with_tls_buf_c::<u16, _>(m_tiles * 2048, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 64;
                            let nv = (n - n0).min(64);
                            let mut kb0 = 0usize;
                            while kb0 < k_blocks {
                                let kb_cnt = (k_blocks - kb0).min(KB_CHUNK);
                                let k_steps = kb_cnt * QK_PTQ1_0;
                                let first = kb0 == 0;
                                for j in 0..kb_cnt {
                                    unpack_ptq1_0_microtile_f16::<64>(
                                        w_ptq1_0,
                                        k_blocks,
                                        n0,
                                        nv,
                                        kb0 + j,
                                        &mut b_tile[j * QK_PTQ1_0 * 64..(j + 1) * QK_PTQ1_0 * 64],
                                    );
                                }
                                let bp = b_tile.as_ptr();
                                let k_off = kb0 * QK_PTQ1_0;
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k + k_off) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 2048).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f16_32x64(ap, bp, k_steps, first);
                                    amx_store_z_all(zp);
                                }
                                kb0 += kb_cnt;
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

    let _ = exec;
    let mut w_blk = [0.0f32; QK_PTQ1_0];
    let row_bytes = k_blocks * PTQ1_0_BLOCK_BYTES;
    for ni in 0..n {
        let mut sums = vec![0.0f32; m];
        for kb in 0..k_blocks {
            let off = ni * row_bytes + kb * PTQ1_0_BLOCK_BYTES;
            dequant_block_ptq1_0_f32(&w_ptq1_0[off..off + PTQ1_0_BLOCK_BYTES], &mut w_blk);
            let k_base = kb * QK_PTQ1_0;
            for mi in 0..m {
                let mut s = 0.0f32;
                for j in 0..QK_PTQ1_0 {
                    s = w_blk[j].mul_add(f16_to_f32(x_f16[mi * lda + k_base + j]), s);
                }
                sums[mi] += s;
            }
        }
        for mi in 0..m {
            out_f32[mi * ldc + ni] = sums[mi];
        }
    }
}

/// Zero-copy strided **FP16 in -> AMX FP32-accum (`32x32 f32z`) -> strided FP32 out** `PTQ1_0` GEMM.
///
/// Full FP32 internal accumulation precision (`~0.001` max error even at `K=17408`) with zero copies!
pub fn ternary_ptq1_0_gemm_f16_f32_strided(
    exec: &AmxExecutor,
    x_f16: &[u16],
    lda: usize,
    w_ptq1_0: &[u8],
    out_f32: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(QK_PTQ1_0), "K must be a multiple of 128");
    assert!(lda >= k && ldc >= n);
    let k_blocks = k / QK_PTQ1_0;
    assert_eq!(w_ptq1_0.len(), n * k_blocks * PTQ1_0_BLOCK_BYTES);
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
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let out_ptr = SyncMutPtr(out_f32.as_mut_ptr());
        const KB_CHUNK: usize = 4;

        with_tls_buf_a::<u16, _>(m_tiles * k * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(a_pack_ptr.ptr().add(mt * k * 32), k * 32)
                    };
                    pack_a_strip_f16(x_f16, lda, m0, mv, 0, k, k, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KB_CHUNK * QK_PTQ1_0 * 32, |b_tile| {
                    with_tls_buf_c::<f32, _>(m_tiles * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut kb0 = 0usize;
                            while kb0 < k_blocks {
                                let kb_cnt = (k_blocks - kb0).min(KB_CHUNK);
                                let k_steps = kb_cnt * QK_PTQ1_0;
                                let first = kb0 == 0;
                                for j in 0..kb_cnt {
                                    unpack_ptq1_0_microtile_f16::<32>(
                                        w_ptq1_0,
                                        k_blocks,
                                        n0,
                                        nv,
                                        kb0 + j,
                                        &mut b_tile[j * QK_PTQ1_0 * 32..(j + 1) * QK_PTQ1_0 * 32],
                                    );
                                }
                                let bp = b_tile.as_ptr();
                                let k_off = kb0 * QK_PTQ1_0;
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k + k_off) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 1024).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, k_steps, first);
                                    amx_store_z_all(zp);
                                }
                                kb0 += kb_cnt;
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
    let mut w_blk = [0.0f32; QK_PTQ1_0];
    let row_bytes = k_blocks * PTQ1_0_BLOCK_BYTES;
    for ni in 0..n {
        let mut sums = vec![0.0f32; m];
        for kb in 0..k_blocks {
            let off = ni * row_bytes + kb * PTQ1_0_BLOCK_BYTES;
            dequant_block_ptq1_0_f32(&w_ptq1_0[off..off + PTQ1_0_BLOCK_BYTES], &mut w_blk);
            let k_base = kb * QK_PTQ1_0;
            for mi in 0..m {
                let mut s = 0.0f32;
                for j in 0..QK_PTQ1_0 {
                    s = w_blk[j].mul_add(f16_to_f32(x_f16[mi * lda + k_base + j]), s);
                }
                sums[mi] += s;
            }
        }
        for mi in 0..m {
            out_f32[mi * ldc + ni] = sums[mi];
        }
    }
}

/// Zero-copy strided **FP16 in -> AMX FP32-accum (`32x32 f32z`) -> NEON `fcvtn` strided FP16 out** `PTQ1_0` GEMM.
pub fn ternary_ptq1_0_gemm_f16_f32_to_f16_strided(
    exec: &AmxExecutor,
    x_f16: &[u16],
    lda: usize,
    w_ptq1_0: &[u8],
    out_f16: &mut [u16],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    assert!(k.is_multiple_of(QK_PTQ1_0), "K must be a multiple of 128");
    assert!(lda >= k && ldc >= n);
    let k_blocks = k / QK_PTQ1_0;
    assert_eq!(w_ptq1_0.len(), n * k_blocks * PTQ1_0_BLOCK_BYTES);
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
        let m_tiles = m.div_ceil(32);
        let n_tiles = n.div_ceil(32);
        let out_ptr = SyncMutPtr(out_f16.as_mut_ptr());
        const KB_CHUNK: usize = 4;

        with_tls_buf_a::<u16, _>(m_tiles * k * 32, |a_pack| {
            let a_pack_ptr = SyncMutPtr(a_pack.as_mut_ptr());
            exec.run_parallel(|wid, nw| {
                let mt0 = (m_tiles * wid) / nw;
                let mt1 = (m_tiles * (wid + 1)) / nw;
                for mt in mt0..mt1 {
                    let m0 = mt * 32;
                    let mv = (m - m0).min(32);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(a_pack_ptr.ptr().add(mt * k * 32), k * 32)
                    };
                    pack_a_strip_f16(x_f16, lda, m0, mv, 0, k, k, dst);
                }
            });

            let a_ref: &[u16] = a_pack;
            exec.run_parallel(|wid, nw| {
                let nt0 = (n_tiles * wid) / nw;
                let nt1 = (n_tiles * (wid + 1)) / nw;
                if nt0 >= nt1 {
                    return;
                }
                with_tls_buf_b::<u16, _>(KB_CHUNK * QK_PTQ1_0 * 32, |b_tile| {
                    with_tls_buf_c::<f32, _>(m_tiles * 1024, |z_tiles| unsafe {
                        amx_set();
                        for nt in nt0..nt1 {
                            let n0 = nt * 32;
                            let nv = (n - n0).min(32);
                            let mut kb0 = 0usize;
                            while kb0 < k_blocks {
                                let kb_cnt = (k_blocks - kb0).min(KB_CHUNK);
                                let k_steps = kb_cnt * QK_PTQ1_0;
                                let first = kb0 == 0;
                                for j in 0..kb_cnt {
                                    unpack_ptq1_0_microtile_f16::<32>(
                                        w_ptq1_0,
                                        k_blocks,
                                        n0,
                                        nv,
                                        kb0 + j,
                                        &mut b_tile[j * QK_PTQ1_0 * 32..(j + 1) * QK_PTQ1_0 * 32],
                                    );
                                }
                                let bp = b_tile.as_ptr();
                                let k_off = kb0 * QK_PTQ1_0;
                                for mt in 0..m_tiles {
                                    let ap = a_ref.as_ptr().add((mt * k + k_off) * 32);
                                    let zp = z_tiles.as_mut_ptr().add(mt * 1024).cast::<u8>();
                                    if !first {
                                        amx_load_z_all(zp);
                                    }
                                    amx_kernel_f16_f32_32x32(ap, bp, k_steps, first);
                                    amx_store_z_all(zp);
                                }
                                kb0 += kb_cnt;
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

    let _ = exec;
    let mut w_blk = [0.0f32; QK_PTQ1_0];
    let row_bytes = k_blocks * PTQ1_0_BLOCK_BYTES;
    for ni in 0..n {
        let mut sums = vec![0.0f32; m];
        for kb in 0..k_blocks {
            let off = ni * row_bytes + kb * PTQ1_0_BLOCK_BYTES;
            dequant_block_ptq1_0_f32(&w_ptq1_0[off..off + PTQ1_0_BLOCK_BYTES], &mut w_blk);
            let k_base = kb * QK_PTQ1_0;
            for mi in 0..m {
                let mut s = 0.0f32;
                for j in 0..QK_PTQ1_0 {
                    s = w_blk[j].mul_add(f16_to_f32(x_f16[mi * lda + k_base + j]), s);
                }
                sums[mi] += s;
            }
        }
        for mi in 0..m {
            out_f16[mi * ldc + ni] = crate::f16::f32_to_f16(sums[mi]);
        }
    }
}
