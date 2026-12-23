#![allow(clippy::too_many_arguments)]

//! `nemochonk-amx-m1`: Production dual-P-cluster Apple Silicon AMX (`corsix/amx` `.word`)
//! hybrid CPU+AMX GEMM and fused quantized micro-tile unpackers for Omarchy Mac Linux.
//!
//! ## Architecture Overview
//! On Apple M1 Pro (`G13S C0`), each Firestorm P-cluster shares one AMX matrix coprocessor
//! (`cpu2` for P-cluster 0, `cpu6` for P-cluster 1), delivering **`5.51 TF FP16`**,
//! **`2.90 TF FP16->FP32`**, and **`2.82 TF FP32`** with **0% DRAM bus contention** alongside
//! 177.6 GB/s Borealis Vulkan GPU streaming.
//!
//! This crate exposes:
//! - [`AmxExecutor`]: Persistent P-cluster pinned thread pool (auto-detects `[2, 6]` on M1 Pro).
//! - [`gemm_f16_f16`], [`gemm_nt_f16_f16`], [`gemm_f16_f16_packed`]: Tiled `32x64` FP16->FP16 GEMM.
//! - [`gemm_f16_f32`], [`gemm_nt_f16_f32`], [`gemm_f16_f32_packed`]: Tiled `32x32` FP16->FP32 GEMM.
//! - [`gemm_f32_f32`], [`gemm_nt_f32_f32`]: Tiled `32x32` FP32->FP32 GEMM.
//! - [`ternary_ptq1_0_gemm_f32`], [`ternary_ptq1_0_gemm_f16`]: Fused `GGML_TYPE_PTQ1_0` + `prism.hadamard` `H_1024` -> AMX.
//! - [`nvfp4_gemm_f32`], [`nvfp4_gemm_f16`]: Fused `NVFP4 (E2M1 + E4M3FN + alpha)` -> AMX.

pub mod f16;
pub mod gemm;
pub mod hadamard;
pub mod lamq;
pub mod nvfp4;
pub mod pool;
pub mod raw;
pub mod ternary;

pub use f16::{f16_slice_to_f32, f16_to_f32, f32_slice_to_f16, f32_to_f16};
pub use gemm::{
    gemm_f16_f16, gemm_f16_f16_packed, gemm_f16_f16_strided, gemm_f16_f32, gemm_f16_f32_packed,
    gemm_f16_f32_strided, gemm_f16_f32_to_f16_strided, gemm_f32_f32, gemm_nt_f16_f16,
    gemm_nt_f16_f32, gemm_nt_f32_f32, PackedB16x32, PackedB16x64,
};
pub use hadamard::{
    fwht_1024_inplace, gdn_v_perm_tiled_to_grouped, hadamard_forward_1024, hadamard_inverse_1024,
    HADAMARD_BLOCK, HADAMARD_INV_SQRT_1024,
};
pub use lamq::{
    decode_rtr_row_f32, lamq_lm_gemm_f32_to_f32_strided, lamq_rtr_gemm_f16_f32_strided,
    lamq_rtr_gemm_f16_f32_to_f16_strided, lamq_rtr_gemm_f16_strided,
    lamq_rtr_gemm_f16_to_f32_strided, lamq_rtr_tiled32_gemm_f32_to_f32_strided,
    lamq_rtr_tiled32_moe_batch_f32, unpack_lm_microtile_f16_64, unpack_rtr_microtile_f16,
    unpack_rtr_tiled32_microtile_f16_64, MoeAmxTile, RtrFormat, RtrSpec,
};
pub use nvfp4::{
    nvfp4_gemm_f16, nvfp4_gemm_f16_f32_strided, nvfp4_gemm_f16_f32_to_f16_strided, nvfp4_gemm_f32,
    unpack_nvfp4_microtile_f16, E2M1_TO_F32, E4M3_TO_F32, NVFP4_F16_LUT,
};
pub use pool::{detect_p_cluster_cpus, pin_current_thread, AmxExecutor};
pub use raw::{is_amx_available, AlignedBuf};
pub use ternary::{
    dequant_block_ptq1_0_f32, encode_5_trits, pack_block_ptq1_0,
    ternary_pq2_tiled16_gemm_f16_to_f32_strided, ternary_ptq1_0_gemm_f16,
    ternary_ptq1_0_gemm_f16_f32_strided, ternary_ptq1_0_gemm_f16_f32_to_f16_strided,
    ternary_ptq1_0_gemm_f16_strided, ternary_ptq1_0_gemm_f16_to_f32_strided,
    ternary_ptq1_0_gemm_f32, unpack_ptq1_0_microtile_f16, DIGIT5_LUT, PTQ1_0_BLOCK_BYTES,
    QK_PTQ1_0,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as i32) - (1 << 23);
        (bits as f32) / (1u32 << 23) as f32
    }

    #[test]
    fn test_f16_roundtrip() {
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, -6.0, 0.03125, 123.5, 65504.0, 6.1035156e-5];
        for &v in &vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-6, "v={v} back={back}");
        }
    }

    #[test]
    fn test_hadamard_involution_and_signs() {
        let k = 2048;
        let mut rng = 0x1234_5678u64;
        let x: Vec<f32> = (0..k).map(|_| lcg(&mut rng)).collect();
        let signs: Vec<i32> = (0..k).map(|i| if (i * 7 + 3) % 2 == 0 { 1 } else { -1 }).collect();
        let mut rot = vec![0.0f32; k];
        let mut back = vec![0.0f32; k];

        hadamard_forward_1024(&x, &signs, &mut rot);
        hadamard_inverse_1024(&rot, &signs, &mut back);
        for i in 0..k {
            assert!((x[i] - back[i]).abs() < 1e-5, "mismatch at {i}: {} vs {}", x[i], back[i]);
        }
    }

    #[test]
    fn test_gemm_f16_f32_and_f16_f16_non_multiple_dims() {
        let exec = AmxExecutor::new_p_clusters();
        let (m, n, k) = (73, 137, 261);
        let mut rng = 42u64;
        let a: Vec<u16> = (0..m * k).map(|_| f32_to_f16(lcg(&mut rng) * 0.25)).collect();
        let b: Vec<u16> = (0..k * n).map(|_| f32_to_f16(lcg(&mut rng) * 0.25)).collect();
        let mut bt = vec![0u16; n * k];
        for r in 0..k {
            for c in 0..n {
                bt[c * k + r] = b[r * n + c];
            }
        }

        // Exact FP32 reference
        let mut c_ref = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += f16_to_f32(a[mi * k + ki]) * f16_to_f32(b[ki * n + ni]);
                }
                c_ref[mi * n + ni] = acc;
            }
        }

        // 1. FP16->FP32 NN, NT, and Packed
        let mut c_nn = vec![0.0f32; m * n];
        let mut c_nt = vec![0.0f32; m * n];
        let mut c_pk = vec![0.0f32; m * n];
        gemm_f16_f32(&exec, &a, &b, &mut c_nn, m, n, k);
        gemm_nt_f16_f32(&exec, &a, &bt, &mut c_nt, m, n, k);
        let pb32 = PackedB16x32::from_nt(&bt, n, k);
        gemm_f16_f32_packed(&exec, &a, &pb32, &mut c_pk, m);
        for i in 0..m * n {
            assert!((c_nn[i] - c_ref[i]).abs() < 1e-3, "f16->f32 NN err at {i}: {} vs {}", c_nn[i], c_ref[i]);
            assert!((c_nt[i] - c_ref[i]).abs() < 1e-3, "f16->f32 NT err at {i}: {} vs {}", c_nt[i], c_ref[i]);
            assert!((c_pk[i] - c_ref[i]).abs() < 1e-3, "f16->f32 PK err at {i}: {} vs {}", c_pk[i], c_ref[i]);
        }

        // 2. FP16->FP16 NN, NT, and Packed
        let mut h_nn = vec![0u16; m * n];
        let mut h_nt = vec![0u16; m * n];
        let mut h_pk = vec![0u16; m * n];
        gemm_f16_f16(&exec, &a, &b, &mut h_nn, m, n, k);
        gemm_nt_f16_f16(&exec, &a, &bt, &mut h_nt, m, n, k);
        let pb64 = PackedB16x64::from_nn(&b, k, n);
        gemm_f16_f16_packed(&exec, &a, &pb64, &mut h_pk, m);
        for i in 0..m * n {
            let e_nn = (f16_to_f32(h_nn[i]) - c_ref[i]).abs();
            let e_nt = (f16_to_f32(h_nt[i]) - c_ref[i]).abs();
            let e_pk = (f16_to_f32(h_pk[i]) - c_ref[i]).abs();
            assert!(e_nn < 2e-2, "f16->f16 NN err at {i}: {} vs {}", f16_to_f32(h_nn[i]), c_ref[i]);
            assert!(e_nt < 2e-2, "f16->f16 NT err at {i}: {} vs {}", f16_to_f32(h_nt[i]), c_ref[i]);
            assert!(e_pk < 2e-2, "f16->f16 PK err at {i}: {} vs {}", f16_to_f32(h_pk[i]), c_ref[i]);
        }
    }

    #[test]
    fn test_gemm_f32_f32_non_multiple_dims() {
        let exec = AmxExecutor::new_p_clusters();
        let (m, n, k) = (67, 99, 131);
        let mut rng = 99u64;
        let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut rng)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut rng)).collect();
        let mut bt = vec![0.0f32; n * k];
        for r in 0..k {
            for c in 0..n {
                bt[c * k + r] = b[r * n + c];
            }
        }
        let mut c_nn = vec![0.0f32; m * n];
        let mut c_nt = vec![0.0f32; m * n];
        gemm_f32_f32(&exec, &a, &b, &mut c_nn, m, n, k);
        gemm_nt_f32_f32(&exec, &a, &bt, &mut c_nt, m, n, k);

        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc = a[mi * k + ki].mul_add(b[ki * n + ni], acc);
                }
                assert!((c_nn[mi * n + ni] - acc).abs() < 1e-4);
                assert!((c_nt[mi * n + ni] - acc).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn test_ternary_ptq1_0_hadamard_gemm_parity() {
        let exec = AmxExecutor::new_p_clusters();
        let (m, n, k) = (48, 70, 1024);
        let k_blocks = k / QK_PTQ1_0;
        let mut rng = 0xBEEFu64;
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut rng) * 0.5).collect();
        let signs: Vec<i32> = (0..k).map(|i| if (i % 3) == 0 { -1 } else { 1 }).collect();

        // Pack random PTQ1_0 weights and build FP32 reference matrix simultaneously
        let mut w_raw = vec![0u8; n * k_blocks * PTQ1_0_BLOCK_BYTES];
        let mut w_ref = vec![0.0f32; n * k];
        for ni in 0..n {
            for kb in 0..k_blocks {
                let mut trits = [0i8; QK_PTQ1_0];
                for t in &mut trits {
                    let r = ((lcg(&mut rng) + 1.0) * 1.5) as i32;
                    *t = (r.clamp(0, 2) - 1) as i8;
                }
                let d_f16 = f32_to_f16(0.015 + 0.01 * (kb as f32));
                let off = (ni * k_blocks + kb) * PTQ1_0_BLOCK_BYTES;
                let mut blk = [0u8; PTQ1_0_BLOCK_BYTES];
                pack_block_ptq1_0(&trits, d_f16, &mut blk);
                w_raw[off..off + PTQ1_0_BLOCK_BYTES].copy_from_slice(&blk);

                let mut dq = [0.0f32; QK_PTQ1_0];
                dequant_block_ptq1_0_f32(&blk, &mut dq);
                w_ref[ni * k + kb * QK_PTQ1_0..ni * k + (kb + 1) * QK_PTQ1_0].copy_from_slice(&dq);
            }
        }

        // Exact reference: y = H_1024(signs * x) @ w_ref^T
        let mut x_rot = vec![0.0f32; m * k];
        for mi in 0..m {
            hadamard_forward_1024(&x[mi * k..(mi + 1) * k], &signs, &mut x_rot[mi * k..(mi + 1) * k]);
        }
        let mut y_ref = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut s = 0.0f32;
                for ki in 0..k {
                    s += x_rot[mi * k + ki] * w_ref[ni * k + ki];
                }
                y_ref[mi * n + ni] = s;
            }
        }

        let mut y_f32 = vec![0.0f32; m * n];
        ternary_ptq1_0_gemm_f32(&exec, &x, &w_raw, Some(&signs), &mut y_f32, m, n, k);
        let mut y_f16 = vec![0u16; m * n];
        ternary_ptq1_0_gemm_f16(&exec, &x, &w_raw, Some(&signs), &mut y_f16, m, n, k);

        let mut max_err_f32 = 0.0f32;
        let mut max_err_f16 = 0.0f32;
        for i in 0..m * n {
            max_err_f32 = max_err_f32.max((y_f32[i] - y_ref[i]).abs());
            max_err_f16 = max_err_f16.max((f16_to_f32(y_f16[i]) - y_ref[i]).abs());
        }
        assert!(max_err_f32 < 2e-3, "ternary f32 max_err={max_err_f32}");
        assert!(max_err_f16 < 1.5e-2, "ternary f16 max_err={max_err_f16}");
    }

    #[test]
    fn test_nvfp4_gemm_parity() {
        let exec = AmxExecutor::new_p_clusters();
        let (m, n, k) = (45, 77, 512);
        let mut rng = 0xCAFEu64;
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut rng) * 0.25).collect();
        let w_codes: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        // Choose valid finite positive/negative E4M3FN scales in reasonable range [0.0625..2.0]
        let valid_scales: [u8; 8] = [0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0xA8, 0xB8];
        let w_scales: Vec<u8> = (0..n * (k / 16))
            .map(|i| valid_scales[i % valid_scales.len()])
            .collect();
        let alpha = 0.375f32;

        // Exact FP32 reference
        let e4m3 = &*E4M3_TO_F32;
        let mut y_ref = vec![0.0f32; m * n];
        for ni in 0..n {
            for mi in 0..m {
                let mut sum = 0.0f32;
                for g in 0..k / 16 {
                    let s = e4m3[w_scales[ni * (k / 16) + g] as usize];
                    let mut gs = 0.0f32;
                    for j in 0..8 {
                        let b = w_codes[ni * (k / 2) + g * 8 + j];
                        gs += E2M1_TO_F32[(b & 0x0F) as usize] * x[mi * k + g * 16 + 2 * j];
                        gs += E2M1_TO_F32[(b >> 4) as usize] * x[mi * k + g * 16 + 2 * j + 1];
                    }
                    sum += gs * s;
                }
                y_ref[mi * n + ni] = sum * alpha;
            }
        }

        let mut y_f32 = vec![0.0f32; m * n];
        nvfp4_gemm_f32(&exec, &x, &w_codes, &w_scales, alpha, &mut y_f32, m, n, k);
        let mut y_f16 = vec![0u16; m * n];
        nvfp4_gemm_f16(&exec, &x, &w_codes, &w_scales, alpha, &mut y_f16, m, n, k);

        let mut max_err_f32 = 0.0f32;
        let mut max_err_f16 = 0.0f32;
        for i in 0..m * n {
            max_err_f32 = max_err_f32.max((y_f32[i] - y_ref[i]).abs());
            max_err_f16 = max_err_f16.max((f16_to_f32(y_f16[i]) - y_ref[i]).abs());
        }
        assert!(max_err_f32 < 2e-2, "nvfp4 f32 max_err={max_err_f32}");
        assert!(max_err_f16 < 5e-2, "nvfp4 f16 max_err={max_err_f16}");
    }

    #[test]
    fn test_strided_zero_copy_gemm_and_ternary_and_nvfp4() {
        let exec = AmxExecutor::new_p_clusters();
        let (m, n, k) = (41, 75, 256);
        let lda = k + 37;
        let ldc = n + 53;
        let col_off = 19usize; // simulates GPU owning [0..19], AMX owning [19..19+n]

        let mut rng = 0x55AAu64;
        let mut x_strided = vec![f32_to_f16(99.0); m * lda];
        let mut x_dense_f16 = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let h = f32_to_f16(lcg(&mut rng) * 0.25);
                x_strided[r * lda + c] = h;
                x_dense_f16[r * k + c] = h;
            }
        }

        // 1. Dense strided FP16->FP16, FP16->FP32, FP16->FP32->FP16 (verify canary untouched!)
        let ldb = k + 17;
        let mut bt_strided = vec![f32_to_f16(-77.0); n * ldb];
        let mut bt_dense = vec![0u16; n * k];
        for r in 0..n {
            for c in 0..k {
                let h = f32_to_f16(lcg(&mut rng) * 0.25);
                bt_strided[r * ldb + c] = h;
                bt_dense[r * k + c] = h;
            }
        }
        let mut c_ref = vec![0.0f32; m * n];
        gemm_nt_f16_f32(&exec, &x_dense_f16, &bt_dense, &mut c_ref, m, n, k);

        let canary_f16 = f32_to_f16(-13.5);
        let canary_f32 = -13.5f32;
        let mut c_f16 = vec![canary_f16; m * ldc];
        let mut c_f32 = vec![canary_f32; m * ldc];
        let mut c_f32_to_f16 = vec![canary_f16; m * ldc];
        gemm_f16_f16_strided(
            &exec, &x_strided, lda, &bt_strided, ldb, true, &mut c_f16[col_off..], ldc, m, n, k,
        );
        gemm_f16_f32_strided(
            &exec, &x_strided, lda, &bt_strided, ldb, true, &mut c_f32[col_off..], ldc, m, n, k,
        );
        gemm_f16_f32_to_f16_strided(
            &exec,
            &x_strided,
            lda,
            &bt_strided,
            ldb,
            true,
            &mut c_f32_to_f16[col_off..],
            ldc,
            m,
            n,
            k,
        );
        for r in 0..m {
            for c in 0..ldc {
                if c < col_off || c >= col_off + n {
                    assert_eq!(c_f16[r * ldc + c], canary_f16);
                    assert_eq!(c_f32[r * ldc + c], canary_f32);
                    assert_eq!(c_f32_to_f16[r * ldc + c], canary_f16);
                } else {
                    let ref_v = c_ref[r * n + (c - col_off)];
                    assert!((c_f32[r * ldc + c] - ref_v).abs() < 1e-3);
                    assert!((f16_to_f32(c_f32_to_f16[r * ldc + c]) - ref_v).abs() < 3e-3);
                    assert!((f16_to_f32(c_f16[r * ldc + c]) - ref_v).abs() < 1.5e-2);
                }
            }
        }

        // 2. Strided Ternary PTQ1_0 (all 4 zero-copy strided entrypoints!)
        let k_blocks = k / QK_PTQ1_0;
        let mut w_raw = vec![0u8; n * k_blocks * PTQ1_0_BLOCK_BYTES];
        let mut w_ref = vec![0.0f32; n * k];
        for ni in 0..n {
            for kb in 0..k_blocks {
                let mut trits = [0i8; QK_PTQ1_0];
                for t in &mut trits {
                    *t = ((((lcg(&mut rng) + 1.0) * 1.5) as i32).clamp(0, 2) - 1) as i8;
                }
                let mut blk = [0u8; PTQ1_0_BLOCK_BYTES];
                pack_block_ptq1_0(&trits, f32_to_f16(0.02), &mut blk);
                let off = (ni * k_blocks + kb) * PTQ1_0_BLOCK_BYTES;
                w_raw[off..off + PTQ1_0_BLOCK_BYTES].copy_from_slice(&blk);
                let mut dq = [0.0f32; QK_PTQ1_0];
                dequant_block_ptq1_0_f32(&blk, &mut dq);
                w_ref[ni * k + kb * QK_PTQ1_0..ni * k + (kb + 1) * QK_PTQ1_0].copy_from_slice(&dq);
            }
        }
        let mut t_ref = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0.0f32;
                for ki in 0..k {
                    s += f16_to_f32(x_dense_f16[r * k + ki]) * w_ref[c * k + ki];
                }
                t_ref[r * n + c] = s;
            }
        }
        let mut t_f16 = vec![canary_f16; m * ldc];
        let mut t_f16_to_f32 = vec![canary_f32; m * ldc];
        let mut t_f32 = vec![canary_f32; m * ldc];
        let mut t_f32_to_f16 = vec![canary_f16; m * ldc];
        ternary_ptq1_0_gemm_f16_strided(
            &exec, &x_strided, lda, &w_raw, &mut t_f16[col_off..], ldc, m, n, k,
        );
        ternary_ptq1_0_gemm_f16_to_f32_strided(
            &exec, &x_strided, lda, &w_raw, &mut t_f16_to_f32[col_off..], ldc, m, n, k,
        );
        ternary_ptq1_0_gemm_f16_f32_strided(
            &exec, &x_strided, lda, &w_raw, &mut t_f32[col_off..], ldc, m, n, k,
        );
        ternary_ptq1_0_gemm_f16_f32_to_f16_strided(
            &exec, &x_strided, lda, &w_raw, &mut t_f32_to_f16[col_off..], ldc, m, n, k,
        );
        for r in 0..m {
            for c in 0..ldc {
                if c < col_off || c >= col_off + n {
                    assert_eq!(t_f16[r * ldc + c], canary_f16);
                    assert_eq!(t_f16_to_f32[r * ldc + c], canary_f32);
                    assert_eq!(t_f32[r * ldc + c], canary_f32);
                    assert_eq!(t_f32_to_f16[r * ldc + c], canary_f16);
                } else {
                    let ref_v = t_ref[r * n + (c - col_off)];
                    assert!((t_f32[r * ldc + c] - ref_v).abs() < 1e-3);
                    assert!((f16_to_f32(t_f32_to_f16[r * ldc + c]) - ref_v).abs() < 3e-3);
                    assert!((t_f16_to_f32[r * ldc + c] - ref_v).abs() < 5e-3);
                    assert!((f16_to_f32(t_f16[r * ldc + c]) - ref_v).abs() < 5e-3);
                }
            }
        }

        // 3. Strided NVFP4
        let w_codes: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let w_scales = vec![0x30u8; n * (k / 16)]; // 0.5
        let mut x_dense_f32 = vec![0.0f32; m * k];
        f16_slice_to_f32(&x_dense_f16, &mut x_dense_f32);
        let mut nv_ref = vec![0.0f32; m * n];
        nvfp4_gemm_f32(&exec, &x_dense_f32, &w_codes, &w_scales, 0.5, &mut nv_ref, m, n, k);
        let mut nv_s32 = vec![canary_f32; m * ldc];
        let mut nv_s16 = vec![canary_f16; m * ldc];
        nvfp4_gemm_f16_f32_strided(
            &exec, &x_strided, lda, &w_codes, &w_scales, 0.5, &mut nv_s32[col_off..], ldc, m, n, k,
        );
        nvfp4_gemm_f16_f32_to_f16_strided(
            &exec, &x_strided, lda, &w_codes, &w_scales, 0.5, &mut nv_s16[col_off..], ldc, m, n, k,
        );
        for r in 0..m {
            for c in 0..ldc {
                if c < col_off || c >= col_off + n {
                    assert_eq!(nv_s32[r * ldc + c], canary_f32);
                    assert_eq!(nv_s16[r * ldc + c], canary_f16);
                } else {
                    let ref_v = nv_ref[r * n + (c - col_off)];
                    assert!((nv_s32[r * ldc + c] - ref_v).abs() < 2e-3);
                    assert!((f16_to_f32(nv_s16[r * ldc + c]) - ref_v).abs() < 5e-3);
                }
            }
        }
    }

    #[test]
    fn test_lamq_rtr_all_formats_parity() {
        let exec = AmxExecutor::new_p_clusters();
        let (m, n, k) = (37, 69, 256);
        let lda = k + 13;
        let ldc = n + 21;
        let col_off = 7usize;

        let mut rng = 0x7711u64;
        let lut: Vec<f32> = (0..4096).map(|_| lcg(&mut rng) * 1.5).collect();
        let scales: Vec<u16> = (0..n).map(|i| f32_to_f16(0.05 + 0.002 * (i as f32))).collect();
        let mut x_strided = vec![f32_to_f16(0.0); m * lda];
        for r in 0..m {
            for c in 0..k {
                x_strided[r * lda + c] = f32_to_f16(lcg(&mut rng) * 0.25);
            }
        }

        let formats = [
            RtrFormat::Rtr1p5,
            RtrFormat::Rtr2,
            RtrFormat::Rtr2p25,
            RtrFormat::Rtr2p5,
            RtrFormat::Rtr2p75,
            RtrFormat::Rtr3,
            RtrFormat::Rtr3p5,
            RtrFormat::Rtr4,
        ];

        for fmt in formats {
            let wpr = fmt.words_per_row(k);
            let codes: Vec<u32> = (0..n * wpr)
                .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9)) ^ 0xA5A5_5A5A)
                .collect();

            // Exact reference using decode_rtr_row_f32
            let mut y_ref = vec![0.0f32; m * n];
            let mut w_row = vec![0.0f32; k];
            for ni in 0..n {
                decode_rtr_row_f32(
                    fmt,
                    &codes[ni * wpr..(ni + 1) * wpr],
                    scales[ni],
                    &lut,
                    k,
                    &mut w_row,
                );
                for mi in 0..m {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += f16_to_f32(x_strided[mi * lda + ki]) * w_row[ki];
                    }
                    y_ref[mi * n + ni] = acc;
                }
            }

            let canary32 = -99.0f32;
            let canary16 = f32_to_f16(-99.0);
            let mut y_f32 = vec![canary32; m * ldc];
            let mut y_f32_f16 = vec![canary16; m * ldc];
            let mut y_f16_f32 = vec![canary32; m * ldc];
            let mut y_f16 = vec![canary16; m * ldc];

            lamq_rtr_gemm_f16_f32_strided(
                &exec, fmt, &x_strided, lda, &codes, wpr, &scales, &lut, &mut y_f32[col_off..],
                ldc, m, n, k,
            );
            lamq_rtr_gemm_f16_f32_to_f16_strided(
                &exec, fmt, &x_strided, lda, &codes, wpr, &scales, &lut,
                &mut y_f32_f16[col_off..], ldc, m, n, k,
            );
            lamq_rtr_gemm_f16_to_f32_strided(
                &exec, fmt, &x_strided, lda, &codes, wpr, &scales, &lut,
                &mut y_f16_f32[col_off..], ldc, m, n, k,
            );
            lamq_rtr_gemm_f16_strided(
                &exec, fmt, &x_strided, lda, &codes, wpr, &scales, &lut, &mut y_f16[col_off..],
                ldc, m, n, k,
            );

            for r in 0..m {
                for c in 0..ldc {
                    if c < col_off || c >= col_off + n {
                        assert_eq!(y_f32[r * ldc + c], canary32);
                        assert_eq!(y_f32_f16[r * ldc + c], canary16);
                        assert_eq!(y_f16_f32[r * ldc + c], canary32);
                        assert_eq!(y_f16[r * ldc + c], canary16);
                    } else {
                        let ref_v = y_ref[r * n + (c - col_off)];
                        assert!(
                            (y_f32[r * ldc + c] - ref_v).abs() < 3e-3,
                            "{fmt:?} f32 err: {} vs {}",
                            y_f32[r * ldc + c],
                            ref_v
                        );
                        assert!(
                            (f16_to_f32(y_f32_f16[r * ldc + c]) - ref_v).abs() < 5e-3,
                            "{fmt:?} f32->f16 err"
                        );
                        assert!(
                            (y_f16_f32[r * ldc + c] - ref_v).abs() < 1.5e-2,
                            "{fmt:?} f16->f32 err"
                        );
                        assert!(
                            (f16_to_f32(y_f16[r * ldc + c]) - ref_v).abs() < 1.5e-2,
                            "{fmt:?} f16->f16 err"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_pq2_tiled16_and_lamq_tiled32_and_lm_parity() {
        let exec = AmxExecutor::new_p_clusters();
        let mut rng = 0x5150_CAFEu64;

        // 1. PQ2-Tiled16 parity (including multi-KC K=2560 > 2048!)
        let (m, n, k) = (48usize, 80usize, 2560usize);
        let n_tiles = n / 16;
        let v4_per_row = k / 64;
        let k_blocks = k / 128;
        let mut codes = vec![0u8; n_tiles * v4_per_row * 256];
        let mut scales = vec![0u16; n_tiles * k_blocks * 16];
        let mut w_ref = vec![0.0f32; n * k];
        for t16 in 0..n_tiles {
            for lane in 0..16 {
                let ni = t16 * 16 + lane;
                for ib in 0..k_blocks {
                    let d = f32_to_f16(0.02 + 0.01 * ((ib + lane) % 5) as f32);
                    scales[(t16 * k_blocks + ib) * 16 + lane] = d;
                    let df = f16_to_f32(d);
                    for half in 0..2 {
                        let v4i = ib * 2 + half;
                        let off = (t16 * v4_per_row + v4i) * 256 + lane * 16;
                        for j in 0..16 {
                            let mut byte = 0u8;
                            for q in 0..4 {
                                let trit = ((lcg(&mut rng) + 1.0) * 1.5) as i32;
                                let d2 = trit.clamp(0, 2) as u8;
                                byte |= d2 << (q * 2);
                                w_ref[ni * k + v4i * 64 + j * 4 + q] = (d2 as i32 - 1) as f32 * df;
                            }
                            codes[off + j] = byte;
                        }
                    }
                }
            }
        }
        let x_f16: Vec<u16> = (0..m * k).map(|_| f32_to_f16(lcg(&mut rng) * 0.25)).collect();
        let mut y_out = vec![0.0f32; m * n];
        ternary_pq2_tiled16_gemm_f16_to_f32_strided(
            &exec, &x_f16, k, &codes, &scales, &mut y_out, n, m, n, k,
        );
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += f16_to_f32(x_f16[mi * k + ki]) * w_ref[ni * k + ki];
                }
                assert!(
                    (y_out[mi * n + ni] - acc).abs() < 3e-2,
                    "pq2 mismatch ({mi},{ni}): {} vs {acc}",
                    y_out[mi * n + ni]
                );
            }
        }

        // 2. LAMQ RTR Row-Tiled-32 parity across ALL key formats
        let (mr, nr, kr) = (40usize, 96usize, 512usize);
        let x_f32: Vec<f32> = (0..mr * kr).map(|_| lcg(&mut rng) * 0.25).collect();
        let lut_f32: Vec<f32> = (0..4096).map(|_| lcg(&mut rng)).collect();
        let lut_f16: Vec<u16> = lut_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let r_scales: Vec<u16> = (0..nr).map(|i| f32_to_f16(0.05 + 0.01 * (i % 7) as f32)).collect();
        for fmt in [
            RtrFormat::Rtr1p5,
            RtrFormat::Rtr2,
            RtrFormat::Rtr2p25,
            RtrFormat::Rtr2p5,
            RtrFormat::Rtr2p75,
            RtrFormat::Rtr3,
            RtrFormat::Rtr3p5,
            RtrFormat::Rtr4,
        ] {
            let wpr = fmt.words_per_row(kr);
            let wpr_pad = wpr + 3;
            let spec = fmt.spec();
            let rem = ((kr / spec.period_len) * spec.bits_per_period) & 31;
            let tail_mask = if rem == 0 { u32::MAX } else { (1u32 << rem) - 1 };
            let mut raw = vec![0u32; nr * wpr];
            let mut tiled = vec![0u32; (nr / 32) * wpr_pad * 32];
            for row in 0..nr {
                for wi in 0..wpr {
                    let mut w = ((row as u32 * 37 + wi as u32 * 13 + 7).wrapping_mul(0x9E37_79B9))
                        ^ 0x5A5A_A5A5;
                    if wi + 1 == wpr {
                        w &= tail_mask;
                    }
                    raw[row * wpr + wi] = w;
                    tiled[(row / 32) * wpr_pad * 32 + wi * 32 + (row & 31)] = w;
                }
            }
            let mut y_t = vec![0.0f32; mr * nr];
            lamq_rtr_tiled32_gemm_f32_to_f32_strided(
                &exec, fmt, &x_f32, kr, &tiled, wpr_pad, 0, &r_scales, &lut_f16, &mut y_t, nr, mr,
                nr, kr,
            );
            let mut wrow = vec![0.0f32; kr];
            for ni in 0..nr {
                decode_rtr_row_f32(fmt, &raw[ni * wpr..(ni + 1) * wpr], r_scales[ni], &lut_f32, kr, &mut wrow);
                for mi in 0..mr {
                    let mut acc = 0.0f32;
                    for ki in 0..kr {
                        acc += x_f32[mi * kr + ki] * wrow[ki];
                    }
                    assert!(
                        (y_t[mi * nr + ni] - acc).abs() < 2e-2,
                        "rtr_tiled32 {fmt:?} ({mi},{ni}): {} vs {acc}",
                        y_t[mi * nr + ni]
                    );
                }
            }
        }
    }
}
