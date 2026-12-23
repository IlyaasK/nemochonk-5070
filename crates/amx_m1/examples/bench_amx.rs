//! CPU-only dual-P-cluster Apple AMX benchmark (ZERO GPU usage!).
//!
//! Benchmarks:
//! 1. `FP16 -> FP16` GEMM (unpacked NN, NT, and pre-packed)
//! 2. `FP16 -> FP32` GEMM (unpacked NN, NT, and pre-packed)
//! 3. `FP32 -> FP32` GEMM (unpacked NN, NT)
//! 4. Fused `Ternary PTQ1_0 + prism.hadamard H_1024 -> AMX` (`M=512, N=5120, K=5120` prefill tile!)
//! 5. Fused `NVFP4 (E2M1 + E4M3FN) -> AMX` (`M=512, N=4096, K=4096` prefill tile!)

use std::time::Instant;

use nemochonk_amx_m1::{
    f32_to_f16, gemm_f16_f16, gemm_f16_f16_packed, gemm_f16_f16_strided, gemm_f16_f32,
    gemm_f16_f32_packed, gemm_f16_f32_to_f16_strided, gemm_f32_f32, gemm_nt_f16_f16,
    gemm_nt_f16_f32, is_amx_available, lamq_lm_gemm_f32_to_f32_strided,
    lamq_rtr_gemm_f16_f32_strided, lamq_rtr_gemm_f16_strided, lamq_rtr_gemm_f16_to_f32_strided,
    lamq_rtr_tiled32_gemm_f32_to_f32_strided, nvfp4_gemm_f16, nvfp4_gemm_f32, pack_block_ptq1_0,
    ternary_pq2_tiled16_gemm_f16_to_f32_strided, ternary_ptq1_0_gemm_f16,
    ternary_ptq1_0_gemm_f16_f32_strided, ternary_ptq1_0_gemm_f16_strided,
    ternary_ptq1_0_gemm_f16_to_f32_strided, ternary_ptq1_0_gemm_f32, AmxExecutor, PackedB16x32,
    PackedB16x64, RtrFormat, PTQ1_0_BLOCK_BYTES, QK_PTQ1_0,
};

fn bench<F: FnMut()>(name: &str, flops: f64, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let tf = flops / dt / 1e12;
    println!("  {name:<44} | {:6.2} ms | {:6.3} TFLOPS", dt * 1000.0, tf);
}

fn main() {
    let exec = AmxExecutor::new_p_clusters();
    println!(
        "nemochonk-amx-m1 benchmark | amx_available={} | pinned_cpus={:?}",
        is_amx_available(),
        exec.cpus()
    );

    // 1. Dense GEMM: 2048^3 (small RAM footprint: ~24 MiB total!)
    let (m, n, k) = (2048usize, 2048usize, 2048usize);
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let a16 = vec![f32_to_f16(0.25); m * k];
    let b16 = vec![f32_to_f16(0.25); k * n];
    let mut c16 = vec![0u16; m * n];
    let mut c32 = vec![0.0f32; m * n];

    println!("\n=== 1. DENSE AMX GEMM (2048 x 2048 x 2048, Dual P-Cluster) ===");
    bench("FP16->FP16 NN (unpacked)", flops, 2, 10, || {
        gemm_f16_f16(&exec, &a16, &b16, &mut c16, m, n, k);
    });
    bench("FP16->FP16 NT (unpacked)", flops, 2, 10, || {
        gemm_nt_f16_f16(&exec, &a16, &b16, &mut c16, m, n, k);
    });
    let pb64 = PackedB16x64::from_nn(&b16, k, n);
    bench("FP16->FP16 (pre-packed B)", flops, 2, 10, || {
        gemm_f16_f16_packed(&exec, &a16, &pb64, &mut c16, m);
    });

    bench("FP16->FP32 NN (unpacked)", flops, 2, 8, || {
        gemm_f16_f32(&exec, &a16, &b16, &mut c32, m, n, k);
    });
    bench("FP16->FP32 NT (unpacked)", flops, 2, 8, || {
        gemm_nt_f16_f32(&exec, &a16, &b16, &mut c32, m, n, k);
    });
    let pb32 = PackedB16x32::from_nn(&b16, k, n);
    bench("FP16->FP32 (pre-packed B)", flops, 2, 8, || {
        gemm_f16_f32_packed(&exec, &a16, &pb32, &mut c32, m);
    });
    drop(pb64);
    drop(pb32);
    drop(a16);
    drop(b16);

    let a32 = vec![0.25f32; m * k];
    let b32 = vec![0.25f32; k * n];
    bench("FP32->FP32 NN (unpacked)", flops, 2, 8, || {
        gemm_f32_f32(&exec, &a32, &b32, &mut c32, m, n, k);
    });
    drop(a32);
    drop(b32);
    drop(c16);
    drop(c32);

    // 2. Fused Ternary PTQ1_0 + prism.hadamard H_1024 -> AMX (LLM prefill shape: M=512, N=5120, K=5120)
    println!("\n=== 2. FUSED TERNARY PTQ1_0 + H_1024 -> AMX (M=512, N=5120, K=5120) ===");
    {
        let (tm, tn, tk) = (512usize, 5120usize, 5120usize);
        let tflops = 2.0 * (tm as f64) * (tn as f64) * (tk as f64);
        let x = vec![0.1f32; tm * tk];
        let signs: Vec<i32> = (0..tk).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let k_blocks = tk / QK_PTQ1_0;
        let mut blk = [0u8; PTQ1_0_BLOCK_BYTES];
        let trits = [1i8; QK_PTQ1_0];
        pack_block_ptq1_0(&trits, f32_to_f16(0.02), &mut blk);
        let mut w_raw = vec![0u8; tn * k_blocks * PTQ1_0_BLOCK_BYTES];
        for chunk in w_raw.as_chunks_mut::<PTQ1_0_BLOCK_BYTES>().0 {
            chunk.copy_from_slice(&blk);
        }
        let mut y32 = vec![0.0f32; tm * tn];
        let mut y16 = vec![0u16; tm * tn];

        bench("PTQ1_0 + H_1024 -> AMX FP16->FP32", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f32(&exec, &x, &w_raw, Some(&signs), &mut y32, tm, tn, tk);
        });
        bench("PTQ1_0 (pre-rot X) -> AMX FP16->FP32", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f32(&exec, &x, &w_raw, None, &mut y32, tm, tn, tk);
        });
        bench("PTQ1_0 + H_1024 -> AMX FP16->FP16", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f16(&exec, &x, &w_raw, Some(&signs), &mut y16, tm, tn, tk);
        });
        bench("PTQ1_0 (pre-rot X) -> AMX FP16->FP16", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f16(&exec, &x, &w_raw, None, &mut y16, tm, tn, tk);
        });
        let x16 = vec![f32_to_f16(0.1); tm * tk];
        bench("PTQ1_0 STRIDED f16->AMX f16->f16 (0-copy)", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f16_strided(&exec, &x16, tk, &w_raw, &mut y16, tn, tm, tn, tk);
        });
        bench("PTQ1_0 STRIDED f16->AMX f16->f32 (0-copy)", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f16_to_f32_strided(&exec, &x16, tk, &w_raw, &mut y32, tn, tm, tn, tk);
        });
        bench("PTQ1_0 STRIDED f16->AMX f32->f32 (0-copy)", tflops, 1, 5, || {
            ternary_ptq1_0_gemm_f16_f32_strided(&exec, &x16, tk, &w_raw, &mut y32, tn, tm, tn, tk);
        });
    }

    // 3. Fused NVFP4 (E2M1 + E4M3FN) -> AMX (LLM prefill shape: M=512, N=4096, K=4096)
    println!("\n=== 3. FUSED NVFP4 (E2M1+E4M3) -> AMX (M=512, N=4096, K=4096) ===");
    {
        let (nm, nn, nk) = (512usize, 4096usize, 4096usize);
        let nflops = 2.0 * (nm as f64) * (nn as f64) * (nk as f64);
        let x = vec![0.1f32; nm * nk];
        let w_codes = vec![0x22u8; nn * (nk / 2)]; // 1.0 in E2M1
        let w_scales = vec![0x38u8; nn * (nk / 16)]; // 1.0 in E4M3FN
        let mut y32 = vec![0.0f32; nm * nn];
        let mut y16 = vec![0u16; nm * nn];

        bench("NVFP4 -> AMX FP16->FP32", nflops, 1, 5, || {
            nvfp4_gemm_f32(&exec, &x, &w_codes, &w_scales, 1.0, &mut y32, nm, nn, nk);
        });
        bench("NVFP4 -> AMX FP16->FP16", nflops, 1, 5, || {
            nvfp4_gemm_f16(&exec, &x, &w_codes, &w_scales, 1.0, &mut y16, nm, nn, nk);
        });
    }

    // 4. Fused LAMQ RTR (rtr2 / rtr4) -> AMX (Inkling-2-Mini dense prefill shape: M=512, N=3072, K=2304)
    println!("\n=== 4. FUSED LAMQ RTR -> AMX (M=512, N=3072, K=2304, zero-copy f16) ===");
    {
        let (lm, ln, lk) = (512usize, 3072usize, 2304usize);
        let lflops = 2.0 * (lm as f64) * (ln as f64) * (lk as f64);
        let x16 = vec![f32_to_f16(0.1); lm * lk];
        let lut = vec![0.25f32; 4096];
        let scales = vec![f32_to_f16(0.1); ln];
        let mut y32 = vec![0.0f32; lm * ln];
        let mut y16 = vec![0u16; lm * ln];
        for (fmt, tag) in [(RtrFormat::Rtr2, "rtr2"), (RtrFormat::Rtr4, "rtr4")] {
            let wpr = fmt.words_per_row(lk);
            let codes = vec![0x55AA_33CCu32; ln * wpr];
            bench(&format!("LAMQ {tag} f16->AMX f32->f32"), lflops, 1, 5, || {
                lamq_rtr_gemm_f16_f32_strided(&exec, fmt, &x16, lk, &codes, wpr, &scales, &lut, &mut y32, ln, lm, ln, lk);
            });
            bench(&format!("LAMQ {tag} f16->AMX f16->f32"), lflops, 1, 5, || {
                lamq_rtr_gemm_f16_to_f32_strided(&exec, fmt, &x16, lk, &codes, wpr, &scales, &lut, &mut y32, ln, lm, ln, lk);
            });
            bench(&format!("LAMQ {tag} f16->AMX f16->f16"), lflops, 1, 5, || {
                lamq_rtr_gemm_f16_strided(&exec, fmt, &x16, lk, &codes, wpr, &scales, &lut, &mut y16, ln, lm, ln, lk);
            });
            let wpr_pad = wpr + 3;
            let codes_t32 = vec![0x55AA_33CCu32; (ln / 32) * wpr_pad * 32];
            let lut16 = vec![f32_to_f16(0.25); 4096];
            let x32 = vec![0.1f32; lm * lk];
            bench(&format!("LAMQ {tag} TILED32 f32->AMX f16->f32"), lflops, 1, 5, || {
                lamq_rtr_tiled32_gemm_f32_to_f32_strided(&exec, fmt, &x32, lk, &codes_t32, wpr_pad, 0, &scales, &lut16, &mut y32, ln, lm, ln, lk);
            });
        }
        // PQ2-Tiled16 NEON -> AMX (Bonsai ffn_down shape: M=512, N=2048, K=17408 AND M=512, N=5120, K=5120!)
        println!("\n=== 5. PQ2-TILED16 NEON -> AMX & LAMQ LM -> AMX ===");
        {
            for (pm, pn, pk, label) in [
                (512usize, 5120usize, 5120usize, "PQ2-Tiled16 512x5120x5120"),
                (512usize, 2048usize, 17408usize, "PQ2-Tiled16 ffn_down 512x2048x17408"),
            ] {
                let pflops = 2.0 * (pm as f64) * (pn as f64) * (pk as f64);
                let px16 = vec![f32_to_f16(0.1); pm * pk];
                let pcodes = vec![0x5Au8; (pn / 16) * (pk / 64) * 256];
                let pscales = vec![f32_to_f16(0.05); (pn / 16) * (pk / 128) * 16];
                let mut py32 = vec![0.0f32; pm * pn];
                bench(label, pflops, 1, 5, || {
                    ternary_pq2_tiled16_gemm_f16_to_f32_strided(&exec, &px16, pk, &pcodes, &pscales, &mut py32, pn, pm, pn, pk);
                });
            }
            let x32 = vec![0.1f32; lm * lk];
            let lvls = vec![0.25f32; 256];
            for bits in [5usize, 6, 8] {
                let c_u32 = vec![0x1234_5678u32; ln * ((lk * bits) / 32)];
                bench(&format!("LAMQ lm{bits} f32->AMX f16->f32"), lflops, 1, 5, || {
                    lamq_lm_gemm_f32_to_f32_strided(&exec, bits, &x32, lk, &c_u32, 0, &scales, &lvls, &mut y32, ln, lm, ln, lk);
                });
            }
        }
        let _ = (gemm_f16_f16_strided, gemm_f16_f32_to_f16_strided);
    }
}
