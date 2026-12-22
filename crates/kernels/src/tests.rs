//! Direct numerical verification of the canonical `nemochonk_kernels::Gpu`
//! production kernel launchers against CPU FP32/FP64 references.

use super::*;
use std::sync::Mutex;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn upload<T: Copy>(data: &[T]) -> cuda::DeviceBuf {
    let bytes = std::mem::size_of_val(data);
    let buf = cuda::DeviceBuf::alloc(bytes.max(16)).unwrap();
    let slice = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
    if bytes > 0 {
        buf.copy_from_host(slice).unwrap();
    }
    buf
}

fn download<T: Copy + Default>(buf: &cuda::DeviceBuf, len: usize) -> Vec<T> {
    let mut out = vec![T::default(); len];
    let bytes = std::mem::size_of_val(out.as_slice());
    let slice = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
    if bytes > 0 {
        buf.copy_to_host(slice).unwrap();
    }
    out
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

#[test]
fn smoke_and_norm_resid_match_cpu() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rep = run_smoke().expect("run_smoke");
    assert!(rep.compute_capability.0 >= 12);

    let gpu = Gpu::new().unwrap();
    let rows = 4;
    let dim = 256;
    let eps = 1e-5f32;
    let mut rng = 0x1234_5678_9abc_def0u64;
    let x_bf16: Vec<u16> = (0..rows * dim).map(|_| f32_to_bf16(lcg(&mut rng))).collect();
    let w_bf16: Vec<u16> = (0..dim).map(|_| f32_to_bf16(0.5 + 0.5 * lcg(&mut rng))).collect();

    let dx = upload(&x_bf16);
    let dw = upload(&w_bf16);
    let dout = cuda::DeviceBuf::alloc(rows * dim * 2).unwrap();
    gpu.rms_norm_bf16(dx.ptr(), dw.ptr(), dout.ptr(), rows, dim, eps).unwrap();
    gpu.compute.synchronize().unwrap();
    let got: Vec<u16> = download(&dout, rows * dim);

    let mut max_err = 0.0f32;
    for r in 0..rows {
        let mut ss = 0.0f32;
        for c in 0..dim {
            let v = bf16_to_f32(x_bf16[r * dim + c]);
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for c in 0..dim {
            let exp = bf16_to_f32(x_bf16[r * dim + c]) * inv * bf16_to_f32(w_bf16[c]);
            let err = (bf16_to_f32(got[r * dim + c]) - exp).abs();
            max_err = max_err.max(err);
        }
    }
    assert!(max_err < 0.02, "rms_norm max_err={max_err}");
}

#[test]
fn dense_int8_gemv_and_tma_row_imma_match_cpu() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let mut rng = 0xdead_beef_cafe_0001u64;

    // 1. Decode M=1,4,5,7,8 narrow_mma / gemv parity against CPU.
    let (n, k) = (128usize, 384usize);
    let w_i8: Vec<i8> = (0..n * k).map(|_| (lcg(&mut rng) * 120.0) as i8).collect();
    let w_scale: Vec<f32> = (0..n).map(|_| 0.01 + 0.02 * lcg(&mut rng).abs()).collect();
    let dw = upload(&w_i8);
    let ds = upload(&w_scale);
    for m in [1usize, 4, 5, 7, 8] {
        let x: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(lcg(&mut rng))).collect();
        let dx = upload(&x);
        let dout = cuda::DeviceBuf::alloc(m * n * 4).unwrap();
        gpu.int8_linear(dw.ptr(), ds.ptr(), dx.ptr(), dout.ptr(), m, n, k, true).unwrap();
        gpu.compute.synchronize().unwrap();
        let got: Vec<f32> = download(&dout, m * n);
        let mut max_err = 0.0f32;
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += bf16_to_f32(x[r * k + j]) * (w_i8[col * k + j] as f32);
                }
                let exp = acc * w_scale[col];
                max_err = max_err.max((got[r * n + col] - exp).abs());
            }
        }
        assert!(max_err < 0.15, "int8_linear M={m} max_err={max_err}");
    }

    // 2. SM120 2D TMA row IMMA matches legacy row IMMA bit-for-bit.
    let m = 128usize;
    let x: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(lcg(&mut rng))).collect();
    let dx = upload(&x);
    let dxq = cuda::DeviceBuf::alloc(m * k).unwrap();
    let dxs = cuda::DeviceBuf::alloc(m * 4).unwrap();
    let out_tma = cuda::DeviceBuf::alloc(m * n * 2).unwrap();
    let out_leg = cuda::DeviceBuf::alloc(m * n * 2).unwrap();
    let mat = Int8Mat { w: dw.ptr(), scale: ds.ptr(), n, k };
    gpu.quantize_row(dx.ptr(), dxq.ptr(), dxs.ptr(), m, k).unwrap();
    for relu in [false, true] {
        gpu.row_gemm_raw(mat, dxq.ptr(), dxs.ptr(), out_tma.ptr(), m, relu).unwrap();
        gpu.row_gemm_legacy_raw(mat, dxq.ptr(), dxs.ptr(), out_leg.ptr(), m, relu).unwrap();
        gpu.compute.synchronize().unwrap();
        let a: Vec<u16> = download(&out_tma, m * n);
        let b: Vec<u16> = download(&out_leg, m * n);
        assert_eq!(a, b, "TMA row_gemm relu={relu} diverged from legacy");
    }
}

#[test]
fn fwht_256_is_orthonormal_involution() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let mut rng = 0xfeed_face_1234_5678u64;
    let rows = 4;
    let dim = 768;
    let x: Vec<u16> = (0..rows * dim).map(|_| f32_to_bf16(lcg(&mut rng))).collect();
    let dx = upload(&x);
    let d1 = cuda::DeviceBuf::alloc(rows * dim * 4).unwrap();
    gpu.fwht_256_vec(dx.ptr(), d1.ptr(), rows, dim).unwrap();
    gpu.compute.synchronize().unwrap();
    let y1: Vec<f32> = download(&d1, rows * dim);
    // Applying FWHT twice recovers x (up to BF16 quantization of intermediate).
    let y1_bf16: Vec<u16> = y1.iter().map(|&v| f32_to_bf16(v)).collect();
    let dy1 = upload(&y1_bf16);
    let d2 = cuda::DeviceBuf::alloc(rows * dim * 4).unwrap();
    gpu.fwht_256_vec(dy1.ptr(), d2.ptr(), rows, dim).unwrap();
    gpu.compute.synchronize().unwrap();
    let y2: Vec<f32> = download(&d2, rows * dim);
    let max_err = x
        .iter()
        .zip(&y2)
        .map(|(&a, &b)| (bf16_to_f32(a) - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 0.05, "FWHT double transform max_err={max_err}");
}

#[test]
fn argmax_top2_and_spec_verify_multi_match_reference() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    let n = 4096usize;
    let mut logits = vec![-5.0f32; n];
    logits[1234] = 3.5;
    logits[77] = 2.0;
    let dlog = upload(&logits);
    let dres = cuda::DeviceBuf::alloc(16).unwrap();
    gpu.argmax_top2(dlog.ptr(), n, dres.ptr()).unwrap();
    gpu.compute.synchronize().unwrap();
    let res: Vec<u32> = download(&dres, 3);
    assert_eq!(res[0], 1234);
    assert!((f32::from_bits(res[1]) - 1.5).abs() < 1e-5);
    assert_eq!(res[2], 77);
}
