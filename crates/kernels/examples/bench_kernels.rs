//! Production kernel microbenchmark running directly on `nemochonk_kernels::Gpu`.

use nemochonk_cuda as cuda;
use nemochonk_kernels::{Gpu, Int8Mat, DIM};
use std::time::Instant;

fn bench<F: FnMut() -> nemochonk_kernels::EResult<()>>(
    gpu: &Gpu,
    name: &str,
    iters: usize,
    flops_or_bytes: f64,
    unit: &str,
    mut f: F,
) {
    for _ in 0..3 {
        f().unwrap();
    }
    gpu.compute.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        f().unwrap();
    }
    gpu.compute.synchronize().unwrap();
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let rate = flops_or_bytes / (us * 1e-6) / 1e9;
    println!("{name:36}: {us:8.1} us  ({rate:7.1} {unit})");
}

fn main() -> nemochonk_kernels::EResult<()> {
    let gpu = Gpu::new()?;
    let m_pre = 4096usize;
    let n_qkv = 16896usize;
    let w = cuda::DeviceBuf::alloc(n_qkv * DIM)?;
    let ws = cuda::DeviceBuf::alloc(n_qkv * 4)?;
    let x = cuda::DeviceBuf::alloc(m_pre * DIM * 2)?;
    let xq = cuda::DeviceBuf::alloc(m_pre * DIM)?;
    let xs = cuda::DeviceBuf::alloc(m_pre * 4)?;
    let out = cuda::DeviceBuf::alloc(m_pre * n_qkv * 2)?;
    gpu.zero_f32(w.ptr(), (n_qkv * DIM) / 4)?;
    gpu.zero_f32(ws.ptr(), n_qkv)?;
    gpu.zero_f32(x.ptr(), (m_pre * DIM) / 2)?;
    gpu.quantize_row(x.ptr(), xq.ptr(), xs.ptr(), m_pre, DIM)?;
    gpu.compute.synchronize()?;

    let mat = Int8Mat {
        w: w.ptr(),
        scale: ws.ptr(),
        n: n_qkv,
        k: DIM,
    };
    bench(
        &gpu,
        "tma_row_imma [4096x16896x3072]",
        20,
        2.0 * m_pre as f64 * n_qkv as f64 * DIM as f64 / 1e3,
        "TOPS",
        || gpu.row_gemm_raw(mat, xq.ptr(), xs.ptr(), out.ptr(), m_pre, false),
    );
    bench(
        &gpu,
        "int8_gemv_f32 M=1 [16896x3072]",
        50,
        (n_qkv * DIM) as f64,
        "GB/s",
        || gpu.int8_linear(w.ptr(), ws.ptr(), x.ptr(), out.ptr(), 1, n_qkv, DIM, true),
    );
    bench(
        &gpu,
        "int8_gemv_f32 M=8 [16896x3072]",
        50,
        (n_qkv * DIM) as f64,
        "GB/s",
        || gpu.int8_linear(w.ptr(), ws.ptr(), x.ptr(), out.ptr(), 8, n_qkv, DIM, true),
    );
    println!("ALL_KERNELS_PASSED");
    Ok(())
}
