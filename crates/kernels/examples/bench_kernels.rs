//! Immutable kernel roofline + numerical oracle for NemoChonk-Nano production shapes.
//! 10 warmup + 50 timed CUDA-event iterations, median us, achieved GB/s / TFLOPS,
//! % of 580 GB/s GDDR7 ceiling, and max_abs_err vs CPU FP32 reference (hard assert).

use nemochonk_cuda::{DeviceBuf, Event};
use nemochonk_kernels::{Kernels, RawArg, RawModule};
use nemochonk_model::codebooks::{
    bf16_to_f32, clamped_relu2, dequant_absvq4d256, dequant_absvq8d16, dequant_absvq8d256,
    dequant_mxfp4, e2m1_decode_nibble, e8m0_to_f32, f16_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, f32_to_fp8_e4m3, fp8_e4m3_to_f32, fwht_256_inplace,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const GDDR7_GBS: f64 = 580.0;

fn lift<T>(r: nemochonk_kernels::KResult<T>) -> Result<T, Box<dyn std::error::Error>> {
    r.map_err(|e| format!("{e}").into())
}
macro_rules! tri {
    ($e:expr) => {
        lift($e)?
    };
}

fn ceil_div(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}
fn p(v: u64) -> RawArg {
    RawArg::Ptr(v)
}
fn a32(v: usize) -> RawArg {
    RawArg::I32(v as i32)
}
fn af(v: f32) -> RawArg {
    RawArg::F32(v)
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next_u32() % ((hi - lo) as u32)) as i32
    }
    fn fill_u8(&mut self, out: &mut [u8]) {
        let mut x = self.0;
        for b in out.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x >> 16) as u8;
        }
        self.0 = x;
    }
}

fn rand_f32_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.f32() * scale).collect()
}
fn rand_bf16_vec(seed: u64, n: usize, scale: f32) -> Vec<u16> {
    rand_f32_vec(seed, n, scale)
        .into_iter()
        .map(f32_to_bf16_bits)
        .collect()
}
fn bf16_to_f32_vec(v: &[u16]) -> Vec<f32> {
    v.iter().copied().map(bf16_to_f32).collect()
}
fn finite_err(x: f32, y: f32) -> f32 {
    if x.is_finite() && y.is_finite() {
        (x - y).abs()
    } else {
        f32::INFINITY
    }
}
fn max_abs_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| finite_err(x, y)).fold(0f32, f32::max)
}
fn max_abs_u16(a: &[u16], b: &[u16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| finite_err(bf16_to_f32(x), bf16_to_f32(y)))
        .fold(0f32, f32::max)
}

fn parallel_max_err<F>(n: usize, f: F) -> f32
where
    F: Fn(usize) -> f32 + Sync,
{
    let nt = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(24)
        .min(n.max(1));
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nt);
        for _ in 0..nt {
            let fref = &f;
            let nref = &next;
            hs.push(s.spawn(move || {
                let mut mx = 0f32;
                loop {
                    let i = nref.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    mx = mx.max(fref(i));
                }
                mx
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).fold(0f32, f32::max)
    })
}

fn bench_case<F>(
    k: &Kernels,
    name: &str,
    shape: &str,
    bytes: u64,
    flops: u64,
    max_err: f32,
    tol: f32,
    mut launch: F,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: FnMut() -> Result<(), Box<dyn std::error::Error>>,
{
    assert!(
        max_err <= tol,
        "NUMERICAL MISMATCH {name} {shape}: max_abs_err={max_err:e} > tol={tol:e}"
    );
    for _ in 0..10 {
        launch()?;
    }
    k.sync_stream()?;
    let mut pairs = Vec::with_capacity(50);
    for _ in 0..50 {
        let s = Event::new()?;
        let e = Event::new()?;
        s.record(k.stream())?;
        launch()?;
        e.record(k.stream())?;
        pairs.push((s, e));
    }
    k.sync_stream()?;
    let mut times = Vec::with_capacity(50);
    for (s, e) in &pairs {
        times.push(Event::elapsed_ms(s, e)? as f64 * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_us = (times[24] + times[25]) * 0.5;
    let secs = med_us * 1e-6;
    let gbs = bytes as f64 / secs / 1e9;
    let tflops = flops as f64 / secs / 1e12;
    let pct = 100.0 * gbs / GDDR7_GBS;
    println!(
        "{:<28} {:<24} {:>10.2} {:>9.1} {:>10.2} {:>7.1}% {:>11.4e} {:>9.1e} PASS",
        name, shape, med_us, gbs, tflops, pct, max_err, tol
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// CPU FP32 references (mirroring kernels/src/tests.rs + model/codebooks)
// ---------------------------------------------------------------------------

fn max_err_int8_linear(
    w: &[i8],
    scales: &[f32],
    x: &[u16],
    m: usize,
    n: usize,
    k: usize,
    got_f32: &[f32],
) -> f32 {
    let xf: Vec<f32> = bf16_to_f32_vec(x);
    parallel_max_err(n, |o| {
        let mut err = 0f32;
        let wrow = &w[o * k..(o + 1) * k];
        let sc = scales[o];
        for mi in 0..m {
            let mut acc = 0f32;
            let xrow = &xf[mi * k..(mi + 1) * k];
            for j in 0..k {
                acc += (wrow[j] as f32) * xrow[j];
            }
            let e = (acc * sc - got_f32[mi * n + o]).abs();
            if e > err {
                err = e;
            }
        }
        err
    })
}

fn max_err_bf16_linear(
    w: &[u16],
    x: &[u16],
    m: usize,
    n: usize,
    k: usize,
    got_f32: &[f32],
) -> f32 {
    let wf: Vec<f32> = bf16_to_f32_vec(w);
    let xf: Vec<f32> = bf16_to_f32_vec(x);
    parallel_max_err(n, |o| {
        let mut err = 0f32;
        let wrow = &wf[o * k..(o + 1) * k];
        for mi in 0..m {
            let mut acc = 0f32;
            let xrow = &xf[mi * k..(mi + 1) * k];
            for j in 0..k {
                acc += wrow[j] * xrow[j];
            }
            let e = (acc - got_f32[mi * n + o]).abs();
            if e > err {
                err = e;
            }
        }
        err
    })
}

fn ref_fwht_vec(x_bf16: &[u16], rows: usize, dim: usize) -> Vec<f32> {
    let mut out = bf16_to_f32_vec(x_bf16);
    for r in 0..rows {
        for c in 0..dim / 256 {
            fwht_256_inplace(&mut out[r * dim + c * 256..r * dim + (c + 1) * 256]);
        }
    }
    out
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

struct ExpertRecord {
    bytes: Vec<u8>,
    w1_weight_len: usize,
    w1_scale_len: usize,
    w2_weight_len: usize,
}
impl ExpertRecord {
    fn w2_weight_off(&self) -> usize {
        self.w1_weight_len + self.w1_scale_len
    }
    fn w2_scale_off(&self) -> usize {
        self.w1_weight_len + self.w1_scale_len + self.w2_weight_len
    }
}

fn make_absvq4d_record(seed: u64) -> ExpertRecord {
    let w1w = 4096 * 288;
    let w1s = 4096 * 6;
    let w2w = 768 * 768;
    let w2s = 768 * 32;
    let mut bytes = vec![0u8; w1w + w1s + w2w + w2s];
    let mut r = Rng::new(seed);
    r.fill_u8(&mut bytes[..w1w]);
    for row in 0..4096 {
        for c in 0..3 {
            let bits = f32_to_f16_bits(0.004 + 0.0005 * ((row + c) % 7) as f32);
            let off = w1w + row * 6 + c * 2;
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    r.fill_u8(&mut bytes[w1w + w1s..w1w + w1s + w2w]);
    for row in 0..768 {
        for c in 0..16 {
            let bits = f32_to_f16_bits(0.004 + 0.0005 * ((row + c) % 7) as f32);
            let off = w1w + w1s + w2w + row * 32 + c * 2;
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    ExpertRecord {
        bytes,
        w1_weight_len: w1w,
        w1_scale_len: w1s,
        w2_weight_len: w2w,
    }
}

fn make_mxfp4_record(seed: u64) -> ExpertRecord {
    let w1w = 4096 * 384;
    let w1s = 4096 * 24;
    let w2w = 768 * 768;
    let w2s = 768 * 32;
    let mut bytes = vec![0u8; w1w + w1s + w2w + w2s];
    let mut r = Rng::new(seed);
    r.fill_u8(&mut bytes[..w1w]);
    for i in 0..w1s {
        bytes[w1w + i] = 118 + (i % 5) as u8;
    }
    r.fill_u8(&mut bytes[w1w + w1s..w1w + w1s + w2w]);
    for row in 0..768 {
        for c in 0..16 {
            let bits = f32_to_f16_bits(0.004 + 0.0005 * ((row + c) % 7) as f32);
            let off = w1w + w1s + w2w + row * 32 + c * 2;
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    ExpertRecord {
        bytes,
        w1_weight_len: w1w,
        w1_scale_len: w1s,
        w2_weight_len: w2w,
    }
}

fn make_absvq8d256_record(seed: u64) -> ExpertRecord {
    let w1w = 4096 * 192;
    let w1s = 4096 * 6;
    let w2w = 768 * 768;
    let w2s = 768 * 32;
    let mut bytes = vec![0u8; w1w + w1s + w2w + w2s];
    let mut r = Rng::new(seed);
    r.fill_u8(&mut bytes[..w1w]);
    for row in 0..4096 {
        for c in 0..3 {
            let bits = f32_to_f16_bits(0.004 + 0.0005 * ((row + c) % 7) as f32);
            let off = w1w + row * 6 + c * 2;
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    r.fill_u8(&mut bytes[w1w + w1s..w1w + w1s + w2w]);
    for row in 0..768 {
        for c in 0..16 {
            let bits = f32_to_f16_bits(0.004 + 0.0005 * ((row + c) % 7) as f32);
            let off = w1w + w1s + w2w + row * 32 + c * 2;
            bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    ExpertRecord {
        bytes,
        w1_weight_len: w1w,
        w1_scale_len: w1s,
        w2_weight_len: w2w,
    }
}

fn ref_w1_absvq4d(z_bf16: &[u16], rec: &[u8]) -> Vec<f32> {
    let z = bf16_to_f32_vec(z_bf16);
    let w1w_len = 4096 * 288;
    let mut h = vec![0f32; 4096];
    let mut wrow = vec![0f32; 768];
    for o in 0..4096 {
        let payload = &rec[o * 288..(o + 1) * 288];
        let scales = &rec[w1w_len + o * 6..w1w_len + o * 6 + 6];
        dequant_absvq4d256(payload, scales, 8, &mut wrow).unwrap();
        h[o] = clamped_relu2(dot_f32(&wrow, &z));
    }
    for c in 0..16 {
        fwht_256_inplace(&mut h[c * 256..(c + 1) * 256]);
    }
    h
}

fn ref_w1_mxfp4(z_f32: &[f32], rec: &[u8]) -> Vec<f32> {
    let w1w_len = 4096 * 384;
    let mut h = vec![0f32; 4096];
    let mut wrow = vec![0f32; 768];
    for o in 0..4096 {
        let payload = &rec[o * 384..(o + 1) * 384];
        let scales = &rec[w1w_len + o * 24..w1w_len + o * 24 + 24];
        dequant_mxfp4(payload, scales, &mut wrow).unwrap();
        h[o] = clamped_relu2(dot_f32(&wrow, z_f32));
    }
    for c in 0..16 {
        fwht_256_inplace(&mut h[c * 256..(c + 1) * 256]);
    }
    h
}

fn ref_w1_absvq8d256(z_bf16: &[u16], rec: &[u8]) -> Vec<f32> {
    let z = bf16_to_f32_vec(z_bf16);
    let w1w_len = 4096 * 192;
    let mut h = vec![0f32; 4096];
    let mut wrow = vec![0f32; 768];
    for o in 0..4096 {
        let payload = &rec[o * 192..(o + 1) * 192];
        let scales = &rec[w1w_len + o * 6..w1w_len + o * 6 + 6];
        dequant_absvq8d256(payload, scales, 8, &mut wrow).unwrap();
        h[o] = clamped_relu2(dot_f32(&wrow, &z));
    }
    for c in 0..16 {
        fwht_256_inplace(&mut h[c * 256..(c + 1) * 256]);
    }
    h
}

fn ref_w2_absvq8d16(h_rot: &[f32], rec: &ExpertRecord) -> Vec<f32> {
    let mut h_e = h_rot.to_vec();
    for c in 0..16 {
        fwht_256_inplace(&mut h_e[c * 256..(c + 1) * 256]);
    }
    let w2w_off = rec.w2_weight_off();
    let w2s_off = rec.w2_scale_off();
    let mut z = vec![0f32; 768];
    let mut wrow = vec![0f32; 4096];
    for o in 0..768 {
        let payload = &rec.bytes[w2w_off + o * 768..w2w_off + (o + 1) * 768];
        let scales = &rec.bytes[w2s_off + o * 32..w2s_off + (o + 1) * 32];
        dequant_absvq8d16(payload, scales, 8, &mut wrow).unwrap();
        z[o] = dot_f32(&wrow, &h_e);
    }
    z
}

fn dequant_mxfp4_act(bq: &[u8], bs: &[u8], rows: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        for d in 0..dim {
            let byte = bq[r * (dim / 2) + d / 2];
            let nib = if d % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            let sc = e8m0_to_f32(bs[r * (dim / 32) + d / 32]);
            out[r * dim + d] = e2m1_decode_nibble(nib) * sc;
        }
    }
    out
}

fn ref_gdp_conv(x: &[u16], w: &[u16], rows: usize, channels: usize) -> (Vec<u16>, Vec<f32>) {
    let mut out = vec![0u16; rows * channels];
    let mut state = vec![0f32; channels * 3];
    for c in 0..channels {
        let w0 = bf16_to_f32(w[c * 4]);
        let w1 = bf16_to_f32(w[c * 4 + 1]);
        let w2 = bf16_to_f32(w[c * 4 + 2]);
        let w3 = bf16_to_f32(w[c * 4 + 3]);
        let mut s0 = 0f32;
        let mut s1 = 0f32;
        let mut s2 = 0f32;
        for t in 0..rows {
            let xv = bf16_to_f32(x[t * channels + c]);
            let mut y = s0 * w0;
            y = s1.mul_add(w1, y);
            y = s2.mul_add(w2, y);
            y = xv.mul_add(w3, y);
            let z = y / (1.0f32 + (-y).exp());
            out[t * channels + c] = f32_to_bf16_bits(z);
            s0 = s1;
            s1 = s2;
            s2 = xv;
        }
        state[c * 3] = s0;
        state[c * 3 + 1] = s1;
        state[c * 3 + 2] = s2;
    }
    (out, state)
}

fn softplus_cpu(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0f32 + x.exp()).ln()
    }
}

fn ref_gdp_delta(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    gate_raw: &[u16],
    decay: &[f32],
    beta: &[f32],
    a_log: &[u16],
    dt_bias: &[u16],
    o_norm: &[u16],
    rows: usize,
) -> (Vec<u16>, Vec<f32>) {
    const HEADS: usize = 24;
    const DQK: usize = 128;
    const DV: usize = 64;
    const NR: usize = 3;
    let mut state = vec![0f32; HEADS * DV * DQK];
    let mut out = vec![0u16; rows * HEADS * DV];
    let qscale = 1.0f32 / (128.0f32).sqrt();
    for h in 0..HEADS {
        let a_val = bf16_to_f32(a_log[h]);
        let dtb = bf16_to_f32(dt_bias[h]);
        let s_base = h * DV * DQK;
        for m in 0..rows {
            let qoff = (m * HEADS + h) * DQK;
            let koff = ((m * HEADS + h) * NR) * DQK;
            let voff = ((m * HEADS + h) * NR) * DV;
            let goff = (m * HEADS + h) * DV;
            let mut qhat = [0f32; DQK];
            let mut qsum = 0f32;
            for d in 0..DQK {
                let x = bf16_to_f32(q[qoff + d]);
                qhat[d] = x;
                qsum += x * x;
            }
            let qinv = 1.0f32 / (qsum + 1e-6).sqrt();
            for d in 0..DQK {
                qhat[d] = qhat[d] * qinv * qscale;
            }
            let mut khat = [[0f32; DQK]; NR];
            for r in 0..NR {
                let mut ks = 0f32;
                for d in 0..DQK {
                    let x = bf16_to_f32(k[koff + r * DQK + d]);
                    khat[r][d] = x;
                    ks += x * x;
                }
                let kinv = 1.0f32 / (ks + 1e-6).sqrt();
                for d in 0..DQK {
                    khat[r][d] *= kinv;
                }
            }
            let sp = softplus_cpu(decay[m * HEADS + h] + dtb);
            let g_h = (-a_val.exp() * sp).exp();
            let beta_m = &beta[(m * HEADS + h) * NR..(m * HEADS + h + 1) * NR];
            for r in 0..NR {
                for idx in 0..DV * DQK {
                    state[s_base + idx] *= g_h;
                }
                let mut dvec = [0f32; DV];
                for row in 0..DV {
                    let mut acc = 0f32;
                    for col in 0..DQK {
                        acc += state[s_base + row * DQK + col] * khat[r][col];
                    }
                    dvec[row] = acc;
                }
                let mut cvec = [0f32; DV];
                let beta_r = 1.0f32 / (1.0f32 + (-beta_m[r]).exp());
                for row in 0..DV {
                    let vv = bf16_to_f32(v[voff + r * DV + row]);
                    cvec[row] = beta_r * (vv - dvec[row]);
                }
                for row in 0..DV {
                    for col in 0..DQK {
                        state[s_base + row * DQK + col] += cvec[row] * khat[r][col];
                    }
                }
            }
            let mut yt = [0f32; DV];
            for row in 0..DV {
                let mut acc = 0f32;
                for col in 0..DQK {
                    acc += state[s_base + row * DQK + col] * qhat[col];
                }
                let gr = bf16_to_f32(gate_raw[goff + row]);
                let silu = gr / (1.0f32 + (-gr).exp());
                yt[row] = acc * silu;
            }
            let mut ss = 0f32;
            for row in 0..DV {
                ss += yt[row] * yt[row];
            }
            let inv = 1.0f32 / (ss / DV as f32 + 1e-5).sqrt();
            for row in 0..DV {
                let onw = bf16_to_f32(o_norm[h * DV + row]);
                out[(m * HEADS + h) * DV + row] = f32_to_bf16_bits((yt[row] * inv) * onw);
            }
        }
    }
    (out, state)
}

fn ref_indexer_scores(
    q_idx: &[u16],
    w_h: &[u16],
    k_cache: &[u8],
    n_keys: usize,
    q_pos: usize,
) -> Vec<f32> {
    let wscale = 1.0f32 / (512.0f32).sqrt();
    let mut out = vec![0f32; n_keys];
    for j in 0..n_keys {
        if j == q_pos {
            out[j] = f32::MAX;
            continue;
        }
        if j > q_pos {
            out[j] = f32::NEG_INFINITY;
            continue;
        }
        let row = &k_cache[j * 132..(j + 1) * 132];
        let kscale = f32::from_le_bytes(row[128..132].try_into().unwrap());
        let mut acc = 0f32;
        for h in 0..4 {
            let mut dot = 0f32;
            for d in 0..128 {
                dot += bf16_to_f32(q_idx[h * 128 + d]) * fp8_e4m3_to_f32(row[d]);
            }
            let r = dot.max(0.0);
            acc += bf16_to_f32(w_h[h]) * r;
        }
        out[j] = acc * wscale * kscale;
    }
    out
}

fn dequant_nvfp4_row(q: &[u8], s: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; 256];
    for d in 0..256 {
        let byte = q[d / 2];
        let nib = if d % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        out[d] = e2m1_decode_nibble(nib) * f16_to_f32(s[d / 16]);
    }
    out
}

fn ref_attn_nvfp4_selected(
    q: &[u16],
    k_q: &[u8],
    k_s: &[u16],
    v_q: &[u8],
    v_s: &[u16],
    indices: &[i32],
) -> Vec<u16> {
    let n_attend = indices.len();
    let mut kd = Vec::with_capacity(n_attend);
    let mut vd = Vec::with_capacity(n_attend);
    for &idx in indices {
        let pb = idx as usize;
        kd.push(dequant_nvfp4_row(
            &k_q[pb * 128..(pb + 1) * 128],
            &k_s[pb * 16..(pb + 1) * 16],
        ));
        vd.push(dequant_nvfp4_row(
            &v_q[pb * 128..(pb + 1) * 128],
            &v_s[pb * 16..(pb + 1) * 16],
        ));
    }
    let mut out = vec![0u16; 16 * 256];
    for h in 0..16 {
        let qf: Vec<f32> = bf16_to_f32_vec(&q[h * 256..(h + 1) * 256]);
        let mut scores = Vec::with_capacity(n_attend);
        for a in 0..n_attend {
            let mut dot = 0f32;
            for d in 0..256 {
                dot += qf[d] * kd[a][d];
            }
            scores.push(dot * 0.0625);
        }
        let mut m = f32::NEG_INFINITY;
        for &s in &scores {
            m = m.max(s);
        }
        let mut l = 0f32;
        let mut acc = vec![0f32; 256];
        for (i, &s) in scores.iter().enumerate() {
            let pw = (s - m).exp();
            l += pw;
            for d in 0..256 {
                acc[d] += pw * vd[i][d];
            }
        }
        for d in 0..256 {
            out[h * 256 + d] = f32_to_bf16_bits(acc[d] / l);
        }
    }
    out
}

fn ref_wide_read(
    streams: &[f32],
    read_logit: &[u16],
    norm_w: &[u16],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    let alpha: Vec<f32> = read_logit
        .iter()
        .map(|&b| 1.0 / (1.0 + (-bf16_to_f32(b)).exp()))
        .collect();
    let wf = bf16_to_f32_vec(norm_w);
    for r in 0..rows {
        let base = &streams[r * 3 * dim..(r + 1) * 3 * dim];
        let mut mix = vec![0f32; dim];
        for j in 0..dim {
            let m = alpha[0] * base[j] + alpha[1] * base[dim + j] + alpha[2] * base[2 * dim + j];
            mix[j] = bf16_to_f32(f32_to_bf16_bits(m));
        }
        let ss: f32 = mix.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for j in 0..dim {
            out[r * dim + j] = f32_to_bf16_bits((mix[j] * inv) * wf[j]);
        }
    }
    out
}

fn ref_wide_write(
    streams: &[f32],
    write_logit: &[u16],
    retention_logit: &[u16],
    delta: &[u16],
    extra: &[u16],
    rows: usize,
    dim: usize,
    max_forget: f32,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * 3 * dim];
    let wf: Vec<f32> = write_logit
        .iter()
        .map(|&b| 2.0 * (1.0 / (1.0 + (-bf16_to_f32(b)).exp())))
        .collect();
    let rf: Vec<f32> = retention_logit
        .iter()
        .map(|&b| 1.0 - max_forget * (1.0 / (1.0 + bf16_to_f32(b).exp())))
        .collect();
    for r in 0..rows {
        for j in 0..dim {
            let upd = bf16_to_f32(delta[r * dim + j]) + bf16_to_f32(extra[r * dim + j]);
            for i in 0..3 {
                let s = streams[(r * 3 + i) * dim + j];
                out[(r * 3 + i) * dim + j] = upd.mul_add(wf[i], s * rf[i]);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Benchmark groups
// ---------------------------------------------------------------------------

fn run_dense(k: &Kernels) -> Result<(), Box<dyn std::error::Error>> {
    for &(n, kdim, m) in &[
        (9216usize, 3072usize, 1usize),
        (9216, 3072, 4),
        (12288, 3072, 1),
        (12288, 3072, 4),
        (4096, 3072, 1),
    ] {
        let mut r = Rng::new(0x100 + n as u64 + m as u64);
        let w: Vec<i8> = (0..n * kdim).map(|_| r.range(-3, 4) as i8).collect();
        let scales: Vec<f32> = (0..n).map(|i| 0.01 + 0.001 * (i % 7) as f32).collect();
        let x = rand_bf16_vec(0x200 + n as u64 + m as u64, m * kdim, 0.5);
        let wd = tri!(k.upload(&w));
        let sd = tri!(k.upload(&scales));
        let xd = tri!(k.upload(&x));
        let out = tri!(k.alloc_device(m * n * 2));
        let args = vec![
            p(wd.ptr()),
            p(sd.ptr()),
            p(xd.ptr()),
            p(out.ptr()),
            a32(m),
            a32(n),
            a32(kdim),
        ];
        let grid = (ceil_div(n, 8), 1, 1);
        tri!(k.raw_launch(RawModule::Dense, "int8_gemv_bf16_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got_u16 = tri!(k.read::<u16>(&out, m * n));
        let got_f32: Vec<f32> = got_u16.iter().map(|&b| bf16_to_f32(b)).collect();
        let err1 = max_err_int8_linear(&w, &scales, &x, m, n, kdim, &got_f32);
        let max_out = got_f32.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
        let tol = (0.004 * max_out).max(0.02);
        let bytes = (n * kdim + n * 4 + m * kdim * 2 + m * n * 2) as u64;
        let flops = 2 * (m * n * kdim) as u64;
        let shape_s = format!("[{n},{kdim}] M={m}");
        bench_case(k, "int8_gemv_bf16", &shape_s, bytes, flops, err1, tol, || {
            tri!(k.raw_launch(RawModule::Dense, "int8_gemv_bf16_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((wd, sd, xd, out, got_u16, got_f32));
    }

    for &m in &[1usize, 4usize] {
        let n = 262144usize;
        let kdim = 3072usize;
        let mut w = vec![0i8; n * kdim];
        let mut x = 0x9e3779b97f4a7c15u64;
        for e in w.chunks_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            for (i, b) in e.iter_mut().enumerate() {
                *b = (((x >> (i * 8)) & 7) as i8) - 3;
            }
        }
        let scales: Vec<f32> = (0..n).map(|i| 0.005 + 0.0007 * (i % 11) as f32).collect();
        let xv = rand_bf16_vec(0x310 + m as u64, m * kdim, 0.4);
        let wd = tri!(k.upload(&w));
        let sd = tri!(k.upload(&scales));
        let xd = tri!(k.upload(&xv));
        let out = tri!(k.alloc_device(m * n * 4));
        let args = vec![
            p(wd.ptr()),
            p(sd.ptr()),
            p(xd.ptr()),
            p(out.ptr()),
            a32(m),
            a32(n),
            a32(kdim),
        ];
        let grid = (ceil_div(n, 8), 1, 1);
        tri!(k.raw_launch(RawModule::Dense, "int8_gemv_f32_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got = tri!(k.read::<f32>(&out, m * n));
        let err = max_err_int8_linear(&w, &scales, &xv, m, n, kdim, &got);
        let bytes = (n * kdim + n * 4 + m * kdim * 2 + m * n * 4) as u64;
        let flops = 2 * (m * n * kdim) as u64;
        let shape_s = format!("[{n},{kdim}] M={m}");
        bench_case(k, "int8_gemv_f32", &shape_s, bytes, flops, err, 0.08, || {
            tri!(k.raw_launch(RawModule::Dense, "int8_gemv_f32_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((w, scales, wd, sd, xd, out, got));
    }

    for &m in &[64usize, 128usize] {
        let n = 9216usize;
        let kdim = 3072usize;
        let mut r = Rng::new(0x400 + m as u64);
        let w: Vec<i8> = (0..n * kdim).map(|_| r.range(-3, 4) as i8).collect();
        let scales: Vec<f32> = (0..n).map(|i| 0.01 + 0.001 * (i % 7) as f32).collect();
        let x = rand_bf16_vec(0x410 + m as u64, m * kdim, 0.4);
        let wd = tri!(k.upload(&w));
        let sd = tri!(k.upload(&scales));
        let xd = tri!(k.upload(&x));
        let out = tri!(k.alloc_device(m * n * 2));
        let args = vec![
            p(wd.ptr()),
            p(sd.ptr()),
            p(xd.ptr()),
            p(out.ptr()),
            a32(m),
            a32(n),
            a32(kdim),
        ];
        let grid = (ceil_div(n, 32), ceil_div(m, 32), 1);
        tri!(k.raw_launch(RawModule::Dense, "int8_gemm_bf16_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got_u16 = tri!(k.read::<u16>(&out, m * n));
        let got_f32: Vec<f32> = got_u16.iter().map(|&b| bf16_to_f32(b)).collect();
        let err = max_err_int8_linear(&w, &scales, &x, m, n, kdim, &got_f32);
        let max_out = got_f32.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
        let tol = (0.004 * max_out).max(0.03);
        let bytes = (n * kdim + n * 4 + (m * kdim + m * n) * 2) as u64;
        let flops = 2 * (m * n * kdim) as u64;
        let shape_s = format!("[{n},{kdim}] M={m}");
        bench_case(k, "int8_gemm_bf16", &shape_s, bytes, flops, err, tol, || {
            tri!(k.raw_launch(RawModule::Dense, "int8_gemm_bf16_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((w, scales, wd, sd, xd, out, got_u16, got_f32));
    }

    for &m in &[1usize, 4usize] {
        let n = 512usize;
        let kdim = 3072usize;
        let w = rand_bf16_vec(0x500 + m as u64, n * kdim, 0.05);
        let x = rand_bf16_vec(0x510 + m as u64, m * kdim, 0.5);
        let wd = tri!(k.upload(&w));
        let xd = tri!(k.upload(&x));
        let out = tri!(k.alloc_device(m * n * 4));
        let args = vec![
            p(wd.ptr()),
            p(xd.ptr()),
            p(out.ptr()),
            a32(m),
            a32(n),
            a32(kdim),
        ];
        let grid = (ceil_div(n, 8), 1, 1);
        tri!(k.raw_launch(RawModule::Dense, "bf16_gemv_f32_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got = tri!(k.read::<f32>(&out, m * n));
        let err = max_err_bf16_linear(&w, &x, m, n, kdim, &got);
        let bytes = (n * kdim * 2 + m * kdim * 2 + m * n * 4) as u64;
        let flops = 2 * (m * n * kdim) as u64;
        let shape_s = format!("[{n},{kdim}] M={m}");
        bench_case(k, "bf16_gemv_f32", &shape_s, bytes, flops, err, 0.03, || {
            tri!(k.raw_launch(RawModule::Dense, "bf16_gemv_f32_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((w, x, wd, xd, out, got));
    }
    Ok(())
}

fn moe_ref_err_w1(
    recs: &[ExpertRecord],
    z_bf16: &[u16],
    m: usize,
    e: usize,
    got: &[f32],
    kind: &str,
    z_quant: Option<&[f32]>,
) -> f32 {
    parallel_max_err(m * e, |idx| {
        let ti = idx / e;
        let ei = idx % e;
        let rec = &recs[ei].bytes;
        let zrow = &z_bf16[ti * 768..(ti + 1) * 768];
        let exp = match kind {
            "absvq4d" => ref_w1_absvq4d(zrow, rec),
            "mxfp4" => {
                let zf = if let Some(zq) = z_quant {
                    zq[ti * 768..(ti + 1) * 768].to_vec()
                } else {
                    bf16_to_f32_vec(zrow)
                };
                ref_w1_mxfp4(&zf, rec)
            }
            "absvq8d256" => ref_w1_absvq8d256(zrow, rec),
            _ => unreachable!(),
        };
        let base = (ti * e + ei) * 4096;
        let g = &got[base..base + 4096];
        g.iter().zip(&exp).map(|(&a, &b)| finite_err(a, b)).fold(0f32, f32::max)
    })
}

fn run_moe(k: &Kernels) -> Result<(), Box<dyn std::error::Error>> {
    let e = 10usize;

    {
        let recs: Vec<ExpertRecord> = (0..e).map(|i| make_absvq4d_record(0x600 + i as u64)).collect();
        let rec_devs: Vec<DeviceBuf> = recs.iter().map(|r| lift(k.upload_u8(&r.bytes))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
        for &m in &[1usize, 4usize] {
            let z_bf16 = rand_bf16_vec(0x610 + m as u64, m * 768, 0.4);
            let z_rot = ref_fwht_vec(&z_bf16, m, 768);
            let zd = tri!(k.upload(&z_rot));
            let mut addrs = Vec::with_capacity(m * e);
            for _ in 0..m {
                for ei in 0..e {
                    addrs.push(rec_devs[ei].ptr());
                }
            }
            let ad = tri!(k.upload(&addrs));
            let out = tri!(k.alloc_device(m * e * 4096 * 4));
            let args = vec![
                p(zd.ptr()),
                p(ad.ptr()),
                p(k.cb4d.ptr()),
                p(out.ptr()),
                a32(m),
                a32(e),
            ];
            let grid = (16, e as u32, m as u32);
            tri!(k.raw_launch(RawModule::Moe, "moe_w1_absvq4d256_multi_kernel", &args, grid, (256, 1, 1)));
            tri!(k.sync_stream());
            let got = tri!(k.read::<f32>(&out, m * e * 4096));
            let err = moe_ref_err_w1(&recs, &z_bf16, m, e, &got, "absvq4d", None);
            let max_out = got.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
            let tol = (0.004 * max_out).max(0.1);
            let bytes = (m * e * (4096 * 288 + 4096 * 6) + m * 768 * 4 + m * e * 4096 * 4) as u64;
            let flops = 2 * (m * e * 4096 * 768) as u64;
            let shape_s = format!("E={e} [4096,768] M={m}");
            bench_case(k, "moe_w1_absvq4d256_multi", &shape_s, bytes, flops, err, tol, || {
                tri!(k.raw_launch(RawModule::Moe, "moe_w1_absvq4d256_multi_kernel", &args, grid, (256, 1, 1)));
                Ok(())
            })?;
            drop((zd, ad, out, got));
        }
        drop(rec_devs);
    }

    {
        let recs: Vec<ExpertRecord> = (0..e).map(|i| make_absvq4d_record(0x620 + i as u64)).collect();
        let rec_devs: Vec<DeviceBuf> = recs.iter().map(|r| lift(k.upload_u8(&r.bytes))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
        let h_data: Vec<Vec<f32>> = (0..e).map(|i| rand_f32_vec(0x630 + i as u64, 4096, 0.4)).collect();
        let h_devs: Vec<DeviceBuf> = h_data.iter().map(|h| lift(k.upload(h))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
        let weights: Vec<f32> = (0..e).map(|i| 0.1 + 0.01 * i as f32).collect();
        let wd = tri!(k.upload(&weights));
        let h_addrs: Vec<u64> = h_devs.iter().map(|d| d.ptr()).collect();
        let r_addrs: Vec<u64> = rec_devs.iter().map(|d| d.ptr()).collect();
        let ha = tri!(k.upload(&h_addrs));
        let ra = tri!(k.upload(&r_addrs));
        let w2w_off = recs[0].w2_weight_off();
        let w2s_off = recs[0].w2_scale_off();
        let mut exp = vec![0f32; 768];
        for ei in 0..e {
            let z = ref_w2_absvq8d16(&h_data[ei], &recs[ei]);
            for j in 0..768 {
                exp[j] += weights[ei] * z[j];
            }
        }
        for &m in &[1usize, 4usize] {
            let zero_z = vec![0f32; 768];
            let zouts: Vec<DeviceBuf> = (0..m).map(|_| lift(k.upload(&zero_z))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
            let pair_args: Vec<Vec<RawArg>> = zouts
                .iter()
                .map(|z| {
                    vec![
                        p(ha.ptr()),
                        p(ra.ptr()),
                        p(wd.ptr()),
                        a32(e),
                        a32(w2w_off),
                        a32(w2s_off),
                        p(k.cb8d16.ptr()),
                        p(z.ptr()),
                        a32(0),
                    ]
                })
                .collect();
            let grid = (96, 1, 1);
            for args in &pair_args {
                tri!(k.raw_launch(
                    RawModule::Moe,
                    "moe_w2_absvq8d16_accum_multi_kernel",
                    args,
                    grid,
                    (256, 1, 1),
                ));
            }
            tri!(k.sync_stream());
            let mut err = 0f32;
            for z in &zouts {
                let got = tri!(k.read::<f32>(z, 768));
                err = err.max(max_abs_f32(&got, &exp));
            }
            let max_out = exp.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
            let tol = (0.002 * max_out).max(0.05);
            let bytes = (m * (e * (768 * 768 + 768 * 32) + e * 4096 * 4 + 768 * 4)) as u64;
            let flops = 2 * (m * e * 768 * 4096) as u64;
            let shape_s = format!("E={e} [768,4096] M={m}");
            bench_case(k, "moe_w2_absvq8d16_accum_multi", &shape_s, bytes, flops, err, tol, || {
                for args in &pair_args {
                    tri!(k.raw_launch(
                        RawModule::Moe,
                        "moe_w2_absvq8d16_accum_multi_kernel",
                        args,
                        grid,
                        (256, 1, 1),
                    ));
                }
                Ok(())
            })?;
            drop(zouts);
        }
        drop((rec_devs, h_devs, wd, ha, ra));
    }

    {
        let recs: Vec<ExpertRecord> = (0..e).map(|i| make_mxfp4_record(0x700 + i as u64)).collect();
        let rec_devs: Vec<DeviceBuf> = recs.iter().map(|r| lift(k.upload_u8(&r.bytes))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
        for &m in &[1usize, 4usize] {
            let z_bf16 = rand_bf16_vec(0x710 + m as u64, m * 768, 0.4);
            let zd = tri!(k.upload(&z_bf16));
            let mut addrs = Vec::with_capacity(m * e);
            for _ in 0..m {
                for ei in 0..e {
                    addrs.push(rec_devs[ei].ptr());
                }
            }
            let ad = tri!(k.upload(&addrs));
            let out = tri!(k.alloc_device(m * e * 4096 * 4));
            let args = vec![
                p(zd.ptr()),
                p(ad.ptr()),
                p(out.ptr()),
                a32(m),
                a32(e),
            ];
            let grid = (16, e as u32, m as u32);
            tri!(k.raw_launch(RawModule::Moe, "moe_w1_mxfp4_multi_kernel", &args, grid, (256, 1, 1)));
            tri!(k.sync_stream());
            let got = tri!(k.read::<f32>(&out, m * e * 4096));
            let err = moe_ref_err_w1(&recs, &z_bf16, m, e, &got, "mxfp4", None);
            let max_out = got.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
            let tol = (0.006 * max_out).max(0.15);
            let bytes = (m * e * (4096 * 384 + 4096 * 24) + m * 768 * 2 + m * e * 4096 * 4) as u64;
            let flops = 2 * (m * e * 4096 * 768) as u64;
            let shape_s = format!("E={e} [4096,768] M={m}");
            bench_case(k, "moe_w1_mxfp4_multi", &shape_s, bytes, flops, err, tol, || {
                tri!(k.raw_launch(RawModule::Moe, "moe_w1_mxfp4_multi_kernel", &args, grid, (256, 1, 1)));
                Ok(())
            })?;

            let bq = tri!(k.alloc_device(m * 384));
            let bs = tri!(k.alloc_device(m * 24));
            let qargs = vec![
                p(zd.ptr()),
                p(bq.ptr()),
                p(bs.ptr()),
                a32(m),
                a32(768),
            ];
            tri!(k.raw_launch(
                RawModule::Moe,
                "mxfp4_quantize_vec_kernel",
                &qargs,
                ((m * 24) as u32, 1, 1),
                (32, 1, 1),
            ));
            tri!(k.sync_stream());
            let bq_h = tri!(k.read_raw_u8(&bq, m * 384));
            let bs_h = tri!(k.read_raw_u8(&bs, m * 24));
            let zq = dequant_mxfp4_act(&bq_h, &bs_h, m, 768);
            let omma_outs: Vec<DeviceBuf> = (0..e).map(|_| lift(k.alloc_device(m * 4096 * 4))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
            let omma_args: Vec<Vec<RawArg>> = (0..e)
                .map(|ei| {
                    vec![
                        p(rec_devs[ei].ptr()),
                        p(bq.ptr()),
                        p(bs.ptr()),
                        p(omma_outs[ei].ptr()),
                        a32(m),
                    ]
                })
                .collect();
            let ogrid = (16, ceil_div(m, 8), 1);
            for a in &omma_args {
                tri!(k.raw_launch(RawModule::Moe, "moe_w1_mxfp4_omma_kernel", a, ogrid, (256, 1, 1)));
            }
            tri!(k.sync_stream());
            let per_expert: Vec<Vec<f32>> = omma_outs
                .iter()
                .map(|ob| lift(k.read::<f32>(ob, m * 4096)))
                .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
            let mut got_all = Vec::with_capacity(m * e * 4096);
            for ti in 0..m {
                for ei in 0..e {
                    got_all.extend_from_slice(&per_expert[ei][ti * 4096..(ti + 1) * 4096]);
                }
            }
            let err_o = moe_ref_err_w1(&recs, &z_bf16, m, e, &got_all, "mxfp4", Some(&zq));
            let max_out_o = got_all.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
            let tol_o = (0.01 * max_out_o).max(0.2);
            let bytes_o = (e * (4096 * 384 + 4096 * 24) + m * e * 4096 * 4) as u64;
            let flops_o = 2 * (m * e * 4096 * 768) as u64;
            bench_case(k, "moe_w1_mxfp4_omma", &shape_s, bytes_o, flops_o, err_o, tol_o, || {
                for a in &omma_args {
                    tri!(k.raw_launch(RawModule::Moe, "moe_w1_mxfp4_omma_kernel", a, ogrid, (256, 1, 1)));
                }
                Ok(())
            })?;
            drop((zd, ad, out, got, bq, bs, omma_outs, got_all));
        }
        drop(rec_devs);
    }

    {
        let recs: Vec<ExpertRecord> = (0..e).map(|i| make_absvq8d256_record(0x800 + i as u64)).collect();
        let rec_devs: Vec<DeviceBuf> = recs.iter().map(|r| lift(k.upload_u8(&r.bytes))).collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
        let m = 1usize;
        let z_bf16 = rand_bf16_vec(0x810, m * 768, 0.4);
        let z_rot = ref_fwht_vec(&z_bf16, m, 768);
        let zd = tri!(k.upload(&z_rot));
        let addrs: Vec<u64> = rec_devs.iter().map(|d| d.ptr()).collect();
        let ad = tri!(k.upload(&addrs));
        let out = tri!(k.alloc_device(m * e * 4096 * 4));
        let args = vec![
            p(zd.ptr()),
            p(ad.ptr()),
            p(k.cb8d256.ptr()),
            p(out.ptr()),
            a32(m),
            a32(e),
        ];
        let grid = (16, e as u32, m as u32);
        tri!(k.raw_launch(RawModule::Moe, "moe_w1_absvq8d256_multi_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got = tri!(k.read::<f32>(&out, m * e * 4096));
        let err = moe_ref_err_w1(&recs, &z_bf16, m, e, &got, "absvq8d256", None);
        let max_out = got.iter().cloned().fold(0f32, |a, b| a.max(b.abs()));
        let tol = (0.004 * max_out).max(0.1);
        let bytes = (m * e * (4096 * 192 + 4096 * 6) + m * 768 * 4 + m * e * 4096 * 4) as u64;
        let flops = 2 * (m * e * 4096 * 768) as u64;
        bench_case(k, "moe_w1_absvq8d256_multi", "E=10 [4096,768] M=1", bytes, flops, err, tol, || {
            tri!(k.raw_launch(RawModule::Moe, "moe_w1_absvq8d256_multi_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((zd, ad, out, got, rec_devs));
    }
    Ok(())
}

fn run_gdp(k: &Kernels) -> Result<(), Box<dyn std::error::Error>> {
    let c = 16896usize;
    for &m in &[1usize, 4usize, 64usize] {
        let x = rand_bf16_vec(0x900 + m as u64, m * c, 0.5);
        let w = rand_bf16_vec(0x910 + m as u64, c * 4, 0.15);
        let xd = tri!(k.upload(&x));
        let wd = tri!(k.upload(&w));
        let out = tri!(k.alloc_device(m * c * 2));
        let zeros = vec![0f32; c * 3];
        let state = tri!(k.upload(&zeros));
        let args = vec![
            p(xd.ptr()),
            p(wd.ptr()),
            p(out.ptr()),
            p(state.ptr()),
            p(0),
            a32(m),
            a32(c),
        ];
        let grid = (ceil_div(c, 256), 1, 1);
        tri!(k.raw_launch(RawModule::Gdp, "gdp_conv1d_silu_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got_u16 = tri!(k.read::<u16>(&out, m * c));
        let got_state = tri!(k.read::<f32>(&state, c * 3));
        let (exp_out, exp_state) = ref_gdp_conv(&x, &w, m, c);
        let eo = max_abs_u16(&got_u16, &exp_out);
        let es = max_abs_f32(&got_state, &exp_state);
        let err = eo.max(es);
        let bytes = (m * c * 2 + c * 4 * 2 + m * c * 2 + c * 3 * 4) as u64;
        let flops = (m * c * 8) as u64;
        let shape_s = format!("C={c} M={m}");
        bench_case(k, "gdp_conv1d_silu", &shape_s, bytes, flops, err, 0.05, || {
            tri!(k.raw_launch(RawModule::Gdp, "gdp_conv1d_silu_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((xd, wd, out, state, got_u16, got_state));
    }

    for &m in &[1usize, 4usize, 64usize] {
        let q = rand_bf16_vec(0x920 + m as u64, m * 24 * 128, 0.4);
        let kk = rand_bf16_vec(0x930 + m as u64, m * 24 * 3 * 128, 0.4);
        let v = rand_bf16_vec(0x940 + m as u64, m * 24 * 3 * 64, 0.4);
        let gate = rand_bf16_vec(0x950 + m as u64, m * 24 * 64, 0.6);
        let decay = rand_f32_vec(0x960 + m as u64, m * 24, 1.0);
        let beta = rand_f32_vec(0x970 + m as u64, m * 24 * 3, 1.5);
        let a_log = rand_bf16_vec(0x980, 24, 0.5);
        let dt_bias = rand_bf16_vec(0x990, 24, 0.5);
        let o_norm = rand_bf16_vec(0x9a0, 24 * 64, 1.0);
        let qd = tri!(k.upload(&q));
        let kd = tri!(k.upload(&kk));
        let vd = tri!(k.upload(&v));
        let gd = tri!(k.upload(&gate));
        let decd = tri!(k.upload(&decay));
        let bd = tri!(k.upload(&beta));
        let ad = tri!(k.upload(&a_log));
        let dtd = tri!(k.upload(&dt_bias));
        let ond = tri!(k.upload(&o_norm));
        let zeros = vec![0f32; 24 * 64 * 128];
        let state = tri!(k.upload(&zeros));
        let out = tri!(k.alloc_device(m * 24 * 64 * 2));
        let args = vec![
            p(qd.ptr()),
            p(kd.ptr()),
            p(vd.ptr()),
            p(gd.ptr()),
            p(decd.ptr()),
            p(bd.ptr()),
            p(ad.ptr()),
            p(dtd.ptr()),
            p(ond.ptr()),
            p(state.ptr()),
            p(0),
            p(out.ptr()),
            a32(m),
        ];
        let grid = (24, 1, 1);
        tri!(k.raw_launch(RawModule::Gdp, "gdp_delta_h3_gate_norm_kernel", &args, grid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got_u16 = tri!(k.read::<u16>(&out, m * 24 * 64));
        let got_state = tri!(k.read::<f32>(&state, 24 * 64 * 128));
        let (exp_out, exp_state) =
            ref_gdp_delta(&q, &kk, &v, &gate, &decay, &beta, &a_log, &dt_bias, &o_norm, m);
        let eo = max_abs_u16(&got_u16, &exp_out);
        let es = max_abs_f32(&got_state, &exp_state);
        let err = eo.max(es);
        let bytes = (m * (24 * 128 + 24 * 3 * 128 + 24 * 3 * 64 + 24 * 64) * 2
            + m * (24 + 72) * 4
            + 24 * 64 * 128 * 4 * 2
            + 24 * 64 * 2
            + (24 * 2 + 24 * 2 + 24 * 64 * 2)) as u64;
        let flops = (m * 24 * 3 * 2 * 64 * 128 * 2) as u64;
        let shape_s = format!("M={m}");
        bench_case(k, "gdp_delta_h3_gate_norm", &shape_s, bytes, flops, err, 0.05, || {
            tri!(k.raw_launch(RawModule::Gdp, "gdp_delta_h3_gate_norm_kernel", &args, grid, (256, 1, 1)));
            Ok(())
        })?;
        drop((qd, kd, vd, gd, decd, bd, ad, dtd, ond, out, state));
    }
    Ok(())
}

fn run_dsa(k: &Kernels) -> Result<(), Box<dyn std::error::Error>> {
    for &pos in &[2048usize, 32768usize] {
        let n_keys = pos + 1;
        let q_pos = pos;
        let mut r = Rng::new(0xa00 + pos as u64);
        let q_idx = rand_bf16_vec(0xa10 + pos as u64, 512, 0.5);
        let w_h = rand_bf16_vec(0xa20 + pos as u64, 4, 0.7);
        let mut k_cache = vec![0u8; n_keys * 132];
        for j in 0..n_keys {
            let base = j * 132;
            for d in 0..128 {
                let fv = r.f32() * 0.4;
                k_cache[base + d] = f32_to_fp8_e4m3(fv);
            }
            let sc = 0.05f32;
            k_cache[base + 128..base + 132].copy_from_slice(&sc.to_le_bytes());
        }
        let qd = tri!(k.upload(&q_idx));
        let wd = tri!(k.upload(&w_h));
        let kd = tri!(k.upload_u8(&k_cache));
        let scores = tri!(k.alloc_device(n_keys * 4));
        let sargs = vec![
            p(qd.ptr()),
            p(wd.ptr()),
            p(kd.ptr()),
            a32(n_keys),
            a32(q_pos),
            p(scores.ptr()),
        ];
        let sgrid = (ceil_div(n_keys, 8), 1, 1);
        tri!(k.raw_launch(RawModule::Dsa, "dsa_indexer_scores_fp8_kernel", &sargs, sgrid, (256, 1, 1)));
        tri!(k.sync_stream());
        let got_scores = tri!(k.read::<f32>(&scores, n_keys));
        let exp_scores = ref_indexer_scores(&q_idx, &w_h, &k_cache, n_keys, q_pos);
        let err_s = max_abs_f32(&got_scores, &exp_scores);
        let bytes_s = (n_keys * 132 + 1024 + 8 + n_keys * 4) as u64;
        let flops_s = (n_keys * 4 * 128 * 2) as u64;
        let shape_s = format!("pos={pos} n_keys={n_keys}");
        bench_case(k, "dsa_indexer_scores_fp8", &shape_s, bytes_s, flops_s, err_s, 0.02, || {
            tri!(k.raw_launch(RawModule::Dsa, "dsa_indexer_scores_fp8_kernel", &sargs, sgrid, (256, 1, 1)));
            Ok(())
        })?;

        let topk = 2048usize;
        let idx_buf = tri!(k.alloc_device(topk * 4));
        let targs = vec![p(scores.ptr()), a32(n_keys), a32(topk), p(idx_buf.ptr())];
        tri!(k.raw_launch(RawModule::Dsa, "dsa_indexer_topk2048_kernel", &targs, (1, 1, 1), (256, 1, 1)));
        tri!(k.sync_stream());
        let got_idx = tri!(k.read::<i32>(&idx_buf, topk));
        let mut exp_idx: Vec<i32> = (0..n_keys as i32).collect();
        exp_idx.sort_by(|&a, &b| {
            exp_scores[b as usize]
                .partial_cmp(&exp_scores[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        exp_idx.truncate(topk);
        let mut gs = got_idx.clone();
        let mut es = exp_idx.clone();
        gs.sort();
        es.sort();
        let set_err = if gs == es { 0.0 } else { 1.0 };
        let bytes_t = ((n_keys + topk) * 4) as u64;
        bench_case(k, "dsa_indexer_topk2048", &shape_s, bytes_t, 0, set_err, 1e-6, || {
            tri!(k.raw_launch(RawModule::Dsa, "dsa_indexer_topk2048_kernel", &targs, (1, 1, 1), (256, 1, 1)));
            Ok(())
        })?;

        let k_in = rand_bf16_vec(0xa30 + pos as u64, n_keys * 256, 0.5);
        let v_in = rand_bf16_vec(0xa40 + pos as u64, n_keys * 256, 0.5);
        let mut k_q = vec![0u8; n_keys * 128];
        let mut k_s = vec![0u16; n_keys * 16];
        let mut v_q = vec![0u8; n_keys * 128];
        let mut v_s = vec![0u16; n_keys * 16];
        tri!(k.dsa_kv_append_nvfp4(&k_in, &v_in, &mut k_q, &mut k_s, &mut v_q, &mut v_s, 0, n_keys));
        let q = rand_bf16_vec(0xa50 + pos as u64, 16 * 256, 0.5);
        let qdev = tri!(k.upload(&q));
        let kqdev = tri!(k.upload_u8(&k_q));
        let ksdev = tri!(k.upload(&k_s));
        let vqdev = tri!(k.upload_u8(&v_q));
        let vsdev = tri!(k.upload(&v_s));
        let idx_pos = tri!(k.upload(&got_idx));
        let out = tri!(k.alloc_device(16 * 256 * 2));
        let aargs = vec![
            p(qdev.ptr()),
            p(kqdev.ptr()),
            p(ksdev.ptr()),
            p(vqdev.ptr()),
            p(vsdev.ptr()),
            p(idx_pos.ptr()),
            a32(topk),
            p(out.ptr()),
        ];
        tri!(k.raw_launch(RawModule::Dsa, "dsa_mqa_attn_nvfp4_kernel", &aargs, (16, 1, 1), (32, 1, 1)));
        tri!(k.sync_stream());
        let got_a = tri!(k.read::<u16>(&out, 16 * 256));
        let exp_a = ref_attn_nvfp4_selected(&q, &k_q, &k_s, &v_q, &v_s, &got_idx);
        let err_a = max_abs_u16(&got_a, &exp_a);
        let bytes_a = (16 * 256 * 2 + topk * 320 + 16 * 256 * 2) as u64;
        let flops_a = (2 * 16 * topk * 256 * 2) as u64;
        bench_case(k, "dsa_mqa_attn_nvfp4", &shape_s, bytes_a, flops_a, err_a, 0.05, || {
            tri!(k.raw_launch(RawModule::Dsa, "dsa_mqa_attn_nvfp4_kernel", &aargs, (16, 1, 1), (32, 1, 1)));
            Ok(())
        })?;
        drop((qd, wd, kd, scores, idx_buf, qdev, kqdev, ksdev, vqdev, vsdev, idx_pos, out));
    }
    Ok(())
}

fn run_wide(k: &Kernels) -> Result<(), Box<dyn std::error::Error>> {
    let dim = 3072usize;
    for &m in &[1usize, 4usize] {
        let streams = rand_f32_vec(0xb00 + m as u64, m * 3 * dim, 0.4);
        let read_logit = rand_bf16_vec(0xb10 + m as u64, 3, 1.0);
        let write_logit = rand_bf16_vec(0xb20 + m as u64, 3, 1.0);
        let retention = rand_bf16_vec(0xb30 + m as u64, 3, 1.0);
        let norm_w = rand_bf16_vec(0xb40 + m as u64, dim, 1.0);
        let delta = rand_bf16_vec(0xb50 + m as u64, m * dim, 0.5);
        let extra = rand_bf16_vec(0xb60 + m as u64, m * dim, 0.5);
        let sd = tri!(k.upload(&streams));
        let rd = tri!(k.upload(&read_logit));
        let wd = tri!(k.upload(&write_logit));
        let retd = tri!(k.upload(&retention));
        let nwd = tri!(k.upload(&norm_w));
        let dd = tri!(k.upload(&delta));
        let ed = tri!(k.upload(&extra));
        let out_read = tri!(k.alloc_device(m * dim * 2));
        let out_write = tri!(k.alloc_device(m * 3 * dim * 4));
        let rargs = vec![
            p(sd.ptr()),
            p(rd.ptr()),
            p(nwd.ptr()),
            p(out_read.ptr()),
            a32(m),
            a32(dim),
            af(1e-5),
        ];
        tri!(k.raw_launch(
            RawModule::Norm,
            "wide_residual_read_norm_f32_kernel",
            &rargs,
            (m as u32, 1, 1),
            (256, 1, 1),
        ));
        tri!(k.sync_stream());
        let got_r = tri!(k.read::<u16>(&out_read, m * dim));
        let exp_r = ref_wide_read(&streams, &read_logit, &norm_w, m, dim, 1e-5);
        let err_r = max_abs_u16(&got_r, &exp_r);
        let bytes_r = (m * 3 * dim * 4 + 3 * 2 + dim * 2 + m * dim * 2) as u64;
        let shape_s = format!("dim={dim} M={m}");
        bench_case(k, "wide_residual_read_norm", &shape_s, bytes_r, 0, err_r, 0.04, || {
            tri!(k.raw_launch(
                RawModule::Norm,
                "wide_residual_read_norm_f32_kernel",
                &rargs,
                (m as u32, 1, 1),
                (256, 1, 1),
            ));
            Ok(())
        })?;

        let wargs = vec![
            p(sd.ptr()),
            p(wd.ptr()),
            p(retd.ptr()),
            p(dd.ptr()),
            p(ed.ptr()),
            p(out_write.ptr()),
            a32(m),
            a32(dim),
            af(0.1f32),
        ];
        tri!(k.raw_launch(
            RawModule::Norm,
            "wide_residual_write_f32_kernel",
            &wargs,
            (m as u32, 1, 1),
            (256, 1, 1),
        ));
        tri!(k.sync_stream());
        let got_w = tri!(k.read::<f32>(&out_write, m * 3 * dim));
        let exp_w = ref_wide_write(&streams, &write_logit, &retention, &delta, &extra, m, dim, 0.1);
        let err_w = max_abs_f32(&got_w, &exp_w);
        let bytes_w = (m * 3 * dim * 4 * 2 + m * dim * 2 * 2 + 6) as u64;
        bench_case(k, "wide_residual_write", &shape_s, bytes_w, 0, err_w, 0.02, || {
            tri!(k.raw_launch(
                RawModule::Norm,
                "wide_residual_write_f32_kernel",
                &wargs,
                (m as u32, 1, 1),
                (256, 1, 1),
            ));
            Ok(())
        })?;
        drop((sd, rd, wd, retd, nwd, dd, ed, out_read, out_write, got_r, got_w));
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let k = tri!(Kernels::new());
    println!(
        "{:<28} {:<24} {:>10} {:>9} {:>10} {:>8} {:>11} {:>9} {}",
        "kernel", "shape", "median_us", "GB/s", "TFLOPS", "%580GB/s", "max_abs_err", "tol", "status"
    );
    run_dense(&k)?;
    run_moe(&k)?;
    run_gdp(&k)?;
    run_dsa(&k)?;
    run_wide(&k)?;
    println!("ALL_KERNELS_PASSED");
    Ok(())
}
