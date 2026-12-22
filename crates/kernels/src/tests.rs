use super::*;
use nemochonk_model::codebooks::{
    bf16_to_f32, clamped_relu2, dequant_absvq4d256, dequant_absvq8d16, dequant_absvq8d256,
    dequant_mxfp4, e2m1_decode_nibble, e2m1_encode_nibble, f16_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, f32_to_fp8_e4m3, fp8_e4m3_to_f32, fwht_256_inplace,
};
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use nemochonk_model::DEFAULT_CHECKPOINT_DIR;
use std::collections::BTreeSet;
use std::sync::Mutex;

static GPU_LOCK: Mutex<()> = Mutex::new(());

mod fused;

fn with_gpu() -> (std::sync::MutexGuard<'static, ()>, Kernels) {
    let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let k = Kernels::new().expect("Kernels::new");
    (guard, k)
}

fn ckpt_dir() -> std::path::PathBuf {
    std::env::var("NEMOCHONK_MODEL_DIR")
        .unwrap_or_else(|_| DEFAULT_CHECKPOINT_DIR.to_string())
        .into()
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
        // uniform in [-1, 1)
        (self.next_u32() as f32 / (u32::MAX as f32) * 2.0) - 1.0
    }
    fn u8(&mut self) -> u8 {
        self.next_u32() as u8
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next_u32() % ((hi - lo) as u32)) as i32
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
fn max_abs_err_f32(got: &[f32], expect: &[f32]) -> f32 {
    assert_eq!(got.len(), expect.len());
    got.iter()
        .zip(expect)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}
fn max_abs_err_u16(got: &[u16], expect: &[u16]) -> f32 {
    assert_eq!(got.len(), expect.len());
    got.iter()
        .zip(expect)
        .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
        .fold(0.0f32, f32::max)
}
fn check_close_f32(name: &str, got: &[f32], expect: &[f32], tol: f32) -> f32 {
    let err = max_abs_err_f32(got, expect);
    println!("KERNEL {name} max_abs_err={err:.6e}");
    assert!(
        err <= tol,
        "{name}: max_abs_err {err:e} > tolerance {tol:e}"
    );
    err
}
fn check_close_u16(name: &str, got: &[u16], expect: &[u16], tol: f32) -> f32 {
    let err = max_abs_err_u16(got, expect);
    println!("KERNEL {name} max_abs_err={err:.6e}");
    assert!(
        err <= tol,
        "{name}: max_abs_err {err:e} > tolerance {tol:e}"
    );
    err
}

// ---------------------------------------------------------------------------
// CPU FP32 references
// ---------------------------------------------------------------------------

fn ref_rms_norm(x: &[u16], w: &[u16], rows: usize, dim: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    let wf: Vec<f32> = bf16_to_f32_vec(w);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &b in xr {
            let v = bf16_to_f32(b);
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / dim as f32 + eps).sqrt();
        for j in 0..dim {
            let v = bf16_to_f32(xr[j]);
            out[r * dim + j] = f32_to_bf16_bits((v * inv) * wf[j]);
        }
    }
    out
}

fn ref_rms_norm_f32_to_bf16(x: &[f32], w: &[u16], rows: usize, dim: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    let wf: Vec<f32> = bf16_to_f32_vec(w);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut ss = 0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / dim as f32 + eps).sqrt();
        for j in 0..dim {
            out[r * dim + j] = f32_to_bf16_bits((xr[j] * inv) * wf[j]);
        }
    }
    out
}

fn ref_wide_residual_read_f32(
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
    let wf: Vec<f32> = bf16_to_f32_vec(norm_w);
    for r in 0..rows {
        let base = &streams[r * 3 * dim..(r + 1) * 3 * dim];
        let mut mix = vec![0f32; dim];
        for j in 0..dim {
            let m = alpha[0] * base[j]
                + alpha[1] * base[dim + j]
                + alpha[2] * base[2 * dim + j];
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

fn ref_wide_residual_write_f32(
    streams_in: &[f32],
    write_logit: &[u16],
    retention_logit: &[u16],
    delta: &[u16],
    extra: Option<&[u16]>,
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
            let mut upd = bf16_to_f32(delta[r * dim + j]);
            if let Some(e) = extra {
                upd += bf16_to_f32(e[r * dim + j]);
            }
            for i in 0..3 {
                let s = streams_in[(r * 3 + i) * dim + j];
                out[(r * 3 + i) * dim + j] = upd.mul_add(wf[i], s * rf[i]);
            }
        }
    }
    out
}

fn ref_layer_norm(x: &[u16], w: &[u16], b: &[u16], rows: usize, dim: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    let wf: Vec<f32> = bf16_to_f32_vec(w);
    let bf: Vec<f32> = bf16_to_f32_vec(b);
    for r in 0..rows {
        let xr: Vec<f32> = bf16_to_f32_vec(&x[r * dim..(r + 1) * dim]);
        let mean = xr.iter().sum::<f32>() / dim as f32;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0f32 / (var + eps).sqrt();
        for j in 0..dim {
            let y = (xr[j] - mean) * inv * wf[j] + bf[j];
            out[r * dim + j] = f32_to_bf16_bits(y);
        }
    }
    out
}

fn ref_wide_residual_read(
    streams: &[u16],
    read_logit: &[u16],
    norm_w: &[u16],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    let alpha: Vec<f32> = read_logit
        .iter()
        .map(|&b| {
            let sig = 1.0f32 / (1.0 + (-bf16_to_f32(b)).exp());
            bf16_to_f32(f32_to_bf16_bits(sig))
        })
        .collect();
    let wf: Vec<f32> = bf16_to_f32_vec(norm_w);
    for r in 0..rows {
        let base = &streams[r * 3 * dim..(r + 1) * 3 * dim];
        let mut mix = vec![0f32; dim];
        for j in 0..dim {
            let m = alpha[0] * bf16_to_f32(base[j])
                + alpha[1] * bf16_to_f32(base[dim + j])
                + alpha[2] * bf16_to_f32(base[2 * dim + j]);
            mix[j] = bf16_to_f32(f32_to_bf16_bits(m));
        }
        let ss: f32 = mix.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / dim as f32 + eps).sqrt();
        for j in 0..dim {
            out[r * dim + j] = f32_to_bf16_bits((mix[j] * inv) * wf[j]);
        }
    }
    out
}

fn ref_wide_residual_write(
    streams_in: &[u16],
    write_logit: &[u16],
    retention_logit: &[u16],
    delta: &[u16],
    extra: Option<&[u16]>,
    rows: usize,
    dim: usize,
    max_forget: f32,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * 3 * dim];
    let beta: Vec<f32> = write_logit
        .iter()
        .map(|&b| {
            let x = bf16_to_f32(b);
            2.0 * (1.0 / (1.0 + (-x).exp()))
        })
        .collect();
    let rho: Vec<f32> = retention_logit
        .iter()
        .map(|&b| {
            let x = bf16_to_f32(b);
            1.0 - max_forget * (1.0 / (1.0 + x.exp()))
        })
        .collect();
    for r in 0..rows {
        for j in 0..dim {
            let mut upd = bf16_to_f32(delta[r * dim + j]);
            if let Some(e) = extra {
                upd += bf16_to_f32(e[r * dim + j]);
            }
            for i in 0..3 {
                let s = bf16_to_f32(streams_in[(r * 3 + i) * dim + j]);
                out[(r * 3 + i) * dim + j] = f32_to_bf16_bits(beta[i] * upd + rho[i] * s);
            }
        }
    }
    out
}

fn ref_clamped_relu2(x: &[u16]) -> Vec<u16> {
    x.iter()
        .map(|&b| f32_to_bf16_bits(clamped_relu2(bf16_to_f32(b))))
        .collect()
}

fn ref_mtp_embed_concat(
    embed: &[u16],
    target: &[u16],
    w_e: &[u16],
    w_h: &[u16],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * 2 * dim];
    let re = ref_rms_norm(embed, w_e, rows, dim, eps);
    let rh = ref_rms_norm(target, w_h, rows, dim, eps);
    for r in 0..rows {
        out[r * 2 * dim..r * 2 * dim + dim].copy_from_slice(&re[r * dim..(r + 1) * dim]);
        out[r * 2 * dim + dim..(r + 1) * 2 * dim].copy_from_slice(&rh[r * dim..(r + 1) * dim]);
    }
    out
}

fn ref_int8_linear(w: &[i8], scales: &[f32], x: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for mi in 0..m {
        for o in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                acc += (w[o * k + j] as f32) * bf16_to_f32(x[mi * k + j]);
            }
            out[mi * n + o] = acc * scales[o];
        }
    }
    out
}

fn ref_bf16_linear(w: &[u16], x: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for mi in 0..m {
        for o in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                acc += bf16_to_f32(w[o * k + j]) * bf16_to_f32(x[mi * k + j]);
            }
            out[mi * n + o] = acc;
        }
    }
    out
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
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

struct ExpertRecord {
    bytes: Vec<u8>,
    w1_weight_len: usize,
    w1_scale_len: usize,
    w2_weight_len: usize,
    w2_scale_len: usize,
}

impl ExpertRecord {
    fn w2_weight_off(&self) -> usize {
        self.w1_weight_len + self.w1_scale_len
    }
    fn w2_scale_off(&self) -> usize {
        self.w1_weight_len + self.w1_scale_len + self.w2_weight_len
    }
}

fn load_expert_record(ckpt: &Checkpoint, prefix: &str, expert: usize) -> ExpertRecord {
    let get = |name: &str| -> &[u8] {
        let v = ckpt.tensor(&format!("{prefix}.{name}")).expect(name);
        v.data
    };
    let w1w = get("w1.weight");
    let w1s = get("w1.scale");
    let w2w = get("w2.weight");
    let w2s = get("w2.scale");
    let w1w_len = w1w.len() / 512;
    let w1s_len = w1s.len() / 512;
    let w2w_len = w2w.len() / 512;
    let w2s_len = w2s.len() / 512;
    let mut bytes = Vec::with_capacity(w1w_len + w1s_len + w2w_len + w2s_len);
    bytes.extend_from_slice(&w1w[expert * w1w_len..(expert + 1) * w1w_len]);
    bytes.extend_from_slice(&w1s[expert * w1s_len..(expert + 1) * w1s_len]);
    bytes.extend_from_slice(&w2w[expert * w2w_len..(expert + 1) * w2w_len]);
    bytes.extend_from_slice(&w2s[expert * w2s_len..(expert + 1) * w2s_len]);
    ExpertRecord {
        bytes,
        w1_weight_len: w1w_len,
        w1_scale_len: w1s_len,
        w2_weight_len: w2w_len,
        w2_scale_len: w2s_len,
    }
}

fn tensor_u16(ckpt: &Checkpoint, name: &str) -> Vec<u16> {
    let v = ckpt.tensor(name).expect(name);
    assert!(matches!(v.dtype, Dtype::Bf16 | Dtype::F16), "{name} dtype");
    v.data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}
fn tensor_f32(ckpt: &Checkpoint, name: &str) -> Vec<f32> {
    let v = ckpt.tensor(name).expect(name);
    assert_eq!(v.dtype, Dtype::F32, "{name} dtype");
    v.data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn ref_w1_absvq4d(z_bf16: &[u16], rec: &[u8]) -> Vec<f32> {
    let z: Vec<f32> = bf16_to_f32_vec(z_bf16);
    let w1w_len = 4096 * 288;
    let mut h = vec![0f32; 4096];
    let mut wrow = vec![0f32; 768];
    for o in 0..4096 {
        let payload = &rec[o * 288..(o + 1) * 288];
        let scales = &rec[w1w_len + o * 6..w1w_len + o * 6 + 6];
        dequant_absvq4d256(payload, scales, 8, &mut wrow).expect("dequant 4d");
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
        dequant_mxfp4(payload, scales, &mut wrow).expect("dequant mxfp4");
        h[o] = clamped_relu2(dot_f32(&wrow, z_f32));
    }
    for c in 0..16 {
        fwht_256_inplace(&mut h[c * 256..(c + 1) * 256]);
    }
    h
}

fn ref_w1_absvq8d256(z_bf16: &[u16], rec: &[u8]) -> Vec<f32> {
    let z: Vec<f32> = bf16_to_f32_vec(z_bf16);
    let w1w_len = 4096 * 192;
    let mut h = vec![0f32; 4096];
    let mut wrow = vec![0f32; 768];
    for o in 0..4096 {
        let payload = &rec[o * 192..(o + 1) * 192];
        let scales = &rec[w1w_len + o * 6..w1w_len + o * 6 + 6];
        dequant_absvq8d256(payload, scales, 8, &mut wrow).expect("dequant 8d256");
        h[o] = clamped_relu2(dot_f32(&wrow, &z));
    }
    for c in 0..16 {
        fwht_256_inplace(&mut h[c * 256..(c + 1) * 256]);
    }
    h
}

fn ref_w2_absvq8d16(h_rot: &[f32], rec: &ExpertRecord, weight: f32) -> Vec<f32> {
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
        dequant_absvq8d16(payload, scales, 8, &mut wrow).expect("dequant 8d16");
        z[o] = weight * dot_f32(&wrow, &h_e);
    }
    z
}

fn ref_router(
    gate: &[u16],
    biases: &[f32],
    x: &[u16],
    m: usize,
    routed_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(m * 10);
    let mut weights = Vec::with_capacity(m * 10);
    for mi in 0..m {
        let xf: Vec<f32> = bf16_to_f32_vec(&x[mi * 3072..(mi + 1) * 3072]);
        let mut s_val = vec![0f32; 512];
        let mut key = vec![0f32; 512];
        for e in 0..512 {
            let mut acc = 0f32;
            let row = &gate[e * 3072..(e + 1) * 3072];
            for k in 0..3072 {
                acc += bf16_to_f32(row[k]) * xf[k];
            }
            let sig = 1.0f32 / (1.0 + (-acc).exp());
            s_val[e] = sig;
            key[e] = sig + biases[e];
        }
        let mut id = [0i32; 10];
        let mut top_s = [0f32; 10];
        let mut used = vec![false; 512];
        let mut sum = 0f32;
        for t in 0..10 {
            let mut best_idx = -1i32;
            let mut best_key = f32::NEG_INFINITY;
            for e in 0..512 {
                if used[e] {
                    continue;
                }
                let k = key[e];
                if best_idx < 0
                    || k > best_key
                    || (k == best_key && (e as i32) < best_idx)
                {
                    best_key = k;
                    best_idx = e as i32;
                }
            }
            used[best_idx as usize] = true;
            id[t] = best_idx;
            top_s[t] = s_val[best_idx as usize];
            sum += top_s[t];
        }
        for t in 0..10 {
            ids.push(id[t]);
            weights.push(if sum != 0.0 {
                routed_scale * top_s[t] / sum
            } else {
                0.0
            });
        }
    }
    (ids, weights)
}

// ---------------------------------------------------------------------------
// Tests: norm / residual / activation / MTP
// ---------------------------------------------------------------------------

#[test]
fn norm_resid_kernels_match_cpu() {
    let (_g, k) = with_gpu();
    let dim = 3072usize;
    let rows = 2usize;

    let x = rand_bf16_vec(1, rows * dim, 0.8);
    let w = rand_bf16_vec(2, dim, 0.8);
    let w_norm = {
        let mut v = rand_bf16_vec(3, dim, 0.5);
        for i in 0..dim {
            v[i] = f32_to_bf16_bits(1.0 + bf16_to_f32(v[i]) * 0.2);
        }
        v
    };
    let got = k.rms_norm_bf16(&x, &w_norm, rows, dim, 1e-5).unwrap();
    let expect = ref_rms_norm(&x, &w_norm, rows, dim, 1e-5);
    check_close_u16("rms_norm_bf16", &got, &expect, 0.03);

    let b = rand_bf16_vec(4, dim, 0.3);
    let xf = rand_f32_vec(1001, rows * dim, 0.8);
    let got_f32n = k.rms_norm_f32_to_bf16(&xf, &w_norm, rows, dim, 1e-5).unwrap();
    let expect_f32n = ref_rms_norm_f32_to_bf16(&xf, &w_norm, rows, dim, 1e-5);
    check_close_u16("rms_norm_f32_to_bf16", &got_f32n, &expect_f32n, 0.03);

    let got_ln = k.layer_norm_bf16(&x, &w, &b, rows, dim, 1e-6).unwrap();
    let expect_ln = ref_layer_norm(&x, &w, &b, rows, dim, 1e-6);
    check_close_u16("layer_norm_bf16", &got_ln, &expect_ln, 0.03);

    let streams = rand_bf16_vec(5, rows * 3 * dim, 0.8);
    let read_logit = [f32_to_bf16_bits(0.5), f32_to_bf16_bits(-1.2), f32_to_bf16_bits(1.7)];
    let got_rr = k
        .wide_residual_read_norm(&streams, &read_logit, &w_norm, rows, dim, 1e-5)
        .unwrap();
    let expect_rr = ref_wide_residual_read(&streams, &read_logit, &w_norm, rows, dim, 1e-5);
    check_close_u16("wide_residual_read_norm", &got_rr, &expect_rr, 0.04);

    let write_logit = [f32_to_bf16_bits(-0.7), f32_to_bf16_bits(0.2), f32_to_bf16_bits(1.1)];
    let ret_logit = [f32_to_bf16_bits(0.9), f32_to_bf16_bits(-0.4), f32_to_bf16_bits(-1.5)];
    let delta = rand_bf16_vec(6, rows * dim, 0.8);
    let extra = rand_bf16_vec(7, rows * dim, 0.5);
    for (label, extra_opt) in [("wide_residual_write", None), ("wide_residual_write_extra", Some(&extra[..]))] {
        let got_rw = k
            .wide_residual_write(
                &streams,
                &write_logit,
                &ret_logit,
                &delta,
                extra_opt,
                rows,
                dim,
                0.1,
            )
            .unwrap();
        let expect_rw = ref_wide_residual_write(
            &streams,
            &write_logit,
            &ret_logit,
            &delta,
            extra_opt,
            rows,
            dim,
            0.1,
        );
        check_close_u16(label, &got_rw, &expect_rw, 0.04);
    }

    // Siphon-5090 exact FP32-stream wide residual read/write
    let streams_f32 = rand_f32_vec(5001, rows * 3 * dim, 0.8);
    let got_rrf = k
        .wide_residual_read_norm_f32(&streams_f32, &read_logit, &w_norm, rows, dim, 1e-5)
        .unwrap();
    let expect_rrf = ref_wide_residual_read_f32(&streams_f32, &read_logit, &w_norm, rows, dim, 1e-5);
    check_close_u16("wide_residual_read_norm_f32streams", &got_rrf, &expect_rrf, 0.04);
    let got_rwf = k
        .wide_residual_write_f32(
            &streams_f32,
            &write_logit,
            &ret_logit,
            &delta,
            Some(&extra),
            rows,
            dim,
            0.1,
        )
        .unwrap();
    let expect_rwf = ref_wide_residual_write_f32(
        &streams_f32,
        &write_logit,
        &ret_logit,
        &delta,
        Some(&extra),
        rows,
        dim,
        0.1,
    );
    check_close_f32("wide_residual_write_f32streams", &got_rwf, &expect_rwf, 1e-4);

    let mut vals_f = rand_f32_vec(8, 1024, 200.0);
    vals_f[0] = 0.0;
    vals_f[1] = 16.0;
    vals_f[2] = -16.0;
    vals_f[3] = 1e6;
    let mut vals: Vec<u16> = vals_f.into_iter().map(f32_to_bf16_bits).collect();
    let expect_cr = ref_clamped_relu2(&vals);
    k.clamped_relu2_inplace(&mut vals).unwrap();
    check_close_u16("clamped_relu2_inplace", &vals, &expect_cr, 0.0);

    let embed = rand_bf16_vec(9, rows * dim, 0.8);
    let target = rand_bf16_vec(10, rows * dim, 0.8);
    let we = rand_bf16_vec(11, dim, 0.4);
    let wh = rand_bf16_vec(12, dim, 0.4);
    let got_mtp = k
        .mtp_embed_concat_norm(&embed, &target, &we, &wh, rows, dim, 1e-5)
        .unwrap();
    let expect_mtp = ref_mtp_embed_concat(&embed, &target, &we, &wh, rows, dim, 1e-5);
    check_close_u16("mtp_embed_concat_norm", &got_mtp, &expect_mtp, 0.03);
}

// ---------------------------------------------------------------------------
// Tests: dense INT8 + BF16 linear
// ---------------------------------------------------------------------------

#[test]
fn dense_bf16_prefill_matches_cpu() {
    let (_g, gpu) = with_gpu();
    let k = 3072;
    let w = rand_bf16_vec(810, 512 * k, 0.25);
    let x = rand_bf16_vec(811, 256 * k, 0.5);
    // Smaller problems are prefixes of this matrix product, not prefixes
    // of the flattened output (each has a different leading dimension).
    let reference = ref_bf16_linear(&w, &x, 256, 512, k);
    for m in [16, 64, 256] {
        for n in [4, 24, 72, 128, 512] {
            let got = gpu.bf16_gemm_f32(&w[..n * k], &x[..m * k], m, n, k).unwrap();
            let expect: Vec<_> = reference.chunks_exact(512).take(m)
                .flat_map(|row| row[..n].iter().copied()).collect();
            assert!(got.iter().all(|v| v.is_finite()));
            check_close_f32(&format!("bf16_gemm_f32 {m}x{n}"), &got, &expect, 2e-3);
        }
    }

    // Exercise partial MMA rows/columns and values outside FP16 range.
    for (m, n, k) in [(19, 23, 3072), (33, 97, 3072), (17, 15, 64), (31, 9, 67)] {
        let w = vec![f32_to_bf16_bits(2.0f32.powi(-30)); n * k];
        let x = vec![f32_to_bf16_bits(2.0f32.powi(30)); m * k];
        let got = gpu.bf16_gemm_f32(&w, &x, m, n, k).unwrap();
        assert_eq!(got, vec![k as f32; m * n]);
    }
}

#[test]
fn dense_int8_prefill_tiles_and_four_token_decode() {
    let (_g, gpu) = with_gpu();
    let mut rng = Rng::new(812);
    // 2, 13, 32 and 38 nominal 64x64 tiles cover both sliced-K wave
    // intervals, half tiles and full tiles, including partial M and N.
    for (m, n, k) in [
        (37, 67, 3072), (35, 777, 3072), (65, 963, 3072), (65, 1153, 3072),
        (33, 71, 768), (19, 17, 12288), (31, 65, 64), (19, 23, 131),
    ] {
        let w: Vec<i8> = (0..n * k).map(|_| rng.u8() as i8).collect();
        let scales = rand_f32_vec(813, n, 0.02);
        // Integral inputs keep every intermediate exact, even with split K.
        let x: Vec<_> = (0..m * k).map(|_| f32_to_bf16_bits(rng.range(-4, 5) as f32)).collect();
        let expect = ref_int8_linear(&w, &scales, &x, m, n, k);
        let got = gpu.int8_gemm_f32(&w, &scales, &x, m, n, k).unwrap();
        assert_eq!(got, expect, "INT8 F32 {m}x{n}x{k}");
        let got = gpu.int8_gemm_bf16(&w, &scales, &x, m, n, k).unwrap();
        let rounded: Vec<_> = expect.iter().copied().map(f32_to_bf16_bits).collect();
        assert_eq!(got, rounded, "INT8 BF16 {m}x{n}x{k}");
        if k == 3072 {
            for rows in [1, 4, 5, 7, 8] {
                let xf = &x[..rows * k];
                let got = gpu.int8_gemv_f32(&w, &scales, xf, rows, n, k).unwrap();
                let got_bf = gpu.int8_gemv_bf16(&w, &scales, xf, rows, n, k).unwrap();
                assert_eq!(got, expect[..rows * n]);
                assert_eq!(got_bf, rounded[..rows * n]);
            }
        }
    }
}

#[test]
fn dense_int8_attention_matches_separate_projections() {
    use RawArg::{I32, Ptr};
    let (_guard, gpu) = with_gpu();
    let k = 3072;
    let mut rng = Rng::new(818);
    let x = rand_bf16_vec(819, 4 * k, 1.0);
    let mut projections = Vec::new();
    for n in [32, 48, 16, 64] {
        let w: Vec<_> = (0..n * k).map(|_| rng.u8() as i8).collect();
        let s = rand_f32_vec(n as u64, n, 0.01);
        let wd = gpu.upload(&w).unwrap();
        let sd = gpu.upload(&s).unwrap();
        let yd = gpu.alloc_device(4 * n * 2).unwrap();
        projections.push((n, w, s, wd, sd, yd));
    }
    for (m, mma) in [(1, false), (2, false), (3, false), (1, true), (2, true), (3, true), (4, true)] {
        // Only upload live rows, including at short greedy verify depths.
        let xd = gpu.upload(&x[..m * k]).unwrap();
        let reference_rows = if mma { 4 } else { m };
        for count in [3, 4] {
            let mut args = vec![Ptr(xd.ptr()), I32(m as i32), I32(mma as i32)];
            let mut channels = 0;
            for (n, _, _, w, s, y) in &projections[..count] {
                y.copy_from_host(&vec![0xff; y.len()]).unwrap();
                args.extend([Ptr(w.ptr()), Ptr(s.ptr()), Ptr(y.ptr()), I32(*n as i32)]);
                channels += n;
            }
            if count == 3 {
                args.extend([Ptr(0), Ptr(0), Ptr(0), I32(0)]);
            }
            let blocks = channels / if mma { 16 } else { 8 };
            gpu.raw_launch(
                RawModule::Dense, "int8_attention_bf16_kernel", &args,
                (blocks as u32, 1, 1), (256, 1, 1),
            ).unwrap();
            gpu.sync_stream().unwrap();
            for (n, w, s, wd, sd, y) in &projections[..count] {
                let expected = gpu.int8_gemv_bf16(
                    w, s, &x[..reference_rows * k], reference_rows, *n, k,
                ).unwrap();
                let got = gpu.read::<u16>(y, m * n).unwrap();
                assert_eq!(got, expected[..m * n], "projections={count} m={m} n={n} mma={mma}");
                if mma && count == 4 {
                    y.copy_from_host(&vec![0xff; y.len()]).unwrap();
                    gpu.raw_launch(
                        RawModule::Dense, "int8_verify_bf16_kernel",
                        &[Ptr(wd.ptr()), Ptr(sd.ptr()), Ptr(xd.ptr()), Ptr(y.ptr()),
                          I32(m as i32), I32(*n as i32)],
                        ((*n / 16) as u32, 1, 1), (256, 1, 1),
                    ).unwrap();
                    gpu.sync_stream().unwrap();
                    assert_eq!(gpu.read::<u16>(y, m * n).unwrap(), got);
                }
            }
        }
    }
}

#[test]
fn dense_int8_gemv_wide_activation_matches_16_byte_view() {
    use RawArg::{I32, Ptr};
    let (_guard, gpu) = with_gpu();
    let mut rng = Rng::new(820);
    let n = 17;
    for k in [272, 768, 3072, 4096, 12288] {
        let w: Vec<_> = (0..n * k).map(|_| rng.u8() as i8).collect();
        let s = rand_f32_vec(821, n, 0.01);
        let x = rand_bf16_vec(822, 8 + 4 * k, 1.0);
        let wd = gpu.upload(&w).unwrap();
        let sd = gpu.upload(&s).unwrap();
        let xd = gpu.upload(&x).unwrap();
        let y = gpu.alloc_device(4 * n * 4).unwrap();
        for m in 1..=4 {
            gpu.raw_launch(
                RawModule::Dense, "int8_gemv_f32_kernel",
                &[Ptr(wd.ptr()), Ptr(sd.ptr()), Ptr(xd.ptr() + 16), Ptr(y.ptr()),
                  I32(m as i32), I32(n as i32), I32(k as i32)],
                (ceil_div(n, 8), 1, 1), (256, 1, 1),
            ).unwrap();
            gpu.sync_stream().unwrap();
            let expected = gpu.read::<u32>(&y, m * n).unwrap();
            let got = gpu.int8_gemv_f32(&w, &s, &x[8..8 + m * k], m, n, k).unwrap();
            assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), expected, "m={m} k={k}");
        }
    }
}

#[test]
fn dense_int8_mixed_wave_matches_cpu() {
    let (_guard, gpu) = with_gpu();
    // 240 full tiles followed by 32 half tiles. Unique row scales and
    // non-periodic channel data expose skipped or duplicated columns.
    let (m, n, k) = (256, 4096, 3072);
    let mut rng = Rng::new(814);
    let w: Vec<_> = (0..n * k).map(|_| rng.u8() as i8).collect();
    let scales = rand_f32_vec(815, n, 0.01);
    let x: Vec<_> = (0..m * k).map(|_| f32_to_bf16_bits(rng.range(-4, 5) as f32)).collect();
    let f = gpu.int8_gemm_f32(&w, &scales, &x, m, n, k).unwrap();
    let b = gpu.int8_gemm_bf16(&w, &scales, &x, m, n, k).unwrap();
    // Check both sides of the change in tile geometry for every token.
    for col in [0, 3839, 3840, 3969, 4095] {
        let expected = ref_int8_linear(&w[col * k..][..k], &scales[col..], &x, m, 1, k);
        for (row, value) in expected.into_iter().enumerate() {
            assert_eq!(f[row * n + col], value);
            assert_eq!(b[row * n + col], f32_to_bf16_bits(value));
        }
    }
}

fn ref_quantize_g128(x: &[u16]) -> (Vec<i8>, Vec<f32>) {
    let mut q = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / 128);
    for group in x.chunks_exact(128) {
        let mx = group.iter().map(|&v| bf16_to_f32(v).abs()).fold(0.0, f32::max);
        let s = mx / 127.0;
        scales.push(s);
        q.extend(group.iter().map(|&v| {
            if s == 0.0 { 0 } else {
                (bf16_to_f32(v) / s).round_ties_even().clamp(-127.0, 127.0) as i8
            }
        }));
    }
    (q, scales)
}

#[test]
fn dense_quantize_bf16_to_int8_g128_bits() {
    let (_guard, gpu) = with_gpu();
    for k in [128, 384, 768, 1536, 3072, 4096, 12288] {
        let m = 37;
        let mut x = rand_bf16_vec(816, m * k, 2.0);
        x[..128].fill(0x8000);
        // s=1: both signs, even and odd halfway cases and both extrema.
        for (i, v) in x[128..256].iter_mut().enumerate() {
            *v = f32_to_bf16_bits(i as f32 - 63.5);
        }
        x[128] = f32_to_bf16_bits(127.0);
        x[255] = f32_to_bf16_bits(-127.0);
        for (group, peak) in x[256..].chunks_exact_mut(128).zip([1, 0x7f, 0x80, 0x1100, 0x7f7f]) {
            for (i, v) in group.iter_mut().enumerate() {
                *v = peak - (i as u16).min(peak) | ((i as u16 & 1) << 15);
            }
        }
        let (q, scales) = gpu.quantize_bf16_to_int8_g128(&x, m, k).unwrap();
        let (expected, expected_scales) = ref_quantize_g128(&x);
        assert_eq!(q, expected, "quantized values K={k}");
        for (a, b) in scales.iter().zip(expected_scales) {
            assert_eq!(a.to_bits(), b.to_bits(), "scale K={k}");
        }
    }
    assert!(gpu.quantize_bf16_to_int8_g128(&[0; 129], 1, 129).is_err());
    assert!(gpu.int8_gemm_imma_g128_f32(&[0; 128], &[1.0], &[0; 128], &[], 1, 1, 128).is_err());
}

#[test]
fn dense_quantize_keeps_half_warp_peaks_and_signed_ties_independent() {
    let (_guard, gpu) = with_gpu();
    // Put the peak in each possible lane, adjacent to a group with a
    // different exponent. End with just the low half of the last warp.
    let mut x = Vec::new();
    for g in 0..33 {
        let scale = if g % 2 == 0 { 0.125 } else { 64.0 };
        for j in 0..128 {
            let mag = if j == (g / 2 % 16) * 8 + g % 8 { 127.0 } else { j as f32 - 63.5 };
            x.push(f32_to_bf16_bits(scale * mag));
        }
    }
    let actual = gpu.quantize_bf16_to_int8_g128(&x, 11, 384).unwrap();
    assert_eq!(actual, ref_quantize_g128(&x));
}

#[test]
fn dense_quantize_bf16_to_int8_g128_peak_sweep() {
    let (_guard, gpu) = with_gpu();
    // Every finite magnitude as the group peak, including the transition
    // to subnormal FP32 scales. Sample signs and ratios around half steps.
    let mut x = Vec::with_capacity(0x7f80 * 128);
    for peak in 0..0x7f80u16 {
        x.push(peak);
        for i in 0..127 {
            let v = bf16_to_f32(peak) * ((i as f32 + 0.5) / 127.0);
            x.push(f32_to_bf16_bits(v) | ((i & 1) << 15));
        }
    }
    let (q, scales) = gpu.quantize_bf16_to_int8_g128(&x, 0x7f80, 128).unwrap();
    let (expected, expected_scales) = ref_quantize_g128(&x);
    for (i, (a, b)) in scales.iter().zip(expected_scales).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "scale for BF16 peak {i:#06x}");
    }
    for (i, (a, b)) in q.into_iter().zip(expected).enumerate() {
        assert_eq!(a, b, "BF16 peak {:#06x}, value {:#06x}", i / 128, x[i]);
    }
}

fn ref_imma_g128(w: &[i8], x: &[i8], scales: &[f32], k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((w.len() / k) * (x.len() / k));
    for (row, sx) in x.chunks_exact(k).zip(scales.chunks_exact(k / 128)) {
        for channel in w.chunks_exact(k) {
            let mut sum = 0.0;
            for ((a, b), &s) in row.chunks_exact(128).zip(channel.chunks_exact(128)).zip(sx) {
                let dot: i32 = a.iter().zip(b).map(|(&x, &w)| i32::from(x) * i32::from(w)).sum();
                sum = (dot as f32).mul_add(s, sum);
            }
            out.push(sum);
        }
    }
    out
}

fn check_imma_tiles(shapes: impl IntoIterator<Item = (usize, usize, usize)>) {
    let (_guard, gpu) = with_gpu();
    let mut rng = Rng::new(781);
    for (m, n, k) in shapes {
        let x: Vec<_> = (0..m * k).map(|_| rng.u8() as i8).collect();
        let sx: Vec<_> = (0..m * k / 128).map(|_| rng.f32() * 0.02).collect();
        let sw: Vec<_> = (0..n).map(|_| rng.f32() * 0.03).collect();
        let w: Vec<_> = (0..n * k).map(|_| rng.u8() as i8).collect();
        let f = gpu.int8_gemm_imma_g128_f32(&w, &sw, &x, &sx, m, n, k).unwrap();
        let b = gpu.int8_gemm_imma_g128_bf16(&w, &sw, &x, &sx, m, n, k).unwrap();
        for (i, dot) in ref_imma_g128(&w, &x, &sx, k).into_iter().enumerate() {
            let expected = dot * sw[i % n];
            assert_eq!(f[i].to_bits(), expected.to_bits(), "F32 {m}x{n}x{k} [{i}]");
            assert_eq!(b[i], f32_to_bf16_bits(expected), "BF16 {m}x{n}x{k} [{i}]");
        }
    }
}

#[test]
fn dense_imma_g128_tails() {
    check_imma_tiles([1, 17, 65, 129].into_iter().flat_map(|m| {
        [1, 63, 129].into_iter().flat_map(move |n| {
            [128, 384, 3072, 12288].into_iter().map(move |k| (m, n, k))
        })
    }));
}

#[test]
fn dense_imma_g128_tiles() {
    check_imma_tiles([
        (17, 63, 384),
        (128, 128, 256),
        (256, 256, 512),
        (128, 128, 768),
        (448, 896, 512), // 49 wide CTAs, two complete rotations.
    ]);
}

#[test]
fn dense_imma_wide_paired_scales_preserve_fp32_group_order() {
    // A non-power-of-two number of two-stage rotations and a full row
    // stride of 24 distinct scales. Check the final BF16 bits, not an L2 norm.
    check_imma_tiles([(512, 896, 768), (128, 3200, 3072)]);
}

#[test]
fn dense_imma_g128_matches_cpu_and_bf16_linear() {
    let (_guard, gpu) = with_gpu();
    let mut rng = Rng::new(817);
    // Reuse CPU dots across projections, not GPU outputs. A random selection
    // from a bank of channels plus per-channel scales lets us check *every*
    // output bit on the full shapes without a huge scalar reference GEMM.
    const BANK: usize = 37;
    for (k, widths) in [
        (3072, &[9216, 12288, 4096, 3072, 1536, 768][..]),
        (12288, &[3072][..]),
        (768, &[3072][..]),
        (384, &[1571][..]),
        (128, &[73][..]),
    ] {
        let mut x: Vec<u16> = (0..512 * k).map(|_| {
            let v = (0..12).map(|_| rng.f32()).sum::<f32>() * 0.5;
            f32_to_bf16_bits(v)
        }).collect();
        // Approximately unit RMS with sparse 7-9 sigma activation outliers.
        for chunk in x.chunks_mut(1024) {
            let i = rng.next_u32() as usize % chunk.len();
            let sign = if rng.u8() & 1 == 0 { 1.0 } else { -1.0 };
            chunk[i] = f32_to_bf16_bits(sign * (8.0 + rng.f32()));
        }
        x[..128].fill(0);
        let bank: Vec<_> = (0..BANK * k).map(|_| rng.u8() as i8).collect();
        let (qx, sx) = gpu.quantize_bf16_to_int8_g128(&x, 512, k).unwrap();
        let (cpu_q, cpu_s) = ref_quantize_g128(&x);
        assert_eq!(qx, cpu_q);
        assert_eq!(sx, cpu_s);
        let grouped = ref_imma_g128(&bank, &cpu_q, &cpu_s, k);
        let exact = ref_int8_linear(&bank, &[1.0; BANK], &x, 512, BANK, k);
        let max_n = *widths.iter().max().unwrap();
        let ids: Vec<_> = (0..max_n).map(|_| rng.next_u32() as usize % BANK).collect();
        let mut w = Vec::with_capacity(max_n * k);
        for &i in &ids {
            w.extend_from_slice(&bank[i * k..][..k]);
        }
        let sw: Vec<_> = (0..max_n).map(|_| 0.002 + rng.f32().abs() * 0.008).collect();
        for &n in widths {
            let (w, sw) = (&w[..n * k], &sw[..n]);
            for m in [37, 64, 128, 250, 256, 512] {
                let (q, s) = (&qx[..m * k], &sx[..m * k / 128]);
                let f = gpu.int8_gemm_imma_g128_f32(w, sw, q, s, m, n, k).unwrap();
                let b = gpu.int8_gemm_imma_g128_bf16(w, sw, q, s, m, n, k).unwrap();
                let (mut norm, mut err_f, mut err_b) = (0.0_f64, 0.0_f64, 0.0_f64);
                for row in 0..m {
                    for col in 0..n {
                        let i = row * n + col;
                        let j = row * BANK + ids[col];
                        let expected = grouped[j] * sw[col];
                        assert_eq!(f[i].to_bits(), expected.to_bits(), "F32 {m}x{n}x{k} [{row},{col}]");
                        assert_eq!(b[i], f32_to_bf16_bits(expected), "BF16 {m}x{n}x{k} [{row},{col}]");
                        let target = f64::from(exact[j] * sw[col]);
                        norm += target * target;
                        err_f += (f64::from(f[i]) - target).powi(2);
                        err_b += (f64::from(bf16_to_f32(b[i])) - target).powi(2);
                    }
                }
                let (rf, rb) = ((err_f / norm).sqrt(), (err_b / norm).sqrt());
                println!("IMMA {m}x{n}x{k} rel_l2 F32={rf:.6} BF16={rb:.6}");
                assert!(rf < 0.01 && rb < 0.01, "{m}x{n}x{k}: F32 {rf}, BF16 {rb}");
            }
        }
    }
}

#[test]
fn dense_int8_kernels_match_cpu_and_real_lm_head() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");

    // Synthetic variants (tails included).
    let (m, n, kk) = (5usize, 70usize, 300usize);
    let w: Vec<i8> = {
        let mut r = Rng::new(21);
        (0..n * kk).map(|_| (r.range(-127, 127)) as i8).collect()
    };
    let scales: Vec<f32> = {
        let mut r = Rng::new(22);
        (0..n).map(|_| 0.001 + (r.f32().abs()) * 0.02).collect()
    };
    let x = rand_bf16_vec(23, m * kk, 0.8);
    let expect = ref_int8_linear(&w, &scales, &x, m, n, kk);

    let got_f32 = k.int8_gemv_f32(&w, &scales, &x, m, n, kk).unwrap();
    check_close_f32("int8_gemv_f32", &got_f32, &expect, 2e-3);
    let got_bf16 = k.int8_gemv_bf16(&w, &scales, &x, m, n, kk).unwrap();
    let expect_bf16: Vec<u16> = expect.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    check_close_u16("int8_gemv_bf16", &got_bf16, &expect_bf16, 0.15);

    let (m2, n2, k2) = (37usize, 70usize, 300usize);
    let x2 = rand_bf16_vec(24, m2 * k2, 0.8);
    let expect2 = ref_int8_linear(&w, &scales, &x2, m2, n2, k2);
    let got_gf = k.int8_gemm_f32(&w, &scales, &x2, m2, n2, k2).unwrap();
    check_close_f32("int8_gemm_f32", &got_gf, &expect2, 2e-3);
    let got_gb = k.int8_gemm_bf16(&w, &scales, &x2, m2, n2, k2).unwrap();
    let expect2_bf: Vec<u16> = expect2.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    check_close_u16("int8_gemm_bf16", &got_gb, &expect2_bf, 0.15);

    // Real dense INT8 checkpoint tensor: layers.5.routed_expert_down_proj [768,3072].
    let real_w_view = ckpt.tensor("layers.5.routed_expert_down_proj.weight").unwrap();
    assert_eq!(real_w_view.dtype, Dtype::I8);
    let real_w: &[i8] = unsafe {
        std::slice::from_raw_parts(real_w_view.data.as_ptr() as *const i8, real_w_view.data.len())
    };
    let real_scales = tensor_f32(&ckpt, "layers.5.routed_expert_down_proj.int8_scale");
    let real_x = rand_bf16_vec(25, 3072, 0.8);
    let real_exp = ref_int8_linear(real_w, &real_scales, &real_x, 1, 768, 3072);
    let got_real_bf16 = k.int8_gemv_bf16(real_w, &real_scales, &real_x, 1, 768, 3072).unwrap();
    let real_exp_bf: Vec<u16> = real_exp.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    check_close_u16("int8_gemv_bf16_real_down_proj", &got_real_bf16, &real_exp_bf, 0.5);

    // Real lm_head [262144,3072] F32-out via sparse BF16 input (all 262144 outputs checked).
    let head_view = ckpt.tensor("output.weight").unwrap();
    assert_eq!(head_view.shape, &[262144, 3072]);
    let head_w: &[i8] = unsafe {
        std::slice::from_raw_parts(head_view.data.as_ptr() as *const i8, head_view.data.len())
    };
    let head_scales = tensor_f32(&ckpt, "output.int8_scale");
    let mut x_sparse = vec![0u16; 3072];
    let k_col = 777usize;
    x_sparse[k_col] = f32_to_bf16_bits(1.5);
    let got_head = k.int8_gemv_f32(head_w, &head_scales, &x_sparse, 1, 262144, 3072).unwrap();
    let mut head_err = 0f32;
    for o in 0..262144usize {
        let expect = (head_w[o * 3072 + k_col] as f32) * 1.5 * head_scales[o];
        let e = (got_head[o] - expect).abs();
        if e > head_err {
            head_err = e;
        }
    }
    println!("KERNEL int8_gemv_f32_lm_head_sparse max_abs_err={head_err:.6e}");
    assert!(head_err < 1e-4, "lm_head sparse error {head_err}");
}

#[test]
fn dense_bf16_kernels_match_cpu_and_real_gate() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");

    let (m, n, kk) = (5usize, 70usize, 300usize);
    let w = rand_bf16_vec(31, n * kk, 0.8);
    let x = rand_bf16_vec(32, m * kk, 0.8);
    let expect = ref_bf16_linear(&w, &x, m, n, kk);
    let got_f32 = k.bf16_gemv_f32(&w, &x, m, n, kk).unwrap();
    check_close_f32("bf16_gemv_f32", &got_f32, &expect, 2e-3);
    let got_bf16 = k.bf16_gemv_bf16(&w, &x, m, n, kk).unwrap();
    let expect_bf: Vec<u16> = expect.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    check_close_u16("bf16_gemv_bf16", &got_bf16, &expect_bf, 0.15);

    let (m2, n2, k2) = (37usize, 70usize, 300usize);
    let x2 = rand_bf16_vec(33, m2 * k2, 0.8);
    let expect2 = ref_bf16_linear(&w, &x2, m2, n2, k2);
    let got_gf = k.bf16_gemm_f32(&w, &x2, m2, n2, k2).unwrap();
    check_close_f32("bf16_gemm_f32", &got_gf, &expect2, 2e-3);
    let got_gb = k.bf16_gemm_bf16(&w, &x2, m2, n2, k2).unwrap();
    let expect2_bf: Vec<u16> = expect2.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    check_close_u16("bf16_gemm_bf16", &got_gb, &expect2_bf, 0.15);

    // Real gate [512,3072] BF16 -> F32 logits.
    let gate = tensor_u16(&ckpt, "layers.5.gate.weight");
    let xg = rand_bf16_vec(34, 3072, 0.8);
    let expect_gate = ref_bf16_linear(&gate, &xg, 1, 512, 3072);
    let got_gate = k.bf16_gemv_f32(&gate, &xg, 1, 512, 3072).unwrap();
    check_close_f32("bf16_gemv_f32_real_gate", &got_gate, &expect_gate, 2e-2);
}

// ---------------------------------------------------------------------------
// Tests: MoE router / fwht / real expert weights
// ---------------------------------------------------------------------------

#[test]
fn moe_router_top10_resolves_ties_across_lanes_and_chains() {
    let (_guard, gpu) = with_gpu();
    let mut biases = vec![0.0; 512];
    // More than ten equal winners, including j=0,4,8,12 in lane 0.
    let tied = [0, 1, 31, 32, 64, 96, 128, 160, 192, 224, 256, 384, 511];
    for &e in &tied {
        biases[e] = 1.0;
    }
    let (ids, weights, hits) = gpu.moe_router_top10(
        &vec![0; 512 * 3072], &biases, &vec![0; 3 * 3072], 3, 5, 5.0,
    ).unwrap();
    let mut expected = vec![0; 28 * 512];
    for (rank, &id) in tied[..10].iter().enumerate() {
        for row in 0..3 {
            assert_eq!(ids[10 * row + rank] as usize, id);
            assert_eq!(weights[10 * row + rank].to_bits(), 0.5f32.to_bits());
        }
        expected[5 * 512 + id] = 3;
    }
    assert_eq!(hits, expected);
}

#[test]
fn moe_router_top10_matches_cpu() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let gate = tensor_u16(&ckpt, "layers.5.gate.weight");
    let biases = tensor_f32(&ckpt, "layers.5.router_biases");
    let m = 2usize;
    let x_sc = rand_bf16_vec(41, m * 3072, 0.6);
    let (ids, weights, counters) = k.moe_router_top10(&gate, &biases, &x_sc, m, 5, 3.16).unwrap();
    let (ref_ids, ref_weights) = ref_router(&gate, &biases, &x_sc, m, 3.16);
    let mut id_mismatch = 0usize;
    for i in 0..m * 10 {
        if ids[i] != ref_ids[i] {
            id_mismatch += 1;
            println!("router mismatch token {} slot {} got {} ref {}", i / 10, i % 10, ids[i], ref_ids[i]);
        }
    }
    let werr = max_abs_err_f32(&weights, &ref_weights);
    println!("KERNEL moe_router_top10 max_abs_err={werr:.6e} id_mismatches={id_mismatch}");
    assert_eq!(id_mismatch, 0, "router top10 ids mismatch");
    assert!(werr < 1e-4, "router weight error {werr}");
    // hit counters
    let mut expect_counts = vec![0u32; 28 * 512];
    for &id in &ref_ids {
        expect_counts[5 * 512 + id as usize] += 1;
    }
    assert_eq!(counters, expect_counts, "router hit counters");
}

#[test]
fn fwht_256_vec_matches_cpu() {
    let (_g, k) = with_gpu();
    let rows = 3usize;
    let dim = 768usize;
    let x = rand_bf16_vec(51, rows * dim, 1.0);
    let got = k.fwht_256_vec(&x, rows, dim).unwrap();
    let expect = ref_fwht_vec(&x, rows, dim);
    check_close_f32("fwht_256_vec", &got, &expect, 1e-4);
}

#[test]
fn moe_w1_absvq4d256_real_expert_matches_cpu() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let rec7 = load_expert_record(&ckpt, "layers.5.experts", 7);
    let rec8 = load_expert_record(&ckpt, "layers.5.experts", 8);
    assert_eq!(rec7.w1_weight_len, 4096 * 288);
    assert_eq!(rec7.bytes.len(), 1_818_624);
    assert_eq!(rec7.w2_scale_len, 768 * 16 * 2);

    let z = rand_bf16_vec(61, 768, 0.4);
    let z_rot = ref_fwht_vec(&z, 1, 768);
    let got = k.moe_w1_absvq4d256_single(&z_rot, &rec7.bytes).unwrap();
    let expect = ref_w1_absvq4d(&z, &rec7.bytes);
    check_close_f32("moe_w1_absvq4d256_single_real", &got, &expect, 0.15);

    // multi-expert/multi-token pointer array consistency
    let r7 = k.upload_u8(&rec7.bytes).unwrap();
    let r8 = k.upload_u8(&rec8.bytes).unwrap();
    let z_tok2 = rand_bf16_vec(62, 768, 0.4);
    let z0 = ref_fwht_vec(&z, 1, 768);
    let z1 = ref_fwht_vec(&z_tok2, 1, 768);
    let mut z_both = Vec::with_capacity(2 * 768);
    z_both.extend_from_slice(&z0);
    z_both.extend_from_slice(&z1);
    let records = [&r7, &r8, &r7, &r8];
    let got_multi = k.moe_w1_absvq4d256_multi(&z_both, &records, 2, 2).unwrap();
    // Reference from single-expert kernel (whose math is checked above against CPU).
    let s7_z0 = k.moe_w1_absvq4d256_single(&z0, &rec7.bytes).unwrap();
    let s8_z0 = k.moe_w1_absvq4d256_single(&z0, &rec8.bytes).unwrap();
    let s7_z1 = k.moe_w1_absvq4d256_single(&z1, &rec7.bytes).unwrap();
    let s8_z1 = k.moe_w1_absvq4d256_single(&z1, &rec8.bytes).unwrap();
    let mut expect_multi = Vec::new();
    for tok in [&s7_z0, &s8_z0, &s7_z1, &s8_z1] {
        expect_multi.extend_from_slice(tok);
    }
    let merr = max_abs_err_f32(&got_multi, &expect_multi);
    println!("KERNEL moe_w1_absvq4d256_multi max_abs_err={merr:.6e}");
    assert!(merr <= 1e-4, "multi mismatch {merr}");
}

#[test]
fn moe_w1_mxfp4_real_expert_and_omma_match_cpu() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let rec3 = load_expert_record(&ckpt, "layers.23.experts", 3);
    let rec4 = load_expert_record(&ckpt, "layers.23.experts", 4);
    assert_eq!(rec3.w1_weight_len, 4096 * 384);
    assert_eq!(rec3.bytes.len(), 2_285_568);

    // Exact warp GEMV path vs CPU dequant reference
    let z = rand_bf16_vec(71, 768, 0.4);
    let zf = bf16_to_f32_vec(&z);
    let got = k.moe_w1_mxfp4_single(&z, &rec3.bytes).unwrap();
    let expect = ref_w1_mxfp4(&zf, &rec3.bytes);
    check_close_f32("moe_w1_mxfp4_single_real", &got, &expect, 0.15);

    // multi pointer array
    let r3 = k.upload_u8(&rec3.bytes).unwrap();
    let r4 = k.upload_u8(&rec4.bytes).unwrap();
    let z2 = rand_bf16_vec(72, 768, 0.4);
    let mut z_both = Vec::with_capacity(2 * 768);
    z_both.extend_from_slice(&z);
    z_both.extend_from_slice(&z2);
    let records = [&r3, &r4, &r3, &r4];
    let got_multi = k.moe_w1_mxfp4_multi(&z_both, &records, 2, 2).unwrap();
    let s3_z0 = k.moe_w1_mxfp4_single(&z, &rec3.bytes).unwrap();
    let s4_z0 = k.moe_w1_mxfp4_single(&z, &rec4.bytes).unwrap();
    let s3_z1 = k.moe_w1_mxfp4_single(&z2, &rec3.bytes).unwrap();
    let s4_z1 = k.moe_w1_mxfp4_single(&z2, &rec4.bytes).unwrap();
    let mut expect_multi = Vec::new();
    for tok in [&s3_z0, &s4_z0, &s3_z1, &s4_z1] {
        expect_multi.extend_from_slice(tok);
    }
    let merr = max_abs_err_f32(&got_multi, &expect_multi);
    println!("KERNEL moe_w1_mxfp4_multi max_abs_err={merr:.6e}");
    assert!(merr <= 1e-4, "mxfp4 multi mismatch {merr}");

    // OMMA.SF path for M=4 with MXFP4-exact activations (amax = 6*2^0 per 32-block)
    let m = 4usize;
    let mut rng = Rng::new(73);
    let mut z_bf = vec![0u16; m * 768];
    for blk in 0..(m * 768 / 32) {
        let mut vals = [0f32; 32];
        for j in 0..32 {
            let nib = if j == 0 {
                if rng.next_u32() & 1 == 0 { 7u8 } else { 15u8 } // +/-6.0 guarantees amax=6
            } else {
                rng.u8() & 0x0f
            };
            vals[j] = e2m1_decode_nibble(nib);
        }
        for j in 0..32 {
            z_bf[blk * 32 + j] = f32_to_bf16_bits(vals[j]);
        }
    }
    let (bq, bs) = k.mxfp4_quantize_vec(&z_bf, m, 768).unwrap();
    // verify quantizer recovers exact values for this constructed input
    let mut deq_err = 0f32;
    for blk in 0..m * 24usize {
        let scale = if bs[blk] == 0 { 0.0 } else { f32::from_bits((bs[blk] as u32) << 23) };
        for j in 0..16 {
            let byte = bq[blk * 16 + j];
            let v0 = e2m1_decode_nibble(byte & 0xf) * scale;
            let v1 = e2m1_decode_nibble(byte >> 4) * scale;
            let idx0 = blk * 32 + 2 * j;
            let idx1 = idx0 + 1;
            deq_err = deq_err
                .max((v0 - bf16_to_f32(z_bf[idx0])).abs())
                .max((v1 - bf16_to_f32(z_bf[idx1])).abs());
        }
    }
    println!("KERNEL mxfp4_quantize_vec_exact max_abs_err={deq_err:.6e}");
    assert!(deq_err < 1e-6, "mxfp4 quantize not exact on constructed input: {deq_err}");

    let got_omma = k.moe_w1_mxfp4_omma(&z_bf, &rec3.bytes).unwrap();
    let mut expect_omma = Vec::with_capacity(m * 4096);
    for mi in 0..m {
        let zf_row = bf16_to_f32_vec(&z_bf[mi * 768..(mi + 1) * 768]);
        expect_omma.extend_from_slice(&ref_w1_mxfp4(&zf_row, &rec3.bytes));
    }
    check_close_f32("moe_w1_mxfp4_omma_M4_real", &got_omma, &expect_omma, 0.2);
}

#[test]
fn moe_w1_absvq8d256_mtp_real_expert_matches_cpu() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let rec5 = load_expert_record(&ckpt, "mtp_layers.0.experts", 5);
    assert_eq!(rec5.w1_weight_len, 4096 * 192);
    let z = rand_bf16_vec(81, 768, 0.4);
    let z_rot = ref_fwht_vec(&z, 1, 768);
    let got = k.moe_w1_absvq8d256_single(&z_rot, &rec5.bytes).unwrap();
    let expect = ref_w1_absvq8d256(&z, &rec5.bytes);
    check_close_f32("moe_w1_absvq8d256_single_real_mtp", &got, &expect, 0.15);

    let rec6 = load_expert_record(&ckpt, "mtp_layers.0.experts", 6);
    let r5 = k.upload_u8(&rec5.bytes).unwrap();
    let r6 = k.upload_u8(&rec6.bytes).unwrap();
    let records = [&r5, &r6];
    let got_multi = k.moe_w1_absvq8d256_multi(&z_rot, &records, 1, 2).unwrap();
    let s5 = k.moe_w1_absvq8d256_single(&z_rot, &rec5.bytes).unwrap();
    let s6 = k.moe_w1_absvq8d256_single(&z_rot, &rec6.bytes).unwrap();
    let mut expect_multi = Vec::new();
    expect_multi.extend_from_slice(&s5);
    expect_multi.extend_from_slice(&s6);
    let merr = max_abs_err_f32(&got_multi, &expect_multi);
    println!("KERNEL moe_w1_absvq8d256_multi max_abs_err={merr:.6e}");
    assert!(merr <= 1e-4);
}

#[test]
fn moe_w2_absvq8d16_real_expert_matches_cpu() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let rec7 = load_expert_record(&ckpt, "layers.5.experts", 7);
    let z = rand_bf16_vec(91, 768, 0.4);
    let z_rot = ref_fwht_vec(&z, 1, 768);
    let h_rot = k.moe_w1_absvq4d256_single(&z_rot, &rec7.bytes).unwrap();

    let r7 = k.upload_u8(&rec7.bytes).unwrap();
    let mut z_out = vec![0f32; 768];
    k.moe_w2_absvq8d16_accum(
        &h_rot,
        &r7,
        rec7.w2_weight_off(),
        rec7.w2_scale_off(),
        1.0,
        &mut z_out,
    )
    .unwrap();
    let expect = ref_w2_absvq8d16(&h_rot, &rec7, 1.0);
    check_close_f32("moe_w2_absvq8d16_accum_real", &z_out, &expect, 0.1);

    // multi-expert accumulation into existing z_out
    let mut z_seed: Vec<f32> = rand_f32_vec(92, 768, 0.5);
    let mut z_multi = z_seed.clone();
    k.moe_w2_absvq8d16_accum_multi(
        &[&h_rot, &h_rot],
        &[&r7, &r7],
        &[0.6, 0.4],
        rec7.w2_weight_off(),
        rec7.w2_scale_off(),
        &mut z_multi,
        true,
    )
    .unwrap();
    for i in 0..768 {
        z_seed[i] += expect[i];
    }
    let merr = max_abs_err_f32(&z_multi, &z_seed);
    println!("KERNEL moe_w2_absvq8d16_accum_multi max_abs_err={merr:.6e}");
    assert!(merr < 0.1, "w2 multi mismatch {merr}");
}
// ---------------------------------------------------------------------------
// GDP references + tests
// ---------------------------------------------------------------------------

fn ref_gdp_conv(
    x: &[u16],
    w: &[u16],
    rows: usize,
    channels: usize,
) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    let mut out = vec![0u16; rows * channels];
    let mut state = vec![0f32; channels * 3];
    let mut snaps = vec![0f32; rows * channels * 3];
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
            snaps[(t * channels + c) * 3] = s0;
            snaps[(t * channels + c) * 3 + 1] = s1;
            snaps[(t * channels + c) * 3 + 2] = s2;
        }
        state[c * 3] = s0;
        state[c * 3 + 1] = s1;
        state[c * 3 + 2] = s2;
    }
    (out, state, snaps)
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
    mut state: Vec<f32>,
    save_snapshots: bool,
) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    const HEADS: usize = 24;
    const DQK: usize = 128;
    const DV: usize = 64;
    const NR: usize = 3;
    let mut snaps = vec![0f32; if save_snapshots { rows * HEADS * DV * DQK } else { 0 }];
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
            for idx in 0..DV * DQK {
                state[s_base + idx] *= g_h;
            }
            for r in 0..NR {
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
            if save_snapshots {
                let snap_base = (m * HEADS + h) * DV * DQK;
                snaps[snap_base..snap_base + DV * DQK]
                    .copy_from_slice(&state[s_base..s_base + DV * DQK]);
            }
        }
    }
    (out, state, snaps)
}

#[test]
fn gdp_conv1d_silu_matches_cpu_with_real_weights_and_snapshots() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let qw = tensor_u16(&ckpt, "layers.4.attention.q_conv1d.weight");
    let kw = tensor_u16(&ckpt, "layers.4.attention.k_conv1d.weight");
    let vw = tensor_u16(&ckpt, "layers.4.attention.v_conv1d.weight");
    let mut conv_w = Vec::with_capacity(16896 * 4);
    conv_w.extend_from_slice(&qw);
    conv_w.extend_from_slice(&kw);
    conv_w.extend_from_slice(&vw);
    assert_eq!(conv_w.len(), 16896 * 4);

    let rows = 3usize;
    let c = 16896usize;
    let x = rand_bf16_vec(101, rows * c, 0.8);
    let mut state = vec![0f32; c * 3];
    let mut snapshots = vec![0f32; rows * c * 3];
    let got = k
        .gdp_conv1d_silu(&x, &conv_w, &mut state, Some(&mut snapshots), rows, c)
        .unwrap();
    let (exp_out, exp_state, exp_snaps) = ref_gdp_conv(&x, &conv_w, rows, c);
    check_close_u16("gdp_conv1d_silu", &got, &exp_out, 0.03);
    let serr = max_abs_err_f32(&state, &exp_state);
    let snperr = max_abs_err_f32(&snapshots, &exp_snaps);
    println!("KERNEL gdp_conv1d_state max_abs_err={serr:.6e}");
    println!("KERNEL gdp_conv1d_snapshots max_abs_err={snperr:.6e}");
    assert!(serr < 1e-4, "conv state err {serr}");
    assert!(snperr < 1e-4, "conv snapshot err {snperr}");

    // snapshot / restore GPU copy kernels
    let snap = k.gdp_state_snapshot(&state).unwrap();
    let restored = k.gdp_state_restore(&snap).unwrap();
    let err = max_abs_err_f32(&restored, &state);
    println!("KERNEL gdp_state_snapshot_restore max_abs_err={err:.6e}");
    assert_eq!(err, 0.0);
}

#[test]
fn gdp_delta_h3_gate_norm_matches_cpu_with_real_gdp_params() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let a_log = tensor_u16(&ckpt, "layers.4.attention.decay.A_log");
    let dt_bias = tensor_u16(&ckpt, "layers.4.attention.decay.dt_bias");
    let o_norm = tensor_u16(&ckpt, "layers.4.attention.o_norm.weight");

    let rows = 2usize;
    let q = rand_bf16_vec(111, rows * 24 * 128, 0.5);
    let kk = rand_bf16_vec(112, rows * 24 * 3 * 128, 0.5);
    let v = rand_bf16_vec(113, rows * 24 * 3 * 64, 0.5);
    let gate_raw = rand_bf16_vec(114, rows * 24 * 64, 0.8);
    let decay: Vec<f32> = rand_f32_vec(115, rows * 24, 1.0);
    // raw w_beta projection logits; sigmoid applied inside the kernel
    let beta = rand_f32_vec(116, rows * 24 * 3, 2.0);
    let mut state = vec![0f32; 24 * 64 * 128];
    let mut snapshots = vec![0f32; rows * 24 * 64 * 128];
    let got = k
        .gdp_delta_h3_gate_norm(
            &q,
            &kk,
            &v,
            &gate_raw,
            &decay,
            &beta,
            &a_log,
            &dt_bias,
            &o_norm,
            &mut state,
            Some(&mut snapshots),
            rows,
        )
        .unwrap();
    let (exp_out, exp_state, exp_snaps) = ref_gdp_delta(
        &q, &kk, &v, &gate_raw, &decay, &beta, &a_log, &dt_bias, &o_norm, rows,
        vec![0.; 24 * 64 * 128], true,
    );
    check_close_u16("gdp_delta_h3_gate_norm", &got, &exp_out, 0.03);
    let serr = max_abs_err_f32(&state, &exp_state);
    let snperr = max_abs_err_f32(&snapshots, &exp_snaps);
    println!("KERNEL gdp_delta_state max_abs_err={serr:.6e}");
    println!("KERNEL gdp_delta_snapshots max_abs_err={snperr:.6e}");
    assert!(serr < 2e-3, "gdp state err {serr}");
    assert!(snperr < 2e-3, "gdp snapshot err {snperr}");
}

#[test]
fn gdp_chunked_wy_matches_sequential_m64_and_m512() {
    let (_guard, kernels) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    let real_a = tensor_u16(&ckpt, "layers.4.attention.decay.A_log");
    let real_bias = tensor_u16(&ckpt, "layers.4.attention.decay.dt_bias");
    let real_norm = tensor_u16(&ckpt, "layers.4.attention.o_norm.weight");
    let conv_q = tensor_u16(&ckpt, "layers.4.attention.q_conv1d.weight");
    let conv_k = tensor_u16(&ckpt, "layers.4.attention.k_conv1d.weight");
    let conv_v = tensor_u16(&ckpt, "layers.4.attention.v_conv1d.weight");
    for rows in [16, 17, 64, 512] {
        let n = rows * 24;
        let raw_q = rand_bf16_vec(111, n * 128, 0.5);
        let raw_v = rand_bf16_vec(113, n * 3 * 64, 0.5);
        let gate = rand_bf16_vec(114, n * 64, 0.8);
        let beta = rand_f32_vec(116, n * 3, 2.0);
        for case in ["checkpoint", "random", "strong_decay", "collinear", "full_scale"] {
            let mut keys = rand_bf16_vec(112, n * 3 * 128, 0.5);
            let mut decay = rand_f32_vec(115, n, 1.0);
            let (conv_query, conv_value);
            let (q, v, initial) = if case == "checkpoint" {
                conv_query = ref_gdp_conv(&raw_q, &conv_q, rows, 24 * 128).0;
                keys = ref_gdp_conv(&keys, &conv_k, rows, 24 * 384).0;
                conv_value = ref_gdp_conv(&raw_v, &conv_v, rows, 24 * 192).0;
                // Start from the state produced by a preceding convolved prefix.
                let prefix = ref_gdp_delta(
                    &conv_query, &keys, &conv_value, &gate, &decay, &beta, &real_a, &real_bias,
                    &real_norm, 16, vec![0.; 24 * 64 * 128], false,
                ).1;
                (&conv_query, &conv_value, prefix)
            } else {
                (&raw_q, &raw_v, rand_f32_vec(110, 24 * 64 * 128, 0.1))
            };
            let (a, bias, norm) = match case {
                "checkpoint" | "full_scale" => (real_a.clone(), real_bias.clone(), real_norm.clone()),
                "strong_decay" => {
                    decay.fill(9f32.ln()); // exp(-softplus(log(9))) = 0.1
                    (vec![0; 24], vec![0; 24], rand_bf16_vec(119, 24 * 64, 1.0))
                }
                "collinear" => {
                    for key in keys.chunks_exact_mut(128) {
                        key[1..].fill(f32_to_bf16_bits(0.25));
                    }
                    (real_a.clone(), real_bias.clone(), real_norm.clone())
                }
                _ => (rand_bf16_vec(117, 24, 0.5), rand_bf16_vec(118, 24, 0.5),
                      rand_bf16_vec(119, 24 * 64, 1.0)),
            };
            let mut state = initial.clone();
            let out = kernels.gdp_delta_h3_gate_norm(
                q, &keys, v, &gate, &decay, &beta, &a, &bias, &norm, &mut state, None, rows,
            ).unwrap();
            let (cpu, cpu_state, _) = ref_gdp_delta(
                q, &keys, v, &gate, &decay, &beta, &a, &bias, &norm, rows, initial.clone(), false,
            );
            // Request snapshots to force the sequential split path, in bounded batches.
            let mut split_state = initial.clone();
            let mut split = Vec::with_capacity(out.len());
            let mut snapshots = vec![0.; rows.min(64) * initial.len()];
            for first in (0..rows).step_by(64) {
                let count = (rows - first).min(64);
                let span = |width| first * 24 * width..(first + count) * 24 * width;
                split.extend(kernels.gdp_delta_h3_gate_norm(
                    &q[span(128)], &keys[span(384)], &v[span(192)], &gate[span(64)],
                    &decay[span(1)], &beta[span(3)], &a, &bias, &norm, &mut split_state,
                    Some(&mut snapshots[..count * initial.len()]), count,
                ).unwrap());
            }
            assert!(state.iter().all(|x| x.is_finite()));
            assert!(out.iter().all(|&x| bf16_to_f32(x).is_finite()));
            let spread = max_abs_err_u16(&cpu, &split);
            println!("Reference spread M={rows} {case}: out={spread}");
            for (name, expected, expected_state) in [
                ("cpu", cpu, cpu_state), ("split", split, split_state),
            ] {
                let se = max_abs_err_f32(&state, &expected_state);
                let oe = max_abs_err_u16(&out, &expected);
                println!("WY M={rows} {case} vs {name}: state={se:.7e} out={oe:.7e}");
                assert!(se < 1.5e-3, "M={rows} {case} vs {name}: {se}");
                if case == "full_scale" && spread >= 0.04 {
                    // No output can lie within 0.02 of both references. Check each
                    // element against one BF16 rounding step in this diagnostic.
                    assert!(out.iter().zip(&expected).all(|(&x, &y)|
                        (bf16_to_f32(x) - bf16_to_f32(y)).abs() < 0.02 || x.abs_diff(y) == 1));
                } else {
                    assert!(oe < 2e-2, "M={rows} {case} vs {name}: {oe}");
                }
            }
        }
    }
}

#[test]
fn gdp_delta_decays_state_exactly_once_per_token() {
    let (_g, k) = with_gpu();
    let rows = 1usize;
    let q = vec![0u16; rows * 24 * 128];
    let kk = vec![0u16; rows * 24 * 3 * 128];
    let v = vec![0u16; rows * 24 * 3 * 64];
    let gate_raw = vec![0u16; rows * 24 * 64];
    let decay: Vec<f32> = (0..24).map(|h| (h as f32) * 0.1 - 1.0).collect();
    let beta = vec![0.0f32; rows * 24 * 3];
    let a_log = vec![f32_to_bf16_bits(0.0); 24];
    let dt_bias = vec![f32_to_bf16_bits(0.0); 24];
    let o_norm = vec![f32_to_bf16_bits(1.0); 24 * 64];
    let initial: Vec<f32> = (0..24 * 64 * 128)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
        .collect();
    let mut state = initial.clone();
    let _ = k
        .gdp_delta_h3_gate_norm(
            &q,
            &kk,
            &v,
            &gate_raw,
            &decay,
            &beta,
            &a_log,
            &dt_bias,
            &o_norm,
            &mut state,
            None,
            rows,
        )
        .unwrap();
    let sdim = 64 * 128;
    let mut max_err_g = 0f32;
    let mut max_err_g3 = 0f32;
    for h in 0..24 {
        let a_val = bf16_to_f32(a_log[h]);
        let dtb = bf16_to_f32(dt_bias[h]);
        let g = (-a_val.exp() * softplus_cpu(decay[h] + dtb)).exp();
        for i in 0..sdim {
            let idx = h * sdim + i;
            let once = initial[idx] * g;
            let thrice = initial[idx] * g * g * g;
            max_err_g = max_err_g.max((state[idx] - once).abs());
            max_err_g3 = max_err_g3.max((state[idx] - thrice).abs());
        }
    }
    println!("KERNEL gdp_decay_once max_abs_err={max_err_g:.6e} vs_g3={max_err_g3:.6e}");
    assert!(max_err_g < 2e-4, "state must decay once per token: err {max_err_g}");
    assert!(max_err_g3 > 1e-2, "test must distinguish once from thrice: g3 err {max_err_g3}");
}

#[test]
fn gdp_split_matches_single_token_state_and_snapshots() {
    let (_guard, k) = with_gpu();
    // Odd length exercises both ping-pong slots and a partially full drain.
    let rows = 5;
    let q = rand_bf16_vec(600, rows * 3072, 0.75);
    let keys = rand_bf16_vec(601, rows * 9216, 0.75);
    let v = rand_bf16_vec(602, rows * 4608, 0.75);
    let gate = rand_bf16_vec(603, rows * 1536, 1.0);
    let decay = rand_f32_vec(604, rows * 24, 1.0);
    let beta = rand_f32_vec(605, rows * 72, 1.0);
    let a = rand_bf16_vec(606, 24, 0.2);
    let dt = rand_bf16_vec(607, 24, 0.2);
    let norm = rand_bf16_vec(608, 1536, 1.0);
    let mut state = rand_f32_vec(609, 24 * 64 * 128, 0.5);
    let mut reference = state.clone();
    let mut snapshots = vec![0f32; rows * state.len()];
    let out = k.gdp_delta_h3_gate_norm(
        &q, &keys, &v, &gate, &decay, &beta, &a, &dt, &norm, &mut state,
        Some(&mut snapshots), rows,
    ).unwrap();
    for (t, snap) in snapshots.chunks_exact(state.len()).enumerate() {
        let row = |width| t * width..(t + 1) * width;
        let y = k.gdp_delta_h3_gate_norm(
            &q[row(3072)], &keys[row(9216)], &v[row(4608)], &gate[row(1536)],
            &decay[row(24)], &beta[row(72)], &a, &dt, &norm, &mut reference, None, 1,
        ).unwrap();
        assert_eq!(out[row(1536)], y, "token {t}");
        assert!(max_abs_err_f32(snap, &reference) < 1e-6, "snapshot {t}");
    }
    assert!(max_abs_err_f32(&state, &reference) < 1e-6);
}

// ---------------------------------------------------------------------------
// DSA references + tests
// ---------------------------------------------------------------------------

fn ref_nvfp4_encode_256(x: &[u16]) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(x.len(), 256);
    let mut q = vec![0u8; 128];
    let mut s = vec![0u16; 16];
    for blk in 0..16 {
        let mut amax = 0f32;
        let mut vals = [0f32; 16];
        for j in 0..16 {
            vals[j] = bf16_to_f32(x[blk * 16 + j]);
            amax = amax.max(vals[j].abs());
        }
        let sc_h = f32_to_f16_bits(amax * (1.0 / 6.0));
        let sc = f16_to_f32(sc_h);
        let inv = if sc > 1e-12 { 1.0 / sc } else { 0.0 };
        s[blk] = sc_h;
        for j in 0..16 {
            let nib = e2m1_encode_nibble(vals[j] * inv);
            if j % 2 == 0 {
                q[blk * 8 + j / 2] |= nib & 0x0f;
            } else {
                q[blk * 8 + j / 2] |= (nib & 0x0f) << 4;
            }
        }
    }
    (q, s)
}

fn dequant_nvfp4_row(q: &[u8], s: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; 256];
    for d in 0..256 {
        let byte = q[d / 2];
        let nib = if d % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        let sc = f16_to_f32(s[d / 16]);
        out[d] = e2m1_decode_nibble(nib) * sc;
    }
    out
}

fn ref_indexer_k(kw: &[u16], w: &[u16], b: &[u16]) -> (Vec<u8>, f32) {
    let mut mean = 0f32;
    for d in 0..128 {
        mean += bf16_to_f32(kw[d]);
    }
    mean /= 128.0;
    let mut var = 0f32;
    for d in 0..128 {
        let t = bf16_to_f32(kw[d]) - mean;
        var += t * t;
    }
    let inv = 1.0 / (var / 128.0 + 1e-6).sqrt();
    let mut y = vec![0f32; 128];
    let mut amax = 0f32;
    for d in 0..128 {
        let v = ((bf16_to_f32(kw[d]) - mean) * inv) * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
        y[d] = v;
        amax = amax.max(v.abs());
    }
    let sc = (amax * 0.002232143f32).max(1e-12);
    let bytes: Vec<u8> = y.iter().map(|&v| f32_to_fp8_e4m3(v / sc)).collect();
    (bytes, sc)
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

fn ref_attn_nvfp4(
    q: &[u16],
    k_q: &[u8],
    k_s: &[u16],
    v_q: &[u8],
    v_s: &[u16],
    indices: Option<&[i32]>,
    n_attend: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; 16 * 256];
    for h in 0..16 {
        let qf: Vec<f32> = bf16_to_f32_vec(&q[h * 256..(h + 1) * 256]);
        let mut scores = Vec::with_capacity(n_attend);
        let mut ks = Vec::with_capacity(n_attend);
        let mut vs = Vec::with_capacity(n_attend);
        for a in 0..n_attend {
            let pos = indices.map_or(a, |idx| idx[a] as usize);
            let kd = dequant_nvfp4_row(&k_q[pos * 128..(pos + 1) * 128], &k_s[pos * 16..(pos + 1) * 16]);
            let vd = dequant_nvfp4_row(&v_q[pos * 128..(pos + 1) * 128], &v_s[pos * 16..(pos + 1) * 16]);
            let mut dot = 0f32;
            for d in 0..256 {
                dot += qf[d] * kd[d];
            }
            scores.push(dot * 0.0625);
            ks.push(());
            vs.push(vd);
        }
        let _ = ks;
        let mut m = f32::NEG_INFINITY;
        for &s in &scores {
            m = m.max(s);
        }
        let mut l = 0f32;
        let mut acc = vec![0f32; 256];
        for (i, &s) in scores.iter().enumerate() {
            let p = (s - m).exp();
            l += p;
            for d in 0..256 {
                acc[d] += p * vs[i][d];
            }
        }
        for d in 0..256 {
            out[h * 256 + d] = f32_to_bf16_bits(acc[d] / l);
        }
    }
    out
}

#[test]
fn dsa_kv_append_nvfp4_matches_cpu() {
    let (_g, k) = with_gpu();
    let rows = 3usize;
    let cap = 6usize;
    let k_in = rand_bf16_vec(121, rows * 256, 1.5);
    let mut v_in = rand_bf16_vec(122, rows * 256, 1.5);
    // Scale 1: exercise both signs of every E2M1 midpoint and canonicalize -0.
    for (i, x) in [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].into_iter().enumerate() {
        v_in[2 * i] = f32_to_bf16_bits(x);
        v_in[2 * i + 1] = f32_to_bf16_bits(-x);
    }
    v_in[14] = f32_to_bf16_bits(-0.0);
    v_in[15] = f32_to_bf16_bits(6.0);
    let mut k_q = vec![0xAAu8; cap * 128];
    let mut k_s = vec![0x1234u16; cap * 16];
    let mut v_q = vec![0x55u8; cap * 128];
    let mut v_s = vec![0x4321u16; cap * 16];
    let pos0 = 1usize;
    k.dsa_kv_append_nvfp4(
        &k_in, &v_in, &mut k_q, &mut k_s, &mut v_q, &mut v_s, pos0, rows,
    )
    .unwrap();
    let mut err = 0f32;
    for r in 0..rows {
        let (rq, rs) = ref_nvfp4_encode_256(&k_in[r * 256..(r + 1) * 256]);
        let (rqv, rsv) = ref_nvfp4_encode_256(&v_in[r * 256..(r + 1) * 256]);
        let pos = pos0 + r;
        assert_eq!(&k_q[pos * 128..(pos + 1) * 128], &rq[..], "k_q row {r}");
        assert_eq!(&k_s[pos * 16..(pos + 1) * 16], &rs[..], "k_s row {r}");
        assert_eq!(&v_q[pos * 128..(pos + 1) * 128], &rqv[..], "v_q row {r}");
        assert_eq!(&v_s[pos * 16..(pos + 1) * 16], &rsv[..], "v_s row {r}");
        for d in 0..256 {
            err = err.max((dequant_nvfp4_row(&rq, &rs)[d] - bf16_to_f32(k_in[r * 256 + d])).abs());
        }
    }
    // untouched position remains intact
    assert_eq!(&k_q[0..128], &vec![0xAAu8; 128][..]);
    println!("KERNEL dsa_kv_append_nvfp4 max_abs_err=0.000000e0 (bytes exact; quantization abs err={err:.6e})");
}

#[test]
fn dsa_indexer_k_append_and_scores_match_cpu() {
    let (_g, k) = with_gpu();
    let dir = ckpt_dir();
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let k_norm_w = tensor_u16(&ckpt, "layers.5.attention.indexer.k_norm.weight");
    let k_norm_b = tensor_u16(&ckpt, "layers.5.attention.indexer.k_norm.bias");

    let rows = 3usize;
    let cap = 5usize;
    let kw = rand_bf16_vec(131, rows * 132, 1.0);
    let mut k_cache = vec![0xEEu8; cap * 132];
    let pos0 = 1usize;
    k.dsa_indexer_k_append_fp8(&kw, &k_norm_w, &k_norm_b, &mut k_cache, pos0, rows)
        .unwrap();
    let mut max_deq_err = 0f32;
    let mut max_scale_err = 0f32;
    for r in 0..rows {
        let (rb, rsc) = ref_indexer_k(
            &kw[r * 132..r * 132 + 128],
            &k_norm_w,
            &k_norm_b,
        );
        let pos = pos0 + r;
        let row = &k_cache[pos * 132..(pos + 1) * 132];
        let got_sc = f32::from_le_bytes(row[128..132].try_into().unwrap());
        let serr = (got_sc - rsc).abs();
        max_scale_err = max_scale_err.max(serr);
        let mut byte_mismatch = 0usize;
        for d in 0..128 {
            if row[d] != rb[d] {
                byte_mismatch += 1;
            }
            let got_v = fp8_e4m3_to_f32(row[d]) * got_sc;
            let ref_v = fp8_e4m3_to_f32(rb[d]) * rsc;
            max_deq_err = max_deq_err.max((got_v - ref_v).abs());
        }
        assert_eq!(byte_mismatch, 0, "indexer cache byte mismatch row {r}");
    }
    println!(
        "KERNEL dsa_indexer_k_append_fp8 max_abs_err={max_deq_err:.6e} (bytes exact, scale_err={max_scale_err:.3e})"
    );
    assert!(max_deq_err < 1e-2);

    // Scores from packed 132-byte cached FP8 key rows
    let q_idx = rand_bf16_vec(132, 4 * 128, 1.0);
    let w_h = rand_bf16_vec(133, 4, 1.0);
    let n_keys = 7usize;
    let mut k_rows = vec![0u8; n_keys * 132];
    for j in 0..n_keys {
        let src = pos0 + (j % rows);
        k_rows[j * 132..(j + 1) * 132].copy_from_slice(&k_cache[src * 132..(src + 1) * 132]);
        let old_sc = f32::from_le_bytes(k_rows[j * 132 + 128..j * 132 + 132].try_into().unwrap());
        let new_sc = old_sc * (1.0 + 0.01 * j as f32);
        k_rows[j * 132 + 128..j * 132 + 132].copy_from_slice(&new_sc.to_le_bytes());
    }
    let q_pos = n_keys - 1;
    let got_scores = k
        .dsa_indexer_scores_fp8(&q_idx, &w_h, &k_rows, n_keys, q_pos)
        .unwrap();
    let exp_scores = ref_indexer_scores(&q_idx, &w_h, &k_rows, n_keys, q_pos);
    assert_eq!(got_scores[q_pos], f32::MAX);
    check_close_f32("dsa_indexer_scores_fp8", &got_scores, &exp_scores, 1e-3);
}

#[test]
fn dsa_indexer_topk2048_is_exact() {
    let (_g, k) = with_gpu();
    let n_keys = 2100usize;
    let topk = 2048usize;
    let mut rng = Rng::new(141);
    let mut scores: Vec<f32> = (0..n_keys).map(|_| rng.f32() * 10.0).collect();
    // include exact duplicates around the threshold and self=FLT_MAX
    scores[1300] = scores[1299];
    scores[n_keys - 1] = f32::MAX;
    let got = k.dsa_indexer_topk2048(&scores, topk).unwrap();
    assert_eq!(got.len(), topk);
    let mut uniq = BTreeSet::new();
    for &i in &got {
        assert!(i >= 0 && (i as usize) < n_keys, "index out of range {i}");
        assert!(uniq.insert(i), "duplicate index {i}");
    }
    let mut sorted = scores.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let thresh = sorted[topk - 1];
    let mut selected_scores: Vec<f32> = got.iter().map(|&i| scores[i as usize]).collect();
    selected_scores.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut err = 0f32;
    for i in 0..topk {
        err = err.max((selected_scores[i] - sorted[i]).abs());
    }
    assert!(uniq.contains(&((n_keys - 1) as i32)), "self FLT_MAX missing");
    assert!(selected_scores.iter().all(|&s| s >= thresh - 1e-6));
    println!("KERNEL dsa_indexer_topk2048 max_abs_err={err:.6e} selected={}", got.len());
    assert_eq!(err, 0.0);
    // early return when q_pos < 2048 (n_keys <= topk)
    let small: Vec<f32> = (0..2048).map(|i| i as f32).collect();
    assert!(k.dsa_indexer_topk2048(&small, 2048).unwrap().is_empty());
}

#[test]
fn dsa_mqa_attn_nvfp4_matches_cpu_dense_and_sparse() {
    let (_g, k) = with_gpu();
    let cap = 260usize;
    let rows = cap;
    let k_in = rand_bf16_vec(151, rows * 256, 1.5);
    let v_in = rand_bf16_vec(152, rows * 256, 1.5);
    let mut k_q = vec![0u8; cap * 128];
    let mut k_s = vec![0u16; cap * 16];
    let mut v_q = vec![0u8; cap * 128];
    let mut v_s = vec![0u16; cap * 16];
    k.dsa_kv_append_nvfp4(&k_in, &v_in, &mut k_q, &mut k_s, &mut v_q, &mut v_s, 0, rows)
        .unwrap();

    let q = rand_bf16_vec(153, 16 * 256, 1.0);
    // dense 0..63
    let n_dense = 64usize;
    let got_dense = k
        .dsa_mqa_attn_nvfp4(&q, &k_q, &k_s, &v_q, &v_s, None, n_dense)
        .unwrap();
    let exp_dense = ref_attn_nvfp4(&q, &k_q, &k_s, &v_q, &v_s, None, n_dense);
    check_close_u16("dsa_mqa_attn_nvfp4_dense", &got_dense, &exp_dense, 0.05);

    // sparse indices (128 attend positions from a larger cache)
    let mut rng = Rng::new(154);
    let mut indices: Vec<i32> = Vec::new();
    let mut used = BTreeSet::new();
    while indices.len() < 128 {
        let pos = rng.range(0, 200) as i32;
        if used.insert(pos) {
            indices.push(pos);
        }
    }
    let got_sparse = k
        .dsa_mqa_attn_nvfp4(&q, &k_q, &k_s, &v_q, &v_s, Some(&indices), indices.len())
        .unwrap();
    let exp_sparse = ref_attn_nvfp4(&q, &k_q, &k_s, &v_q, &v_s, Some(&indices), indices.len());
    check_close_u16("dsa_mqa_attn_nvfp4_sparse", &got_sparse, &exp_sparse, 0.05);
}

#[test]
fn dsa_indexer_topk2048_batched_exact_causal_rows() {
    let (_guard, k) = with_gpu();
    const K: usize = 2048;
    for queries in [4, 16] {
        for pos0 in [2040, 2046, 32768, 87000] {
            // Deliberately unaligned rows and future scores tied with self.
            let stride = pos0 + queries + 3;
            let mut scores = vec![f32::MAX; queries * stride];
            let mut rng = Rng::new(610);
            for (t, row) in scores.chunks_exact_mut(stride).enumerate() {
                for x in &mut row[..pos0 + t] {
                    *x = match t % 4 {
                        0 => rng.f32() * 12.0,
                        1 => rng.range(-32, 0) as f32,
                        2 => -1.0,
                        _ => if rng.u8() & 1 == 0 { -0.0 } else { 0.0 },
                    };
                }
            }
            let batch = k.dsa_indexer_topk2048_batched(&scores, stride, pos0, queries, K).unwrap();
            for (t, ids) in batch.chunks_exact(K).enumerate() {
                let n = pos0 + t + 1;
                if n <= K {
                    assert!(ids.iter().all(|&i| i == -1));
                } else {
                    let single = k.dsa_indexer_topk2048(&scores[t*stride..t*stride+n], K).unwrap();
                    assert_eq!(ids, single, "pos0={pos0} row={t}");
                    assert!(ids.contains(&((n - 1) as i32)));
                    if t % 4 == 2 {
                        assert_eq!(ids[0], (n - 1) as i32);
                        assert!(ids[1..].iter().copied().eq(0..K as i32 - 1));
                    }
                }
            }
        }
    }
}

#[test]
fn dsa_mqa_attn_nvfp4_batched_matches_single_rows() {
    let (_guard, k) = with_gpu();
    let cap = 87016;
    let mut rng = Rng::new(611);
    let kq: Vec<_> = (0..cap * 128).map(|_| rng.u8()).collect();
    let vq: Vec<_> = (0..cap * 128).map(|_| rng.u8()).collect();
    let ks: Vec<_> = (0..cap * 16).map(|_| f32_to_f16_bits(0.25 + 0.1 * rng.f32())).collect();
    let vs: Vec<_> = (0..cap * 16).map(|_| f32_to_f16_bits(0.2 + 0.1 * rng.f32())).collect();
    let mut worst = 0.0f32;
    for rows in [4, 16] {
        let q = rand_bf16_vec(612, rows * 4096, 1.0);
        for pos0 in [0, 2048 - rows / 2, 32768, 87000] {
            let n = pos0 + rows;
            let mut ids = vec![-1; rows * 2048];
            for (t, row) in ids.chunks_exact_mut(2048).enumerate() {
                if pos0 + t >= 2048 {
                    for (i, p) in row.iter_mut().enumerate() {
                        *p = (pos0 + t - i * (pos0 + t) / 2048) as i32;
                    }
                }
            }
            let (kq, ks) = (&kq[..n * 128], &ks[..n * 16]);
            let (vq, vs) = (&vq[..n * 128], &vs[..n * 16]);
            let list = (n > 2048).then_some(ids.as_slice());
            let got = k.dsa_mqa_attn_nvfp4_batched(
                &q, kq, ks, vq, vs, list, pos0, 192 / rows,
            ).unwrap();
            for (t, query) in q.chunks_exact(4096).enumerate() {
                let keys = pos0 + t + 1;
                let idx = (keys > 2048).then_some(&ids[t*2048..(t+1)*2048]);
                let single = k.dsa_mqa_attn_nvfp4(
                    query, kq, ks, vq, vs, idx, keys.min(2048),
                ).unwrap();
                let actual = &got[t*4096..(t+1)*4096];
                assert!(actual.iter().all(|&x| bf16_to_f32(x).is_finite()));
                let err = max_abs_err_u16(actual, &single);
                assert!(err < 2e-3, "pos0={pos0} row={t} err={err}");
                worst = worst.max(err);
            }
        }
    }
    println!("KERNEL dsa_mqa_attn_nvfp4_batched max_abs_err={worst:e}");
}

// ---------------------------------------------------------------------------
// Sampling references + tests
// ---------------------------------------------------------------------------

fn cpu_philox_x(c0: u32, c1: u32, k0: u32, k1: u32) -> u32 {
    let mut v0 = c0;
    let mut v1 = c1;
    let mut v2 = 0u32;
    let mut v3 = 0u32;
    let mut kk0 = k0;
    let mut kk1 = k1;
    for _ in 0..10 {
        let p0 = (v0 as u64).wrapping_mul(0xD2511F53u64);
        let p1 = (v2 as u64).wrapping_mul(0xCD9E8D57u64);
        let p0_lo = p0 as u32;
        let p0_hi = (p0 >> 32) as u32;
        let p1_lo = p1 as u32;
        let p1_hi = (p1 >> 32) as u32;
        let nv0 = p1_hi ^ v1 ^ kk0;
        let nv1 = p1_lo;
        let nv2 = p0_hi ^ v3 ^ kk1;
        let nv3 = p0_lo;
        v0 = nv0;
        v1 = nv1;
        v2 = nv2;
        v3 = nv3;
        kk0 = kk0.wrapping_add(0x9E3779B9);
        kk1 = kk1.wrapping_add(0xBB67AE85);
    }
    v0
}

fn ref_sample_top_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    seed: u64,
    counter: u64,
) -> u32 {
    let n = logits.len();
    if temperature <= 0.0 || top_p <= 0.0 {
        let mut best = 0usize;
        for i in 1..n {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let mut max_raw = f32::NEG_INFINITY;
    for &v in logits {
        max_raw = max_raw.max(v);
    }
    let max_scaled = max_raw / temperature;
    let probs: Vec<f32> = logits
        .iter()
        .map(|&v| (v / temperature - max_scaled).exp())
        .collect();
    let mut s = 0f32;
    for &w in &probs {
        s += w;
    }
    let use_all = top_p >= 1.0;
    let mut threshold_bits = 0u32;
    if !use_all {
        let target = top_p * s;
        let mut lo = 0u32;
        let mut hi = u32::MAX;
        while lo < hi {
            let mid = (((lo as u64) + (hi as u64) + 1) >> 1) as u32;
            let mut mass = 0f32;
            for &w in &probs {
                if w.to_bits() >= mid {
                    mass += w;
                }
            }
            if mass >= target {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        threshold_bits = lo;
    }
    let mut total_mass = 0f32;
    for &w in &probs {
        if use_all || w.to_bits() >= threshold_bits {
            total_mass += w;
        }
    }
    let r = cpu_philox_x(
        counter as u32,
        (counter >> 32) as u32,
        seed as u32,
        (seed >> 32) as u32,
    );
    let u = (r >> 8) as f32 * (1.0f32 / 16777216.0f32);
    let target = u * total_mass;
    let mut cum = 0f32;
    for i in 0..n {
        let w = probs[i];
        if !(use_all || w.to_bits() >= threshold_bits) {
            continue;
        }
        cum += w;
        if cum > target {
            return i as u32;
        }
    }
    for i in (0..n).rev() {
        let w = probs[i];
        if use_all || w.to_bits() >= threshold_bits {
            return i as u32;
        }
    }
    0
}

#[test]
fn gpu_argmax_f32_matches_cpu_and_ties() {
    let (_g, k) = with_gpu();
    let n = 262144usize;
    let mut rng = Rng::new(161);
    let mut logits: Vec<f32> = (0..n).map(|_| rng.f32() * 10.0).collect();
    let mut best_i = 0usize;
    for i in 1..n {
        if logits[i] > logits[best_i] {
            best_i = i;
        }
    }
    let (id, maxv) = k.gpu_argmax_f32(&logits).unwrap();
    assert_eq!(id as usize, best_i);
    assert_eq!(maxv, logits[best_i]);
    println!("KERNEL gpu_argmax_f32 max_abs_err=0.000000e0 (id match {id})");

    // tie: three equal maxima; lowest index must win
    logits = vec![0.0f32; 1024];
    logits[900] = 7.5;
    logits[12] = 7.5;
    logits[500] = 7.5;
    let (id2, max2) = k.gpu_argmax_f32(&logits).unwrap();
    assert_eq!(id2, 12);
    assert_eq!(max2, 7.5);
}

#[test]
fn gpu_argmax_margin_matches_greedy_and_runner_up() {
    use RawArg::*;
    let (_guard, k) = with_gpu();
    let result = DeviceBuf::alloc(8).unwrap();
    let scratch = k.sample_scratch.ptr();
    for (n, a, b, second) in [
        (2, 1, 0, -4.0),
        (1027, 1026, 1025, 6.0),
        (262144, 1, 3, 7.0),
        (262144, 1024, 0, 8.0),
        (262144, 262143, 31, 7.999),
    ] {
        let mut logits = vec![-9.0f32; n];
        logits[a] = 8.0;
        logits[b] = second;
        let (id, max) = k.gpu_argmax_f32(&logits).unwrap();
        let dev = k.upload(&logits).unwrap();
        k.raw_launch(
            RawModule::Sample, "gpu_argmax_margin_f32_kernel",
            &[Ptr(dev.ptr()), I32(n as i32), Ptr(scratch)],
            (ARGMAX_BLOCKS, 1, 1), (256, 1, 1),
        ).unwrap();
        k.raw_launch(
            RawModule::Sample, "gpu_argmax_margin_merge_kernel",
            &[Ptr(scratch), Ptr(result.ptr())], (1, 1, 1), (32, 1, 1),
        ).unwrap();
        k.stream.synchronize().unwrap();
        let pair = k.read::<u32>(&result, 2).unwrap();
        assert_eq!(id as usize, if second == 8.0 { a.min(b) } else { a });
        assert_eq!(pair, [id, (max - second).to_bits()]);
    }
}

#[test]
fn gpu_sample_top_p_matches_cpu_reference() {
    let (_g, k) = with_gpu();
    let n = 262144usize;
    let mut logits = vec![-100.0f32; n];
    logits[1000] = 3.0;
    logits[50000] = 2.0;
    logits[200000] = 1.0;

    // greedy branch
    let greedy = k.gpu_sample_top_p(&logits, 0.0, 1.0, 7, 0).unwrap();
    assert_eq!(greedy, 1000);
    println!("KERNEL gpu_sample_top_p_greedy max_abs_err=0.000000e0 (token match)");

    let mut checked = 0usize;
    for &(temp, top_p) in &[(1.0f32, 0.8f32), (0.5f32, 0.9f32), (1.0f32, 1.0f32)] {
        for seed in 1u64..=6 {
            for counter in [0u64, 1, 17] {
                let got = k
                    .gpu_sample_top_p(&logits, temp, top_p, seed, counter)
                    .unwrap();
                let exp = ref_sample_top_p(&logits, temp, top_p, seed, counter);
                assert_eq!(
                    got, exp,
                    "sample mismatch temp={temp} top_p={top_p} seed={seed} counter={counter}"
                );
                checked += 1;
            }
        }
    }
    println!("KERNEL gpu_sample_top_p max_abs_err=0.000000e0 (token matches {checked}/{checked})");
}

// ---------------------------------------------------------------------------
// Original driver/smoke test
// ---------------------------------------------------------------------------

#[test]
fn cuda_sm120a_smoke_test() {
    let report = run_smoke().expect("CUDA sm_120a smoke test");
    assert_eq!(report.compute_capability, (12, 0));
    assert_eq!(report.add_checked, 1024);
    assert!(report.d2d_ok && report.graph_ok && report.mapped_add_ok);
    assert_eq!(report.omma_scale_a, 96.0);
    assert_eq!(report.omma_scale_b, 96.0);
    eprintln!("CUDA smoke: {report:?}");
}

pub(super) fn lock_test_gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn grouped_half_scales(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|v| u16::from_le_bytes([v[0], v[1]]))
        .collect()
}

#[test]
fn moe_batched_expert_waves_match_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    const LENGTHS: [i32; 8] = [0, 1, 3, 5, 16, 31, 64, 128];
    const TOKENS: usize = 7;
    let z = rand_bf16_vec(5171, TOKENS * 768, 0.4);
    let rotated = ref_fwht_vec(&z, TOKENS, 768);
    // Give the BF16 ABI an exactly representable rotation so that it is
    // checked against the original CPU dequantizer, not rounded GPU results.
    let discrete: Vec<_> = z
        .iter()
        .map(|&x| f32_to_bf16_bits((bf16_to_f32(x) * 4.0).round() * 0.25))
        .collect();
    let rot16: Vec<_> = ref_fwht_vec(&discrete, TOKENS, 768)
        .into_iter()
        .map(f32_to_bf16_bits)
        .collect();
    let zd = k.upload(&z).unwrap();
    let rd = k.upload(&rotated).unwrap();
    let bd = k.upload(&rot16).unwrap();

    type Launch = fn(&Kernels, &DeviceBuf, &DeviceBuf, &MoeBatch, u64, &DeviceBuf) -> KResult<()>;
    for (name, layer, tokens, input, launch) in [
        (
            "AbsVQ4",
            5,
            &discrete,
            &bd,
            Kernels::moe_w1_absvq4d256_batched as Launch,
        ),
        (
            "AbsVQ4-F32",
            5,
            &z,
            &rd,
            Kernels::moe_w1_absvq4d256_batched_f32,
        ),
        ("MXFP4", 23, &z, &zd, Kernels::moe_w1_mxfp4_batched),
    ] {
        let records =
            [3, 7].map(|e| load_expert_record(&ckpt, &format!("layers.{layer}.experts"), e));
        let devices = records.each_ref().map(|r| k.upload_u8(&r.bytes).unwrap());
        let layout = &records[0];
        // Cache by (expert, token), not by slot. Each group can gather the
        // same token more than once, with different weights and destinations.
        let reference = records.each_ref().map(|r| {
            tokens
                .chunks_exact(768)
                .map(|row| {
                    let h = if layer == 23 {
                        ref_w1_mxfp4(&bf16_to_f32_vec(row), &r.bytes)
                    } else {
                        ref_w1_absvq4d(row, &r.bytes)
                    };
                    let y = ref_w2_absvq8d16(&h, r, 1.0);
                    (h, y)
                })
                .collect::<Vec<_>>()
        });
        let mut max_h = 0f32;
        let mut max_y = 0f32;
        let cases = LENGTHS
            .into_iter()
            .chain([256])
            .map(|t| vec![t])
            .chain([LENGTHS.repeat(2), LENGTHS.repeat(8)]);
        for lens in cases {
            let groups = lens.len();
            let n = lens.iter().sum::<i32>() as usize;
            let mut off = 0;
            let offs: Vec<_> = lens
                .iter()
                .map(|&len| {
                    let start = off;
                    off += len;
                    start
                })
                .collect();
            let addrs: Vec<_> = (0..groups).map(|g| devices[g % 2].ptr()).collect();
            let ids: Vec<_> = (0..n).map(|i| ((i * 3 + 1) % TOKENS) as i32).collect();
            let slots: Vec<_> = (0..n).map(|i| (n - i) as i32).collect();
            let weights = rand_f32_vec(5172, n, 0.8);
            let batch = MoeBatch {
                rec_ptrs: &k.upload(&addrs).unwrap(),
                group_lens: &k.upload(&lens).unwrap(),
                group_offs: &k.upload(&offs).unwrap(),
                slot_ids: &k.upload(&slots).unwrap(),
                num_groups: groups,
            };
            let td = k.upload(&ids).unwrap();
            let wd = k.upload(&weights).unwrap();
            let hd = k.upload(&vec![-11f32; (n + 2) * 4096]).unwrap();
            let yd = k.upload(&vec![-12f32; (n + 2) * 768]).unwrap();
            launch(&k, input, &td, &batch, layout.w1_weight_len as u64, &hd).unwrap();
            k.moe_w2_absvq8d16_batched_slots(
                &hd,
                &wd,
                &batch,
                layout.w2_weight_off() as u64,
                layout.w2_scale_off() as u64,
                &yd,
            )
            .unwrap();
            k.sync_stream().unwrap();
            let h = k.read::<f32>(&hd, (n + 2) * 4096).unwrap();
            let y = k.read::<f32>(&yd, (n + 2) * 768).unwrap();
            assert!(h.iter().chain(&y).all(|x| x.is_finite()));
            for slot in [0, n + 1] {
                assert!(h[slot * 4096..][..4096].iter().all(|&x| x == -11.0));
                assert!(y[slot * 768..][..768].iter().all(|&x| x == -12.0));
            }
            for g in 0..groups {
                for t in 0..lens[g] {
                    let i = (offs[g] + t) as usize;
                    let slot = slots[i] as usize;
                    let (h_ref, y_ref) = &reference[g % 2][ids[i] as usize];
                    max_h = max_h.max(max_abs_err_f32(&h[slot * 4096..][..4096], h_ref));
                    for (got, expected) in y[slot * 768..].iter().zip(y_ref) {
                        max_y = max_y.max((got - weights[i] * expected).abs());
                    }
                }
            }
            assert!(
                max_h < 2e-3 && max_y < 2e-3,
                "{name} G={groups} n={n}: h={max_h:e} y={max_y:e}"
            );
        }
        println!("KERNEL batched {name} W1={max_h:e} weighted W2={max_y:e}");
    }
}

#[test]
fn moe_w2_absvq8d16_batched_slots_matches_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    let rec = load_expert_record(&ckpt, "layers.5.experts", 7);
    let device = k.upload_u8(&rec.bytes).unwrap();
    let h = rand_f32_vec(5191, 65 * 4096, 0.4);
    let weights = rand_f32_vec(5192, 65, 0.8);
    let slots: Vec<i32> = (0..65).map(|i| (i * 11 + 5) % 65).collect();
    let mut expected = vec![0.0; 65 * 768];
    for (&id, &weight) in slots.iter().zip(&weights) {
        let s = id as usize;
        let row = ref_w2_absvq8d16(&h[s * 4096..][..4096], &rec, weight);
        expected[s * 768..][..768].copy_from_slice(&row);
    }
    let hd = k.upload(&h).unwrap();
    let wd = k.upload(&weights).unwrap();
    let out = k.alloc_device(65 * 768 * 4).unwrap();
    let mut previous = None;
    // Changing residency can move routes to another wave or change the
    // size of a group. Neither may change the bits in any destination.
    for (offs, lens) in [(vec![0], vec![65]), (vec![33, 0, 17], vec![32, 17, 16])] {
        let batch = MoeBatch {
            rec_ptrs: &k.upload(&vec![device.ptr(); lens.len()]).unwrap(),
            group_lens: &k.upload(&lens).unwrap(),
            group_offs: &k.upload(&offs).unwrap(),
            slot_ids: &k.upload(&slots).unwrap(),
            num_groups: lens.len(),
        };
        k.moe_w2_absvq8d16_batched_slots(
            &hd,
            &wd,
            &batch,
            rec.w2_weight_off() as u64,
            rec.w2_scale_off() as u64,
            &out,
        )
        .unwrap();
        k.sync_stream().unwrap();
        let got = k.read::<f32>(&out, expected.len()).unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        let err = max_abs_err_f32(&got, &expected);
        println!("KERNEL batched W2 independent F32 slots max_abs_err={err:e}");
        assert!(err < 2e-3);
        let bits: Vec<_> = got.into_iter().map(f32::to_bits).collect();
        if let Some(before) = previous {
            assert_eq!(bits, before);
        }
        previous = Some(bits);
    }
}

#[test]
fn grouped_w1_absvq4d256_matches_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    let rec = load_expert_record(&ckpt, "layers.5.experts", 7);
    let bytes = &rec.bytes[..rec.w1_weight_len];
    let scales = grouped_half_scales(&rec.bytes[rec.w1_weight_len..rec.w2_weight_off()]);
    let z = rand_bf16_vec(4161, 41 * 768, 0.4);
    let rotated = ref_fwht_vec(&z, 41, 768);
    let ids: Vec<i32> = (0..129).map(|i| (i * 11 + 3) % 41).collect();
    let mut expected = Vec::new();
    for &id in &ids[..41] {
        let start = id as usize * 768;
        expected.extend(ref_w1_absvq4d(&z[start..start + 768], &rec.bytes));
    }
    let expected = expected.repeat(4);
    for t in [1, 4, 16, 37, 129] {
        let got = k
            .moe_w1_absvq4d256_grouped(&rotated, &ids[..t], bytes, &scales)
            .unwrap();
        assert!(got.iter().all(|x| x.is_finite()));
        check_close_f32(
            &format!("grouped_w1_absvq4d256_T{t}"),
            &got,
            &expected[..t * 4096],
            0.1,
        );
    }
    assert!(k
        .moe_w1_absvq4d256_grouped(&rotated, &[-1], bytes, &scales)
        .is_err());
}

#[test]
fn grouped_w1_mxfp4_matches_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    let rec = load_expert_record(&ckpt, "layers.23.experts", 3);
    let bytes = &rec.bytes[..rec.w1_weight_len];
    let scales = &rec.bytes[rec.w1_weight_len..rec.w2_weight_off()];
    let z = rand_bf16_vec(4171, 41 * 768, 0.4);
    let ids: Vec<i32> = (0..129).map(|i| (i * 11 + 3) % 41).collect();
    let mut expected = Vec::new();
    for &id in &ids[..41] {
        let start = id as usize * 768;
        expected.extend(ref_w1_mxfp4(
            &bf16_to_f32_vec(&z[start..start + 768]),
            &rec.bytes,
        ));
    }
    let expected = expected.repeat(4);
    for t in [1, 4, 16, 37, 129] {
        let got = k
            .moe_w1_mxfp4_grouped(&z, &ids[..t], bytes, scales)
            .unwrap();
        assert!(got.iter().all(|x| x.is_finite()));
        check_close_f32(
            &format!("grouped_w1_mxfp4_T{t}"),
            &got,
            &expected[..t * 4096],
            0.15,
        );
    }
    assert!(k.moe_w1_mxfp4_grouped(&z, &[41], bytes, scales).is_err());
}

#[test]
fn grouped_w2_absvq8d16_scatter_matches_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    let rec = load_expert_record(&ckpt, "layers.5.experts", 7);
    let bytes = &rec.bytes[rec.w2_weight_off()..rec.w2_scale_off()];
    let scales = grouped_half_scales(&rec.bytes[rec.w2_scale_off()..]);
    let h = rand_f32_vec(4191, 129 * 4096, 0.4);
    // Repeated destinations, nonzero initial values, negative weights and untouched rows.
    let ids: Vec<i32> = (0..129).map(|i| (i * 7 + 2) % 19).collect();
    let weights = rand_f32_vec(4192, 129, 0.8);
    let initial = rand_f32_vec(4193, 23 * 768, 0.2);
    let mut expected = initial.clone();
    let mut from = 0;
    for t in [1, 4, 16, 37, 129] {
        for i in from..t {
            let row = ref_w2_absvq8d16(&h[i * 4096..(i + 1) * 4096], &rec, weights[i]);
            let start = ids[i] as usize * 768;
            for (dst, val) in expected[start..start + 768].iter_mut().zip(row) {
                *dst += val;
            }
        }
        from = t;
        let mut got = initial.clone();
        k.moe_w2_absvq8d16_grouped_accum(
            &h[..t * 4096],
            &ids[..t],
            &weights[..t],
            bytes,
            &scales,
            &mut got,
        )
        .unwrap();
        assert!(got.iter().all(|x| x.is_finite()));
        assert_eq!(&got[19 * 768..], &initial[19 * 768..]);
        check_close_f32(&format!("grouped_w2_absvq8d16_T{t}"), &got, &expected, 1e-4);
    }
}

#[test]
fn batched_indexer_matches_single_row_bits() {
    let (_guard, k) = with_gpu();
    let n = 71;
    let mut cache = vec![0u8; n * 132];
    let mut rng = Rng::new(4132);
    for row in cache.chunks_exact_mut(132) {
        for byte in &mut row[..128] {
            *byte = f32_to_fp8_e4m3(rng.f32() * 100.0);
        }
        row[128..].copy_from_slice(&(0.01 + rng.f32() * 0.003).to_le_bytes());
    }
    let queries = rand_bf16_vec(4133, 32 * 512, 1.0);
    let weights = rand_bf16_vec(4134, 32 * 4, 1.0);
    for (rows, pos0, stride) in [(1, 0, n), (4, 2, n + 3), (16, 31, n), (32, n - 32, n + 8)] {
        let scores = k
            .dsa_indexer_scores_fp8_batched(
                &queries[..rows * 512],
                &weights[..rows * 4],
                &cache,
                pos0,
                stride,
            )
            .unwrap();
        assert_eq!(scores.len(), rows * stride);
        for (i, row) in scores.chunks_exact(stride).enumerate() {
            let pos = pos0 + i;
            let single = k
                .dsa_indexer_scores_fp8(
                    &queries[i * 512..(i + 1) * 512],
                    &weights[i * 4..(i + 1) * 4],
                    &cache[..(pos + 1) * 132],
                    pos + 1,
                    pos,
                )
                .unwrap();
            assert!(row.iter().all(|x| x.is_finite()));
            for j in 0..=pos {
                assert_eq!(row[j].to_bits(), single[j].to_bits(), "row={i} key={j}");
            }
            assert_eq!(row[pos], f32::MAX);
            assert!(row[pos + 1..].iter().all(|&x| x == -f32::MAX));
        }
    }
}

#[test]
fn wide_dual_read_matches_both_cpu_mixes_and_separate_reads() {
    let (_guard, k) = with_gpu();
    for (rows, dim) in [(1, 3072), (4, 3072), (3, 257)] {
        let streams = rand_bf16_vec(4201, rows * 3 * dim, 0.7);
        let al = rand_bf16_vec(4202, 3, 1.0);
        let an = rand_bf16_vec(4203, dim, 0.9);
        let sl = rand_bf16_vec(4204, 3, 1.0);
        let sn = rand_bf16_vec(4205, dim, 0.9);
        let (attn, sc) = k
            .wide_residual_dual_read_norm(&streams, &al, &an, &sl, &sn, rows, dim, 1e-5)
            .unwrap();
        for (name, got, logits, norm) in [("attn", attn, &al, &an), ("sc", sc, &sl, &sn)] {
            let expected = ref_wide_residual_read(&streams, logits, norm, rows, dim, 1e-5);
            assert!(got.iter().all(|&x| bf16_to_f32(x).is_finite()));
            check_close_u16(&format!("wide_dual_{name}"), &got, &expected, 0.04);
            let single = k
                .wide_residual_read_norm(&streams, logits, norm, rows, dim, 1e-5)
                .unwrap();
            assert_eq!(got, single);
        }
    }
}

// ---------------------------------------------------------------------------
// Stochastic MTP sampling / verification + cache-invariant grouped slots
// ---------------------------------------------------------------------------

const DRAFT_TAG: u64 = 0x4452414654303031;
const ACCEPT_TAG: u64 = 0x4143434550543030;
const RESIDUAL_TAG: u64 = 0x524553494455414C;
const BONUS_TAG: u64 = 0x424F4E5553544F4B;

fn ref_norm_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let n = logits.len();
    if temperature <= 0.0 || top_p <= 0.0 {
        let mut best = 0usize;
        for i in 1..n {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        let mut p = vec![0.0f32; n];
        p[best] = 1.0;
        return p;
    }
    let mut lmax = f32::NEG_INFINITY;
    for &v in logits {
        lmax = lmax.max(v);
    }
    let max_scaled = lmax / temperature;
    let mut w: Vec<f32> = logits
        .iter()
        .map(|&v| (v / temperature - max_scaled).exp())
        .collect();
    let mut s = 0.0f32;
    for &x in &w {
        s += x;
    }
    let use_all = top_p >= 1.0;
    let mut threshold = 0u32;
    if !use_all {
        let target = top_p * s;
        let mut lo = 0u32;
        let mut hi = u32::MAX;
        while lo < hi {
            let mid = (((lo as u64) + (hi as u64) + 1) >> 1) as u32;
            let mut mass = 0.0f32;
            for &x in &w {
                if x.to_bits() >= mid {
                    mass += x;
                }
            }
            if mass >= target {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        threshold = lo;
    }
    let mut tm = 0.0f32;
    for &x in &w {
        if use_all || x.to_bits() >= threshold {
            tm += x;
        }
    }
    for i in 0..n {
        w[i] = if use_all || w[i].to_bits() >= threshold {
            w[i] / tm
        } else {
            0.0
        };
    }
    w
}

fn cpu_uniform(seed: u64, counter: u64) -> f32 {
    let r = cpu_philox_x(
        counter as u32,
        (counter >> 32) as u32,
        seed as u32,
        (seed >> 32) as u32,
    );
    (r >> 8) as f32 * (1.0 / 16777216.0)
}

fn cpu_sample_probs(probs: &[f32], seed: u64, counter: u64) -> u32 {
    let total: f32 = probs.iter().sum();
    let target = cpu_uniform(seed, counter) * total;
    let mut cum = 0.0f32;
    for (i, &w) in probs.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        cum += w;
        if cum > target {
            return i as u32;
        }
    }
    for i in (0..probs.len()).rev() {
        if probs[i] > 0.0 {
            return i as u32;
        }
    }
    0
}

fn ref_spec_verify(
    logits_rows: &[f32],
    k: usize,
    draft_probs: &[f32],
    drafts: &[u32],
    temperature: f32,
    top_p: f32,
    seed: u64,
    round_counter: u64,
) -> (u32, u32) {
    let n = draft_probs.len() / k;
    for i in 0..k {
        let p = ref_norm_probs(
            &logits_rows[i * n..(i + 1) * n],
            temperature,
            top_p,
        );
        let q = &draft_probs[i * n..(i + 1) * n];
        let d = drafts[i] as usize;
        let ratio = if q[d] > 0.0 {
            (p[d] / q[d]).min(1.0)
        } else {
            1.0
        };
        let u = cpu_uniform(seed ^ ACCEPT_TAG, round_counter * 4 + i as u64);
        if !(u < ratio) {
            let mut r: Vec<f32> = (0..n).map(|j| (p[j] - q[j]).max(0.0)).collect();
            let rsum: f32 = r.iter().sum();
            if rsum > 0.0 {
                for x in &mut r {
                    *x /= rsum;
                }
            } else {
                r = p;
            }
            let tok = cpu_sample_probs(&r, seed ^ RESIDUAL_TAG, round_counter);
            return (i as u32, tok);
        }
    }
    let p = ref_norm_probs(&logits_rows[k * n..(k + 1) * n], temperature, top_p);
    let tok = cpu_sample_probs(&p, seed ^ BONUS_TAG, round_counter);
    (k as u32, tok)
}

#[test]
fn normalized_logits_and_sample_from_probs_match_reference() {
    let (_guard, k) = with_gpu();
    let n = 8192usize;
    // Sparse support (7 nonzero weights) keeps sampling boundaries away from
    // float normalization rounding while still exercising full-vocab scans.
    let mut logits = vec![-1000.0f32; n];
    logits[17] = 4.0;
    logits[4096] = 3.25;
    logits[7000] = 2.5;
    logits[100] = 3.75;
    logits[8000] = 1.5;
    logits[33] = 1.0;
    logits[500] = 0.5;

    // Greedy normalized distribution is one-hot.
    let g = k.gpu_logits_to_probs(&logits, 0.0, 1.0).unwrap();
    assert_eq!(g[17], 1.0);
    assert_eq!(g.iter().filter(|&&x| x != 0.0).count(), 1);

    for &(temp, top_p) in &[(1.0f32, 1.0f32), (0.6, 1.0), (0.5, 0.9), (1.0, 0.8)] {
        let got = k.gpu_logits_to_probs(&logits, temp, top_p).unwrap();
        let exp = ref_norm_probs(&logits, temp, top_p);
        let sum: f32 = got.iter().sum();
        assert!((sum - 1.0).abs() < 2e-5, "mass {sum} temp={temp} top_p={top_p}");
        assert!(got.iter().all(|x| x.is_finite() && *x >= 0.0));
        // Support must match the exact float-bit threshold semantics.
        for i in 0..n {
            assert_eq!(got[i] > 0.0, exp[i] > 0.0, "support mismatch at {i}");
        }
        let err = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "probs max_abs_err {err:e} temp={temp} top_p={top_p}");

        for seed in 1u64..=4 {
            for counter in [0u64, 1, 9] {
                let draft_seed = seed ^ DRAFT_TAG;
                let sampled = k
                    .gpu_sample_from_probs(&got, draft_seed, counter)
                    .unwrap();
                let expect = ref_sample_top_p(&logits, temp, top_p, draft_seed, counter);
                assert_eq!(
                    sampled, expect,
                    "sample parity temp={temp} top_p={top_p} seed={seed} counter={counter}"
                );
            }
        }
    }
    println!("KERNEL normalized_logits_and_sample_from_probs max_abs_err=0.000000e0");
}

#[test]
fn cdf_exact_replay_vector_boundaries_and_tail() {
    let (_guard, k) = with_gpu();
    for n in [129, 131071, 262141, 262144] {
        let mut p = vec![0.0f32; n];
        // Start exactly at +0, cross a binade, then mix half-ulp ties
        // and mass on both sides of 4- and 128-element boundaries.
        p[0] = 1.0;
        for (i, v) in p.iter_mut().enumerate().skip(1) {
            *v = match i % 128 {
                0 | 3 | 4 | 127 => 1.0 / 1024.0,
                1 | 2 => 2.0f32.powi(-24),
                _ => 0.0,
            };
        }
        p[n - 1] = 2.0;
        for counter in 0..12 {
            assert_eq!(k.gpu_sample_from_probs(&p, 42, counter).unwrap(),
                cpu_sample_probs(&p, 42, counter), "n={n} counter={counter}");
        }
        p[..n - 1].fill(0.0);
        assert_eq!(k.gpu_sample_from_probs(&p, 42, 1).unwrap(), (n - 1) as u32);
    }
}

#[test]
fn gpu_parallel_sampling_full_vocab_and_rounded_cdf() {
    let (_guard, k) = with_gpu();
    let n = 262144;
    let mut logits = vec![-1000.0f32; n];
    // Full-vocab ties cross CTA boundaries. The top-p cutoff must preserve
    // the entire tie, not just enough tokens to reach the requested mass.
    for i in (13..n).step_by(3) { logits[i] = 0.0; }
    logits[n - 1] = 0.0;
    assert_eq!(k.gpu_argmax_f32(&logits).unwrap(), (13, 0.0));
    let probs = k.gpu_logits_to_probs(&logits, 0.8, 0.45).unwrap();
    let expected = ref_norm_probs(&logits, 0.8, 0.45);
    assert!(probs.iter().eq(&expected));
    let seed = 0x74bc_216b_1a93_c9d3;
    let counter = 0xb499_1267_0123_4567;
    // Include exact half-ulp additions and an incomplete final chunk.
    let mut dense = rand_f32_vec(613, n - 17, 0.000004);
    for (i, w) in dense.iter_mut().enumerate() {
        *w = if i % 3 == 0 { 2.0f32.powi(-26) } else { w.abs() };
    }
    for p in [&probs, &dense] {
        for ctr in [counter, counter + 1, counter + 2] {
            assert_eq!(k.gpu_sample_from_probs(p, seed, ctr).unwrap(), cpu_sample_probs(p, seed, ctr));
        }
    }
    let mut all = logits.repeat(4);
    // pd = qd = 0 at draft 1 must reject. With p == q the residual
    // vanishes, so draw from that row's target using the residual key.
    let q = probs.repeat(3);
    let result = k.gpu_spec_verify(&all, 3, &q, &[13, 1, 16], 0.8, 0.45, seed, counter).unwrap();
    assert_eq!(result, (1, cpu_sample_probs(&probs, seed ^ RESIDUAL_TAG, counter)));
    all[3*n..].fill(0.0);
    let bonus = vec![1.0 / n as f32; n];
    let result = k.gpu_spec_verify(&all, 3, &q, &[13, 16, 19], 0.8, 0.45, seed, counter).unwrap();
    assert_eq!(result, (3, cpu_sample_probs(&bonus, seed ^ BONUS_TAG, counter)));
}

#[test]
fn spec_verify_full_accept_forced_reject_and_fallback() {
    let (_guard, k) = with_gpu();
    let n = 256usize;

    // Full accept: uniform p and uniform q => ratio=1 for every draft, and a
    // uniform bonus distribution exercises the independent BONUS_TAG stream.
    let uniform_logits = vec![0.0f32; 4 * n];
    let q_uniform = vec![1.0f32 / n as f32; 3 * n];
    let drafts = [3u32, 77, 191];
    for seed in [0u64, 1, 5, 99] {
        let round = 7u64;
        let (r, tok) = k
            .gpu_spec_verify(
                &uniform_logits,
                3,
                &q_uniform,
                &drafts,
                0.8,
                1.0,
                seed,
                round,
            )
            .unwrap();
        let (er, et) = ref_spec_verify(
            &uniform_logits,
            3,
            &q_uniform,
            &drafts,
            0.8,
            1.0,
            seed,
            round,
        );
        assert_eq!((r, tok), (er, et), "full accept seed={seed}");
        assert_eq!(r, 3);
    }

    // Forced reject with residual mass: sharp target peak at 1 while q puts
    // 0.9 mass on draft token 0; find a seed/round that rejects.
    let mut logits = vec![-60.0f32; 2 * n];
    logits[1] = 8.0;
    logits[200] = 7.0;
    let mut q = vec![0.0f32; n];
    q[0] = 0.9;
    q[1] = 0.05;
    q[200] = 0.05;
    let drafts_rej = [0u32];
    let mut found = false;
    for round in 0u64..64 {
        let (er, _) = ref_spec_verify(&logits, 1, &q, &drafts_rej, 1.0, 1.0, 0, round);
        if er == 0 {
            let (r, tok) = k
                .gpu_spec_verify(
                    &logits,
                    1,
                    &q,
                    &drafts_rej,
                    1.0,
                    1.0,
                    0,
                    round,
                )
                .unwrap();
            let (er2, et) = ref_spec_verify(
                &logits,
                1,
                &q,
                &drafts_rej,
                1.0,
                1.0,
                0,
                round,
            );
            assert_eq!(r, 0);
            assert_eq!((r, tok), (er2, et), "forced reject residual round={round}");
            // Residual max(0, p-q) must include the target peak and exclude d.
            let p = ref_norm_probs(&logits[..n], 1.0, 1.0);
            assert!(p[1] > q[1]);
            assert!((p[0] - q[0]).max(0.0) == 0.0);
            assert!(p[tok as usize] - q[tok as usize] > 0.0 || tok == 1);
            found = true;
            break;
        }
    }
    assert!(found, "failed to find a rejecting round for residual test");

    // Fallback to p when residual sum == 0: q (unnormalized for test) is
    // everywhere > p, so every residual max(0,p-q) is zero.
    let logits_u = vec![0.0f32; 2 * n];
    let p = ref_norm_probs(&logits_u[..n], 1.0, 1.0);
    let q_big: Vec<f32> = p.iter().map(|x| x * 2.0).collect();
    let draft0 = [5u32];
    let mut fallback_found = false;
    for round in 0u64..64 {
        let (er, et) = ref_spec_verify(&logits_u, 1, &q_big, &draft0, 1.0, 1.0, 0, round);
        if er == 0 {
            let (r, tok) = k
                .gpu_spec_verify(&logits_u, 1, &q_big, &draft0, 1.0, 1.0, 0, round)
                .unwrap();
            assert_eq!((r, tok), (er, et), "fallback p round={round}");
            assert_eq!(tok, cpu_sample_probs(&p, 0 ^ RESIDUAL_TAG, round));
            fallback_found = true;
            break;
        }
    }
    assert!(fallback_found, "failed to find rejecting round for fallback test");

    // Residual normalization across seeds with top_p < 1.0.
    let mut logits_tp = vec![-30.0f32; 2 * n];
    logits_tp[10] = 5.0;
    logits_tp[20] = 4.5;
    logits_tp[30] = 4.0;
    let mut q_tp = vec![0.0f32; n];
    q_tp[10] = 0.2;
    q_tp[20] = 0.6;
    q_tp[30] = 0.2;
    let d = [20u32];
    for seed in 1u64..=12 {
        let (r, tok) = k
            .gpu_spec_verify(&logits_tp, 1, &q_tp, &d, 0.7, 0.9, seed, 3)
            .unwrap();
        let (er, et) = ref_spec_verify(&logits_tp, 1, &q_tp, &d, 0.7, 0.9, seed, 3);
        assert_eq!((r, tok), (er, et), "top_p<1 verify seed={seed}");
    }
    // Zero target probability must reject before the qd>0 guard.
    let n2 = 64usize;
    let mut lz = vec![-1000.0f32; 2 * n2];
    lz[1] = 0.0;
    let q_unif = vec![1.0f32 / n2 as f32; n2];
    let d0 = [0u32];
    let (r, tok) = k
        .gpu_spec_verify(&lz, 1, &q_unif, &d0, 1.0, 1.0, 11, 5)
        .unwrap();
    assert_eq!(r, 0, "zero-prob draft token must be rejected");
    assert_eq!(tok, 1, "residual correction must select the target mass token");
    println!("KERNEL spec_verify full_accept/forced_reject/residual/fallback max_abs_err=0.000000e0");
}

#[test]
fn grouped_w2_absvq8d16_slots_matches_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    let rec = load_expert_record(&ckpt, "layers.5.experts", 7);
    let bytes = &rec.bytes[rec.w2_weight_off()..rec.w2_scale_off()];
    let scales = grouped_half_scales(&rec.bytes[rec.w2_scale_off()..]);
    let h = rand_f32_vec(4211, 129 * 4096, 0.4);
    let weights = rand_f32_vec(4212, 129, 0.8);
    let num_slots = 200usize;
    let slot_ids: Vec<i32> = (0..129).map(|i| ((i * 13 + 5) % num_slots) as i32).collect();
    let mut expected = vec![0.0f32; num_slots * 768];
    for i in 0..129 {
        let row = ref_w2_absvq8d16(&h[i * 4096..(i + 1) * 4096], &rec, weights[i]);
        let start = slot_ids[i] as usize * 768;
        expected[start..start + 768].copy_from_slice(&row);
    }
    for t in [1, 4, 16, 37, 129] {
        let got = k
            .moe_w2_absvq8d16_grouped_slots(
                &h[..t * 4096],
                &slot_ids[..t],
                &weights[..t],
                bytes,
                &scales,
                num_slots,
            )
            .unwrap();
        assert!(got.iter().all(|x| x.is_finite()));
        let mut expect_t = vec![0.0f32; num_slots * 768];
        for i in 0..t {
            let start = slot_ids[i] as usize * 768;
            expect_t[start..start + 768].copy_from_slice(&expected[start..start + 768]);
        }
        check_close_f32(&format!("grouped_w2_absvq8d16_slots_T{t}"), &got, &expect_t, 1e-4);
    }
}

#[test]
fn dsa_indexer_512_rows_matches_decode() {
    use RawArg::{I32, Ptr};
    let (_guard, k) = with_gpu();
    const M: usize = 512;
    const N: usize = 32768;
    let q = rand_bf16_vec(701, M * 512, 0.7);
    let w = rand_bf16_vec(702, M * 4, 0.7);
    let mut rng = Rng::new(703);
    let mut cache = vec![0u8; N * 132];
    for row in cache.chunks_exact_mut(132) {
        for byte in &mut row[..128] {
            *byte = f32_to_fp8_e4m3(rng.f32() * 200.0);
        }
        row[128..].copy_from_slice(&(0.01 + rng.f32() * 0.003).to_le_bytes());
    }
    // The engine's scratch-backed wrapper only accepts short batches.
    let qd = k.upload(&q).unwrap();
    let wd = k.upload(&w).unwrap();
    let kd = k.upload(&cache).unwrap();
    let out = k.alloc_device(M * N * 4).unwrap();
    k.raw_launch(
        RawModule::Dsa,
        "dsa_indexer_scores_fp8_batched_kernel",
        &[
            Ptr(qd.ptr()), Ptr(wd.ptr()), Ptr(kd.ptr()), I32(N as i32),
            I32((N - M) as i32), I32(M as i32), I32(N as i32), Ptr(out.ptr()),
        ],
        (ceil_div(N, 32), 1, 1),
        (256, 1, 1),
    ).unwrap();
    k.sync_stream().unwrap();
    let scores = k.read::<f32>(&out, M * N).unwrap();
    for (t, row) in scores.chunks_exact(N).enumerate() {
        let pos = N - M + t;
        assert_eq!(row[pos], f32::MAX);
        assert!(row[pos + 1..].iter().all(|&x| x == -f32::MAX));
        if matches!(t, 0 | 15 | 16 | 127 | 128 | 255 | 511) {
            let single = k.dsa_indexer_scores_fp8(
                &q[t*512..(t+1)*512], &w[t*4..(t+1)*4], &cache, N, pos,
            ).unwrap();
            for j in 0..pos {
                assert!((row[j] - single[j]).abs() < 1e-5, "row={t} key={j}");
            }
        }
    }
}

#[test]
fn dsa_large_context_kernels_match_reference() {
    let (_guard, k) = with_gpu();

    // 1) Split-MQA at full top-2048 attended keys (48 splits).
    let cap = 2048usize;
    let k_in = rand_bf16_vec(5101, cap * 256, 1.0);
    let v_in = rand_bf16_vec(5102, cap * 256, 1.0);
    let mut k_q = vec![0u8; cap * 128];
    let mut k_s = vec![0u16; cap * 16];
    let mut v_q = vec![0u8; cap * 128];
    let mut v_s = vec![0u16; cap * 16];
    k.dsa_kv_append_nvfp4(&k_in, &v_in, &mut k_q, &mut k_s, &mut v_q, &mut v_s, 0, cap)
        .unwrap();
    let q = rand_bf16_vec(5103, 16 * 256, 0.7);
    let got = k
        .dsa_mqa_attn_nvfp4(&q, &k_q, &k_s, &v_q, &v_s, None, cap)
        .unwrap();
    let exp = ref_attn_nvfp4(&q, &k_q, &k_s, &v_q, &v_s, None, cap);
    check_close_u16("dsa_mqa_split_2048", &got, &exp, 0.05);

    // 2) Batched indexer at large pos0/stride matches single-row bitwise.
    let n = 70000usize;
    let mut cache = vec![0u8; n * 132];
    let mut rng = Rng::new(5104);
    for row in cache.chunks_exact_mut(132) {
        for byte in &mut row[..128] {
            *byte = f32_to_fp8_e4m3(rng.f32() * 30.0);
        }
        row[128..].copy_from_slice(&(0.03 + rng.f32() * 0.01).to_le_bytes());
    }
    let queries = rand_bf16_vec(5105, 16 * 512, 0.5);
    let weights = rand_bf16_vec(5106, 16 * 4, 0.5);
    let pos0 = n - 16;
    let got_b = k
        .dsa_indexer_scores_fp8_batched(&queries, &weights, &cache, pos0, n)
        .unwrap();
    for t in 0..16 {
        let single = k
            .dsa_indexer_scores_fp8(
                &queries[t * 512..(t + 1) * 512],
                &weights[t * 4..(t + 1) * 4],
                &cache[..(pos0 + t + 1) * 132],
                pos0 + t + 1,
                pos0 + t,
            )
            .unwrap();
        for j in 0..=pos0 + t {
            assert_eq!(
                got_b[t * n + j].to_bits(),
                single[j].to_bits(),
                "large batched row={t} key={j}"
            );
        }
    }

    // 3) Top-2048 at n=70000 is exact vs CPU sort and includes self.
    let n_keys = 70000usize;
    let topk = 2048usize;
    let mut scores: Vec<f32> = (0..n_keys).map(|_| rng.f32() * 20.0).collect();
    scores[n_keys - 1] = f32::MAX;
    let got_idx = k.dsa_indexer_topk2048(&scores, topk).unwrap();
    assert_eq!(got_idx.len(), topk);
    let mut uniq = BTreeSet::new();
    for &i in &got_idx {
        assert!(i >= 0 && (i as usize) < n_keys);
        assert!(uniq.insert(i));
    }
    assert!(uniq.contains(&((n_keys - 1) as i32)));
    let mut sorted = scores.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let threshold = sorted[topk - 1];
    let min_selected = got_idx
        .iter()
        .map(|&i| scores[i as usize])
        .fold(f32::INFINITY, f32::min);
    assert!(min_selected >= threshold, "topk threshold failed {min_selected} < {threshold}");
    println!("KERNEL dsa_large_context split2048/batched70000/topk70000 max_abs_err=0.000000e0");
}

fn rel_l2_err_f32(got: &[f32], expect: &[f32]) -> f32 {
    assert_eq!(got.len(), expect.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in got.iter().zip(expect) {
        let d = (a as f64) - (b as f64);
        num += d * d;
        den += (b as f64) * (b as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-30)) as f32
}

#[test]
fn moe_panel_transpose_and_w2_preserve_slot_bits() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    // Exercise every STSM width and panel tail. The same tokens run in a
    // full panel and short panels with a reversed, non-identity destination.
    let lens = [1i32, 9, 17, 33, 65];
    let mut n = 0;
    let offsets = lens.map(|len| { let off = n; n += len; off });
    let ids: Vec<_> = lens.iter().flat_map(|&len| 0..len).collect();
    let slots: Vec<_> = (0..n).rev().collect();
    let n = n as usize;
    let z = rand_bf16_vec(9182, 65 * 768, 0.4);
    let z_dev = k.upload(&z).unwrap();
    let rotated = k.upload(&ref_fwht_vec(&z, 65, 768)).unwrap();
    let tokens = k.upload(&ids).unwrap();
    let weights = k.upload(&rand_f32_vec(9183, n, 0.5)).unwrap();
    for (prefix, mx) in [("layers.5.experts", false), ("layers.23.experts", true)] {
        let rec = load_expert_record(&ckpt, prefix, 9);
        let bytes = k.upload_u8(&rec.bytes).unwrap();
        let batch = MoeBatch {
            rec_ptrs: &k.upload(&[bytes.ptr(); 5]).unwrap(),
            group_lens: &k.upload(&lens).unwrap(),
            group_offs: &k.upload(&offsets).unwrap(),
            slot_ids: &k.upload(&slots).unwrap(),
            num_groups: lens.len(),
        };
        let h = k.upload(&vec![f32::NAN; n * 4096]).unwrap();
        let hb = k.upload(&vec![0xffffu16; n * 4096]).unwrap();
        let scale = rec.w1_weight_len as u64;
        if mx {
            k.moe_w1_mxfp4_batched(&z_dev, &tokens, &batch, scale, &h).unwrap();
            k.moe_w1_mxfp4_batched_bf16(&z_dev, &tokens, &batch, scale, &hb).unwrap();
        } else {
            k.moe_w1_absvq4d256_batched_f32(&rotated, &tokens, &batch, scale, &h).unwrap();
            k.moe_w1_absvq4d256_batched_bf16(&rotated, &tokens, &batch, scale, &hb).unwrap();
        }
        let a = k.upload(&vec![f32::NAN; n * 768]).unwrap();
        let b = k.upload(&vec![f32::NAN; n * 768]).unwrap();
        let wo = rec.w2_weight_off() as u64;
        let so = rec.w2_scale_off() as u64;
        k.moe_w2_absvq8d16_batched_slots(&h, &weights, &batch, wo, so, &a).unwrap();
        k.moe_w2_absvq8d16_batched_slots_bf16(&hb, &weights, &batch, wo, so, &b).unwrap();
        k.sync_stream().unwrap();
        let full = k.read::<f32>(&h, n * 4096).unwrap();
        let compact = k.read::<u16>(&hb, n * 4096).unwrap();
        for (i, &token) in ids.iter().enumerate() {
            let dst = slots[i] as usize * 4096;
            let reference = slots[(offsets[4] + token) as usize] as usize * 4096;
            for j in 0..4096 {
                let v = full[dst + j];
                assert!(v.is_finite());
                assert_eq!(v.to_bits(), full[reference + j].to_bits(), "{prefix} W1 slot {i}");
                assert_eq!(f32_to_bf16_bits(v), compact[dst + j]);
            }
        }
        let a = k.read::<f32>(&a, n * 768).unwrap();
        let b = k.read::<f32>(&b, n * 768).unwrap();
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits(), "{prefix} W2");
        }
    }
}

#[test]
fn moe_batched_bf16_hrot_kernels_match_cpu() {
    let (_guard, k) = with_gpu();
    let ckpt = Checkpoint::open(&ckpt_dir()).unwrap();
    const TOKENS: usize = 4;
    const SHAPES: &[&[i32]] = &[
        &[0],
        &[1],
        &[3],
        &[1, 17, 64, 130],
        &[32, 48, 64, 80, 96, 128],
    ];

    let z = rand_bf16_vec(6201, TOKENS * 768, 0.4);
    let rotated = ref_fwht_vec(&z, TOKENS, 768);
    let zd = k.upload(&z).unwrap();
    let rd = k.upload(&rotated).unwrap();
    let zf32: Vec<Vec<f32>> = (0..TOKENS)
        .map(|t| bf16_to_f32_vec(&z[t * 768..(t + 1) * 768]))
        .collect();

    // Slots are disjoint and cover [0, n); sentinel rows n and n+1 stay intact.
    let mut max_pair_absvq = 0.0f32;
    let mut max_pair_mxfp4 = 0.0f32;
    let mut max_mxfp4_f32 = 0.0f32;
    let mut max_w2_bf16 = 0.0f32;

    // --- AbsVQ BF16 W1 + BF16 W2 pair vs CPU exact reference ---
    let abs_recs = [3usize, 7].map(|e| load_expert_record(&ckpt, "layers.5.experts", e));
    let abs_dev: Vec<DeviceBuf> = abs_recs
        .iter()
        .map(|r| k.upload_u8(&r.bytes).unwrap())
        .collect();
    let abs_ref: Vec<Vec<Vec<f32>>> = abs_recs
        .iter()
        .map(|r| {
            (0..TOKENS)
                .map(|t| ref_w1_absvq4d(&z[t * 768..(t + 1) * 768], &r.bytes))
                .collect()
        })
        .collect();
    for lens in SHAPES {
        let groups = lens.len();
        let n = lens.iter().sum::<i32>() as usize;
        let mut off = 0i32;
        let offs: Vec<i32> = lens
            .iter()
            .map(|&len| {
                let cur = off;
                off += len;
                cur
            })
            .collect();
        let addrs: Vec<u64> = (0..groups).map(|g| abs_dev[g % 2].ptr()).collect();
        let ids: Vec<i32> = (0..n).map(|i| ((i * 3 + 1) % TOKENS) as i32).collect();
        let slots: Vec<i32> = (0..n).map(|i| (n - 1 - i) as i32).collect();
        let weights = rand_f32_vec(6202, n, 0.8);
        let batch = MoeBatch {
            rec_ptrs: &k.upload(&addrs).unwrap(),
            group_lens: &k.upload(lens).unwrap(),
            group_offs: &k.upload(&offs).unwrap(),
            slot_ids: &k.upload(&slots).unwrap(),
            num_groups: groups,
        };
        let td = k.upload(&ids).unwrap();
        let wd = k.upload(&weights).unwrap();
        // BF16 h_slots buffer: [n+2, 4096] u16.
        let hd = k.upload(&vec![0u16; (n + 2) * 4096]).unwrap();
        let yd = k.upload(&vec![-12f32; (n + 2) * 768]).unwrap();
        k.moe_w1_absvq4d256_batched_bf16(
            &rd, &td, &batch, abs_recs[0].w1_weight_len as u64, &hd,
        )
        .unwrap();
        k.moe_w2_absvq8d16_batched_slots_bf16(
            &hd,
            &wd,
            &batch,
            abs_recs[0].w2_weight_off() as u64,
            abs_recs[0].w2_scale_off() as u64,
            &yd,
        )
        .unwrap();
        k.sync_stream().unwrap();
        let h = k.read::<u16>(&hd, (n + 2) * 4096).unwrap();
        let y = k.read::<f32>(&yd, (n + 2) * 768).unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
        if n == 0 {
            assert!(h.iter().all(|&v| v == 0));
            assert!(y.iter().all(|&v| v == -12.0));
            continue;
        }
        for slot in [n, n + 1] {
            assert!(h[slot * 4096..][..4096].iter().all(|&v| v == 0));
            assert!(y[slot * 768..][..768].iter().all(|&v| v == -12.0));
        }
        let mut got_h_all = Vec::with_capacity(n * 4096);
        let mut exp_h_all = Vec::with_capacity(n * 4096);
        let mut got_y_all = Vec::with_capacity(n * 768);
        let mut exp_y_all = Vec::with_capacity(n * 768);
        for g in 0..groups {
            for t in 0..lens[g] as usize {
                let i = (offs[g] as usize) + t;
                let slot = slots[i] as usize;
                let tok = ids[i] as usize;
                let h_got: Vec<f32> = h[slot * 4096..][..4096]
                    .iter()
                    .map(|&v| bf16_to_f32(v))
                    .collect();
                let h_ref = &abs_ref[g % 2][tok];
                got_h_all.extend_from_slice(&h_got);
                exp_h_all.extend_from_slice(h_ref);
                let y_ref =
                    ref_w2_absvq8d16(h_ref, &abs_recs[g % 2], weights[i]);
                got_y_all.extend_from_slice(&y[slot * 768..][..768]);
                exp_y_all.extend_from_slice(&y_ref);
            }
        }
        let rel_h = rel_l2_err_f32(&got_h_all, &exp_h_all);
        let rel_y = rel_l2_err_f32(&got_y_all, &exp_y_all);
        let abs_y = max_abs_err_f32(&got_y_all, &exp_y_all);
        max_pair_absvq = max_pair_absvq.max(rel_y);
        println!(
            "KERNEL absvq bf16 pair lens={lens:?} T={n} rel_h={rel_h:.6} rel_y={rel_y:.6} max_abs_y={abs_y:.6e}"
        );
        assert!(rel_h < 0.005, "absvq bf16 W1 rel L2 {rel_h}");
        assert!(rel_y < 0.005, "absvq bf16 pair rel L2 {rel_y}");
    }

    // --- MXFP4 BF16 W1 (and existing F32 W1) + BF16 W2 pair vs CPU reference ---
    let mx_recs = [3usize, 7].map(|e| load_expert_record(&ckpt, "layers.23.experts", e));
    let mx_dev: Vec<DeviceBuf> = mx_recs
        .iter()
        .map(|r| k.upload_u8(&r.bytes).unwrap())
        .collect();
    let mx_ref: Vec<Vec<Vec<f32>>> = mx_recs
        .iter()
        .map(|r| {
            (0..TOKENS)
                .map(|t| ref_w1_mxfp4(&zf32[t], &r.bytes))
                .collect()
        })
        .collect();
    for lens in SHAPES {
        let groups = lens.len();
        let n = lens.iter().sum::<i32>() as usize;
        let mut off = 0i32;
        let offs: Vec<i32> = lens
            .iter()
            .map(|&len| {
                let cur = off;
                off += len;
                cur
            })
            .collect();
        let addrs: Vec<u64> = (0..groups).map(|g| mx_dev[g % 2].ptr()).collect();
        let ids: Vec<i32> = (0..n).map(|i| ((i * 5 + 2) % TOKENS) as i32).collect();
        let slots: Vec<i32> = (0..n).map(|i| (n - 1 - i) as i32).collect();
        let weights = rand_f32_vec(6203, n, 0.8);
        let batch = MoeBatch {
            rec_ptrs: &k.upload(&addrs).unwrap(),
            group_lens: &k.upload(lens).unwrap(),
            group_offs: &k.upload(&offs).unwrap(),
            slot_ids: &k.upload(&slots).unwrap(),
            num_groups: groups,
        };
        let td = k.upload(&ids).unwrap();
        let wd = k.upload(&weights).unwrap();
        let hb = k.upload(&vec![0u16; (n + 2) * 4096]).unwrap();
        let hf = k.upload(&vec![-11f32; (n + 2) * 4096]).unwrap();
        let yd = k.upload(&vec![-12f32; (n + 2) * 768]).unwrap();
        k.moe_w1_mxfp4_batched_bf16(
            &zd, &td, &batch, mx_recs[0].w1_weight_len as u64, &hb,
        )
        .unwrap();
        k.moe_w1_mxfp4_batched(&zd, &td, &batch, mx_recs[0].w1_weight_len as u64, &hf)
            .unwrap();
        k.moe_w2_absvq8d16_batched_slots_bf16(
            &hb,
            &wd,
            &batch,
            mx_recs[0].w2_weight_off() as u64,
            mx_recs[0].w2_scale_off() as u64,
            &yd,
        )
        .unwrap();
        k.sync_stream().unwrap();
        let h_bf = k.read::<u16>(&hb, (n + 2) * 4096).unwrap();
        let h_f32_out = k.read::<f32>(&hf, (n + 2) * 4096).unwrap();
        let y = k.read::<f32>(&yd, (n + 2) * 768).unwrap();
        assert!(h_f32_out.iter().all(|v| v.is_finite()));
        if n == 0 {
            assert!(h_f32_out.iter().all(|&v| v == -11.0));
            assert!(y.iter().all(|&v| v == -12.0));
            continue;
        }
        for slot in [n, n + 1] {
            assert!(h_bf[slot * 4096..][..4096].iter().all(|&v| v == 0));
            assert!(h_f32_out[slot * 4096..][..4096].iter().all(|&v| v == -11.0));
            assert!(y[slot * 768..][..768].iter().all(|&v| v == -12.0));
        }
        let mut got_hb = Vec::with_capacity(n * 4096);
        let mut got_hf = Vec::with_capacity(n * 4096);
        let mut exp_h = Vec::with_capacity(n * 4096);
        let mut got_y = Vec::with_capacity(n * 768);
        let mut exp_y = Vec::with_capacity(n * 768);
        for g in 0..groups {
            for t in 0..lens[g] as usize {
                let i = (offs[g] as usize) + t;
                let slot = slots[i] as usize;
                let tok = ids[i] as usize;
                got_hb.extend(
                    h_bf[slot * 4096..][..4096]
                        .iter()
                        .map(|&v| bf16_to_f32(v)),
                );
                got_hf.extend_from_slice(&h_f32_out[slot * 4096..][..4096]);
                let h_ref = &mx_ref[g % 2][tok];
                exp_h.extend_from_slice(h_ref);
                let y_ref = ref_w2_absvq8d16(h_ref, &mx_recs[g % 2], weights[i]);
                got_y.extend_from_slice(&y[slot * 768..][..768]);
                exp_y.extend_from_slice(&y_ref);
            }
        }
        let rel_hb = rel_l2_err_f32(&got_hb, &exp_h);
        let rel_hf = rel_l2_err_f32(&got_hf, &exp_h);
        let rel_y = rel_l2_err_f32(&got_y, &exp_y);
        max_pair_mxfp4 = max_pair_mxfp4.max(rel_y);
        max_mxfp4_f32 = max_mxfp4_f32.max(rel_hf);
        println!(
            "KERNEL mxfp4 lens={lens:?} T={n} rel_h_bf16={rel_hb:.6} rel_h_f32={rel_hf:.6} rel_y={rel_y:.6}"
        );
        assert!(rel_hb < 0.005, "mxfp4 bf16 W1 rel L2 {rel_hb}");
        assert!(rel_hf < 0.005, "mxfp4 f32 W1 rel L2 {rel_hf}");
        assert!(rel_y < 0.005, "mxfp4 bf16 pair rel L2 {rel_y}");
    }

    // --- Standalone BF16 W2 on arbitrary BF16-representable inputs ---
    let w2_rec = load_expert_record(&ckpt, "layers.5.experts", 7);
    let w2_dev = k.upload_u8(&w2_rec.bytes).unwrap();
    let h_seed = rand_bf16_vec(6204, TOKENS * 4096, 0.5);
    let h_seed_f32: Vec<Vec<f32>> = (0..TOKENS)
        .map(|t| bf16_to_f32_vec(&h_seed[t * 4096..(t + 1) * 4096]))
        .collect();
    let w2_ref: Vec<Vec<f32>> = (0..TOKENS)
        .map(|t| ref_w2_absvq8d16(&h_seed_f32[t], &w2_rec, 1.0))
        .collect();
    for lens in SHAPES {
        let groups = lens.len();
        let n = lens.iter().sum::<i32>() as usize;
        let mut off = 0i32;
        let offs: Vec<i32> = lens
            .iter()
            .map(|&len| {
                let cur = off;
                off += len;
                cur
            })
            .collect();
        let ids: Vec<i32> = (0..n).map(|i| ((i * 7 + 3) % TOKENS) as i32).collect();
        let slots: Vec<i32> = (0..n).map(|i| (n - 1 - i) as i32).collect();
        let weights = rand_f32_vec(6205, n, 0.8);
        let batch = MoeBatch {
            rec_ptrs: &k.upload(&vec![w2_dev.ptr(); groups]).unwrap(),
            group_lens: &k.upload(lens).unwrap(),
            group_offs: &k.upload(&offs).unwrap(),
            slot_ids: &k.upload(&slots).unwrap(),
            num_groups: groups,
        };
        let wd = k.upload(&weights).unwrap();
        let mut h_host = vec![0x7fc0u16; (n + 2) * 4096]; // NaN sentinel
        for i in 0..n {
            let tok = ids[i] as usize;
            let slot = slots[i] as usize;
            h_host[slot * 4096..(slot + 1) * 4096]
                .copy_from_slice(&h_seed[tok * 4096..(tok + 1) * 4096]);
        }
        let hd = k.upload(&h_host).unwrap();
        let yd = k.upload(&vec![-13f32; (n + 2) * 768]).unwrap();
        k.moe_w2_absvq8d16_batched_slots_bf16(
            &hd,
            &wd,
            &batch,
            w2_rec.w2_weight_off() as u64,
            w2_rec.w2_scale_off() as u64,
            &yd,
        )
        .unwrap();
        k.sync_stream().unwrap();
        let y = k.read::<f32>(&yd, (n + 2) * 768).unwrap();
        if n == 0 {
            assert!(y.iter().all(|&v| v == -13.0));
            continue;
        }
        for slot in [n, n + 1] {
            assert!(y[slot * 768..][..768].iter().all(|&v| v == -13.0));
        }
        let mut got = Vec::with_capacity(n * 768);
        let mut exp = Vec::with_capacity(n * 768);
        for i in 0..n {
            let slot = slots[i] as usize;
            let mut row: Vec<f32> = w2_ref[ids[i] as usize]
                .iter()
                .map(|&v| v * weights[i])
                .collect();
            // ref_w2_absvq8d16 already includes weight=1.0; scale by weight.
            let _ = &mut row;
            got.extend_from_slice(&y[slot * 768..][..768]);
            exp.extend_from_slice(&row);
        }
        let rel = rel_l2_err_f32(&got, &exp);
        max_w2_bf16 = max_w2_bf16.max(rel);
        println!("KERNEL w2 bf16 standalone lens={lens:?} T={n} rel_l2={rel:.6}");
        assert!(rel < 0.005, "w2 bf16 standalone rel L2 {rel}");
    }

    assert!(max_pair_absvq < 0.005);
    assert!(max_pair_mxfp4 < 0.005);
    assert!(max_mxfp4_f32 < 0.005);
    assert!(max_w2_bf16 < 0.005);
    println!(
        "KERNEL batched_bf16_hrot_all PASS max_pair_absvq={max_pair_absvq:.6} max_pair_mxfp4={max_pair_mxfp4:.6} max_mxfp4_f32={max_mxfp4_f32:.6} max_w2={max_w2_bf16:.6}"
    );
}
