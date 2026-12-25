//! Unified GPU weight loader for BOTH `Underdog-Bark-3.0-Pro` (BF16 safetensors)
//! and `Underdog-Bark-3.0-Plus` (`model.bark` lossless `levels2` 4-bit-nibble+LUT8!).

use crate::bark_format::{bf16_to_f32, f32_to_bf16, BarkArchive, DecodedTensor};
use crate::config::{BarkAsrConfig, BarkFormat, BarkNvfp4Mode, BarkPrecision};
use crate::kernels::BarkSm120Kernels;
use nemochonk_cuda::{CUtensorMap, DeviceBuf, Stream};
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use std::collections::HashMap;
use std::path::Path;

pub struct Mxfp8Weight {
    pub q: DeviceBuf,
    pub s: DeviceBuf,
    pub s_k64: DeviceBuf,
    pub tma_128: CUtensorMap,
    pub tma_64: CUtensorMap,
    pub tma_256: CUtensorMap,
    pub tma_64_128: CUtensorMap,
    pub tma_64_256: CUtensorMap,
}

pub struct Nvfp4Weight {
    pub q: DeviceBuf,
    pub s_k128: DeviceBuf,
    pub row_scale: DeviceBuf,
    pub tma_64_128: CUtensorMap,
    pub tma_64_256: CUtensorMap,
    pub tma_64_64: CUtensorMap,
}

impl Nvfp4Weight {
    pub fn vram_bytes(&self) -> usize {
        self.q.len() + self.s_k128.len() + self.row_scale.len()
    }
}

pub struct Levels2Qkv {
    pub w_k64: DeviceBuf,
    pub lut_prmt4: DeviceBuf,
    pub lut_stride_u4: usize,
}

#[allow(clippy::large_enum_variant)]
pub enum BarkLinear {
    /// Lossless BF16 row-major `[out, in]`.
    Bf16(DeviceBuf),
    /// Lossless `model.bark` `levels2`:
    /// - R2 default: repacked `[N/8, K/256, 32, 32]` for `v8.b32` + 4x L2-slice `PRMT` exact FP16 LUT (`lut_prmt4`).
    /// - Bark-100MFU: optional `w_k64` `[N/128, K/64, 16, 2, 32]` u32 for 1D+2D TMA FP16-ACC.
    /// - Optional `BARK_KEEP_OLD_LEVELS2=1`: keeps raw `codes` + BF16 `lut8` for A/B testing.
    Levels2 {
        codes: Option<DeviceBuf>,
        lut8: Option<DeviceBuf>,
        packed: DeviceBuf,
        w_k64: Option<DeviceBuf>,
        lut_prmt4: DeviceBuf,
        lut_stride_u4: usize,
    },
    /// Double-rate `QMMA.SF` MXFP8: `q[out, in]` E4M3 + `s[out, in/32]` UE8M0 + `s_k64[in/64, pad_out]` u16 + cached TMA maps.
    Mxfp8 {
        q: DeviceBuf,
        s: DeviceBuf,
        s_k64: DeviceBuf,
        tma_128: CUtensorMap,
        tma_64: CUtensorMap,
        tma_256: CUtensorMap,
        tma_64_128: CUtensorMap,
        tma_64_256: CUtensorMap,
    },
    /// Non-owning slice into a fused `qkv_mxfp8` buffer (0 extra VRAM for A/B fallback!).
    Mxfp8Slice {
        q_ptr: u64,
        s_ptr: u64,
        tma_128: CUtensorMap,
        tma_64: CUtensorMap,
        tma_256: CUtensorMap,
    },
    /// Opt-in 2-level NVFP4 (`E2M1` + `UE4M3` block-16 `[K/128, pad_m] uint2` + per-row `f32` scale) for `OMMA.SF` (`557.0 TF`).
    Nvfp4(Nvfp4Weight),
    /// Non-owning slice into a fused `qkv_nvfp4` buffer.
    Nvfp4Slice {
        q_ptr: u64,
        s_k128_ptr: u64,
        row_scale_ptr: u64,
    },
}

pub struct SubsamplingWeights {
    pub conv0_w: DeviceBuf, // [256, 9] bf16
    pub conv0_b: DeviceBuf,
    pub conv2_w: DeviceBuf, // [256, 9] bf16 (dw)
    pub conv2_b: DeviceBuf,
    pub conv3_w: DeviceBuf, // [256, 256] bf16 (pw)
    pub conv3_w_f16: DeviceBuf,
    pub conv3_b: DeviceBuf,
    pub conv5_w: DeviceBuf, // [256, 9] bf16 (dw)
    pub conv5_b: DeviceBuf,
    pub conv6_w: DeviceBuf, // [256, 256] bf16 (pw)
    pub conv6_w_f16: DeviceBuf,
    pub conv6_b: DeviceBuf,
    pub linear_w: DeviceBuf,     // [1024, 4096] bf16 (TCF input layout)
    pub linear_w_tfc: DeviceBuf, // [1024, 4096] bf16 (TFC input layout: (c*16+f) -> (f*256+c))
    pub linear_w_tfc_f16: DeviceBuf,
    pub linear_b: DeviceBuf,
    pub conv6_mxfp8: Option<Mxfp8Weight>,
    pub linear_mxfp8: Option<Mxfp8Weight>,
}

fn quant_bf16_to_mxfp8_weight(
    src: &DeviceBuf,
    m: usize,
    k: usize,
    kernels: &BarkSm120Kernels,
    stream: &Stream,
) -> Result<(Mxfp8Weight, usize), String> {
    let q = DeviceBuf::alloc(m * k).map_err(|e| e.to_string())?;
    let s = DeviceBuf::alloc(m * (k / 32)).map_err(|e| e.to_string())?;
    let pad_m = m.next_multiple_of(128);
    let s_k64 = DeviceBuf::alloc((k / 64) * pad_m * 2).map_err(|e| e.to_string())?;
    kernels
        .mxfp8_quant(stream, src.ptr(), q.ptr(), s.ptr(), m, k)
        .map_err(|e| e.to_string())?;
    kernels
        .pack_sf_k64(stream, s.ptr(), s_k64.ptr(), m, pad_m, k)
        .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let tma_128 = BarkSm120Kernels::encode_tma_map_128(q.ptr(), m, k, 128).map_err(|e| e.to_string())?;
    let tma_64 = BarkSm120Kernels::encode_tma_map_128(q.ptr(), m, k, 64).map_err(|e| e.to_string())?;
    let tma_256 = BarkSm120Kernels::encode_tma_map_128(q.ptr(), m, k, 256).map_err(|e| e.to_string())?;
    let tma_64_128 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k, 128).map_err(|e| e.to_string())?;
    let tma_64_256 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k, 256).map_err(|e| e.to_string())?;
    let bytes = q.len() + s.len() + s_k64.len();
    Ok((Mxfp8Weight { q, s, s_k64, tma_128, tma_64, tma_256, tma_64_128, tma_64_256 }, bytes))
}

fn permute_linear_w_tcf_to_tfc(raw: &[u8]) -> Result<Vec<u8>, String> {
    const N: usize = 1024;
    const C: usize = 256;
    const F: usize = 16;
    const K: usize = C * F;
    if raw.len() != N * K * 2 {
        return Err(format!("subsampling.linear.weight expected {} B, got {} B", N * K * 2, raw.len()));
    }
    let mut out = vec![0u8; raw.len()];
    for n in 0..N {
        let src_row = &raw[n * K * 2..(n + 1) * K * 2];
        let dst_row = &mut out[n * K * 2..(n + 1) * K * 2];
        for c in 0..C {
            for f in 0..F {
                let s = (c * F + f) * 2;
                let d = (f * C + c) * 2;
                dst_row[d] = src_row[s];
                dst_row[d + 1] = src_row[s + 1];
            }
        }
    }
    Ok(out)
}

pub struct EncoderLayerWeights {
    pub norm_ff1_w: DeviceBuf,
    pub norm_ff1_b: DeviceBuf,
    pub ff1_w1: BarkLinear,
    pub ff1_w2: BarkLinear,
    pub norm_att_w: DeviceBuf,
    pub norm_att_b: DeviceBuf,
    pub q_proj: BarkLinear,
    pub k_proj: BarkLinear,
    pub v_proj: BarkLinear,
    pub qkv_mxfp8: Option<Mxfp8Weight>,
    pub qkv_nvfp4: Option<Nvfp4Weight>,
    pub qkv_l2: Option<Levels2Qkv>,
    pub o_proj: BarkLinear,
    pub rel_k_proj: BarkLinear,
    pub bias_u: DeviceBuf,
    pub bias_v: DeviceBuf,
    pub bias_u_f16: DeviceBuf,
    pub bias_v_f16: DeviceBuf,
    pub norm_conv_w: DeviceBuf,
    pub norm_conv_b: DeviceBuf,
    pub conv_pw1: BarkLinear,
    pub conv_dw: DeviceBuf, // [1024, 9] bf16
    pub bn_scale: DeviceBuf, // [1024] f32 folded!
    pub bn_bias: DeviceBuf,  // [1024] f32 folded!
    pub conv_pw2: BarkLinear,
    pub norm_ff2_w: DeviceBuf,
    pub norm_ff2_b: DeviceBuf,
    pub ff2_w1: BarkLinear,
    pub ff2_w2: BarkLinear,
    pub norm_out_w: DeviceBuf,
    pub norm_out_b: DeviceBuf,
}

pub struct DecoderJointWeights {
    pub emb: DeviceBuf,       // [8193, 640] bf16
    pub w_ih0: DeviceBuf,     // [2560, 640] bf16
    pub w_hh0: DeviceBuf,     // [2560, 640] bf16
    pub b0: DeviceBuf,        // [2560] bf16 (bias_ih_l0 + bias_hh_l0 folded!)
    pub w_ih1: DeviceBuf,     // [2560, 640] bf16
    pub w_hh1: DeviceBuf,     // [2560, 640] bf16
    pub b1: DeviceBuf,        // [2560] bf16 (bias_ih_l1 + bias_hh_l1 folded!)
    pub dec_proj_w: DeviceBuf,
    pub dec_proj_b: DeviceBuf,
    pub enc_proj_w: DeviceBuf, // [640, 1024] bf16
    pub enc_proj_w_f16: DeviceBuf,
    pub enc_proj_b: DeviceBuf, // [640] bf16
    pub enc_proj_mxfp8: Option<Mxfp8Weight>,
    pub joint_w: DeviceBuf,    // [8198, 640] bf16
    pub joint_b: DeviceBuf,    // [8198] bf16
    pub fp8: Option<DecoderFp8Weights>,
    pub i8: Option<DecoderFp8Weights>,
}

pub struct DecoderFp8Weights {
    pub w_ih0_q: DeviceBuf, pub w_ih0_s: DeviceBuf,
    pub w_hh0_q: DeviceBuf, pub w_hh0_s: DeviceBuf,
    pub w_ih1_q: DeviceBuf, pub w_ih1_s: DeviceBuf,
    pub w_hh1_q: DeviceBuf, pub w_hh1_s: DeviceBuf,
    pub proj_q: DeviceBuf, pub proj_s: DeviceBuf,
    pub joint_q: DeviceBuf, pub joint_s: DeviceBuf,
    pub ptrs_dev: DeviceBuf,
}

fn build_quant_decoder(
    emb: &DeviceBuf,
    w_ih0: &DeviceBuf, w_hh0: &DeviceBuf, b0: &DeviceBuf,
    w_ih1: &DeviceBuf, w_hh1: &DeviceBuf, b1: &DeviceBuf,
    proj_w: &DeviceBuf, proj_b: &DeviceBuf,
    joint_w: &DeviceBuf, joint_b: &DeviceBuf,
    h: usize, joint_out: usize,
    use_i8: bool,
    kernels: &BarkSm120Kernels,
    stream: &Stream,
) -> Result<(DecoderFp8Weights, usize), String> {
    let quant = |src: &DeviceBuf, rows: usize, k: usize| -> Result<(DeviceBuf, DeviceBuf), String> {
        let q = DeviceBuf::alloc(rows * k).map_err(|e| e.to_string())?;
        let s = DeviceBuf::alloc(rows * 4).map_err(|e| e.to_string())?;
        if use_i8 {
            kernels
                .quant_bf16_row_to_i8(stream, src.ptr(), q.ptr(), s.ptr(), rows, k)
                .map_err(|e| e.to_string())?;
        } else {
            kernels
                .quant_bf16_row_to_fp8(stream, src.ptr(), q.ptr(), s.ptr(), rows, k)
                .map_err(|e| e.to_string())?;
        }
        Ok((q, s))
    };
    let (w_ih0_q, w_ih0_s) = quant(w_ih0, 4 * h, h)?;
    let (w_hh0_q, w_hh0_s) = quant(w_hh0, 4 * h, h)?;
    let (w_ih1_q, w_ih1_s) = quant(w_ih1, 4 * h, h)?;
    let (w_hh1_q, w_hh1_s) = quant(w_hh1, 4 * h, h)?;
    let (proj_q, proj_s) = quant(proj_w, h, h)?;
    let (joint_q, joint_s) = quant(joint_w, joint_out, h)?;
    let ptrs = crate::kernels::TdtFp8Ptrs {
        emb: emb.ptr(),
        w_ih0: w_ih0_q.ptr(), s_ih0: w_ih0_s.ptr(),
        w_hh0: w_hh0_q.ptr(), s_hh0: w_hh0_s.ptr(),
        b0: b0.ptr(),
        w_ih1: w_ih1_q.ptr(), s_ih1: w_ih1_s.ptr(),
        w_hh1: w_hh1_q.ptr(), s_hh1: w_hh1_s.ptr(),
        b1: b1.ptr(),
        proj_w: proj_q.ptr(), proj_s: proj_s.ptr(),
        proj_b: proj_b.ptr(),
        joint_w: joint_q.ptr(), joint_s: joint_s.ptr(),
        joint_b: joint_b.ptr(),
    };
    let raw = unsafe {
        std::slice::from_raw_parts(
            &ptrs as *const crate::kernels::TdtFp8Ptrs as *const u8,
            std::mem::size_of::<crate::kernels::TdtFp8Ptrs>(),
        )
    };
    let ptrs_dev = upload_bytes(raw)?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let bytes = w_ih0_q.len() + w_ih0_s.len() + w_hh0_q.len() + w_hh0_s.len()
        + w_ih1_q.len() + w_ih1_s.len() + w_hh1_q.len() + w_hh1_s.len()
        + proj_q.len() + proj_s.len() + joint_q.len() + joint_s.len() + ptrs_dev.len();
    Ok((
        DecoderFp8Weights {
            w_ih0_q, w_ih0_s, w_hh0_q, w_hh0_s,
            w_ih1_q, w_ih1_s, w_hh1_q, w_hh1_s,
            proj_q, proj_s, joint_q, joint_s, ptrs_dev,
        },
        bytes,
    ))
}

pub struct BarkWeights {
    pub format: BarkFormat,
    pub precision: BarkPrecision,
    pub nvfp4_mode: BarkNvfp4Mode,
    pub inv_freq: DeviceBuf, // [D/2] f32
    pub subsampling: SubsamplingWeights,
    pub layers: Vec<EncoderLayerWeights>,
    pub decoder: DecoderJointWeights,
    pub total_vram_bytes: usize,
}

fn upload_bytes(bytes: &[u8]) -> Result<DeviceBuf, String> {
    let buf = DeviceBuf::alloc(bytes.len()).map_err(|e| e.to_string())?;
    buf.copy_from_host(bytes).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn upload_u16(vals: &[u16]) -> Result<DeviceBuf, String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
    };
    upload_bytes(bytes)
}

fn upload_f32(vals: &[f32]) -> Result<DeviceBuf, String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
    };
    upload_bytes(bytes)
}

fn fold_batchnorm(gamma: &[f32], beta: &[f32], mean: &[f32], var: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let eps = 1e-5f32;
    let n = gamma.len();
    let mut scale = Vec::with_capacity(n);
    let mut bias = Vec::with_capacity(n);
    for i in 0..n {
        let s = gamma[i] / (var[i] + eps).sqrt();
        let b = beta[i] - mean[i] * s;
        scale.push(s);
        bias.push(b);
    }
    (scale, bias)
}

fn compute_inv_freq(hidden_size: usize) -> Vec<f32> {
    let half = hidden_size / 2;
    (0..half)
        .map(|i| (1.0f64 / 10000.0f64.powf((2 * i) as f64 / (hidden_size as f64))) as f32)
        .collect()
}

fn quant_bf16_buf_to_mxfp8(
    bf16_buf: DeviceBuf,
    m: usize,
    k: usize,
    kernels: &BarkSm120Kernels,
    stream: &Stream,
) -> Result<BarkLinear, String> {
    let q = DeviceBuf::alloc(m * k).map_err(|e| e.to_string())?;
    let s = DeviceBuf::alloc(m * (k / 32)).map_err(|e| e.to_string())?;
    let pad_m = m.next_multiple_of(128);
    let s_k64 = DeviceBuf::alloc((k / 64) * pad_m * 2).map_err(|e| e.to_string())?;
    kernels
        .mxfp8_quant(stream, bf16_buf.ptr(), q.ptr(), s.ptr(), m, k)
        .map_err(|e| e.to_string())?;
    kernels
        .pack_sf_k64(stream, s.ptr(), s_k64.ptr(), m, pad_m, k)
        .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let tma_128 = BarkSm120Kernels::encode_tma_map_128(q.ptr(), m, k, 128)
        .map_err(|e| e.to_string())?;
    let tma_64 = BarkSm120Kernels::encode_tma_map_128(q.ptr(), m, k, 64)
        .map_err(|e| e.to_string())?;
    let tma_256 = BarkSm120Kernels::encode_tma_map_128(q.ptr(), m, k, 256)
        .map_err(|e| e.to_string())?;
    let tma_64_128 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k, 128)
        .map_err(|e| e.to_string())?;
    let tma_64_256 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k, 256)
        .map_err(|e| e.to_string())?;
    Ok(BarkLinear::Mxfp8 {
        q,
        s,
        s_k64,
        tma_128,
        tma_64,
        tma_256,
        tma_64_128,
        tma_64_256,
    })
}

fn quant_bf16_buf_to_nvfp4(
    bf16_buf: DeviceBuf,
    m: usize,
    k: usize,
    use_h64: bool,
    use_rht16: bool,
    mse_opt: bool,
    kernels: &BarkSm120Kernels,
    stream: &Stream,
) -> Result<Nvfp4Weight, String> {
    if !k.is_multiple_of(128) || !m.is_multiple_of(64) {
        return Err(format!("NVFP4 weight shape [{m}, {k}] must satisfy m%64==0, k%128==0"));
    }
    if use_rht16 {
        kernels.rht16_bf16_rows(stream, bf16_buf.ptr(), m, k).map_err(|e| e.to_string())?;
    } else if use_h64 {
        kernels.fwht64_bf16_rows(stream, bf16_buf.ptr(), m, k).map_err(|e| e.to_string())?;
    }
    let m_pad = m.next_multiple_of(128);
    let q = DeviceBuf::alloc(m * (k / 2)).map_err(|e| e.to_string())?;
    let s_k128 = DeviceBuf::alloc((k / 128) * m_pad * 8).map_err(|e| e.to_string())?;
    let row_scale = DeviceBuf::alloc(m * 4).map_err(|e| e.to_string())?;
    kernels
        .quant_bf16_to_nvfp4_row(stream, bf16_buf.ptr(), q.ptr(), s_k128.ptr(), row_scale.ptr(), m, m_pad, k, mse_opt)
        .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let tma_64_128 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k / 2, 128).map_err(|e| e.to_string())?;
    let tma_64_256 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k / 2, 256).map_err(|e| e.to_string())?;
    let tma_64_64 = BarkSm120Kernels::encode_tma_map_64(q.ptr(), m, k / 2, 64).map_err(|e| e.to_string())?;
    Ok(Nvfp4Weight { q, s_k128, row_scale, tma_64_128, tma_64_256, tma_64_64 })
}

type FusedQkv = (BarkLinear, BarkLinear, BarkLinear, Option<Mxfp8Weight>, Option<Nvfp4Weight>, Option<Levels2Qkv>);

fn fuse_qkv_mxfp8(
    q_lin: BarkLinear,
    k_lin: BarkLinear,
    v_lin: BarkLinear,
    h: usize,
    kernels: &BarkSm120Kernels,
    stream: &Stream,
) -> Result<FusedQkv, String> {
    match (&q_lin, &k_lin, &v_lin) {
        (
            BarkLinear::Nvfp4(qw),
            BarkLinear::Nvfp4(kw),
            BarkLinear::Nvfp4(vw),
        ) if h.is_multiple_of(128) => {
            let q_bytes = h * (h / 2);
            let rs_bytes = h * 4;
            let k128 = h / 128;
            let m_pad_full = (3 * h).next_multiple_of(128);
            let m_pad_one = h.next_multiple_of(128);
            let qkv_q = DeviceBuf::alloc(3 * q_bytes).map_err(|e| e.to_string())?;
            let qkv_s = DeviceBuf::alloc(k128 * m_pad_full * 8).map_err(|e| e.to_string())?;
            let qkv_rs = DeviceBuf::alloc(3 * rs_bytes).map_err(|e| e.to_string())?;
            for (i, w) in [qw, kw, vw].iter().enumerate() {
                nemochonk_cuda::memcpy_d2d_async(
                    qkv_q.ptr() + (i * q_bytes) as u64,
                    w.q.ptr(),
                    q_bytes,
                    Some(stream),
                )
                .map_err(|e| e.to_string())?;
                nemochonk_cuda::memcpy_d2d_async(
                    qkv_rs.ptr() + (i * rs_bytes) as u64,
                    w.row_scale.ptr(),
                    rs_bytes,
                    Some(stream),
                )
                .map_err(|e| e.to_string())?;
                for kk in 0..k128 {
                    nemochonk_cuda::memcpy_d2d_async(
                        qkv_s.ptr() + ((kk * m_pad_full + i * h) * 8) as u64,
                        w.s_k128.ptr() + (kk * m_pad_one * 8) as u64,
                        h * 8,
                        Some(stream),
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            let tma_64_128 = BarkSm120Kernels::encode_tma_map_64(qkv_q.ptr(), 3 * h, h / 2, 128).map_err(|e| e.to_string())?;
            let tma_64_256 = BarkSm120Kernels::encode_tma_map_64(qkv_q.ptr(), 3 * h, h / 2, 256).map_err(|e| e.to_string())?;
            let tma_64_64 = BarkSm120Kernels::encode_tma_map_64(qkv_q.ptr(), 3 * h, h / 2, 64).map_err(|e| e.to_string())?;
            let s0 = BarkLinear::Nvfp4Slice { q_ptr: qkv_q.ptr(), s_k128_ptr: qkv_s.ptr(), row_scale_ptr: qkv_rs.ptr() };
            let s1 = BarkLinear::Nvfp4Slice { q_ptr: qkv_q.ptr() + q_bytes as u64, s_k128_ptr: qkv_s.ptr() + (h * 8) as u64, row_scale_ptr: qkv_rs.ptr() + rs_bytes as u64 };
            let s2 = BarkLinear::Nvfp4Slice { q_ptr: qkv_q.ptr() + (2 * q_bytes) as u64, s_k128_ptr: qkv_s.ptr() + (2 * h * 8) as u64, row_scale_ptr: qkv_rs.ptr() + (2 * rs_bytes) as u64 };
            Ok((s0, s1, s2, None, Some(Nvfp4Weight { q: qkv_q, s_k128: qkv_s, row_scale: qkv_rs, tma_64_128, tma_64_256, tma_64_64 }), None))
        }
        (
            BarkLinear::Mxfp8 { q: qq, s: qs, .. },
            BarkLinear::Mxfp8 { q: kq, s: ks, .. },
            BarkLinear::Mxfp8 { q: vq, s: vs, .. },
        ) => {
            let q_bytes = h * h;
            let s_bytes = h * (h / 32);
            let qkv_q = DeviceBuf::alloc(3 * q_bytes).map_err(|e| e.to_string())?;
            let qkv_s = DeviceBuf::alloc(3 * s_bytes).map_err(|e| e.to_string())?;
            let pad_m = (3 * h).next_multiple_of(128);
            let qkv_s_k64 = DeviceBuf::alloc((h / 64) * pad_m * 2).map_err(|e| e.to_string())?;
            for (i, (src_q, src_s)) in [(qq, qs), (kq, ks), (vq, vs)].iter().enumerate() {
                nemochonk_cuda::memcpy_d2d_async(
                    qkv_q.ptr() + (i * q_bytes) as u64,
                    src_q.ptr(),
                    q_bytes,
                    Some(stream),
                )
                .map_err(|e| e.to_string())?;
                nemochonk_cuda::memcpy_d2d_async(
                    qkv_s.ptr() + (i * s_bytes) as u64,
                    src_s.ptr(),
                    s_bytes,
                    Some(stream),
                )
                .map_err(|e| e.to_string())?;
            }
            kernels
                .pack_sf_k64(stream, qkv_s.ptr(), qkv_s_k64.ptr(), 3 * h, pad_m, h)
                .map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            let tma_128 = BarkSm120Kernels::encode_tma_map_128(qkv_q.ptr(), 3 * h, h, 128)
                .map_err(|e| e.to_string())?;
            let tma_64 = BarkSm120Kernels::encode_tma_map_128(qkv_q.ptr(), 3 * h, h, 64)
                .map_err(|e| e.to_string())?;
            let tma_256 = BarkSm120Kernels::encode_tma_map_128(qkv_q.ptr(), 3 * h, h, 256)
                .map_err(|e| e.to_string())?;
            let tma_64_128 = BarkSm120Kernels::encode_tma_map_64(qkv_q.ptr(), 3 * h, h, 128)
                .map_err(|e| e.to_string())?;
            let tma_64_256 = BarkSm120Kernels::encode_tma_map_64(qkv_q.ptr(), 3 * h, h, 256)
                .map_err(|e| e.to_string())?;
            let make_slice = |idx: usize| -> Result<BarkLinear, String> {
                let qp = qkv_q.ptr() + (idx * q_bytes) as u64;
                let sp = qkv_s.ptr() + (idx * s_bytes) as u64;
                Ok(BarkLinear::Mxfp8Slice {
                    q_ptr: qp,
                    s_ptr: sp,
                    tma_128: BarkSm120Kernels::encode_tma_map_128(qp, h, h, 128)
                        .map_err(|e| e.to_string())?,
                    tma_64: BarkSm120Kernels::encode_tma_map_128(qp, h, h, 64)
                        .map_err(|e| e.to_string())?,
                    tma_256: BarkSm120Kernels::encode_tma_map_128(qp, h, h, 256)
                        .map_err(|e| e.to_string())?,
                })
            };
            let s0 = make_slice(0)?;
            let s1 = make_slice(1)?;
            let s2 = make_slice(2)?;
            Ok((
                s0,
                s1,
                s2,
                Some(Mxfp8Weight {
                    q: qkv_q,
                    s: qkv_s,
                    s_k64: qkv_s_k64,
                    tma_128,
                    tma_64,
                    tma_256,
                    tma_64_128,
                    tma_64_256,
                }),
                None,
                None,
            ))
        }
        (
            BarkLinear::Levels2 { w_k64: Some(qw), lut_prmt4: ql, lut_stride_u4: qs, .. },
            BarkLinear::Levels2 { w_k64: Some(kw), lut_prmt4: kl, lut_stride_u4: ks, .. },
            BarkLinear::Levels2 { w_k64: Some(vw), lut_prmt4: vl, lut_stride_u4: vs, .. },
        ) if h.is_multiple_of(128) => {
            let w_bytes = qw.len();
            let qkv_w = DeviceBuf::alloc(3 * w_bytes).map_err(|e| e.to_string())?;
            for (i, src) in [qw, kw, vw].iter().enumerate() {
                nemochonk_cuda::memcpy_d2d_async(
                    qkv_w.ptr() + (i * w_bytes) as u64,
                    src.ptr(),
                    w_bytes,
                    Some(stream),
                )
                .map_err(|e| e.to_string())?;
            }
            let row_bytes = h * 16;
            let qkv_stride_bytes = (3 * row_bytes).next_multiple_of(4096);
            let qkv_stride_u4 = qkv_stride_bytes / 16;
            let qkv_lut = DeviceBuf::alloc(4 * qkv_stride_bytes).map_err(|e| e.to_string())?;
            for rep in 0..4usize {
                for (i, (src_l, src_s)) in [(ql, *qs), (kl, *ks), (vl, *vs)].iter().enumerate() {
                    nemochonk_cuda::memcpy_d2d_async(
                        qkv_lut.ptr() + (rep * qkv_stride_bytes + i * row_bytes) as u64,
                        src_l.ptr() + (rep * src_s * 16) as u64,
                        row_bytes,
                        Some(stream),
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            Ok((
                q_lin,
                k_lin,
                v_lin,
                None,
                None,
                Some(Levels2Qkv {
                    w_k64: qkv_w,
                    lut_prmt4: qkv_lut,
                    lut_stride_u4: qkv_stride_u4,
                }),
            ))
        }
        _ => Ok((q_lin, k_lin, v_lin, None, None, None)),
    }
}

fn build_levels2_linear(
    raw_codes: &[u8],
    lut8_fp16_u16: &[u16],
    lut8_bf16_old: Option<&[u16]>,
    rows: usize,
    cols: usize,
    kernels: &BarkSm120Kernels,
    stream: &Stream,
) -> Result<(BarkLinear, usize), String> {
    let codes_buf = upload_bytes(raw_codes)?;
    let lut_fp16_buf = upload_u16(lut8_fp16_u16)?;
    let packed = DeviceBuf::alloc(raw_codes.len()).map_err(|e| e.to_string())?;
    let stride_bytes = (rows * 16).next_multiple_of(4096);
    let lut_stride_u4 = stride_bytes / 16;
    let lut_prmt4 = DeviceBuf::alloc(4 * stride_bytes).map_err(|e| e.to_string())?;
    kernels
        .levels2_repack_bfrag(stream, codes_buf.ptr(), packed.ptr(), rows, cols)
        .map_err(|e| e.to_string())?;
    let w_k64 = if rows.is_multiple_of(128) && cols.is_multiple_of(256) {
        let wk = DeviceBuf::alloc(raw_codes.len()).map_err(|e| e.to_string())?;
        kernels
            .levels2_repack_w_k64(stream, packed.ptr(), wk.ptr(), rows, cols, 128)
            .map_err(|e| e.to_string())?;
        Some(wk)
    } else {
        None
    };
    kernels
        .levels2_lut_to_prmt(stream, lut_fp16_buf.ptr(), lut_prmt4.ptr(), rows, lut_stride_u4)
        .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let lut_bf16_buf = if let Some(b) = lut8_bf16_old {
        Some(upload_u16(b)?)
    } else {
        None
    };
    let keep_old = lut_bf16_buf.is_some();
    let vram = packed.len()
        + w_k64.as_ref().map_or(0, |b| b.len())
        + lut_prmt4.len()
        + if keep_old {
            codes_buf.len() + lut_bf16_buf.as_ref().unwrap().len()
        } else {
            0
        };
    Ok((
        BarkLinear::Levels2 {
            codes: if keep_old { Some(codes_buf) } else { None },
            lut8: lut_bf16_buf,
            packed,
            w_k64,
            lut_prmt4,
            lut_stride_u4,
        },
        vram,
    ))
}

impl BarkWeights {
    pub fn load(
        model_dir: &Path,
        cfg: &BarkAsrConfig,
        format: BarkFormat,
        precision: BarkPrecision,
        kernels: &BarkSm120Kernels,
        stream: &Stream,
    ) -> Result<Self, String> {
        match format {
            BarkFormat::SafetensorsPro => {
                Self::load_pro_safetensors(model_dir, cfg, precision, kernels, stream)
            }
            BarkFormat::BarkLevelsPlus => {
                Self::load_plus_bark(model_dir, cfg, precision, kernels, stream)
            }
        }
    }

    fn load_pro_safetensors(
        model_dir: &Path,
        cfg: &BarkAsrConfig,
        precision: BarkPrecision,
        kernels: &BarkSm120Kernels,
        stream: &Stream,
    ) -> Result<Self, String> {
        let ckpt = Checkpoint::open_file(model_dir.join("model.safetensors"))
            .map_err(|e| e.to_string())?;
        let total = std::cell::Cell::new(0usize);

        let get_bf16_buf = |name: &str| -> Result<DeviceBuf, String> {
            let v = ckpt.tensor(name).map_err(|e| e.to_string())?;
            if v.dtype != Dtype::Bf16 {
                return Err(format!("{name}: expected BF16, got {:?}", v.dtype));
            }
            total.set(total.get() + v.data.len());
            upload_bytes(v.data)
        };
        let get_f32_vec = |name: &str| -> Result<Vec<f32>, String> {
            let v = ckpt.tensor(name).map_err(|e| e.to_string())?;
            if v.dtype != Dtype::Bf16 {
                return Err(format!("{name}: expected BF16, got {:?}", v.dtype));
            }
            Ok(v.data
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        };

        let inv_freq_vec = compute_inv_freq(cfg.encoder_config.hidden_size);
        total.set(total.get() + inv_freq_vec.len() * 4);
        let inv_freq = upload_f32(&inv_freq_vec)?;

        let sub_conv3_w = get_bf16_buf("encoder.subsampling.layers.3.weight")?;
        let sub_conv6_w = get_bf16_buf("encoder.subsampling.layers.6.weight")?;
        let sub_linear_w_tfc = {
            let v = ckpt.tensor("encoder.subsampling.linear.weight").map_err(|e| e.to_string())?;
            let perm = permute_linear_w_tcf_to_tfc(v.data)?;
            total.set(total.get() + perm.len());
            upload_bytes(&perm)?
        };
        let to_f16 = |src: &DeviceBuf| -> Result<DeviceBuf, String> {
            let dst = DeviceBuf::alloc(src.len()).map_err(|e| e.to_string())?;
            kernels.bf16_to_fp16(stream, src.ptr(), dst.ptr(), src.len() / 2).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            total.set(total.get() + dst.len());
            Ok(dst)
        };
        let sub_conv3_w_f16 = to_f16(&sub_conv3_w)?;
        let sub_conv6_w_f16 = to_f16(&sub_conv6_w)?;
        let sub_linear_w_tfc_f16 = to_f16(&sub_linear_w_tfc)?;
        let (conv6_mxfp8, linear_mxfp8) = if precision == BarkPrecision::Mxfp8 {
            let (c6, b6) = quant_bf16_to_mxfp8_weight(&sub_conv6_w, 256, 256, kernels, stream)?;
            let (ln, bl) = quant_bf16_to_mxfp8_weight(&sub_linear_w_tfc, cfg.encoder_config.hidden_size, 4096, kernels, stream)?;
            total.set(total.get() + b6 + bl);
            (Some(c6), Some(ln))
        } else {
            (None, None)
        };
        let subsampling = SubsamplingWeights {
            conv0_w: get_bf16_buf("encoder.subsampling.layers.0.weight")?,
            conv0_b: get_bf16_buf("encoder.subsampling.layers.0.bias")?,
            conv2_w: get_bf16_buf("encoder.subsampling.layers.2.weight")?,
            conv2_b: get_bf16_buf("encoder.subsampling.layers.2.bias")?,
            conv3_w: sub_conv3_w,
            conv3_w_f16: sub_conv3_w_f16,
            conv3_b: get_bf16_buf("encoder.subsampling.layers.3.bias")?,
            conv5_w: get_bf16_buf("encoder.subsampling.layers.5.weight")?,
            conv5_b: get_bf16_buf("encoder.subsampling.layers.5.bias")?,
            conv6_w: sub_conv6_w,
            conv6_w_f16: sub_conv6_w_f16,
            conv6_b: get_bf16_buf("encoder.subsampling.layers.6.bias")?,
            linear_w: get_bf16_buf("encoder.subsampling.linear.weight")?,
            linear_w_tfc: sub_linear_w_tfc,
            linear_w_tfc_f16: sub_linear_w_tfc_f16,
            linear_b: get_bf16_buf("encoder.subsampling.linear.bias")?,
            conv6_mxfp8,
            linear_mxfp8,
        };

        let nvfp4_mode = BarkNvfp4Mode::from_env();
        let nvfp4_rht16 = BarkPrecision::nvfp4_rht16();
        let nvfp4_h64 = BarkPrecision::nvfp4_h64();
        let nvfp4_mse = BarkPrecision::nvfp4_mse_opt();
        let nvfp4_skip_ends = BarkPrecision::nvfp4_skip_ends();
        let nvfp4_skip_layers = BarkPrecision::nvfp4_skip_layers();
        let nvfp4_mx_projs = BarkPrecision::nvfp4_mxfp8_projs();
        let n_layers = cfg.encoder_config.num_hidden_layers;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("encoder.layers.{l}");
            let is_end_skip = l < nvfp4_skip_ends || l + nvfp4_skip_ends >= n_layers || nvfp4_skip_layers.contains(&l);
            let load_lin_named = |suffix: &str, proj_key: &str, m: usize, k: usize, is_ffn: bool| -> Result<BarkLinear, String> {
                let name = format!("{p}.{suffix}");
                let v = ckpt.tensor(&name).map_err(|e| e.to_string())?;
                if v.dtype != Dtype::Bf16 {
                    return Err(format!("{name}: expected BF16, got {:?}", v.dtype));
                }
                let buf = upload_bytes(v.data)?;
                let proj_skip = nvfp4_mx_projs.contains(proj_key)
                    || (is_ffn && (nvfp4_mx_projs.contains("ffn") || (proj_key.starts_with("ff1") && nvfp4_mx_projs.contains("ff1")) || (proj_key.starts_with("ff2") && nvfp4_mx_projs.contains("ff2"))))
                    || (proj_key == "qkv" && nvfp4_mx_projs.contains("attn"))
                    || (proj_key == "o_proj" && (nvfp4_mx_projs.contains("o") || nvfp4_mx_projs.contains("attn")))
                    || (proj_key == "rel_k" && (nvfp4_mx_projs.contains("relk") || nvfp4_mx_projs.contains("attn")))
                    || (proj_key == "conv_pw1" && (nvfp4_mx_projs.contains("pw1") || nvfp4_mx_projs.contains("conv")))
                    || (proj_key == "conv_pw2" && (nvfp4_mx_projs.contains("pw2") || nvfp4_mx_projs.contains("conv")));
                let mode_allows = match nvfp4_mode {
                    BarkNvfp4Mode::Full | BarkNvfp4Mode::Smart => !proj_skip,
                    BarkNvfp4Mode::FfnOnly => is_ffn && !proj_skip,
                };
                let use_nvfp4 = precision == BarkPrecision::Nvfp4 && !is_end_skip && mode_allows;
                if use_nvfp4 {
                    let nw = quant_bf16_buf_to_nvfp4(buf, m, k, is_ffn && nvfp4_h64, nvfp4_rht16, nvfp4_mse, kernels, stream)?;
                    total.set(total.get() + nw.vram_bytes());
                    return Ok(BarkLinear::Nvfp4(nw));
                }
                match precision {
                    BarkPrecision::Native => {
                        total.set(total.get() + buf.len());
                        Ok(BarkLinear::Bf16(buf))
                    }
                    BarkPrecision::Mxfp8 | BarkPrecision::Nvfp4 => {
                        let lin = quant_bf16_buf_to_mxfp8(buf, m, k, kernels, stream)?;
                        if let BarkLinear::Mxfp8 { ref q, ref s, ref s_k64, .. } = lin {
                            total.set(total.get() + q.len() + s.len() + s_k64.len());
                        }
                        Ok(lin)
                    }
                }
            };
            let h = cfg.encoder_config.hidden_size;
            let inter = cfg.encoder_config.intermediate_size;
            let bn_g = get_f32_vec(&format!("{p}.conv.norm.weight"))?;
            let bn_b = get_f32_vec(&format!("{p}.conv.norm.bias"))?;
            let bn_m = get_f32_vec(&format!("{p}.conv.norm.running_mean"))?;
            let bn_v = get_f32_vec(&format!("{p}.conv.norm.running_var"))?;
            let (s_vec, b_vec) = fold_batchnorm(&bn_g, &bn_b, &bn_m, &bn_v);
            total.set(total.get() + (s_vec.len() + b_vec.len()) * 4);

            let (q_proj, k_proj, v_proj, qkv_mxfp8, qkv_nvfp4, qkv_l2) = fuse_qkv_mxfp8(
                load_lin_named("self_attn.q_proj.weight", "qkv", h, h, false)?,
                load_lin_named("self_attn.k_proj.weight", "qkv", h, h, false)?,
                load_lin_named("self_attn.v_proj.weight", "qkv", h, h, false)?,
                h,
                kernels,
                stream,
            )?;
            let bias_u = get_bf16_buf(&format!("{p}.self_attn.bias_u"))?;
            let bias_v = get_bf16_buf(&format!("{p}.self_attn.bias_v"))?;
            let bias_u_f16 = DeviceBuf::alloc(bias_u.len()).map_err(|e| e.to_string())?;
            let bias_v_f16 = DeviceBuf::alloc(bias_v.len()).map_err(|e| e.to_string())?;
            kernels.bf16_to_fp16(stream, bias_u.ptr(), bias_u_f16.ptr(), bias_u.len() / 2).map_err(|e| e.to_string())?;
            kernels.bf16_to_fp16(stream, bias_v.ptr(), bias_v_f16.ptr(), bias_v.len() / 2).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;

            layers.push(EncoderLayerWeights {
                norm_ff1_w: get_bf16_buf(&format!("{p}.norm_feed_forward1.weight"))?,
                norm_ff1_b: get_bf16_buf(&format!("{p}.norm_feed_forward1.bias"))?,
                ff1_w1: load_lin_named("feed_forward1.linear1.weight", "ff1_w1", inter, h, true)?,
                ff1_w2: load_lin_named("feed_forward1.linear2.weight", "ff1_w2", h, inter, true)?,
                norm_att_w: get_bf16_buf(&format!("{p}.norm_self_att.weight"))?,
                norm_att_b: get_bf16_buf(&format!("{p}.norm_self_att.bias"))?,
                q_proj,
                k_proj,
                v_proj,
                qkv_mxfp8,
                qkv_nvfp4,
                qkv_l2,
                o_proj: load_lin_named("self_attn.o_proj.weight", "o_proj", h, h, false)?,
                rel_k_proj: load_lin_named("self_attn.relative_k_proj.weight", "rel_k", h, h, false)?,
                bias_u,
                bias_v,
                bias_u_f16,
                bias_v_f16,
                norm_conv_w: get_bf16_buf(&format!("{p}.norm_conv.weight"))?,
                norm_conv_b: get_bf16_buf(&format!("{p}.norm_conv.bias"))?,
                conv_pw1: load_lin_named("conv.pointwise_conv1.weight", "conv_pw1", 2 * h, h, false)?,
                conv_dw: get_bf16_buf(&format!("{p}.conv.depthwise_conv.weight"))?,
                bn_scale: upload_f32(&s_vec)?,
                bn_bias: upload_f32(&b_vec)?,
                conv_pw2: load_lin_named("conv.pointwise_conv2.weight", "conv_pw2", h, h, false)?,
                norm_ff2_w: get_bf16_buf(&format!("{p}.norm_feed_forward2.weight"))?,
                norm_ff2_b: get_bf16_buf(&format!("{p}.norm_feed_forward2.bias"))?,
                ff2_w1: load_lin_named("feed_forward2.linear1.weight", "ff2_w1", inter, h, true)?,
                ff2_w2: load_lin_named("feed_forward2.linear2.weight", "ff2_w2", h, inter, true)?,
                norm_out_w: get_bf16_buf(&format!("{p}.norm_out.weight"))?,
                norm_out_b: get_bf16_buf(&format!("{p}.norm_out.bias"))?,
            });
        }

        let fold_lstm_bias = |a: &str, b: &str| -> Result<DeviceBuf, String> {
            let va = get_f32_vec(a)?;
            let vb = get_f32_vec(b)?;
            let fused: Vec<u16> = va
                .iter()
                .zip(vb.iter())
                .map(|(&x, &y)| f32_to_bf16(x + y))
                .collect();
            total.set(total.get() + fused.len() * 2);
            upload_u16(&fused)
        };

        let emb = get_bf16_buf("decoder.embedding.weight")?;
        let w_ih0 = get_bf16_buf("decoder.lstm.weight_ih_l0")?;
        let w_hh0 = get_bf16_buf("decoder.lstm.weight_hh_l0")?;
        let b0 = fold_lstm_bias("decoder.lstm.bias_ih_l0", "decoder.lstm.bias_hh_l0")?;
        let w_ih1 = get_bf16_buf("decoder.lstm.weight_ih_l1")?;
        let w_hh1 = get_bf16_buf("decoder.lstm.weight_hh_l1")?;
        let b1 = fold_lstm_bias("decoder.lstm.bias_ih_l1", "decoder.lstm.bias_hh_l1")?;
        let dec_proj_w = get_bf16_buf("decoder.decoder_projector.weight")?;
        let dec_proj_b = get_bf16_buf("decoder.decoder_projector.bias")?;
        let enc_proj_w = get_bf16_buf("encoder_projector.weight")?;
        let enc_proj_w_f16 = DeviceBuf::alloc(enc_proj_w.len()).map_err(|e| e.to_string())?;
        kernels.bf16_to_fp16(stream, enc_proj_w.ptr(), enc_proj_w_f16.ptr(), enc_proj_w.len() / 2).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        total.set(total.get() + enc_proj_w_f16.len());
        let enc_proj_b = get_bf16_buf("encoder_projector.bias")?;
        let joint_w = get_bf16_buf("joint.head.weight")?;
        let joint_b = get_bf16_buf("joint.head.bias")?;
        let i8 = if matches!(precision, BarkPrecision::Mxfp8 | BarkPrecision::Nvfp4) {
            let (f, b) = build_quant_decoder(
                &emb, &w_ih0, &w_hh0, &b0, &w_ih1, &w_hh1, &b1,
                &dec_proj_w, &dec_proj_b, &joint_w, &joint_b,
                cfg.decoder_hidden_size, cfg.joint_out_dim(), true, kernels, stream,
            )?;
            total.set(total.get() + b);
            Some(f)
        } else {
            None
        };
        let enc_proj_mxfp8 = if precision == BarkPrecision::Mxfp8 {
            let (mw, mb) = quant_bf16_to_mxfp8_weight(
                &enc_proj_w, cfg.decoder_hidden_size, cfg.encoder_config.hidden_size, kernels, stream,
            )?;
            total.set(total.get() + mb);
            Some(mw)
        } else {
            None
        };
        let decoder = DecoderJointWeights {
            emb, w_ih0, w_hh0, b0, w_ih1, w_hh1, b1,
            dec_proj_w, dec_proj_b, enc_proj_w, enc_proj_w_f16, enc_proj_b, enc_proj_mxfp8, joint_w, joint_b, fp8: None, i8,
        };

        Ok(Self {
            format: BarkFormat::SafetensorsPro,
            precision,
            nvfp4_mode,
            inv_freq,
            subsampling,
            layers,
            decoder,
            total_vram_bytes: total.get(),
        })
    }

    fn load_plus_bark(
        model_dir: &Path,
        cfg: &BarkAsrConfig,
        precision: BarkPrecision,
        kernels: &BarkSm120Kernels,
        stream: &Stream,
    ) -> Result<Self, String> {
        if precision == BarkPrecision::Nvfp4 {
            return Err("BarkPrecision::Nvfp4 is only supported for Underdog-Bark-3.0-Pro checkpoints".into());
        }
        let archive = BarkArchive::open(&model_dir.join("model.bark"))?;
        let n_entries = archive.header.index.len();
        let n_workers = 8usize.min(n_entries.max(1));

        // Parallel lossless rANS + XZ decoding across all 723 tensors.
        let mut decoded_vec: Vec<(String, DecodedTensor)> = Vec::with_capacity(n_entries);
        let chunk_size = n_entries.div_ceil(n_workers);
        let results: Vec<Result<Vec<(String, DecodedTensor)>, String>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for w in 0..n_workers {
                let start = w * chunk_size;
                let end = (start + chunk_size).min(n_entries);
                let arch_ref = &archive;
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(end.saturating_sub(start));
                    for idx in start..end {
                        let e = &arch_ref.header.index[idx];
                        if e.n.ends_with("num_batches_tracked") {
                            continue;
                        }
                        let t = arch_ref.decode_entry(idx)?;
                        local.push((e.n.clone(), t));
                    }
                    Ok(local)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in results {
            decoded_vec.extend(r?);
        }
        let mut map: HashMap<String, DecodedTensor> = decoded_vec.into_iter().collect();
        let total = std::cell::Cell::new(0usize);

        let take_f32 = |map: &mut HashMap<String, DecodedTensor>, name: &str| -> Result<Vec<f32>, String> {
            match map.remove(name).ok_or_else(|| format!("missing tensor {name}"))? {
                DecodedTensor::F32(v) => Ok(v),
                _ => Err(format!("{name}: expected F32 tensor")),
            }
        };
        let take_bf16_buf = |map: &mut HashMap<String, DecodedTensor>, name: &str| -> Result<DeviceBuf, String> {
            let v = take_f32(map, name)?;
            let bf: Vec<u16> = v.into_iter().map(f32_to_bf16).collect();
            total.set(total.get() + bf.len() * 2);
            upload_u16(&bf)
        };

        let inv_freq_vec = compute_inv_freq(cfg.encoder_config.hidden_size);
        total.set(total.get() + inv_freq_vec.len() * 4);
        let inv_freq = upload_f32(&inv_freq_vec)?;

        let (sub_lin_w, sub_lin_w_tfc) = {
            let name = "encoder.subsampling.linear.weight";
            let raw = match map.remove(name).ok_or_else(|| format!("missing tensor {name}"))? {
                DecodedTensor::F32(v) => {
                    let mut b = Vec::with_capacity(v.len() * 2);
                    for x in v {
                        b.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
                    }
                    b
                }
                other => return Err(format!("{name}: expected F32, got {other:?}")),
            };
            let perm = permute_linear_w_tcf_to_tfc(&raw)?;
            total.set(total.get() + raw.len() + perm.len());
            (upload_bytes(&raw)?, upload_bytes(&perm)?)
        };
        let sub_conv3_w = take_bf16_buf(&mut map, "encoder.subsampling.layers.3.weight")?;
        let sub_conv6_w = take_bf16_buf(&mut map, "encoder.subsampling.layers.6.weight")?;
        let to_f16 = |src: &DeviceBuf| -> Result<DeviceBuf, String> {
            let dst = DeviceBuf::alloc(src.len()).map_err(|e| e.to_string())?;
            kernels.bf16_to_fp16(stream, src.ptr(), dst.ptr(), src.len() / 2).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            total.set(total.get() + dst.len());
            Ok(dst)
        };
        let sub_conv3_w_f16 = to_f16(&sub_conv3_w)?;
        let sub_conv6_w_f16 = to_f16(&sub_conv6_w)?;
        let sub_lin_w_tfc_f16 = to_f16(&sub_lin_w_tfc)?;
        let (conv6_mxfp8, linear_mxfp8) = if precision == BarkPrecision::Mxfp8 {
            let (c6, b6) = quant_bf16_to_mxfp8_weight(&sub_conv6_w, 256, 256, kernels, stream)?;
            let (ln, bl) = quant_bf16_to_mxfp8_weight(&sub_lin_w_tfc, cfg.encoder_config.hidden_size, 4096, kernels, stream)?;
            total.set(total.get() + b6 + bl);
            (Some(c6), Some(ln))
        } else {
            (None, None)
        };
        let subsampling = SubsamplingWeights {
            conv0_w: take_bf16_buf(&mut map, "encoder.subsampling.layers.0.weight")?,
            conv0_b: take_bf16_buf(&mut map, "encoder.subsampling.layers.0.bias")?,
            conv2_w: take_bf16_buf(&mut map, "encoder.subsampling.layers.2.weight")?,
            conv2_b: take_bf16_buf(&mut map, "encoder.subsampling.layers.2.bias")?,
            conv3_w: sub_conv3_w,
            conv3_w_f16: sub_conv3_w_f16,
            conv3_b: take_bf16_buf(&mut map, "encoder.subsampling.layers.3.bias")?,
            conv5_w: take_bf16_buf(&mut map, "encoder.subsampling.layers.5.weight")?,
            conv5_b: take_bf16_buf(&mut map, "encoder.subsampling.layers.5.bias")?,
            conv6_w: sub_conv6_w,
            conv6_w_f16: sub_conv6_w_f16,
            conv6_b: take_bf16_buf(&mut map, "encoder.subsampling.layers.6.bias")?,
            linear_w: sub_lin_w,
            linear_w_tfc: sub_lin_w_tfc,
            linear_w_tfc_f16: sub_lin_w_tfc_f16,
            linear_b: take_bf16_buf(&mut map, "encoder.subsampling.linear.bias")?,
            conv6_mxfp8,
            linear_mxfp8,
        };

        let mut layers = Vec::with_capacity(cfg.encoder_config.num_hidden_layers);
        for l in 0..cfg.encoder_config.num_hidden_layers {
            let p = format!("encoder.layers.{l}");
            let take_lin = |map: &mut HashMap<String, DecodedTensor>, suffix: &str| -> Result<BarkLinear, String> {
                let name = format!("{p}.{suffix}");
                match map.remove(&name).ok_or_else(|| format!("missing tensor {name}"))? {
                    DecodedTensor::Levels2(l2) => match precision {
                        BarkPrecision::Native => {
                            let lut8_fp16 = l2.build_fp16_lut8();
                            let lut8_bf16_old = if std::env::var_os("BARK_KEEP_OLD_LEVELS2").is_some() {
                                Some(l2.build_bf16_lut8())
                            } else {
                                None
                            };
                            let (lin, vram) = build_levels2_linear(
                                &l2.packed_codes,
                                &lut8_fp16,
                                lut8_bf16_old.as_deref(),
                                l2.rows,
                                l2.cols,
                                kernels,
                                stream,
                            )?;
                            total.set(total.get() + vram);
                            Ok(lin)
                        }
                        BarkPrecision::Mxfp8 => {
                            let bf = l2.to_bf16_vec();
                            let buf = upload_u16(&bf)?;
                            let lin = quant_bf16_buf_to_mxfp8(buf, l2.rows, l2.cols, kernels, stream)?;
                            if let BarkLinear::Mxfp8 { ref q, ref s, .. } = lin {
                                total.set(total.get() + q.len() + s.len());
                            }
                            Ok(lin)
                        }
                        BarkPrecision::Nvfp4 => unreachable!(),
                    },
                    DecodedTensor::F32(v) => {
                        let bf: Vec<u16> = v.into_iter().map(f32_to_bf16).collect();
                        let buf = upload_u16(&bf)?;
                        total.set(total.get() + buf.len());
                        Ok(BarkLinear::Bf16(buf))
                    }
                    _ => Err(format!("{name}: unexpected tensor kind")),
                }
            };

            let bn_g = take_f32(&mut map, &format!("{p}.conv.norm.weight"))?;
            let bn_b = take_f32(&mut map, &format!("{p}.conv.norm.bias"))?;
            let bn_m = take_f32(&mut map, &format!("{p}.conv.norm.running_mean"))?;
            let bn_v = take_f32(&mut map, &format!("{p}.conv.norm.running_var"))?;
            let (s_vec, b_vec) = fold_batchnorm(&bn_g, &bn_b, &bn_m, &bn_v);
            total.set(total.get() + (s_vec.len() + b_vec.len()) * 4);

            let (q_proj, k_proj, v_proj, qkv_mxfp8, qkv_nvfp4, qkv_l2) = fuse_qkv_mxfp8(
                take_lin(&mut map, "self_attn.q_proj.weight")?,
                take_lin(&mut map, "self_attn.k_proj.weight")?,
                take_lin(&mut map, "self_attn.v_proj.weight")?,
                cfg.encoder_config.hidden_size,
                kernels,
                stream,
            )?;
            if let Some(ref ql2) = qkv_l2 {
                total.set(total.get() + ql2.w_k64.len() + ql2.lut_prmt4.len());
            }
            let bias_u = take_bf16_buf(&mut map, &format!("{p}.self_attn.bias_u"))?;
            let bias_v = take_bf16_buf(&mut map, &format!("{p}.self_attn.bias_v"))?;
            let bias_u_f16 = DeviceBuf::alloc(bias_u.len()).map_err(|e| e.to_string())?;
            let bias_v_f16 = DeviceBuf::alloc(bias_v.len()).map_err(|e| e.to_string())?;
            kernels.bf16_to_fp16(stream, bias_u.ptr(), bias_u_f16.ptr(), bias_u.len() / 2).map_err(|e| e.to_string())?;
            kernels.bf16_to_fp16(stream, bias_v.ptr(), bias_v_f16.ptr(), bias_v.len() / 2).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;

            layers.push(EncoderLayerWeights {
                norm_ff1_w: take_bf16_buf(&mut map, &format!("{p}.norm_feed_forward1.weight"))?,
                norm_ff1_b: take_bf16_buf(&mut map, &format!("{p}.norm_feed_forward1.bias"))?,
                ff1_w1: take_lin(&mut map, "feed_forward1.linear1.weight")?,
                ff1_w2: take_lin(&mut map, "feed_forward1.linear2.weight")?,
                norm_att_w: take_bf16_buf(&mut map, &format!("{p}.norm_self_att.weight"))?,
                norm_att_b: take_bf16_buf(&mut map, &format!("{p}.norm_self_att.bias"))?,
                q_proj,
                k_proj,
                v_proj,
                qkv_mxfp8,
                qkv_nvfp4,
                qkv_l2,
                o_proj: take_lin(&mut map, "self_attn.o_proj.weight")?,
                rel_k_proj: take_lin(&mut map, "self_attn.relative_k_proj.weight")?,
                bias_u,
                bias_v,
                bias_u_f16,
                bias_v_f16,
                norm_conv_w: take_bf16_buf(&mut map, &format!("{p}.norm_conv.weight"))?,
                norm_conv_b: take_bf16_buf(&mut map, &format!("{p}.norm_conv.bias"))?,
                conv_pw1: take_lin(&mut map, "conv.pointwise_conv1.weight")?,
                conv_dw: take_bf16_buf(&mut map, &format!("{p}.conv.depthwise_conv.weight"))?,
                bn_scale: upload_f32(&s_vec)?,
                bn_bias: upload_f32(&b_vec)?,
                conv_pw2: take_lin(&mut map, "conv.pointwise_conv2.weight")?,
                norm_ff2_w: take_bf16_buf(&mut map, &format!("{p}.norm_feed_forward2.weight"))?,
                norm_ff2_b: take_bf16_buf(&mut map, &format!("{p}.norm_feed_forward2.bias"))?,
                ff2_w1: take_lin(&mut map, "feed_forward2.linear1.weight")?,
                ff2_w2: take_lin(&mut map, "feed_forward2.linear2.weight")?,
                norm_out_w: take_bf16_buf(&mut map, &format!("{p}.norm_out.weight"))?,
                norm_out_b: take_bf16_buf(&mut map, &format!("{p}.norm_out.bias"))?,
            });
        }

        let fold_lstm_bias = |map: &mut HashMap<String, DecodedTensor>, a: &str, b: &str| -> Result<DeviceBuf, String> {
            let va = take_f32(map, a)?;
            let vb = take_f32(map, b)?;
            let fused: Vec<u16> = va
                .iter()
                .zip(vb.iter())
                .map(|(&x, &y)| f32_to_bf16(x + y))
                .collect();
            total.set(total.get() + fused.len() * 2);
            upload_u16(&fused)
        };

        let emb = take_bf16_buf(&mut map, "decoder.embedding.weight")?;
        let w_ih0 = take_bf16_buf(&mut map, "decoder.lstm.weight_ih_l0")?;
        let w_hh0 = take_bf16_buf(&mut map, "decoder.lstm.weight_hh_l0")?;
        let b0 = fold_lstm_bias(&mut map, "decoder.lstm.bias_ih_l0", "decoder.lstm.bias_hh_l0")?;
        let w_ih1 = take_bf16_buf(&mut map, "decoder.lstm.weight_ih_l1")?;
        let w_hh1 = take_bf16_buf(&mut map, "decoder.lstm.weight_hh_l1")?;
        let b1 = fold_lstm_bias(&mut map, "decoder.lstm.bias_ih_l1", "decoder.lstm.bias_hh_l1")?;
        let dec_proj_w = take_bf16_buf(&mut map, "decoder.decoder_projector.weight")?;
        let dec_proj_b = take_bf16_buf(&mut map, "decoder.decoder_projector.bias")?;
        let enc_proj_w = take_bf16_buf(&mut map, "encoder_projector.weight")?;
        let enc_proj_w_f16 = DeviceBuf::alloc(enc_proj_w.len()).map_err(|e| e.to_string())?;
        kernels.bf16_to_fp16(stream, enc_proj_w.ptr(), enc_proj_w_f16.ptr(), enc_proj_w.len() / 2).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        total.set(total.get() + enc_proj_w_f16.len());
        let enc_proj_b = take_bf16_buf(&mut map, "encoder_projector.bias")?;
        let joint_w = take_bf16_buf(&mut map, "joint.head.weight")?;
        let joint_b = take_bf16_buf(&mut map, "joint.head.bias")?;
        // Plus decoder originates as 6-bit integers -> per-row INT8 __dp4a is lossless & fits in L2!
        let (qdec, b) = build_quant_decoder(
            &emb, &w_ih0, &w_hh0, &b0, &w_ih1, &w_hh1, &b1,
            &dec_proj_w, &dec_proj_b, &joint_w, &joint_b,
            cfg.decoder_hidden_size, cfg.joint_out_dim(), true, kernels, stream,
        )?;
        total.set(total.get() + b);
        let enc_proj_mxfp8 = if precision == BarkPrecision::Mxfp8 {
            let (mw, mb) = quant_bf16_to_mxfp8_weight(
                &enc_proj_w, cfg.decoder_hidden_size, cfg.encoder_config.hidden_size, kernels, stream,
            )?;
            total.set(total.get() + mb);
            Some(mw)
        } else {
            None
        };
        let decoder = DecoderJointWeights {
            emb, w_ih0, w_hh0, b0, w_ih1, w_hh1, b1,
            dec_proj_w, dec_proj_b, enc_proj_w, enc_proj_w_f16, enc_proj_b, enc_proj_mxfp8, joint_w, joint_b,
            fp8: None,
            i8: Some(qdec),
        };

        Ok(Self {
            format: BarkFormat::BarkLevelsPlus,
            precision,
            nvfp4_mode: BarkNvfp4Mode::Full,
            inv_freq,
            subsampling,
            layers,
            decoder,
            total_vram_bytes: total.get(),
        })
    }
}
