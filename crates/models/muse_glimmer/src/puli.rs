//! Loyal-Puli-30B (`glimmer-ternary-v2`) 100%-VRAM direct-ternary `sm_120a` backend.
//!
//! Layout (`5-way transposed 320-weight = 64-byte blocks`, `+0.98%` padding overhead):
//! - `q_pack`: `[N, K_pad / 320, 64]` uint8 (`byte j` packs trits `[j, j+64, j+128, j+192, j+256]` in base-3)
//! - `g_pack`: `[N, K_pad / 64]` uint8 (4 x 2-bit gain indices into `{0.62, 0.86, 1.12, 1.48}`)
//! - `s_pack`: `[N, s_stride]` uint8 (`exp2((s - 128) / 24)` per 128 weights)
//! - `r_pack`: `[N]` F16 per-row reference multiplier
//!
//! Total VRAM (52 layers + `head.st`): `6,478,484,480 B` (`6.034 GiB`).
//! Host RAM (`embedding.st` 3-bit): `546,351,448 B` (`0.509 GiB`, `0` VRAM).
//! Paired with `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.742 GiB`): `7.775 GiB` total -> ZERO PCIe streaming!

use crate::config::MuseConfig;
use nemochonk_cuda::{
    encode_tensor_map_2d_u8, CUtensorMap, DeviceBuf, Function, GraphExec, Module, PinnedBuf,
    Stream, CU_TENSOR_MAP_SWIZZLE_64B,
};
use nemochonk_kernels::{EResult, KernelArgs};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::{ModelError, Result};
use std::collections::HashMap;
use std::path::Path;

pub const PULI_TERNARY_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/puli_ternary_sm120.cubin"));

/// 10 stages x (4096 A + 4096 W + 512 SA + 512 SW + 512 S128) = 97,280 bytes dynamic SMEM.
/// Static SMEM (`s_lut` + barriers) = 3,072 bytes => total 100,352 <= 101,376 bytes (99 KiB).
/// 5 stages x (8192 A + 8192 W + 1024 SA + 1024 SW) = 92,160 bytes dynamic SMEM (540 TF TMA!).
const PULI_TMA_SMEM_5: u32 = 5 * (8192 + 8192 + 1024 + 1024);

/// Default fallback path for the compatible Z-Lab DFlash2 assistant checkpoint (NVFP4).
pub const DEFAULT_PULI_DFLASH2_DIR: &str = "/home/ilyaas/models/Muse-Glimmer-30B-DFlash2-NVFP4";

/// L2-hot N-chunk sizes for two-phase OMMA.SF prefill (keeps W_fp4 <= 21 MiB inside 48 MiB L2!).
const PULI_N_CHUNK_SMALL_K: usize = 4096;
const PULI_N_CHUNK_LARGE_K: usize = 2048;

pub const PULI_GAIN_LUT: [f32; 4] = [0.62, 0.86, 1.12, 1.48];
const INV_SQRT_512: f32 = 0.044_194_174;

#[inline]
pub const fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// Detect whether `dir` contains a `LoyalAI/Loyal-Puli-30B` (`glimmer-ternary-v2`) checkpoint.
pub fn is_loyal_puli_dir(dir: impl AsRef<Path>) -> bool {
    let d = dir.as_ref();
    d.join("pack.json").is_file()
        && d.join("layer-00.st").is_file()
        && d.join("scales.st").is_file()
        && d.join("head.st").is_file()
        && d.join("embedding.st").is_file()
}

/// Exact IEEE-754 half-precision (`f16`) -> `f32` conversion (no libm dependency).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) & 1) as u32;
    let e = ((bits >> 10) & 0x1f) as i32;
    let m = (bits & 0x03ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s << 31);
        }
        let mut mant = m;
        let mut exp = -14i32;
        while (mant & 0x0400) == 0 {
            mant <<= 1;
            exp -= 1;
        }
        mant &= 0x03ff;
        let out_e = (exp + 127) as u32;
        f32::from_bits((s << 31) | (out_e << 23) | (mant << 13))
    } else if e == 31 {
        let out_m = if m != 0 { (m << 13) | 0x0040_0000 } else { 0 };
        f32::from_bits((s << 31) | 0x7f80_0000 | out_m)
    } else {
        let out_e = (e - 15 + 127) as u32;
        f32::from_bits((s << 31) | (out_e << 23) | (m << 13))
    }
}

#[inline]
pub fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Exact in-place 512-point Fast Walsh-Hadamard Transform scaled by `1 / sqrt(512)`.
pub fn fwht512_inplace(x: &mut [f32]) {
    debug_assert!(x.len().is_multiple_of(512));
    for blk in x.chunks_exact_mut(512) {
        let mut h = 1usize;
        while h < 512 {
            let step = h << 1;
            let mut i = 0usize;
            while i < 512 {
                for j in 0..h {
                    let a = blk[i + j];
                    let b = blk[i + j + h];
                    blk[i + j] = a + b;
                    blk[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= INV_SQRT_512;
        }
    }
}

/// Host-side packed 5-way transposed `320`-weight ternary matrix.
pub struct PackedTernaryHost {
    pub q_pack: Vec<u8>,
    pub g_pack: Vec<u8>,
    pub s_pack: Vec<u8>,
    pub r_pack: Vec<u8>,
    pub n: usize,
    pub k: usize,
    pub k_pad: usize,
    pub s_stride: usize,
}

/// Decode flat base-3 `raw_q` bytes and repack into 5-way transposed `320`-weight (`64`-byte) blocks.
///
/// Exact bijection with `codec.py`'s `packT` / `unpackT`:
/// - `raw_q` packs `n * k` trits `y = trit + 1 in {0, 1, 2}` row-major flat, 5 per byte (`1,3,9,27,81`).
/// - Output `q_pack[row, blk, j]` packs `[k0+j, k0+64+j, k0+128+j, k0+192+j, k0+256+j]`, zero-padded
///   (`y = 1`, i.e., `trit = 0`) for `col >= k`.
pub fn pack_ternary_5way_320(
    raw_q: &[u8],
    raw_g: &[u8],
    raw_s: &[u8],
    raw_r: &[u8],
    n: usize,
    k: usize,
) -> Result<PackedTernaryHost> {
    let expected_q = (n * k).div_ceil(5);
    let g_in_str = k / 64;
    let s_in_str = k / 128;
    if raw_q.len() != expected_q
        || raw_g.len() != n * g_in_str
        || raw_s.len() != n * s_in_str
        || raw_r.len() != n * 2
    {
        return Err(ModelError::Invalid(format!(
            "ternary tensor shape mismatch for [{n}, {k}]: q={} (exp {expected_q}), g={}, s={}, r={}",
            raw_q.len(),
            raw_g.len(),
            raw_s.len(),
            raw_r.len()
        )));
    }

    let k_pad = align_up(k, 320);
    let num_blks = k_pad / 320;
    let g_out_str = k_pad / 64;
    let s_out_str = k_pad.div_ceil(128);
    let row_q_bytes = num_blks * 64;

    let mut q_pack = vec![0u8; n * row_q_bytes];
    let mut g_pack = vec![0u8; n * g_out_str];
    let mut s_pack = vec![128u8; n * s_out_str];
    let r_pack = raw_r.to_vec();

    // Decode lookup table: byte (0..242) -> 5 base-3 digits y in {0, 1, 2}
    let mut d_lut = [[1u8; 5]; 256];
    for (b, row_lut) in d_lut.iter_mut().enumerate().take(243) {
        let mut q = b;
        for slot in row_lut.iter_mut() {
            *slot = (q % 3) as u8;
            q /= 3;
        }
    }

    // Parallelize across up to 16 threads so loading 52 layers takes < 1 s.
    let n_threads = if n >= 256 { 16usize.min(n / 64).max(1) } else { 1 };
    let chunk_rows = n.div_ceil(n_threads);

    std::thread::scope(|sc| {
        let mut q_rem = q_pack.as_mut_slice();
        let mut g_rem = g_pack.as_mut_slice();
        let mut s_rem = s_pack.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n {
            let take = chunk_rows.min(n - r0);
            let (q_dst, q_rest) = q_rem.split_at_mut(take * row_q_bytes);
            let (g_dst, g_rest) = g_rem.split_at_mut(take * g_out_str);
            let (s_dst, s_rest) = s_rem.split_at_mut(take * s_out_str);
            q_rem = q_rest;
            g_rem = g_rest;
            s_rem = s_rest;
            let lut = &d_lut;
            sc.spawn(move || {
                let mut row_y = vec![1u8; k_pad];
                for lr in 0..take {
                    let row = r0 + lr;
                    let elem_start = row * k;
                    // Fill row_y[0..k] directly from flat base-3 byte stream
                    let mut c = 0usize;
                    while c < k {
                        let gi = elem_start + c;
                        let bi = gi / 5;
                        let pi = gi % 5;
                        let digits = &lut[raw_q[bi] as usize];
                        if pi == 0 && c + 5 <= k {
                            row_y[c..c + 5].copy_from_slice(digits);
                            c += 5;
                        } else {
                            let avail = (5 - pi).min(k - c);
                            row_y[c..c + avail].copy_from_slice(&digits[pi..pi + avail]);
                            c += avail;
                        }
                    }
                    for v in &mut row_y[k..k_pad] {
                        *v = 1;
                    }
                    // Transpose into 5-way 64-byte blocks: byte j packs [j, j+64, j+128, j+192, j+256]
                    let rq = &mut q_dst[lr * row_q_bytes..(lr + 1) * row_q_bytes];
                    for blk in 0..num_blks {
                        let k0 = blk * 320;
                        let bdst = &mut rq[blk * 64..(blk + 1) * 64];
                        for j in 0..64 {
                            let y0 = row_y[k0 + j];
                            let y1 = row_y[k0 + 64 + j];
                            let y2 = row_y[k0 + 128 + j];
                            let y3 = row_y[k0 + 192 + j];
                            let y4 = row_y[k0 + 256 + j];
                            bdst[j] = y0 + 3 * y1 + 9 * y2 + 27 * y3 + 81 * y4;
                        }
                    }
                    g_dst[lr * g_out_str..lr * g_out_str + g_in_str]
                        .copy_from_slice(&raw_g[row * g_in_str..(row + 1) * g_in_str]);
                    s_dst[lr * s_out_str..lr * s_out_str + s_in_str]
                        .copy_from_slice(&raw_s[row * s_in_str..(row + 1) * s_in_str]);
                }
            });
            r0 += take;
        }
    });

    Ok(PackedTernaryHost {
        q_pack,
        g_pack,
        s_pack,
        r_pack,
        n,
        k,
        k_pad,
        s_stride: s_out_str,
    })
}

/// Pure-CPU decoder for a single element `(row, col)` of a `PackedTernaryHost`
/// (exact mirror of the CUDA kernels & `codec.py`).
pub fn decode_ternary_5way_elem(m: &PackedTernaryHost, row: usize, col: usize) -> f32 {
    let num_blks = m.k_pad / 320;
    let blk = col / 320;
    let rem = col - blk * 320;
    let p = rem / 64;
    let j = rem - p * 64;
    let mut b = m.q_pack[(row * num_blks + blk) * 64 + j] as u32;
    for _ in 0..p {
        b = (b * 171) >> 9;
    }
    let q_next = (b * 171) >> 9;
    let trit = (b - q_next * 3) as i32 - 1;
    let g_stride = m.k_pad / 64;
    let gb = m.g_pack[row * g_stride + col / 64];
    let gi = ((gb >> (((col / 16) % 4) * 2)) & 3) as usize;
    let sb = m.s_pack[row * m.s_stride + col / 128];
    let sc = 2.0f32.powf((sb as f32 - 128.0) / 24.0);
    let r_bits = u16::from_le_bytes([m.r_pack[row * 2], m.r_pack[row * 2 + 1]]);
    let ref_sc = f16_to_f32(r_bits);
    (trit as f32) * PULI_GAIN_LUT[gi] * sc * ref_sc
}

/// Decode `ids` from Puli's host-RAM 3-bit `embedding.st` (`unpack3 - 3.5 * s_f16`,
/// `rot() * d_f16`), with optional unweighted RMSNorm (`eps = 1e-5` for target, `false` for DFlash2).
#[allow(clippy::too_many_arguments)]
pub fn embed_rows_puli_cpu_bf16(
    ids: &[u32],
    emb_q: &[u8],
    emb_s: &[u8],
    emb_d: &[u8],
    dim: usize,
    normalize: bool,
    eps: f32,
    out_bf16: &mut [u16],
) {
    let row_q = (dim / 8) * 3; // 2496 for dim=6656
    let row_s_groups = dim / 64; // 104 for dim=6656
    let row_s = row_s_groups * 2;
    let d_f32: Vec<f32> = (0..dim)
        .map(|i| f16_to_f32(u16::from_le_bytes([emb_d[2 * i], emb_d[2 * i + 1]])))
        .collect();

    let decode_slice = |slice_ids: &[u32], dst_slice: &mut [u16]| {
        let mut buf = vec![0.0f32; dim];
        for (ri, &tok_id) in slice_ids.iter().enumerate() {
            let tid = tok_id as usize;
            let rq = &emb_q[tid * row_q..(tid + 1) * row_q];
            let rs = &emb_s[tid * row_s..(tid + 1) * row_s];
            for t in 0..(dim / 8) {
                let y = (rq[3 * t] as u32)
                    | ((rq[3 * t + 1] as u32) << 8)
                    | ((rq[3 * t + 2] as u32) << 16);
                let g = (t * 8) / 64;
                let sc = f16_to_f32(u16::from_le_bytes([rs[2 * g], rs[2 * g + 1]]));
                for j in 0..8 {
                    let a = ((y >> (3 * j)) & 7) as f32;
                    buf[t * 8 + j] = (a - 3.5) * sc;
                }
            }
            fwht512_inplace(&mut buf);
            let mut sq = 0.0f64;
            for (v, &d) in buf.iter_mut().zip(d_f32.iter()) {
                let bf = f32_to_bf16_rn(*v * d);
                let vf = f32::from_bits((bf as u32) << 16);
                *v = vf;
                if normalize {
                    sq += (vf as f64) * (vf as f64);
                }
            }
            let inv = if normalize {
                (1.0 / ((sq / dim as f64) + eps as f64).sqrt()) as f32
            } else {
                1.0
            };
            let dst = &mut dst_slice[ri * dim..(ri + 1) * dim];
            for (o, &v) in dst.iter_mut().zip(buf.iter()) {
                *o = f32_to_bf16_rn(v * inv);
            }
        }
    };

    if ids.len() >= 128 {
        let n_threads = 16usize.min(ids.len() / 64).max(2);
        let chunk = ids.len().div_ceil(n_threads);
        std::thread::scope(|sc| {
            let mut rem = out_bf16;
            for id_chunk in ids.chunks(chunk) {
                let (dst, rest) = rem.split_at_mut(id_chunk.len() * dim);
                rem = rest;
                sc.spawn(move || decode_slice(id_chunk, dst));
            }
        });
    } else {
        decode_slice(ids, out_bf16);
    }
}

/// Bindings for all zero-spill `puli_ternary_sm120.cubin` kernels.
pub struct PuliKernels {
    _module: Module,
    fwht512_batch: Function,
    fwht512: Function,
    fwht512_qkvg_i8: Function,
    fwht512_gu_i8: Function,
    fwht512_i8: Function,
    swiglu_sep_fwht512_i8: Function,
    swiglu_fwht512: Function,
    swiglu_sep_fwht512: Function,
    ternary_gemv_m1: Function,
    ternary_gemv_m1_4: Function,
    ternary_swiglu_m1: Function,
    ternary_swiglu_m1_4: Function,
    ternary_bf16_mma_verify: Function,
    quant_x_i8_g64: Function,
    ternary_gemv_m1_dp4a_g8: Function,
    ternary_swiglu_m1_dp4a_g8: Function,
    ternary_imma_g8_sk4: Function,
    fwht512_a4_tma: Function,
    swiglu_sep_fwht512_a4_tma: Function,
    reduce_sk4_bf16: Function,
    unpack_ternary_tma_fp4: Function,
    nvfp4_tma_gemm: Function,
    q4_gemv_m1: Function,
    q4_linear: Function,
    q4_gemm_bf16_mma: Function,
    q4_gemm_m16_n8_sk8: Function,
    q4_gemm_m64_n64_cp: Function,
    i8_linear: Function,
    i8_gemm_bf16_mma: Function,
    i8_gemm_m16_n8_sk8: Function,
    qk_prep_kv_store_graph: Function,
    gqa_split_graph: Function,
    gqa_merge_gate_discard: Function,
}

impl PuliKernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(PULI_TERNARY_SM120_CUBIN)?;
        let nvfp4_tma_gemm = module.function("puli_nvfp4_tma_gemm_kernel")?;
        nvfp4_tma_gemm.set_max_dynamic_shared(PULI_TMA_SMEM_5 as i32)?;
        Ok(PuliKernels {
            fwht512_batch: module.function("puli_fwht512_batch_bf16_kernel")?,
            fwht512: module.function("puli_fwht512_bf16_kernel")?,
            fwht512_qkvg_i8: module.function("puli_fwht512_qkvg_i8_kernel")?,
            fwht512_gu_i8: module.function("puli_fwht512_gu_i8_kernel")?,
            fwht512_i8: module.function("puli_fwht512_i8_kernel")?,
            swiglu_sep_fwht512_i8: module.function("puli_swiglu_sep_fwht512_i8_kernel")?,
            swiglu_fwht512: module.function("puli_swiglu_fwht512_bf16_kernel")?,
            swiglu_sep_fwht512: module.function("puli_swiglu_sep_fwht512_bf16_kernel")?,
            ternary_gemv_m1: module.function("puli_ternary_gemv_m1_kernel")?,
            ternary_gemv_m1_4: module.function("puli_ternary_gemv_m1_4_kernel")?,
            ternary_swiglu_m1: module.function("puli_ternary_swiglu_m1_kernel")?,
            ternary_swiglu_m1_4: module.function("puli_ternary_swiglu_m1_4_kernel")?,
            ternary_bf16_mma_verify: module.function("puli_ternary_bf16_mma_verify_kernel")?,
            quant_x_i8_g64: module.function("puli_quant_x_i8_g64_kernel")?,
            ternary_gemv_m1_dp4a_g8: module.function("puli_ternary_gemv_m1_dp4a_g8_kernel")?,
            ternary_swiglu_m1_dp4a_g8: module.function("puli_ternary_swiglu_m1_dp4a_g8_kernel")?,
            ternary_imma_g8_sk4: module.function("puli_ternary_imma_g8_sk4_kernel")?,
            fwht512_a4_tma: module.function("puli_fwht512_a4_tma_kernel")?,
            swiglu_sep_fwht512_a4_tma: module.function("puli_swiglu_sep_fwht512_a4_tma_kernel")?,
            reduce_sk4_bf16: module.function("puli_reduce_sk4_bf16_kernel")?,
            unpack_ternary_tma_fp4: module.function("puli_unpack_ternary_to_tma_fp4_kernel")?,
            nvfp4_tma_gemm,
            q4_gemv_m1: module.function("puli_q4_gemv_m1_kernel")?,
            q4_linear: module.function("puli_q4_linear_kernel")?,
            q4_gemm_bf16_mma: module.function("puli_q4_gemm_bf16_mma_kernel")?,
            q4_gemm_m16_n8_sk8: module.function("puli_q4_gemm_m16_n8_sk8_kernel")?,
            q4_gemm_m64_n64_cp: module.function("puli_q4_gemm_m64_n64_cp_kernel")?,
            i8_linear: module.function("puli_i8_linear_kernel")?,
            i8_gemm_bf16_mma: module.function("puli_i8_gemm_bf16_mma_kernel")?,
            i8_gemm_m16_n8_sk8: module.function("puli_i8_gemm_m16_n8_sk8_kernel")?,
            qk_prep_kv_store_graph: module.function("puli_qk_prep_kv_store_graph_kernel")?,
            gqa_split_graph: module.function("puli_gqa_split_graph_kernel")?,
            gqa_merge_gate_discard: module.function("puli_gqa_merge_gate_discard_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht512_batch(
        &self,
        stream: &Stream,
        x: u64,
        d: [u64; 4],
        o: [u64; 4],
        m: usize,
        k: usize,
        n_mats: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(d[0])
            .p(d[1])
            .p(d[2])
            .p(d[3])
            .p(o[0])
            .p(o[1])
            .p(o[2])
            .p(o[3])
            .i(m as i32)
            .i(k as i32)
            .i(n_mats as i32)
            .i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, n_mats as u32, 1);
        if use_pdl {
            args.launch_pdl(&self.fwht512_batch, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.fwht512_batch, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht512(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        out: u64,
        m: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(d_f16)
            .p(out)
            .i(m as i32)
            .i(k as i32)
            .i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.fwht512, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.fwht512, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_fwht512(
        &self,
        stream: &Stream,
        gate_up: u64,
        d_f16: u64,
        out: u64,
        m: usize,
        f_dim: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(gate_up)
            .p(d_f16)
            .p(out)
            .i(m as i32)
            .i(f_dim as i32)
            .i(i32::from(use_pdl));
        let grid = ((m * (f_dim / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.swiglu_fwht512, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.swiglu_fwht512, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_sep_fwht512(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        d_f16: u64,
        out: u64,
        m: usize,
        f_dim: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(gate)
            .p(up)
            .p(d_f16)
            .p(out)
            .i(m as i32)
            .i(f_dim as i32)
            .i(i32::from(use_pdl));
        let grid = ((m * (f_dim / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.swiglu_sep_fwht512, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.swiglu_sep_fwht512, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_x_i8_g64(
        &self,
        stream: &Stream,
        x: u64,
        xi: u64,
        xs: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(xi)
            .p(xs)
            .i(m as i32)
            .i(k as i32)
            .i(k_pad as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(k_pad / 64, 4), m as u32, 1);
        if use_pdl {
            args.launch_pdl(&self.quant_x_i8_g64, grid, (32, 4, 1), 0, stream)
        } else {
            args.launch(&self.quant_x_i8_g64, grid, (32, 4, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_linear_dp4a_g8(
        &self,
        stream: &Stream,
        x: u64,
        xi: u64,
        xs: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        self.quant_x_i8_g64(stream, x, xi, xs, m, mat.k, mat.k_pad, use_pdl)?;
        self.ternary_mat_dp4a_g8(stream, xi, xs, mat, y, m, use_pdl)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht512_qkvg_i8(
        &self,
        stream: &Stream,
        x: u64,
        d: [u64; 4],
        xi_q: u64,
        xs_q: u64,
        o_k: u64,
        o_v: u64,
        xi_g: u64,
        xs_g: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(d[0]).p(d[1]).p(d[2]).p(d[3])
            .p(xi_q).p(xs_q)
            .p(o_k).p(o_v)
            .p(xi_g).p(xs_g)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 4, 1);
        if use_pdl {
            args.launch_pdl(&self.fwht512_qkvg_i8, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.fwht512_qkvg_i8, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht512_gu_i8(
        &self,
        stream: &Stream,
        x: u64,
        d0: u64,
        d1: u64,
        xi0: u64,
        xs0: u64,
        xi1: u64,
        xs1: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(d0).p(d1).p(xi0).p(xs0).p(xi1).p(xs1)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 2, 1);
        if use_pdl {
            args.launch_pdl(&self.fwht512_gu_i8, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.fwht512_gu_i8, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht512_i8(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        xi: u64,
        xs: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(d_f16).p(xi).p(xs)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.fwht512_i8, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.fwht512_i8, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_sep_fwht512_i8(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        d_f16: u64,
        xi: u64,
        xs: u64,
        m: usize,
        f_dim: usize,
        f_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(gate).p(up).p(d_f16).p(xi).p(xs)
            .i(m as i32).i(f_dim as i32).i(f_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (f_dim / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.swiglu_sep_fwht512_i8, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.swiglu_sep_fwht512_i8, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_swiglu_m1_dp4a_g8_prequant(
        &self,
        stream: &Stream,
        xi_g: u64,
        xs_g: u64,
        xi_u: u64,
        xs_u: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        out_mid: u64,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (1280 + 2 * (gate.k_pad + (gate.k_pad / 64) * 4)) as u32;
        let mut args = KernelArgs::new();
        args.p(xi_g).p(xs_g).p(xi_u).p(xs_u)
            .p(gate.q.ptr()).p(gate.g.ptr()).p(gate.s.ptr()).p(gate.r.ptr())
            .p(up.q.ptr()).p(up.g.ptr()).p(up.s.ptr()).p(up.r.ptr())
            .p(out_mid)
            .i(gate.n as i32).i(gate.k_pad as i32).i(gate.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(gate.n, 16), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.ternary_swiglu_m1_dp4a_g8, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.ternary_swiglu_m1_dp4a_g8, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwht512_a4_tma(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        out_codes: u64,
        out_sc_swiz: u64,
        row_inv_dx: u64,
        m: usize,
        k: usize,
        k_pad: usize,
    ) -> EResult<()> {
        let m_pad = align_up(m, 128);
        let smem = (k * 2) as u32;
        KernelArgs::new()
            .p(x).p(d_f16).p(out_codes).p(out_sc_swiz).p(row_inv_dx)
            .i(m as i32).i(k as i32).i(k_pad as i32)
            .launch(&self.fwht512_a4_tma, (m_pad as u32, 1, 1), (256, 1, 1), smem, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_sep_fwht512_a4_tma(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        d_f16: u64,
        out_codes: u64,
        out_sc_swiz: u64,
        row_inv_dx: u64,
        m: usize,
        f_dim: usize,
        f_pad: usize,
    ) -> EResult<()> {
        let m_pad = align_up(m, 128);
        let smem = (f_dim * 2) as u32;
        KernelArgs::new()
            .p(gate).p(up).p(d_f16).p(out_codes).p(out_sc_swiz).p(row_inv_dx)
            .i(m as i32).i(f_dim as i32).i(f_pad as i32)
            .launch(&self.swiglu_sep_fwht512_a4_tma, (m_pad as u32, 1, 1), (256, 1, 1), smem, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_mat_imma_g8_sk4(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        y_tmp_ws: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xi).p(xs)
            .p(mat.q.ptr()).p(mat.g.ptr()).p(mat.s.ptr()).p(mat.r.ptr())
            .p(y_tmp_ws).i(m as i32).i(mat.n as i32).i(mat.k_pad as i32).i(mat.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(mat.n, 32), ceil_div(m, 16), 4);
        if use_pdl {
            args.launch_pdl(&self.ternary_imma_g8_sk4, grid, (128, 1, 1), 0, stream)?;
        } else {
            args.launch(&self.ternary_imma_g8_sk4, grid, (128, 1, 1), 0, stream)?;
        }
        let count = m * mat.n;
        let mut rargs = KernelArgs::new();
        rargs.p(y_tmp_ws).p(y).i(count as i32).i(i32::from(use_pdl));
        let rgrid = (ceil_div(count, 256), 1, 1);
        if use_pdl {
            rargs.launch_pdl(&self.reduce_sk4_bf16, rgrid, (256, 1, 1), 0, stream)
        } else {
            rargs.launch(&self.reduce_sk4_bf16, rgrid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_mat_dp4a_g8(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        if m == 1 {
            let warps = 16usize;
            let smem = (1280 + mat.k_pad + (mat.k_pad / 64) * 4) as u32;
            let mut args = KernelArgs::new();
            args.p(xi)
                .p(xs)
                .p(mat.q.ptr())
                .p(mat.g.ptr())
                .p(mat.s.ptr())
                .p(mat.r.ptr())
                .p(y)
                .i(mat.n as i32)
                .i(mat.k_pad as i32)
                .i(mat.s_stride as i32)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(mat.n, warps), 1, 1);
            let block = ((warps * 32) as u32, 1, 1);
            if use_pdl {
                args.launch_pdl(&self.ternary_gemv_m1_dp4a_g8, grid, block, smem, stream)
            } else {
                args.launch(&self.ternary_gemv_m1_dp4a_g8, grid, block, smem, stream)
            }
        } else {
            unreachable!("m={m} > 1 must call ternary_mat_imma_g8_sk4");
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_swiglu_m1_dp4a_g8(
        &self,
        stream: &Stream,
        x_gate: u64,
        x_up: u64,
        xi_g: u64,
        xs_g: u64,
        xi_u: u64,
        xs_u: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        out_mid: u64,
        use_pdl: bool,
    ) -> EResult<()> {
        self.quant_x_i8_g64(stream, x_gate, xi_g, xs_g, 1, gate.k, gate.k_pad, use_pdl)?;
        self.quant_x_i8_g64(stream, x_up, xi_u, xs_u, 1, up.k, up.k_pad, use_pdl)?;
        self.ternary_swiglu_m1_dp4a_g8_prequant(stream, xi_g, xs_g, xi_u, xs_u, gate, up, out_mid, use_pdl)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_linear(
        &self,
        stream: &Stream,
        x: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        if m == 1 {
            let mut args = KernelArgs::new();
            args.p(x)
                .p(mat.q.ptr())
                .p(mat.g.ptr())
                .p(mat.s.ptr())
                .p(mat.r.ptr())
                .p(y)
                .i(mat.n as i32)
                .i(mat.k as i32)
                .i(mat.k_pad as i32)
                .i(mat.s_stride as i32)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(mat.n, 8), 1, 1);
            let smem = ((mat.k_pad / 320) * 328 * 2) as u32;
            if use_pdl {
                args.launch_pdl(&self.ternary_gemv_m1, grid, (256, 1, 1), smem, stream)
            } else {
                args.launch(&self.ternary_gemv_m1, grid, (256, 1, 1), smem, stream)
            }
        } else if m <= 4 {
            let mut args = KernelArgs::new();
            args.p(x)
                .p(mat.q.ptr())
                .p(mat.g.ptr())
                .p(mat.s.ptr())
                .p(mat.r.ptr())
                .p(y)
                .i(m as i32)
                .i(mat.n as i32)
                .i(mat.k as i32)
                .i(mat.k_pad as i32)
                .i(mat.s_stride as i32)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(mat.n, 4), 1, 1);
            if use_pdl {
                args.launch_pdl(&self.ternary_gemv_m1_4, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.ternary_gemv_m1_4, grid, (128, 1, 1), 0, stream)
            }
        } else {
            let mut args = KernelArgs::new();
            args.p(x)
                .p(mat.q.ptr())
                .p(mat.g.ptr())
                .p(mat.s.ptr())
                .p(mat.r.ptr())
                .p(y)
                .i(m as i32)
                .i(mat.n as i32)
                .i(mat.k as i32)
                .i(mat.k_pad as i32)
                .i(mat.s_stride as i32)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(mat.n, 32), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.ternary_bf16_mma_verify, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.ternary_bf16_mma_verify, grid, (128, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_swiglu_m1_4(
        &self,
        stream: &Stream,
        x_gate: u64,
        x_up: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        out_mid: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        if m == 1 {
            let grid = (ceil_div(gate.n, 8), 1, 1);
            let smem = (2 * (gate.k_pad / 320) * 328 * 2) as u32;
            let mut args = KernelArgs::new();
            args.p(x_gate)
                .p(x_up)
                .p(gate.q.ptr())
                .p(gate.g.ptr())
                .p(gate.s.ptr())
                .p(gate.r.ptr())
                .p(up.q.ptr())
                .p(up.g.ptr())
                .p(up.s.ptr())
                .p(up.r.ptr())
                .p(out_mid)
                .i(gate.n as i32)
                .i(gate.k as i32)
                .i(gate.k_pad as i32)
                .i(gate.s_stride as i32)
                .i(i32::from(use_pdl));
            if use_pdl {
                args.launch_pdl(&self.ternary_swiglu_m1, grid, (256, 1, 1), smem, stream)
            } else {
                args.launch(&self.ternary_swiglu_m1, grid, (256, 1, 1), smem, stream)
            }
        } else {
            let grid = (ceil_div(gate.n, 4), 1, 1);
            let mut args = KernelArgs::new();
            args.p(x_gate)
                .p(x_up)
                .p(gate.q.ptr())
                .p(gate.g.ptr())
                .p(gate.s.ptr())
                .p(gate.r.ptr())
                .p(up.q.ptr())
                .p(up.g.ptr())
                .p(up.s.ptr())
                .p(up.r.ptr())
                .p(out_mid)
                .i(m as i32)
                .i(gate.n as i32)
                .i(gate.k as i32)
                .i(gate.k_pad as i32)
                .i(gate.s_stride as i32)
                .i(i32::from(use_pdl));
            if use_pdl {
                args.launch_pdl(&self.ternary_swiglu_m1_4, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.ternary_swiglu_m1_4, grid, (128, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_w4a4_omma_prefill(
        &self,
        stream: &Stream,
        a_codes: u64,
        a_scales_swiz: u64,
        row_inv_dx: u64,
        mat: &TernaryDev,
        w_fp4_ws: u64,
        sw_swiz_ws: u64,
        _s128_unused: u64,
        y: u64,
        m: usize,
    ) -> EResult<()> {
        let num_blks = mat.k_pad / 320;
        let m_pad = align_up(m, 128);
        let half_k = mat.k_pad / 2;
        let max_chunk = if mat.k_pad > 8192 {
            PULI_N_CHUNK_LARGE_K
        } else {
            PULI_N_CHUNK_SMALL_K
        };
        let a_map: CUtensorMap = encode_tensor_map_2d_u8(
            a_codes,
            m_pad,
            half_k,
            128,
            64,
            CU_TENSOR_MAP_SWIZZLE_64B,
        )?;
        let mut n0 = 0usize;
        while n0 < mat.n {
            let n_chunk = (mat.n - n0).min(max_chunk);
            debug_assert!(n_chunk % 128 == 0);
            KernelArgs::new()
                .p(mat.q.ptr())
                .p(mat.g.ptr())
                .p(mat.s.ptr())
                .p(w_fp4_ws)
                .p(sw_swiz_ws)
                .i(n0 as i32)
                .i(n_chunk as i32)
                .i(mat.k_pad as i32)
                .i(mat.s_stride as i32)
                .launch(
                    &self.unpack_ternary_tma_fp4,
                    (ceil_div(n_chunk, 16), num_blks as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                )?;
            let w_map: CUtensorMap = encode_tensor_map_2d_u8(
                w_fp4_ws,
                n_chunk,
                half_k,
                128,
                64,
                CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let total_tiles = ceil_div(m, 128) * (n_chunk / 128) as u32;
            let grid_x = total_tiles.min(48);
            let mut as_p = a_scales_swiz;
            let mut ws_p = sw_swiz_ws;
            let mut rs_p = row_inv_dx;
            let mut rp_p = mat.r.ptr();
            let mut y_p = y;
            let mut m_i = m as i32;
            let mut nf_i = mat.n as i32;
            let mut n0_i = n0 as i32;
            let mut nc_i = n_chunk as i32;
            let mut kp_i = mat.k_pad as i32;
            let mut raw_params: [*mut std::ffi::c_void; 12] = [
                (&a_map as *const CUtensorMap) as *mut _,
                (&w_map as *const CUtensorMap) as *mut _,
                (&mut as_p as *mut u64) as *mut _,
                (&mut ws_p as *mut u64) as *mut _,
                (&mut rs_p as *mut u64) as *mut _,
                (&mut rp_p as *mut u64) as *mut _,
                (&mut y_p as *mut u64) as *mut _,
                (&mut m_i as *mut i32) as *mut _,
                (&mut nf_i as *mut i32) as *mut _,
                (&mut n0_i as *mut i32) as *mut _,
                (&mut nc_i as *mut i32) as *mut _,
                (&mut kp_i as *mut i32) as *mut _,
            ];
            self.nvfp4_tma_gemm.launch(
                (grid_x, 1, 1),
                (384, 1, 1),
                PULI_TMA_SMEM_5,
                Some(stream),
                &mut raw_params,
            )?;
            n0 += n_chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_linear(
        &self,
        stream: &Stream,
        x: u64,
        q4: u64,
        scales: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        out_mult: f32,
        softcap: f32,
        out_mode: i32,
        use_pdl: bool,
    ) -> EResult<()> {
        if m == 1 {
            let rows_per_cta = if n >= 1024 { 8usize } else { 1usize };
            let smem = ((k / 64) * (72 * 2 + 4)) as u32;
            let mut args = KernelArgs::new();
            args.p(x)
                .p(q4)
                .p(scales)
                .p(y)
                .i(n as i32)
                .i(k as i32)
                .f(out_mult)
                .f(softcap)
                .i(out_mode)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(n, rows_per_cta), 1, 1);
            let block = (32, rows_per_cta as u32, 1);
            if use_pdl {
                args.launch_pdl(&self.q4_gemv_m1, grid, block, smem, stream)
            } else {
                args.launch(&self.q4_gemv_m1, grid, block, smem, stream)
            }
        } else if m <= 4 {
            let mut args = KernelArgs::new();
            args.p(x)
                .p(q4)
                .p(scales)
                .p(y)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .f(out_mult)
                .f(softcap)
                .i(out_mode)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(n, 4), 1, 1);
            if use_pdl {
                args.launch_pdl(&self.q4_linear, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.q4_linear, grid, (128, 1, 1), 0, stream)
            }
        } else if n <= 512 && m <= 32 {
            let mut args = KernelArgs::new();
            args.p(x).p(q4).p(scales).p(y)
                .i(m as i32).i(n as i32).i(k as i32)
                .f(out_mult).f(softcap).i(out_mode).i(i32::from(use_pdl));
            let grid = (ceil_div(n, 8), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.q4_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.q4_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            }
        } else if n >= 64 && m >= 64 {
            let mut args = KernelArgs::new();
            args.p(x).p(q4).p(scales).p(y)
                .i(m as i32).i(n as i32).i(k as i32)
                .f(out_mult).f(softcap).i(out_mode).i(i32::from(use_pdl));
            let grid = (ceil_div(n, 64), ceil_div(m, 64), 1);
            if use_pdl {
                args.launch_pdl(&self.q4_gemm_m64_n64_cp, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.q4_gemm_m64_n64_cp, grid, (256, 1, 1), 0, stream)
            }
        } else {
            let mut args = KernelArgs::new();
            args.p(x)
                .p(q4)
                .p(scales)
                .p(y)
                .i(m as i32)
                .i(n as i32)
                .i(k as i32)
                .f(out_mult)
                .f(softcap)
                .i(out_mode)
                .i(i32::from(use_pdl));
            let grid = (ceil_div(n, 32), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.q4_gemm_bf16_mma, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.q4_gemm_bf16_mma, grid, (128, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn i8_linear(
        &self,
        stream: &Stream,
        x: u64,
        w_i8: u64,
        scales: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(w_i8)
            .p(scales)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(i32::from(use_pdl));
        if m <= 4 {
            let grid = (ceil_div(n, 4), 1, 1);
            if use_pdl {
                args.launch_pdl(&self.i8_linear, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.i8_linear, grid, (128, 1, 1), 0, stream)
            }
        } else if n <= 512 && m <= 32 {
            let grid = (ceil_div(n, 8), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.i8_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.i8_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            }
        } else {
            let grid = (ceil_div(n, 32), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.i8_gemm_bf16_mma, grid, (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.i8_gemm_bf16_mma, grid, (128, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_prep_kv_store_graph(
        &self,
        stream: &Stream,
        q_in: u64,
        k_in: u64,
        v_in: u64,
        q_out: u64,
        k_cache: u64,
        v_cache: u64,
        gp_ptr: u64,
        t_rows: usize,
        n_q: usize,
        n_kv: usize,
        q_scale: f32,
        eps: f32,
        rope_theta: f32,
        is_swa: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_in)
            .p(k_in)
            .p(v_in)
            .p(q_out)
            .p(k_cache)
            .p(v_cache)
            .p(gp_ptr)
            .i(t_rows as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .f(q_scale)
            .f(eps)
            .f(rope_theta)
            .i(i32::from(is_swa))
            .launch(
                &self.qk_prep_kv_store_graph,
                ((n_q + n_kv) as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_split_graph(
        &self,
        stream: &Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        gp_ptr: u64,
        t_rows: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        is_swa: bool,
        max_splits: usize,
    ) -> EResult<()> {
        let col_groups = ceil_div(t_rows, 4);
        KernelArgs::new()
            .p(q)
            .p(k_cache)
            .p(v_cache)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(gp_ptr)
            .i(t_rows as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(i32::from(is_swa))
            .i(max_splits as i32)
            .launch(
                &self.gqa_split_graph,
                (max_splits as u32, n_kv as u32, col_groups),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_merge_gate_discard(
        &self,
        stream: &Stream,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        gate: u64,
        out: u64,
        t_rows: usize,
        n_q: usize,
        max_splits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(gate)
            .p(out)
            .i(t_rows as i32)
            .i(n_q as i32)
            .i(max_splits as i32)
            .launch(
                &self.gqa_merge_gate_discard,
                (n_q as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }
}

pub struct TernaryDev {
    pub q: DeviceBuf,
    pub g: DeviceBuf,
    pub s: DeviceBuf,
    pub r: DeviceBuf,
    pub d: DeviceBuf,
    pub n: usize,
    pub k: usize,
    pub k_pad: usize,
    pub s_stride: usize,
}

pub enum KvProjDev {
    Q4 {
        q: DeviceBuf,
        s: DeviceBuf,
        d: DeviceBuf,
    },
    I8 {
        w: DeviceBuf,
        s: DeviceBuf,
        d: DeviceBuf,
    },
}

pub struct PuliLayerWeights {
    pub q_proj: TernaryDev,
    pub k_proj: KvProjDev,
    pub v_proj: KvProjDev,
    pub gate_proj: TernaryDev,
    pub o_proj: TernaryDev,
    pub mlp_gate: TernaryDev,
    pub mlp_up: TernaryDev,
    pub mlp_down: TernaryDev,
    pub in_norm: DeviceBuf,
    pub post_attn_norm: DeviceBuf,
    pub pre_ffn_norm: DeviceBuf,
    pub post_ffn_norm: DeviceBuf,
}

/// 100%-VRAM `Loyal-Puli-30B` weights (`6.034 GiB` VRAM + `0.509 GiB` host-RAM `embedding.st`).
pub struct PuliWeights {
    pub layers: Vec<PuliLayerWeights>,
    pub lm_head_q: DeviceBuf,
    pub lm_head_s: DeviceBuf,
    pub lm_head_d: DeviceBuf,
    pub final_norm: DeviceBuf,
    pub emb_q: Vec<u8>,
    pub emb_s: Vec<u8>,
    pub emb_d: Vec<u8>,
    pub vram_bytes: usize,
}

fn upload_buf(data: &[u8]) -> EResult<DeviceBuf> {
    let b = DeviceBuf::alloc(data.len())?;
    b.copy_from_host(data)?;
    Ok(b)
}

fn load_ternary_dev(
    layer_ckpt: &Checkpoint,
    scales_ckpt: &Checkpoint,
    layer: usize,
    prefix: &str,
    n: usize,
    k: usize,
) -> EResult<(TernaryDev, usize)> {
    let rq = layer_ckpt.tensor(&format!("{prefix}.weight.q"))?;
    let rg = layer_ckpt.tensor(&format!("{prefix}.weight.g"))?;
    let rr = layer_ckpt.tensor(&format!("{prefix}.weight.r"))?;
    let rs = scales_ckpt.tensor(&format!("{layer}.{prefix}.weight.s"))?;
    let rd = scales_ckpt.tensor(&format!("{layer}.{prefix}.weight.d"))?;
    let packed = pack_ternary_5way_320(rq.data, rg.data, rs.data, rr.data, n, k)?;
    let bytes = packed.q_pack.len()
        + packed.g_pack.len()
        + packed.s_pack.len()
        + packed.r_pack.len()
        + rd.data.len();
    Ok((
        TernaryDev {
            q: upload_buf(&packed.q_pack)?,
            g: upload_buf(&packed.g_pack)?,
            s: upload_buf(&packed.s_pack)?,
            r: upload_buf(&packed.r_pack)?,
            d: upload_buf(rd.data)?,
            n,
            k,
            k_pad: packed.k_pad,
            s_stride: packed.s_stride,
        },
        bytes,
    ))
}

fn load_kv_proj_dev(
    layer_ckpt: &Checkpoint,
    scales_ckpt: &Checkpoint,
    layer: usize,
    prefix: &str,
) -> EResult<(KvProjDev, usize)> {
    let tq = layer_ckpt.tensor(&format!("{prefix}.weight.q"))?;
    let ts = scales_ckpt.tensor(&format!("{layer}.{prefix}.weight.s"))?;
    let td = scales_ckpt.tensor(&format!("{layer}.{prefix}.weight.d"))?;
    let bytes = tq.data.len() + ts.data.len() + td.data.len();
    let is_i8 = tq.dtype.name() == "I8";
    let dev = if is_i8 {
        KvProjDev::I8 {
            w: upload_buf(tq.data)?,
            s: upload_buf(ts.data)?,
            d: upload_buf(td.data)?,
        }
    } else {
        KvProjDev::Q4 {
            q: upload_buf(tq.data)?,
            s: upload_buf(ts.data)?,
            d: upload_buf(td.data)?,
        }
    };
    Ok((dev, bytes))
}

impl PuliWeights {
    pub fn load(model_dir: impl AsRef<Path>, cfg: &MuseConfig) -> EResult<Self> {
        let dir = model_dir.as_ref();
        let emb_ckpt = Checkpoint::open_file(dir.join("embedding.st"))?;
        let emb_q = emb_ckpt
            .tensor("model.language_model.embed_tokens.weight.q")?
            .data
            .to_vec();
        let emb_s = emb_ckpt
            .tensor("model.language_model.embed_tokens.weight.s")?
            .data
            .to_vec();
        let emb_d = emb_ckpt
            .tensor("model.language_model.embed_tokens.weight.d")?
            .data
            .to_vec();
        drop(emb_ckpt);

        let head_ckpt = Checkpoint::open_file(dir.join("head.st"))?;
        let hq = head_ckpt.tensor("lm_head.weight.q")?.data;
        let hs = head_ckpt.tensor("lm_head.weight.s")?.data;
        let hd = head_ckpt.tensor("lm_head.weight.d")?.data;
        let fn_t = head_ckpt.tensor("model.language_model.norm.weight")?.data;
        let lm_head_q = upload_buf(hq)?;
        let lm_head_s = upload_buf(hs)?;
        let lm_head_d = upload_buf(hd)?;
        let final_norm = upload_buf(fn_t)?;
        let mut vram_bytes = hq.len() + hs.len() + hd.len() + fn_t.len();
        drop(head_ckpt);

        let scales_ckpt = Checkpoint::open_file(dir.join("scales.st"))?;
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_layers);

        for l in 0..cfg.num_layers {
            let lckpt = Checkpoint::open_file(dir.join(format!("layer-{l:02}.st")))?;
            let (q_proj, b0) = load_ternary_dev(&lckpt, &scales_ckpt, l, "self_attn.q_proj", q_dim, h)?;
            let (gate_proj, b1) =
                load_ternary_dev(&lckpt, &scales_ckpt, l, "self_attn.gate_proj", q_dim, h)?;
            let (o_proj, b2) = load_ternary_dev(&lckpt, &scales_ckpt, l, "self_attn.o_proj", h, q_dim)?;
            let (mlp_gate, b3) = load_ternary_dev(&lckpt, &scales_ckpt, l, "mlp.gate_proj", f, h)?;
            let (mlp_up, b4) = load_ternary_dev(&lckpt, &scales_ckpt, l, "mlp.up_proj", f, h)?;
            let (mlp_down, b5) = load_ternary_dev(&lckpt, &scales_ckpt, l, "mlp.down_proj", h, f)?;
            let (k_proj, b6) = load_kv_proj_dev(&lckpt, &scales_ckpt, l, "self_attn.k_proj")?;
            let (v_proj, b7) = load_kv_proj_dev(&lckpt, &scales_ckpt, l, "self_attn.v_proj")?;
            let in_n = scales_ckpt.tensor(&format!("{l}.input_layernorm.weight"))?.data;
            let pa_n = scales_ckpt
                .tensor(&format!("{l}.post_attention_layernorm.weight"))?
                .data;
            let pr_n = scales_ckpt
                .tensor(&format!("{l}.pre_feedforward_layernorm.weight"))?
                .data;
            let pf_n = scales_ckpt
                .tensor(&format!("{l}.post_feedforward_layernorm.weight"))?
                .data;
            vram_bytes += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7
                + in_n.len()
                + pa_n.len()
                + pr_n.len()
                + pf_n.len();
            layers.push(PuliLayerWeights {
                q_proj,
                k_proj,
                v_proj,
                gate_proj,
                o_proj,
                mlp_gate,
                mlp_up,
                mlp_down,
                in_norm: upload_buf(in_n)?,
                post_attn_norm: upload_buf(pa_n)?,
                pre_ffn_norm: upload_buf(pr_n)?,
                post_ffn_norm: upload_buf(pf_n)?,
            });
        }

        Ok(PuliWeights {
            layers,
            lm_head_q,
            lm_head_s,
            lm_head_d,
            final_norm,
            emb_q,
            emb_s,
            emb_d,
            vram_bytes,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PuliGraphParams {
    pub start_pos: i32,
    pub ring_cap: i32,
    pub num_splits: i32,
    pub split_len: i32,
}

/// Scratch buffers, compiled kernels, and captured 52-layer VRAM CUDA Graphs for Puli.
/// Attention-phase buffers alias `gate_buf` / `up_buf` (non-overlapping lifetimes) so
/// `PULI_PREFILL_CHUNK = 2048` fits comfortably with >= 1.1 GiB VRAM free!
pub struct PuliState {
    pub weights: PuliWeights,
    pub kernels: PuliKernels,
    pub max_chunk: usize,
    q_bytes: usize,
    kv_bytes: usize,
    h_bytes: usize,
    pub x_resid: DeviceBuf,
    pub x_norm: DeviceBuf,
    pub sub_out: DeviceBuf,
    pub x_rot_q: DeviceBuf,
    pub x_rot_k: DeviceBuf,
    pub x_rot_dn: DeviceBuf,
    pub gate_buf: DeviceBuf,
    pub up_buf: DeviceBuf,
    pub a_codes: DeviceBuf,
    pub a_scales_kmaj: DeviceBuf,
    pub row_scales: DeviceBuf,
    pub w_fp4_ws: DeviceBuf,
    pub sw_kmaj_ws: DeviceBuf,
    pub xi_buf: DeviceBuf,
    pub xs_buf: DeviceBuf,
    pub xi_buf2: DeviceBuf,
    pub xs_buf2: DeviceBuf,
    pub part_out: DeviceBuf,
    pub part_m: DeviceBuf,
    pub part_l: DeviceBuf,
    pub k_fp8_ws: DeviceBuf,
    pub v_fp8_ws: DeviceBuf,
    pub k_scale_ws: DeviceBuf,
    pub v_scale_ws: DeviceBuf,
    pub logits_f32: DeviceBuf,
    pub argmax_ids: DeviceBuf,
    pub tap_pack_buf: DeviceBuf,
    pub graph_params: DeviceBuf,
    pub graph_params_pin: PinnedBuf,
    pub decode_graphs: HashMap<(usize, bool), GraphExec>,
}

impl PuliState {
    // Non-overlapping attention-phase aliases inside `gate_buf` (4*q + 2*kv <= f)
    pub fn q_prep_ptr(&self) -> u64 { self.gate_buf.ptr() }
    pub fn attn_out_ptr(&self) -> u64 { self.gate_buf.ptr() + self.q_bytes as u64 }
    pub fn x_rot_o_ptr(&self) -> u64 { self.gate_buf.ptr() + (2 * self.q_bytes) as u64 }
    pub fn q_buf_ptr(&self) -> u64 { self.gate_buf.ptr() + (3 * self.q_bytes) as u64 }
    pub fn k_buf_ptr(&self) -> u64 { self.gate_buf.ptr() + (4 * self.q_bytes) as u64 }
    pub fn v_buf_ptr(&self) -> u64 { self.gate_buf.ptr() + (4 * self.q_bytes + self.kv_bytes) as u64 }
    // Non-overlapping attention-phase aliases inside `up_buf` (q + 2*h <= f)
    pub fn g_buf_ptr(&self) -> u64 { self.up_buf.ptr() }
    pub fn x_rot_v_ptr(&self) -> u64 { self.up_buf.ptr() + self.q_bytes as u64 }
    pub fn x_rot_g_ptr(&self) -> u64 { self.up_buf.ptr() + (self.q_bytes + self.h_bytes) as u64 }

    pub fn alloc(
        weights: PuliWeights,
        cfg: &MuseConfig,
        max_chunk: usize,
        max_ctx: usize,
        max_verify_cols: usize,
        decode_splits: usize,
        swa_ring_cap: usize,
    ) -> EResult<Self> {
        let kernels = PuliKernels::load()?;
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        // Cap prefill chunk at 512 for >32K context so VRAM stays well above the 1.0 GiB floor at 64K + DFlash2!
        let max_chunk = if max_ctx > 32768 { max_chunk.min(512) } else { max_chunk };
        let q_bytes = max_chunk * q_dim * 2;
        let kv_bytes = max_chunk * kv_dim * 2;
        let h_bytes = max_chunk * h * 2;
        let f_bytes = max_chunk * f * 2;
        assert!(4 * q_bytes + 2 * kv_bytes <= f_bytes);
        assert!(q_bytes + 2 * h_bytes <= f_bytes);
        let m_pad = align_up(max_chunk, 128);
        let f_pad = align_up(f, 320);
        let fp8_cap = max_ctx.max(swa_ring_cap);
        let max_w_fp4 = (PULI_N_CHUNK_LARGE_K * (f_pad / 2))
            .max(PULI_N_CHUNK_SMALL_K * (align_up(h, 320) / 2));
        let max_sw = (PULI_N_CHUNK_LARGE_K * (f_pad / 64) * 4)
            .max(PULI_N_CHUNK_SMALL_K * (align_up(h, 320) / 64) * 4);
        Ok(PuliState {
            weights,
            kernels,
            max_chunk,
            q_bytes,
            kv_bytes,
            h_bytes,
            x_resid: DeviceBuf::alloc(h_bytes)?,
            x_norm: DeviceBuf::alloc(h_bytes)?,
            sub_out: DeviceBuf::alloc(h_bytes)?,
            x_rot_q: DeviceBuf::alloc(h_bytes)?,
            x_rot_k: DeviceBuf::alloc(h_bytes)?,
            x_rot_dn: DeviceBuf::alloc(f_bytes)?,
            gate_buf: DeviceBuf::alloc(f_bytes)?,
            up_buf: DeviceBuf::alloc(f_bytes)?,
            a_codes: DeviceBuf::alloc(m_pad * (f_pad / 2))?,
            a_scales_kmaj: DeviceBuf::alloc(m_pad * (f_pad / 64) * 4)?,
            row_scales: DeviceBuf::alloc(m_pad * 4)?,
            w_fp4_ws: DeviceBuf::alloc(max_w_fp4)?,
            sw_kmaj_ws: DeviceBuf::alloc(max_sw)?,
            xi_buf: DeviceBuf::alloc(64 * f_pad)?,
            xs_buf: DeviceBuf::alloc(64 * (f_pad / 64) * 4)?,
            xi_buf2: DeviceBuf::alloc(64 * align_up(h, 320))?,
            xs_buf2: DeviceBuf::alloc(64 * (align_up(h, 320) / 64) * 4)?,
            // Support T <= 63 (e.g., short prefills & oracle chat T=53 before is_prefill=64 threshold)
            part_out: DeviceBuf::alloc(
                max_verify_cols.max(64) * cfg.num_q_heads * decode_splits * cfg.head_dim * 4,
            )?,
            part_m: DeviceBuf::alloc(max_verify_cols.max(64) * cfg.num_q_heads * decode_splits * 4)?,
            part_l: DeviceBuf::alloc(max_verify_cols.max(64) * cfg.num_q_heads * decode_splits * 4)?,
            k_fp8_ws: DeviceBuf::alloc(fp8_cap * kv_dim)?,
            v_fp8_ws: DeviceBuf::alloc(fp8_cap * kv_dim)?,
            k_scale_ws: DeviceBuf::alloc(fp8_cap * cfg.num_kv_heads * 4)?,
            v_scale_ws: DeviceBuf::alloc(fp8_cap * cfg.num_kv_heads * 4)?,
            logits_f32: DeviceBuf::alloc(max_verify_cols * cfg.vocab_size * 4)?,
            argmax_ids: DeviceBuf::alloc(max_verify_cols * 4)?,
            tap_pack_buf: DeviceBuf::alloc(max_verify_cols * 5 * h * 2)?,
            graph_params: DeviceBuf::alloc(64)?,
            graph_params_pin: PinnedBuf::alloc(64)?,
            decode_graphs: HashMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_5way_320_roundtrips_real_layer0_and_prot_layer20() {
        let dir = Path::new("/home/ilyaas/models/Loyal-Puli-30B");
        if !is_loyal_puli_dir(dir) {
            return;
        }
        let l0 = Checkpoint::open_file(dir.join("layer-00.st")).unwrap();
        let sc = Checkpoint::open_file(dir.join("scales.st")).unwrap();
        let rq = l0.tensor("self_attn.q_proj.weight.q").unwrap().data;
        let rg = l0.tensor("self_attn.q_proj.weight.g").unwrap().data;
        let rr = l0.tensor("self_attn.q_proj.weight.r").unwrap().data;
        let rs = sc.tensor("0.self_attn.q_proj.weight.s").unwrap().data;
        let (n, k) = (4096usize, 6656usize);
        let packed = pack_ternary_5way_320(rq, rg, rs, rr, n, k).unwrap();
        assert_eq!(packed.k_pad, 6720);
        assert_eq!(packed.s_stride, 53);

        // Cross-check 256 pseudo-random (row, col) elements bit-exact against raw codec.py formula!
        for t in 0..256usize {
            let row = (t * 997) % n;
            let col = (t * 3313) % k;
            let got = decode_ternary_5way_elem(&packed, row, col);

            let gi_flat = row * k + col;
            let byte = rq[gi_flat / 5] as u32;
            let p = gi_flat % 5;
            let denom = [1u32, 3, 9, 27, 81][p];
            let trit = (((byte / denom) % 3) as i32) - 1;
            let g_byte = rg[row * (k / 64) + col / 64];
            let gain = PULI_GAIN_LUT[((g_byte >> (((col / 16) % 4) * 2)) & 3) as usize];
            let s_byte = rs[row * (k / 128) + col / 128];
            let scale = 2.0f32.powf((s_byte as f32 - 128.0) / 24.0);
            let r_f16 = f16_to_f32(u16::from_le_bytes([rr[row * 2], rr[row * 2 + 1]]));
            let want = (trit as f32) * gain * scale * r_f16;
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "mismatch at row={row} col={col}: got={got} want={want}"
            );
        }
        // Check padded cols are strictly zero
        assert_eq!(decode_ternary_5way_elem(&packed, 0, k), 0.0);
        assert_eq!(decode_ternary_5way_elem(&packed, 17, packed.k_pad - 1), 0.0);

        // Confirm protected v_proj on layer 20 is I8
        let l20 = Checkpoint::open_file(dir.join("layer-20.st")).unwrap();
        let v20 = l20.tensor("self_attn.v_proj.weight.q").unwrap();
        assert_eq!(v20.dtype.name(), "I8");
        assert_eq!(v20.shape, vec![256, 6656]);
    }

    #[test]
    fn fwht512_is_involution_and_embed_is_finite() {
        let mut x: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.13).sin()).collect();
        let orig = x.clone();
        fwht512_inplace(&mut x);
        fwht512_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "FWHT involution err={max_err}");

        let dir = Path::new("/home/ilyaas/models/Loyal-Puli-30B");
        if !is_loyal_puli_dir(dir) {
            return;
        }
        let emb = Checkpoint::open_file(dir.join("embedding.st")).unwrap();
        let eq = emb.tensor("model.language_model.embed_tokens.weight.q").unwrap().data;
        let es = emb.tensor("model.language_model.embed_tokens.weight.s").unwrap().data;
        let ed = emb.tensor("model.language_model.embed_tokens.weight.d").unwrap().data;
        let mut out = vec![0u16; 6656];
        embed_rows_puli_cpu_bf16(&[200000], eq, es, ed, 6656, true, 1e-5, &mut out);
        let rms: f32 = out
            .iter()
            .map(|&b| {
                let v = f32::from_bits((b as u32) << 16);
                assert!(v.is_finite());
                v * v
            })
            .sum::<f32>()
            / 6656.0;
        assert!((rms - 1.0).abs() < 0.02, "normalized embed RMS={rms}");
    }
}
