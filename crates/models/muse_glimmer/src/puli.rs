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
    encode_tensor_map_2d_u8, CUtensorMap, DeviceBuf, Event, Function, GraphExec, Module,
    PinnedBuf, Stream, CU_TENSOR_MAP_SWIZZLE_64B,
};
use nemochonk_kernels::{EResult, KernelArgs};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::{ModelError, Result};
use std::collections::HashMap;
use std::path::Path;

#[repr(C, align(8))]
struct BigKernelArgs {
    vals: [u64; 32],
    count: usize,
}

impl BigKernelArgs {
    fn new() -> Self {
        Self {
            vals: [0; 32],
            count: 0,
        }
    }

    #[inline]
    fn p(&mut self, v: u64) -> &mut Self {
        assert!(self.count < 32);
        self.vals[self.count] = v;
        self.count += 1;
        self
    }

    #[inline]
    fn i(&mut self, v: i32) -> &mut Self {
        self.p(v as u32 as u64)
    }

    fn launch(
        &mut self,
        func: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        stream: &Stream,
    ) -> EResult<()> {
        let mut ptrs: [*mut std::ffi::c_void; 32] = [std::ptr::null_mut(); 32];
        for (ptr, val) in ptrs.iter_mut().zip(self.vals.iter_mut()).take(self.count) {
            *ptr = (val as *mut u64).cast();
        }
        func.launch(grid, block, smem, Some(stream), &mut ptrs[..self.count])?;
        Ok(())
    }

    fn launch_pdl(
        &mut self,
        func: &Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        stream: &Stream,
    ) -> EResult<()> {
        let mut ptrs: [*mut std::ffi::c_void; 32] = [std::ptr::null_mut(); 32];
        for (ptr, val) in ptrs.iter_mut().zip(self.vals.iter_mut()).take(self.count) {
            *ptr = (val as *mut u64).cast();
        }
        let mut pdl_val = [0u8; 64];
        pdl_val[0] = 1;
        let mut attrs = [nemochonk_cuda::CUlaunchAttribute {
            id: nemochonk_cuda::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            _pad: 0,
            value: pdl_val,
        }];
        func.launch_ex(
            grid,
            block,
            smem,
            Some(stream),
            &mut attrs,
            &mut ptrs[..self.count],
        )?;
        Ok(())
    }
}

pub const PULI_TERNARY_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/puli_ternary_sm120.cubin"));

/// 10 stages x (4096 A + 4096 W + 512 SA + 512 SW + 512 S128) = 97,280 bytes dynamic SMEM.
/// Static SMEM (`s_lut` + barriers) = 3,072 bytes => total 100,352 <= 101,376 bytes (99 KiB).
/// 5 stages x (8192 A + 8192 W + 1024 SA + 1024 SW) = 92,160 bytes dynamic SMEM (540 TF TMA!).
const PULI_TMA_SMEM_5: u32 = 5 * (8192 + 8192 + 1024 + 1024);
/// 3 stages x (8192 AG + 8192 AU + 4096 WG + 4096 WU + 4*1024 S) = 86,016 bytes (1024 B-aligned!).
const PULI_R2_SW_SMEM_3: u32 = 3 * (8192 + 8192 + 4096 + 4096 + 4 * 1024);

/// Default sibling directory name for the compatible Z-Lab DFlash2 assistant checkpoint (NVFP4).
/// Override path via `NEMOCHONK_PULI_DFLASH2_DIR`.
pub const DEFAULT_PULI_DFLASH2_NAME: &str = "Muse-Glimmer-30B-DFlash2-NVFP4";

/// L2-hot N-chunk sizes for R2 two-phase OMMA.SF prefill (exact divisors, ZERO tiny tail waves!).
/// - `q/g` (`4096`): 1 exact chunk of `4096` (`13.76 MB` W)
/// - `o` (`6656`): 2 exact chunks of `3328` (`6.92 MB` W)
/// - `mg+mu` fused (`19968`): 12 exact chunks of `1664` (`11.18 MB` Wg+Wu + `13.76 MB` Ag+Au = `24.9 MB` L2!)
/// - `md` (`6656`, `K_pad=20160`): 4 exact chunks of `1664` (`16.77 MB` W + `20.64 MB` A = `37.4 MB` L2!)
pub const PULI_N_CHUNK_SMALL_K: usize = 4096;
pub const PULI_N_CHUNK_O: usize = 3328;
pub const PULI_N_CHUNK_GU_FUSED: usize = 1664;
pub const PULI_N_CHUNK_LARGE_K: usize = 1664;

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
    unpack_ternary_tma_fp4_ef: Function,
    unpack_ternary_tma_fp4_pers: Function,
    norm_resid_norm_fwht512_a4_tma: Function,
    nvfp4_tma_gemm: Function,
    q4_gemv_m1: Function,
    q4_linear: Function,
    q4_gemm_bf16_mma: Function,
    q4_gemm_m16_n8_sk8: Function,
    q4_gemm_m64_n64_cp: Function,
    q4_gemm_m64_n64_fast: Function,
    i8_gemm_m64_n64_fast: Function,
    i8_linear: Function,
    i8_gemm_bf16_mma: Function,
    i8_gemm_m16_n8_sk8: Function,
    qk_prep_kv_store_graph: Function,
    gqa_split_graph: Function,
    gqa_merge_gate_discard: Function,
    // R2 Opus 5.6 + Astra ILP=4 + FP8 KV + Unified Bit-Exact M=1..16 + Fused SwiGLU TMA
    r2_ternary_m1_stream: Function,
    r2_ternary_m1_ws512: Function,
    r2_swiglu_m1_stream: Function,
    r2_qkvg_m1_fused: Function,
    r2_ternary_imma_g8_sk4: Function,
    r2_reduce_sk4_bf16: Function,
    r2_fwht512_qkvg_i8_xsum: Function,
    r2_fwht512_gu_i8_xsum: Function,
    r2_fwht512_i8_xsum: Function,
    r2_swiglu_sep_fwht512_i8_xsum: Function,
    r2_fwht512_rep4: Function,
    r2_q4_gemm_m16_n8_sk8: Function,
    r2_i8_gemm_m16_n8_sk8: Function,
    r2_q4_lmhead_m1_16: Function,
    r2_q4_gemm_m64_n64_cp: Function,
    r2_i8_gemm_m64_n64_cp: Function,
    r2_unpack_ternary_tma_fp4: Function,
    r2_unpack_gu_tma_fp4: Function,
    r2_nvfp4_tma_gemm: Function,
    r2_nvfp4_tma_swiglu_gemm: Function,
    r2_qk_prep_kv_store_fp8_graph: Function,
    r2_gqa_split_merge_gate_fp8_graph: Function,
    r2_gqa_prefill_fp8_ref: Function,
    // R3 Zero-Stall Opus 5.6 + Unified Bit-Exact M=1..16 (ZERO SK4, ZERO LUT LDS!)
    r3_ternary_m1_dp4a_safe: Function,
    r3_swiglu_m1_dp4a_safe: Function,
    r3_ternary_m2_16_imma_fast: Function,
    r3_q4_m1_fast: Function,
    r3_q4_m2_16_fast: Function,
    r3_i8_m1_16_fast: Function,
    r3_gqa_split_merge_gate_fp8_graph: Function,
    // R4 Persistent LUT-DP4A (M=1) + cp.async.cg IMMA (M=2..16) + Unified Q4/I8 MMA
    r4_ternary_m1_persist: Function,
    r4_swiglu_m1_persist: Function,
    r4_ternary_m2_16_imma_cp: Function,
    r4_q4_m1_16_mma: Function,
    r4_i8_m1_16_mma: Function,
    // R5 Zero-Transpose Bit-Exact OMMA.SF (M=1..16) + V4 High-Occupancy DP4A (M=1)
    r5_fwht512_a4_2t: Function,
    r5_swiglu_sep_fwht512_a4_2t: Function,
    r5_ternary_m1_16_omma_1t: Function,
    r5_ternary_m1_16_omma_2t: Function,
    r5_ternary_m1_v4: Function,
    r5_swiglu_m1_v4: Function,
    // R6: 1-pass SMEM a4 + zero-MUFU PRMT OMMA.SF + evict_first unified Q4 lm_head + coalesced unpack + KU=2 V4
    r6_fwht512_a4_1t: Function,
    r6_fwht512_a4_2t: Function,
    r6_swiglu_sep_fwht512_a4_1t: Function,
    r6_swiglu_sep_fwht512_a4_2t: Function,
    r6_ternary_m1_16_omma_1t: Function,
    r6_ternary_m1_16_omma_2t: Function,
    r6_ternary_m1_16_omma_1t_w2: Function,
    r6_ternary_m1_16_omma_2t_w2: Function,
    r6_q4_lmhead_ef: Function,
    r6_unpack_ternary_tma_fp4: Function,
    r6_ternary_m1_v4_ku2: Function,
    r6_swiglu_m1_v4_ku2: Function,
    // R7: R2 register-reusing ld16_ef OMMA.SF + W1 g=64 KV Q4/I8 + uint32-sq KU=2 lm_head
    r7_omma_2t_r2: Function,
    r7_omma_2t_w2_r2: Function,
    r7_omma_1t_w2_r2: Function,
    r7_kv_q4_w1: Function,
    r7_kv_i8_w1: Function,
    r7_q4_lmhead_ef_w8: Function,
    r8_kv_q4_sk4: Function,
    r8_kv_i8_sk4: Function,
    // W1A: Bit-exact unified DP4A (M=1) + IMMA.s8 (M=2..16) + zero-SMEM lm_head + fused KV SK8
    w1_ternary_m1_dp4a_exact: Function,
    w1_qgate_m1_dp4a_exact: Function,
    w1_swiglu_m1_dp4a_exact: Function,
    w1_ternary_m16_imma_sk1: Function,
    w1_ternary_m16_imma_sk8: Function,
    w1_q4_lmhead_v8_m1: Function,
    w1_q4_lmhead_v8_smx: Function,
    w1_kv_q4_fused_sk8: Function,
    w1_kv_i8_fused_sk8: Function,
    w1_kv_q4i8_fused_sk8: Function,
    w1b_fwht512_kv_i8_rx1: Function,
    w1b_fwht512_gkv: Function,
    w1b_q4_kv_imma_64x256_3s: Function,
    w1b_i8_kv_imma_64x64_3s: Function,
}

impl PuliKernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(PULI_TERNARY_SM120_CUBIN)?;
        let nvfp4_tma_gemm = module.function("puli_nvfp4_tma_gemm_kernel")?;
        nvfp4_tma_gemm.set_max_dynamic_shared(PULI_TMA_SMEM_5 as i32)?;
        let r2_nvfp4_tma_gemm = module.function("puli_r2_nvfp4_tma_gemm_kernel")?;
        r2_nvfp4_tma_gemm.set_max_dynamic_shared(PULI_TMA_SMEM_5 as i32)?;
        let r2_nvfp4_tma_swiglu_gemm = module.function("puli_r2_nvfp4_tma_swiglu_gemm_kernel")?;
        r2_nvfp4_tma_swiglu_gemm.set_max_dynamic_shared(PULI_R2_SW_SMEM_3 as i32)?;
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
            unpack_ternary_tma_fp4_ef: module
                .function("puli_unpack_ternary_to_tma_fp4_ef_kernel")?,
            unpack_ternary_tma_fp4_pers: module
                .function("puli_unpack_ternary_to_tma_fp4_pers_kernel")?,
            norm_resid_norm_fwht512_a4_tma: module
                .function("puli_norm_resid_norm_fwht512_a4_tma_kernel")?,
            nvfp4_tma_gemm,
            q4_gemv_m1: module.function("puli_q4_gemv_m1_kernel")?,
            q4_linear: module.function("puli_q4_linear_kernel")?,
            q4_gemm_bf16_mma: module.function("puli_q4_gemm_bf16_mma_kernel")?,
            q4_gemm_m16_n8_sk8: module.function("puli_q4_gemm_m16_n8_sk8_kernel")?,
            q4_gemm_m64_n64_cp: module.function("puli_q4_gemm_m64_n64_cp_kernel")?,
            q4_gemm_m64_n64_fast: module.function("puli_q4_gemm_m64_n64_fast_kernel")?,
            i8_gemm_m64_n64_fast: module.function("puli_i8_gemm_m64_n64_fast_kernel")?,
            i8_linear: module.function("puli_i8_linear_kernel")?,
            i8_gemm_bf16_mma: module.function("puli_i8_gemm_bf16_mma_kernel")?,
            i8_gemm_m16_n8_sk8: module.function("puli_i8_gemm_m16_n8_sk8_kernel")?,
            qk_prep_kv_store_graph: module.function("puli_qk_prep_kv_store_graph_kernel")?,
            gqa_split_graph: module.function("puli_gqa_split_graph_kernel")?,
            gqa_merge_gate_discard: module.function("puli_gqa_merge_gate_discard_kernel")?,
            r2_ternary_m1_stream: module.function("puli_r2_ternary_m1_stream_kernel")?,
            r2_ternary_m1_ws512: module.function("puli_r2_ternary_m1_ws512_kernel")?,
            r2_swiglu_m1_stream: module.function("puli_r2_swiglu_m1_stream_kernel")?,
            r2_qkvg_m1_fused: module.function("puli_r2_qkvg_m1_fused_kernel")?,
            r2_ternary_imma_g8_sk4: module.function("puli_r2_ternary_imma_g8_sk4_kernel")?,
            r2_reduce_sk4_bf16: module.function("puli_r2_reduce_sk4_bf16_kernel")?,
            r2_fwht512_qkvg_i8_xsum: module.function("puli_r2_fwht512_qkvg_i8_xsum_kernel")?,
            r2_fwht512_gu_i8_xsum: module.function("puli_r2_fwht512_gu_i8_xsum_kernel")?,
            r2_fwht512_i8_xsum: module.function("puli_r2_fwht512_i8_xsum_kernel")?,
            r2_swiglu_sep_fwht512_i8_xsum: module.function("puli_r2_swiglu_sep_fwht512_i8_xsum_kernel")?,
            r2_fwht512_rep4: module.function("puli_r2_fwht512_rep4_bf16_kernel")?,
            r2_q4_gemm_m16_n8_sk8: module.function("puli_r2_q4_gemm_m16_n8_sk8_kernel")?,
            r2_i8_gemm_m16_n8_sk8: module.function("puli_r2_i8_gemm_m16_n8_sk8_kernel")?,
            r2_q4_lmhead_m1_16: module.function("puli_r2_q4_lmhead_m1_16_kernel")?,
            r2_q4_gemm_m64_n64_cp: module.function("puli_r2_q4_gemm_m64_n64_cp_kernel")?,
            r2_i8_gemm_m64_n64_cp: module.function("puli_r2_i8_gemm_m64_n64_cp_kernel")?,
            r2_unpack_ternary_tma_fp4: module.function("puli_r2_unpack_ternary_to_tma_fp4_kernel")?,
            r2_unpack_gu_tma_fp4: module.function("puli_r2_unpack_gu_to_tma_fp4_kernel")?,
            r2_nvfp4_tma_gemm,
            r2_nvfp4_tma_swiglu_gemm,
            r2_qk_prep_kv_store_fp8_graph: module.function("puli_r2_qk_prep_kv_store_fp8_graph_kernel")?,
            r2_gqa_split_merge_gate_fp8_graph: module.function("puli_r2_gqa_split_merge_gate_fp8_graph_kernel")?,
            r2_gqa_prefill_fp8_ref: module.function("puli_r2_gqa_prefill_fp8_ref_kernel")?,
            r3_ternary_m1_dp4a_safe: module.function("puli_r3_ternary_m1_dp4a_safe_kernel")?,
            r3_swiglu_m1_dp4a_safe: module.function("puli_r3_swiglu_m1_dp4a_safe_kernel")?,
            r3_ternary_m2_16_imma_fast: module.function("puli_r3_ternary_m2_16_imma_fast_kernel")?,
            r3_q4_m1_fast: module.function("puli_r3_q4_m1_fast_kernel")?,
            r3_q4_m2_16_fast: module.function("puli_r3_q4_m2_16_fast_kernel")?,
            r3_i8_m1_16_fast: module.function("puli_r3_i8_m1_16_fast_kernel")?,
            r3_gqa_split_merge_gate_fp8_graph: module.function("puli_r3_gqa_split_merge_gate_fp8_graph_kernel")?,
            r4_ternary_m1_persist: module.function("puli_r4_ternary_m1_persist_kernel")?,
            r4_swiglu_m1_persist: module.function("puli_r4_swiglu_m1_persist_kernel")?,
            r4_ternary_m2_16_imma_cp: module.function("puli_r4_ternary_m2_16_imma_cp_kernel")?,
            r4_q4_m1_16_mma: module.function("puli_r4_q4_m1_16_mma_kernel")?,
            r4_i8_m1_16_mma: module.function("puli_r4_i8_m1_16_mma_kernel")?,
            r5_fwht512_a4_2t: module.function("puli_r5_fwht512_a4_2t_kernel")?,
            r5_swiglu_sep_fwht512_a4_2t: module.function("puli_r5_swiglu_sep_fwht512_a4_2t_kernel")?,
            r5_ternary_m1_16_omma_1t: module.function("puli_r5_ternary_m1_16_omma_1t_kernel")?,
            r5_ternary_m1_16_omma_2t: module.function("puli_r5_ternary_m1_16_omma_2t_kernel")?,
            r5_ternary_m1_v4: module.function("puli_r5_ternary_m1_v4_kernel")?,
            r5_swiglu_m1_v4: module.function("puli_r5_swiglu_m1_v4_kernel")?,
            r6_fwht512_a4_1t: module.function("puli_r6_fwht512_a4_1t_kernel")?,
            r6_fwht512_a4_2t: module.function("puli_r6_fwht512_a4_2t_kernel")?,
            r6_swiglu_sep_fwht512_a4_1t: module.function("puli_r6_swiglu_sep_fwht512_a4_1t_kernel")?,
            r6_swiglu_sep_fwht512_a4_2t: module.function("puli_r6_swiglu_sep_fwht512_a4_2t_kernel")?,
            r6_ternary_m1_16_omma_1t: module.function("puli_r6_ternary_m1_16_omma_1t_kernel")?,
            r6_ternary_m1_16_omma_2t: module.function("puli_r6_ternary_m1_16_omma_2t_kernel")?,
            r6_ternary_m1_16_omma_1t_w2: module.function("puli_r6_ternary_m1_16_omma_1t_w2_kernel")?,
            r6_ternary_m1_16_omma_2t_w2: module.function("puli_r6_ternary_m1_16_omma_2t_w2_kernel")?,
            r6_q4_lmhead_ef: module.function("puli_r6_q4_lmhead_ef_kernel")?,
            r6_unpack_ternary_tma_fp4: module.function("puli_r6_unpack_ternary_to_tma_fp4_kernel")?,
            r6_ternary_m1_v4_ku2: module.function("puli_r6_ternary_m1_v4_ku2_kernel")?,
            r6_swiglu_m1_v4_ku2: module.function("puli_r6_swiglu_m1_v4_ku2_kernel")?,
            r7_omma_2t_r2: module.function("puli_r7_ternary_m1_16_omma_2t_r2_kernel")?,
            r7_omma_2t_w2_r2: module.function("puli_r7_ternary_m1_16_omma_2t_w2_r2_kernel")?,
            r7_omma_1t_w2_r2: module.function("puli_r7_ternary_m1_16_omma_1t_w2_r2_kernel")?,
            r7_kv_q4_w1: module.function("puli_r7_kv_q4_w1_kernel")?,
            r7_kv_i8_w1: module.function("puli_r7_kv_i8_w1_kernel")?,
            r7_q4_lmhead_ef_w8: module.function("puli_r7_q4_lmhead_ef_w8_kernel")?,
            r8_kv_q4_sk4: module.function("puli_r8_kv_q4_sk4_kernel")?,
            r8_kv_i8_sk4: module.function("puli_r8_kv_i8_sk4_kernel")?,
            w1_ternary_m1_dp4a_exact: module.function("puli_w1_ternary_m1_dp4a_exact_kernel")?,
            w1_qgate_m1_dp4a_exact: module.function("puli_w1_qgate_m1_dp4a_exact_kernel")?,
            w1_swiglu_m1_dp4a_exact: module.function("puli_w1_swiglu_m1_dp4a_exact_kernel")?,
            w1_ternary_m16_imma_sk1: module.function("puli_w1_ternary_m16_imma_sk1_kernel")?,
            w1_ternary_m16_imma_sk8: module.function("puli_w1_ternary_m16_imma_sk8_kernel")?,
            w1_q4_lmhead_v8_m1: module.function("puli_w1_q4_lmhead_v8_m1_kernel")?,
            w1_q4_lmhead_v8_smx: module.function("puli_w1_q4_lmhead_v8_smx_kernel")?,
            w1_kv_q4_fused_sk8: module.function("puli_w1_kv_q4_fused_sk8_kernel")?,
            w1_kv_i8_fused_sk8: module.function("puli_w1_kv_i8_fused_sk8_kernel")?,
            w1_kv_q4i8_fused_sk8: module.function("puli_w1_kv_q4i8_fused_sk8_kernel")?,
            w1b_fwht512_kv_i8_rx1: module.function("puli_w1b_fwht512_kv_i8_rx1_kernel")?,
            w1b_fwht512_gkv: module.function("puli_w1b_fwht512_gkv_kernel")?,
            w1b_q4_kv_imma_64x256_3s: module.function("puli_w1b_q4_kv_imma_64x256_3s_kernel")?,
            w1b_i8_kv_imma_64x64_3s: module.function("puli_w1b_i8_kv_imma_64x64_3s_kernel")?,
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
    pub fn norm_resid_norm_fwht512_a4_tma(
        &self,
        stream: &Stream,
        x_resid: u64,
        sub_out: u64,
        w_post: u64,
        w_pre: u64,
        x_norm_out: u64,
        d_f16: u64,
        out_codes: u64,
        out_sc_swiz: u64,
        row_inv_dx: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        eps_post: f32,
        eps_pre: f32,
    ) -> EResult<()> {
        let m_pad = align_up(m, 128);
        let smem = (k * 2) as u32;
        KernelArgs::new()
            .p(x_resid)
            .p(sub_out)
            .p(w_post)
            .p(w_pre)
            .p(x_norm_out)
            .p(d_f16)
            .p(out_codes)
            .p(out_sc_swiz)
            .p(row_inv_dx)
            .i(m as i32)
            .i(k as i32)
            .i(k_pad as i32)
            .f(eps_post)
            .f(eps_pre)
            .launch(
                &self.norm_resid_norm_fwht512_a4_tma,
                (m_pad as u32, 1, 1),
                (256, 1, 1),
                smem,
                stream,
            )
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
        self.ternary_w4a4_omma_prefill_opt(
            stream,
            a_codes,
            a_scales_swiz,
            row_inv_dx,
            mat,
            [w_fp4_ws, 0],
            [sw_swiz_ws, 0],
            None,
            y,
            m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ternary_w4a4_omma_prefill_opt(
        &self,
        stream: &Stream,
        a_codes: u64,
        a_scales_swiz: u64,
        row_inv_dx: u64,
        mat: &TernaryDev,
        w_fp4_ws: [u64; 2],
        sw_swiz_ws: [u64; 2],
        overlap: Option<&(&Stream, &Event, &[Event; 2], &[Event; 2])>,
        y: u64,
        m: usize,
    ) -> EResult<()> {
        let num_blks = mat.k_pad / 320;
        let m_pad = align_up(m, 128);
        let half_k = mat.k_pad / 2;
        let opt_chunks = std::env::var("PULI_OPT_CHUNKS")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let max_chunk = if opt_chunks {
            if mat.k_pad > 8192 {
                // md (N=6656, K_pad=20160): 3328 if workspace holds it (96.3% wave eff vs 86.7%!)
                std::env::var("PULI_NC_MD")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(3328)
            } else if mat.n >= 16384 {
                // mg/mu (N=19968, K_pad=6720): 4992 = 4 exact chunks (100.0% wave eff @ M=2048!)
                std::env::var("PULI_NC_MGU")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(4992)
            } else if mat.n == 6656 {
                // o_proj (N=6656, K_pad=4160): 1 exact chunk!
                std::env::var("PULI_NC_O")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(6656)
            } else {
                PULI_N_CHUNK_SMALL_K
            }
        } else if mat.k_pad > 8192 {
            PULI_N_CHUNK_LARGE_K
        } else {
            PULI_N_CHUNK_SMALL_K
        };
        let max_chunk = (max_chunk / 128).max(1) * 128;
        let a_map: CUtensorMap = encode_tensor_map_2d_u8(
            a_codes,
            m_pad,
            half_k,
            128,
            64,
            CU_TENSOR_MAP_SWIZZLE_64B,
        )?;
        let use_r6_unpack = std::env::var("PULI_R6_UNPACK")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let use_pers_unpack = std::env::var("PULI_PERS_UNPACK")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let use_ef_unpack = std::env::var("PULI_EF_UNPACK")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let unpack_fn = if use_r6_unpack {
            &self.r6_unpack_ternary_tma_fp4
        } else if use_pers_unpack {
            &self.unpack_ternary_tma_fp4_pers
        } else if use_ef_unpack {
            &self.unpack_ternary_tma_fp4_ef
        } else {
            &self.unpack_ternary_tma_fp4
        };
        let launch_unpack = |st: &Stream, w_dst: u64, sw_dst: u64, n0: usize, n_chunk: usize| -> EResult<()> {
            let row_tiles = ceil_div(n_chunk, 16);
            let grid_x = if use_pers_unpack && !use_r6_unpack {
                (row_tiles * num_blks as u32).min(192)
            } else {
                row_tiles
            };
            let grid_y = if use_pers_unpack && !use_r6_unpack {
                1u32
            } else {
                num_blks as u32
            };
            KernelArgs::new()
                .p(mat.q.ptr())
                .p(mat.g.ptr())
                .p(mat.s.ptr())
                .p(w_dst)
                .p(sw_dst)
                .i(n0 as i32)
                .i(n_chunk as i32)
                .i(mat.k_pad as i32)
                .i(mat.s_stride as i32)
                .launch(unpack_fn, (grid_x, grid_y, 1), (128, 1, 1), 0, st)
        };
        let launch_gemm = |w_src: u64, sw_src: u64, n0: usize, n_chunk: usize| -> EResult<()> {
            let w_map: CUtensorMap = encode_tensor_map_2d_u8(
                w_src,
                n_chunk,
                half_k,
                128,
                64,
                CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let total_tiles = ceil_div(m, 128) * (n_chunk / 128) as u32;
            let grid_x = total_tiles.min(48);
            let mut as_p = a_scales_swiz;
            let mut ws_p = sw_src;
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
            Ok(())
        };

        let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(8);
        let mut n0 = 0usize;
        while n0 < mat.n {
            let n_chunk = (mat.n - n0).min(max_chunk);
            debug_assert!(n_chunk.is_multiple_of(128));
            chunks.push((n0, n_chunk));
            n0 += n_chunk;
        }
        if let (Some((u_st, ev_start, ev_u, ev_g)), true) =
            (overlap, w_fp4_ws[1] != 0 && sw_swiz_ws[1] != 0 && chunks.len() > 1)
        {
            ev_start.record(stream)?;
            u_st.wait_event(ev_start)?;
            launch_unpack(u_st, w_fp4_ws[0], sw_swiz_ws[0], chunks[0].0, chunks[0].1)?;
            ev_u[0].record(u_st)?;
            for (ci, &(cn0, cnc)) in chunks.iter().enumerate() {
                let s_cur = ci & 1;
                if ci + 1 < chunks.len() {
                    let s_nxt = s_cur ^ 1;
                    if ci >= 1 {
                        u_st.wait_event(&ev_g[s_nxt])?;
                    }
                    launch_unpack(u_st, w_fp4_ws[s_nxt], sw_swiz_ws[s_nxt], chunks[ci + 1].0, chunks[ci + 1].1)?;
                    ev_u[s_nxt].record(u_st)?;
                }
                stream.wait_event(&ev_u[s_cur])?;
                launch_gemm(w_fp4_ws[s_cur], sw_swiz_ws[s_cur], cn0, cnc)?;
                ev_g[s_cur].record(stream)?;
            }
        } else {
            for &(cn0, cnc) in &chunks {
                launch_unpack(stream, w_fp4_ws[0], sw_swiz_ws[0], cn0, cnc)?;
                launch_gemm(w_fp4_ws[0], sw_swiz_ws[0], cn0, cnc)?;
            }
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
            let fast_q4 = std::env::var("PULI_FAST_Q4")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
            let func = if fast_q4 && k.is_multiple_of(64) {
                &self.q4_gemm_m64_n64_fast
            } else {
                &self.q4_gemm_m64_n64_cp
            };
            if use_pdl {
                args.launch_pdl(func, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(func, grid, (256, 1, 1), 0, stream)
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

    // ---- R2 Kernel Launchers ----

    #[allow(clippy::too_many_arguments)]
    pub fn r2_ternary_m1_stream(
        &self,
        stream: &Stream,
        x_bf16: u64,
        mat: &TernaryDev,
        y: u64,
        use_ws512: bool,
        use_pdl: bool,
    ) -> EResult<()> {
        let base_smem = mat.k_pad + (mat.k_pad / 64) * 4 + (mat.k_pad / 16) * 2 + 1040;
        let smem = if use_ws512 {
            (base_smem + 8192) as u32
        } else {
            base_smem as u32
        };
        let mut args = KernelArgs::new();
        args.p(x_bf16)
            .p(mat.d.ptr())
            .p(mat.q.ptr())
            .p(mat.g.ptr())
            .p(mat.s.ptr())
            .p(mat.r.ptr())
            .p(y)
            .i(mat.n as i32)
            .i(mat.k as i32)
            .i(mat.k_pad as i32)
            .i(mat.s_stride as i32)
            .i(0i32) // runtime zero for after_ptr MSHR pacing
            .i(i32::from(use_pdl));
        if use_ws512 {
            let grid = (ceil_div(mat.n, 4).min(48), 1, 1);
            if use_pdl {
                args.launch_pdl(&self.r2_ternary_m1_ws512, grid, (512, 1, 1), smem, stream)
            } else {
                args.launch(&self.r2_ternary_m1_ws512, grid, (512, 1, 1), smem, stream)
            }
        } else {
            let grid = (ceil_div(mat.n, 8).min(48), 1, 1);
            if use_pdl {
                args.launch_pdl(&self.r2_ternary_m1_stream, grid, (256, 1, 1), smem, stream)
            } else {
                args.launch(&self.r2_ternary_m1_stream, grid, (256, 1, 1), smem, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_swiglu_m1_stream(
        &self,
        stream: &Stream,
        x_bf16: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        out_mid: u64,
        use_pdl: bool,
    ) -> EResult<()> {
        let single = align_up(gate.k_pad + (gate.k_pad / 64) * 4 + (gate.k_pad / 16) * 2, 16);
        let smem = (2 * single + 1040) as u32;
        let mut args = KernelArgs::new();
        args.p(x_bf16)
            .p(gate.d.ptr())
            .p(up.d.ptr())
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
            .i(0i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(gate.n, 8).min(48), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r2_swiglu_m1_stream, grid, (256, 1, 1), smem, stream)
        } else {
            args.launch(&self.r2_swiglu_m1_stream, grid, (256, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_qkvg_m1_fused(
        &self,
        stream: &Stream,
        x_bf16: u64,
        q: &TernaryDev,
        g: &TernaryDev,
        k: &KvProjDev,
        v: &KvProjDev,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        g_out: u64,
        kv_dim: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let (dk, kw, ks, ki8) = match k {
            KvProjDev::Q4 { q, s, d } => (d.ptr(), q.ptr(), s.ptr(), 0i32),
            KvProjDev::I8 { w, s, d } => (d.ptr(), w.ptr(), s.ptr(), 1i32),
        };
        let (dv, vw, vs, vi8) = match v {
            KvProjDev::Q4 { q, s, d } => (d.ptr(), q.ptr(), s.ptr(), 0i32),
            KvProjDev::I8 { w, s, d } => (d.ptr(), w.ptr(), s.ptr(), 1i32),
        };
        let phase1 = 1024 + 2 * q.k * 2;
        let single = align_up(q.k_pad + (q.k_pad / 64) * 4 + (q.k_pad / 16) * 2, 16);
        let phase2 = 1024 + 2 * single;
        let smem = phase1.max(phase2) as u32;
        let mut args = BigKernelArgs::new();
        args.p(x_bf16)
            .p(q.d.ptr())
            .p(dk)
            .p(dv)
            .p(g.d.ptr())
            .p(q.q.ptr())
            .p(q.g.ptr())
            .p(q.s.ptr())
            .p(q.r.ptr())
            .p(g.q.ptr())
            .p(g.g.ptr())
            .p(g.s.ptr())
            .p(g.r.ptr())
            .p(kw)
            .p(ks)
            .i(ki8)
            .p(vw)
            .p(vs)
            .i(vi8)
            .p(q_out)
            .p(k_out)
            .p(v_out)
            .p(g_out)
            .i(q.n as i32)
            .i(kv_dim as i32)
            .i(q.k as i32)
            .i(q.k_pad as i32)
            .i(q.s_stride as i32)
            .i(0i32)
            .i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.r2_qkvg_m1_fused, (48, 1, 1), (256, 1, 1), smem, stream)
        } else {
            args.launch(&self.r2_qkvg_m1_fused, (48, 1, 1), (256, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_fwht512_qkvg_i8_xsum(
        &self,
        stream: &Stream,
        x: u64,
        d: [u64; 4],
        xi_q: u64,
        xs_q: u64,
        xm_q: u64,
        o_k: u64,
        o_v: u64,
        xi_g: u64,
        xs_g: u64,
        xm_g: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(d[0]).p(d[1]).p(d[2]).p(d[3])
            .p(xi_q).p(xs_q).p(xm_q)
            .p(o_k).p(o_v)
            .p(xi_g).p(xs_g).p(xm_g)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 4, 1);
        if use_pdl {
            args.launch_pdl(&self.r2_fwht512_qkvg_i8_xsum, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r2_fwht512_qkvg_i8_xsum, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_fwht512_gu_i8_xsum(
        &self,
        stream: &Stream,
        x: u64,
        d0: u64,
        d1: u64,
        xi0: u64,
        xs0: u64,
        xm0: u64,
        xi1: u64,
        xs1: u64,
        xm1: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(d0).p(d1).p(xi0).p(xs0).p(xm0).p(xi1).p(xs1).p(xm1)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 2, 1);
        if use_pdl {
            args.launch_pdl(&self.r2_fwht512_gu_i8_xsum, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r2_fwht512_gu_i8_xsum, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_fwht512_i8_xsum(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        xi: u64,
        xs: u64,
        xm: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(d_f16).p(xi).p(xs).p(xm)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (k / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r2_fwht512_i8_xsum, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r2_fwht512_i8_xsum, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_swiglu_sep_fwht512_i8_xsum(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        d_f16: u64,
        xi: u64,
        xs: u64,
        xm: u64,
        m: usize,
        f_dim: usize,
        f_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(gate).p(up).p(d_f16).p(xi).p(xs).p(xm)
            .i(m as i32).i(f_dim as i32).i(f_pad as i32).i(i32::from(use_pdl));
        let grid = ((m * (f_dim / 512)) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r2_swiglu_sep_fwht512_i8_xsum, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r2_swiglu_sep_fwht512_i8_xsum, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_fwht512_rep4(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        out: u64,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let rep_stride_elems = align_up(k, 2048);
        let mut args = KernelArgs::new();
        args.p(x).p(d_f16).p(out).i(k as i32).i(rep_stride_elems as i32).i(i32::from(use_pdl));
        let grid = ((k / 512) as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r2_fwht512_rep4, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r2_fwht512_rep4, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_ternary_imma_g8_sk4(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        xm: u64,
        y_tmp_ws: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xi).p(xs).p(xm)
            .p(mat.q.ptr()).p(mat.g.ptr()).p(mat.s.ptr()).p(mat.r.ptr())
            .p(y_tmp_ws).i(m as i32).i(mat.n as i32).i(mat.k_pad as i32).i(mat.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(mat.n, 32), ceil_div(m, 16), 4);
        if use_pdl {
            args.launch_pdl(&self.r2_ternary_imma_g8_sk4, grid, (128, 1, 1), 0, stream)?;
        } else {
            args.launch(&self.r2_ternary_imma_g8_sk4, grid, (128, 1, 1), 0, stream)?;
        }
        let count = m * mat.n;
        let mut rargs = KernelArgs::new();
        rargs.p(y_tmp_ws).p(y).i(count as i32).i(i32::from(use_pdl));
        let rgrid = (ceil_div(count, 256), 1, 1);
        if use_pdl {
            rargs.launch_pdl(&self.r2_reduce_sk4_bf16, rgrid, (256, 1, 1), 0, stream)
        } else {
            rargs.launch(&self.r2_reduce_sk4_bf16, rgrid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_q4_linear(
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
        let mut args = KernelArgs::new();
        args.p(x).p(q4).p(scales).p(y)
            .i(m as i32).i(n as i32).i(k as i32)
            .f(out_mult).f(softcap).i(out_mode).i(i32::from(use_pdl));
        if n <= 512 && m <= 32 {
            let grid = (ceil_div(n, 8), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.r2_q4_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.r2_q4_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            }
        } else if m <= 16 {
            let grid = (ceil_div(n, 64).min(96), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.r2_q4_lmhead_m1_16, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.r2_q4_lmhead_m1_16, grid, (256, 1, 1), 0, stream)
            }
        } else if n >= 64 && m >= 64 {
            let grid = (ceil_div(n, 64), ceil_div(m, 64), 1);
            if use_pdl {
                args.launch_pdl(&self.r2_q4_gemm_m64_n64_cp, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.r2_q4_gemm_m64_n64_cp, grid, (256, 1, 1), 0, stream)
            }
        } else {
            let grid = (ceil_div(n, 64).min(96), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.r2_q4_lmhead_m1_16, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.r2_q4_lmhead_m1_16, grid, (256, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_i8_linear(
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
        args.p(x).p(w_i8).p(scales).p(y)
            .i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        if n <= 512 && m <= 32 {
            let grid = (ceil_div(n, 8), ceil_div(m, 16), 1);
            if use_pdl {
                args.launch_pdl(&self.r2_i8_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.r2_i8_gemm_m16_n8_sk8, grid, (256, 1, 1), 0, stream)
            }
        } else {
            let grid = (ceil_div(n, 64), ceil_div(m, 64), 1);
            let fast_q4 = std::env::var("PULI_FAST_Q4")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
            let func = if fast_q4 && k.is_multiple_of(64) && m >= 64 && n >= 64 {
                &self.i8_gemm_m64_n64_fast
            } else {
                &self.r2_i8_gemm_m64_n64_cp
            };
            if use_pdl {
                args.launch_pdl(func, grid, (256, 1, 1), 0, stream)
            } else {
                args.launch(func, grid, (256, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_ternary_w4a4_omma_prefill(
        &self,
        stream: &Stream,
        a_codes: u64,
        a_scales_swiz: u64,
        row_inv_dx: u64,
        mat: &TernaryDev,
        w_fp4_ws: u64,
        sw_swiz_ws: u64,
        y: u64,
        m: usize,
        max_chunk: usize,
    ) -> EResult<()> {
        let num_blks = mat.k_pad / 320;
        let m_pad = align_up(m, 128);
        let half_k = mat.k_pad / 2;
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
            debug_assert!(n_chunk.is_multiple_of(128));
            KernelArgs::new()
                .p(mat.q.ptr()).p(mat.g.ptr()).p(mat.s.ptr())
                .p(w_fp4_ws).p(sw_swiz_ws)
                .i(n0 as i32).i(n_chunk as i32).i(mat.k_pad as i32).i(mat.s_stride as i32)
                .launch(
                    &self.r2_unpack_ternary_tma_fp4,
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
            self.r2_nvfp4_tma_gemm.launch(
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
    pub fn r2_ternary_swiglu_w4a4_omma_prefill(
        &self,
        stream: &Stream,
        ag_codes: u64,
        ag_scales_swiz: u64,
        row_inv_dx_g: u64,
        au_codes: u64,
        au_scales_swiz: u64,
        row_inv_dx_u: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        w_fp4_ws: u64,
        sw_swiz_ws: u64,
        out_mid: u64,
        m: usize,
    ) -> EResult<()> {
        let num_blks = gate.k_pad / 320;
        let m_pad = align_up(m, 128);
        let half_k = gate.k_pad / 2;
        let ag_map: CUtensorMap = encode_tensor_map_2d_u8(
            ag_codes, m_pad, half_k, 128, 64, CU_TENSOR_MAP_SWIZZLE_64B,
        )?;
        let au_map: CUtensorMap = encode_tensor_map_2d_u8(
            au_codes, m_pad, half_k, 128, 64, CU_TENSOR_MAP_SWIZZLE_64B,
        )?;
        let mut f0 = 0usize;
        while f0 < gate.n {
            let n_chunk = (gate.n - f0).min(PULI_N_CHUNK_GU_FUSED);
            debug_assert!(n_chunk.is_multiple_of(128));
            KernelArgs::new()
                .p(gate.q.ptr()).p(gate.g.ptr()).p(gate.s.ptr())
                .p(up.q.ptr()).p(up.g.ptr()).p(up.s.ptr())
                .p(w_fp4_ws).p(sw_swiz_ws)
                .i(f0 as i32).i(n_chunk as i32).i(gate.k_pad as i32).i(gate.s_stride as i32)
                .launch(
                    &self.r2_unpack_gu_tma_fp4,
                    (ceil_div(n_chunk, 16), num_blks as u32, 2),
                    (128, 1, 1),
                    0,
                    stream,
                )?;
            let w_map64: CUtensorMap = encode_tensor_map_2d_u8(
                w_fp4_ws, 2 * n_chunk, half_k, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B,
            )?;
            let total_tiles = ceil_div(m, 128) * (n_chunk / 64) as u32;
            let grid_x = total_tiles.min(48);
            let mut asg_p = ag_scales_swiz;
            let mut asu_p = au_scales_swiz;
            let mut ws_p = sw_swiz_ws;
            let mut rdg_p = row_inv_dx_g;
            let mut rdu_p = row_inv_dx_u;
            let mut rg_p = gate.r.ptr();
            let mut ru_p = up.r.ptr();
            let mut y_p = out_mid;
            let mut m_i = m as i32;
            let mut ff_i = gate.n as i32;
            let mut f0_i = f0 as i32;
            let mut nc_i = n_chunk as i32;
            let mut kp_i = gate.k_pad as i32;
            let mut raw_params: [*mut std::ffi::c_void; 16] = [
                (&ag_map as *const CUtensorMap) as *mut _,
                (&au_map as *const CUtensorMap) as *mut _,
                (&w_map64 as *const CUtensorMap) as *mut _,
                (&mut asg_p as *mut u64) as *mut _,
                (&mut asu_p as *mut u64) as *mut _,
                (&mut ws_p as *mut u64) as *mut _,
                (&mut rdg_p as *mut u64) as *mut _,
                (&mut rdu_p as *mut u64) as *mut _,
                (&mut rg_p as *mut u64) as *mut _,
                (&mut ru_p as *mut u64) as *mut _,
                (&mut y_p as *mut u64) as *mut _,
                (&mut m_i as *mut i32) as *mut _,
                (&mut ff_i as *mut i32) as *mut _,
                (&mut f0_i as *mut i32) as *mut _,
                (&mut nc_i as *mut i32) as *mut _,
                (&mut kp_i as *mut i32) as *mut _,
            ];
            self.r2_nvfp4_tma_swiglu_gemm.launch(
                (grid_x, 1, 1),
                (384, 1, 1),
                PULI_R2_SW_SMEM_3,
                Some(stream),
                &mut raw_params,
            )?;
            f0 += n_chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_qk_prep_kv_store_fp8_graph(
        &self,
        stream: &Stream,
        q_in: u64,
        k_in: u64,
        v_in: u64,
        q_out: u64,
        k_fp8: u64,
        v_fp8: u64,
        k_scale: u64,
        v_scale: u64,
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
            .p(q_in).p(k_in).p(v_in).p(q_out)
            .p(k_fp8).p(v_fp8).p(k_scale).p(v_scale)
            .p(gp_ptr)
            .i(t_rows as i32).i(n_q as i32).i(n_kv as i32)
            .f(q_scale).f(eps).f(rope_theta).i(i32::from(is_swa))
            .launch(
                &self.r2_qk_prep_kv_store_fp8_graph,
                ((n_q + n_kv) as u32, t_rows as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_gqa_split_merge_gate_fp8_graph(
        &self,
        stream: &Stream,
        q: u64,
        k_fp8: u64,
        v_fp8: u64,
        k_scale: u64,
        v_scale: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        counters: u64,
        gate: u64,
        out: u64,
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
            .p(q).p(k_fp8).p(v_fp8).p(k_scale).p(v_scale)
            .p(part_out).p(part_m).p(part_l).p(counters)
            .p(gate).p(out).p(gp_ptr)
            .i(t_rows as i32).i(n_q as i32).i(n_kv as i32)
            .i(window_size as i32).i(i32::from(is_swa)).i(max_splits as i32)
            .launch(
                &self.r2_gqa_split_merge_gate_fp8_graph,
                (max_splits as u32, n_kv as u32, col_groups),
                (128, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r2_gqa_prefill_fp8_ref(
        &self,
        stream: &Stream,
        q: u64,
        k_fp8: u64,
        v_fp8: u64,
        k_scale: u64,
        v_scale: u64,
        gate: u64,
        out: u64,
        t_rows: usize,
        start_pos: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q).p(k_fp8).p(v_fp8).p(k_scale).p(v_scale).p(gate).p(out)
            .i(t_rows as i32).i(start_pos as i32).i(n_q as i32).i(n_kv as i32)
            .i(window_size as i32).i(ring_cap as i32)
            .launch(
                &self.r2_gqa_prefill_fp8_ref,
                (t_rows as u32, n_q as u32, 1),
                (32, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r3_ternary_m1_dp4a_safe(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        xsum: u64,
        mat: &TernaryDev,
        y: u64,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (1024 + mat.k_pad + (mat.k_pad / 64) * 4 + (mat.k_pad / 16) * 2) as u32;
        let mut args = KernelArgs::new();
        args.p(xi)
            .p(xs)
            .p(xsum)
            .p(mat.q.ptr())
            .p(mat.g.ptr())
            .p(mat.s.ptr())
            .p(mat.r.ptr())
            .p(y)
            .i(mat.n as i32)
            .i(mat.k_pad as i32)
            .i(mat.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(mat.n, 16), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r3_ternary_m1_dp4a_safe, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r3_ternary_m1_dp4a_safe, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r3_swiglu_m1_dp4a_safe(
        &self,
        stream: &Stream,
        xi_g: u64,
        xs_g: u64,
        xsum_g: u64,
        xi_u: u64,
        xs_u: u64,
        xsum_u: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        out_mid: u64,
        use_pdl: bool,
    ) -> EResult<()> {
        let one = align_up(gate.k_pad + (gate.k_pad / 64) * 4 + (gate.k_pad / 16) * 2, 16);
        let smem = (1024 + 2 * one) as u32;
        let mut args = KernelArgs::new();
        args.p(xi_g)
            .p(xs_g)
            .p(xsum_g)
            .p(xi_u)
            .p(xs_u)
            .p(xsum_u)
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
            .i(gate.k_pad as i32)
            .i(gate.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(gate.n, 16), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r3_swiglu_m1_dp4a_safe, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r3_swiglu_m1_dp4a_safe, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r3_ternary_m2_16_imma_fast(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        xsum: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        debug_assert!((2..=16).contains(&m));
        let mut args = KernelArgs::new();
        args.p(xi)
            .p(xs)
            .p(xsum)
            .p(mat.q.ptr())
            .p(mat.g.ptr())
            .p(mat.s.ptr())
            .p(mat.r.ptr())
            .p(y)
            .i(m as i32)
            .i(mat.n as i32)
            .i(mat.k_pad as i32)
            .i(mat.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(mat.n, 32), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r3_ternary_m2_16_imma_fast, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(&self.r3_ternary_m2_16_imma_fast, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r3_q4_m1_16_fast(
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
        let n_grp = k >> 6;
        let rows_per_cta = if n >= 65536 { 8usize } else { 4usize };
        let smem = if m == 1 {
            (n_grp * (72 * 2 + 4)) as u32
        } else {
            (m * n_grp * 4) as u32
        };
        let mut args = KernelArgs::new();
        let grid = (ceil_div(n, rows_per_cta), 1, 1);
        let block = (32, rows_per_cta as u32, 1);
        if m == 1 {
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
            if use_pdl {
                args.launch_pdl(&self.r3_q4_m1_fast, grid, block, smem, stream)
            } else {
                args.launch(&self.r3_q4_m1_fast, grid, block, smem, stream)
            }
        } else {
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
            if use_pdl {
                args.launch_pdl(&self.r3_q4_m2_16_fast, grid, block, smem, stream)
            } else {
                args.launch(&self.r3_q4_m2_16_fast, grid, block, smem, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r3_i8_m1_16_fast(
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
        let grid = (ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r3_i8_m1_16_fast, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.r3_i8_m1_16_fast, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r3_gqa_split_merge_gate_fp8_graph(
        &self,
        stream: &Stream,
        q_prep: u64,
        k_fp8: u64,
        v_fp8: u64,
        k_scale: u64,
        v_scale: u64,
        part_out: u64,
        part_m: u64,
        part_l: u64,
        counters: u64,
        gate: u64,
        out: u64,
        gp_ptr: u64,
        m: usize,
        n_q: usize,
        n_kv: usize,
        window_size: usize,
        is_swa: bool,
        max_splits: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(q_prep)
            .p(k_fp8)
            .p(v_fp8)
            .p(k_scale)
            .p(v_scale)
            .p(part_out)
            .p(part_m)
            .p(part_l)
            .p(counters)
            .p(gate)
            .p(out)
            .p(gp_ptr)
            .i(m as i32)
            .i(n_q as i32)
            .i(n_kv as i32)
            .i(window_size as i32)
            .i(i32::from(is_swa))
            .i(max_splits as i32)
            .launch(
                &self.r3_gqa_split_merge_gate_fp8_graph,
                (max_splits as u32, n_kv as u32, ceil_div(m, 4)),
                (512, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r4_ternary_m1_persist(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        mat: &TernaryDev,
        y: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (2304 + mat.k_pad + (mat.k_pad / 64) * 4) as u32;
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
        let grid = (ceil_div(mat.n, 16).min(grid_cap.max(1)), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r4_ternary_m1_persist, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r4_ternary_m1_persist, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r4_swiglu_m1_persist(
        &self,
        stream: &Stream,
        xi_g: u64,
        xs_g: u64,
        xi_u: u64,
        xs_u: u64,
        gate: &TernaryDev,
        up: &TernaryDev,
        out_mid: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let one = align_up(gate.k_pad + (gate.k_pad / 64) * 4, 16);
        let smem = (2304 + 2 * one) as u32;
        let mut args = KernelArgs::new();
        args.p(xi_g)
            .p(xs_g)
            .p(xi_u)
            .p(xs_u)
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
            .i(gate.k_pad as i32)
            .i(gate.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(gate.n, 16).min(grid_cap.max(1)), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r4_swiglu_m1_persist, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r4_swiglu_m1_persist, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r4_ternary_m2_16_imma_cp(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        mat: &TernaryDev,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xi)
            .p(xs)
            .p(mat.q.ptr())
            .p(mat.g.ptr())
            .p(mat.s.ptr())
            .p(mat.r.ptr())
            .p(y)
            .i(m as i32)
            .i(mat.n as i32)
            .i(mat.k_pad as i32)
            .i(mat.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(mat.n, 32), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r4_ternary_m2_16_imma_cp, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(&self.r4_ternary_m2_16_imma_cp, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r4_q4_m1_16_mma(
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
        let grid = (ceil_div(n, 64), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r4_q4_m1_16_mma, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.r4_q4_m1_16_mma, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r4_i8_m1_16_mma(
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
        let grid = (ceil_div(n, 32), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r4_i8_m1_16_mma, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(&self.r4_i8_m1_16_mma, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r5_fwht512_a4_2t(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x)
            .p(d_f16)
            .p(a_hi)
            .p(sa_hi)
            .p(a_lo)
            .p(sa_lo)
            .p(row_dx)
            .i(m as i32)
            .i(k as i32)
            .i(k_pad as i32)
            .i(i32::from(use_pdl));
        let grid = (m as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r5_fwht512_a4_2t, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.r5_fwht512_a4_2t, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r5_swiglu_sep_fwht512_a4_2t(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        d_f16: u64,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        m: usize,
        f: usize,
        f_pad: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(gate)
            .p(up)
            .p(d_f16)
            .p(a_hi)
            .p(sa_hi)
            .p(a_lo)
            .p(sa_lo)
            .p(row_dx)
            .i(m as i32)
            .i(f as i32)
            .i(f_pad as i32)
            .i(i32::from(use_pdl));
        let grid = (m as u32, 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r5_swiglu_sep_fwht512_a4_2t, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.r5_swiglu_sep_fwht512_a4_2t, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r5_ternary_m1_16_omma(
        &self,
        stream: &Stream,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        w: &TernaryDev,
        y: u64,
        m: usize,
        two_term: bool,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(a_hi)
            .p(sa_hi)
            .p(a_lo)
            .p(sa_lo)
            .p(row_dx)
            .p(w.q.ptr())
            .p(w.g.ptr())
            .p(w.s.ptr())
            .p(w.r.ptr())
            .p(y)
            .i(m as i32)
            .i(w.n as i32)
            .i(w.k_pad as i32)
            .i(w.s_stride as i32)
            .i(i32::from(use_pdl));
        let grid = (ceil_div(w.n, 32), 1, 1);
        let func = if two_term {
            &self.r5_ternary_m1_16_omma_2t
        } else {
            &self.r5_ternary_m1_16_omma_1t
        };
        if use_pdl {
            args.launch_pdl(func, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(func, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r5_ternary_m1_v4(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        xsum: u64,
        w: &TernaryDev,
        y: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (1024 + w.k_pad + (w.k_pad >> 6) * 4 + (w.k_pad >> 4) * 2) as u32;
        let max_g = ceil_div(w.n, 16);
        let grid = (max_g.min(grid_cap.max(1)), 1, 1);
        let mut args = KernelArgs::new();
        args.p(xi)
            .p(xs)
            .p(xsum)
            .p(w.q.ptr())
            .p(w.g.ptr())
            .p(w.s.ptr())
            .p(w.r.ptr())
            .p(y)
            .i(w.n as i32)
            .i(w.k_pad as i32)
            .i(w.s_stride as i32)
            .i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.r5_ternary_m1_v4, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r5_ternary_m1_v4, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r5_swiglu_m1_v4(
        &self,
        stream: &Stream,
        xi_g: u64,
        xs_g: u64,
        xsm_g: u64,
        xi_u: u64,
        xs_u: u64,
        xsm_u: u64,
        wg: &TernaryDev,
        wu: &TernaryDev,
        out_mid: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let h_pad = wg.k_pad;
        let one = (h_pad + (h_pad >> 6) * 4 + (h_pad >> 4) * 2 + 15) & !15usize;
        let smem = (1024 + 2 * one) as u32;
        let max_g = ceil_div(wg.n, 16);
        let grid = (max_g.min(grid_cap.max(1)), 1, 1);
        let mut args = BigKernelArgs::new();
        args.p(xi_g)
            .p(xs_g)
            .p(xsm_g)
            .p(xi_u)
            .p(xs_u)
            .p(xsm_u)
            .p(wg.q.ptr())
            .p(wg.g.ptr())
            .p(wg.s.ptr())
            .p(wg.r.ptr())
            .p(wu.q.ptr())
            .p(wu.g.ptr())
            .p(wu.s.ptr())
            .p(wu.r.ptr())
            .p(out_mid)
            .i(wg.n as i32)
            .i(h_pad as i32)
            .i(wg.s_stride as i32)
            .i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.r5_swiglu_m1_v4, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r5_swiglu_m1_v4, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r6_fwht512_a4(
        &self,
        stream: &Stream,
        x: u64,
        d_f16: u64,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        m: usize,
        k: usize,
        k_pad: usize,
        two_term: bool,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (k * 2) as u32;
        let func = if two_term { &self.r6_fwht512_a4_2t } else { &self.r6_fwht512_a4_1t };
        let mut args = KernelArgs::new();
        args.p(x).p(d_f16).p(a_hi).p(sa_hi).p(a_lo).p(sa_lo).p(row_dx)
            .i(m as i32).i(k as i32).i(k_pad as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(func, (m as u32, 1, 1), (512, 1, 1), smem, stream)
        } else {
            args.launch(func, (m as u32, 1, 1), (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r6_swiglu_sep_fwht512_a4(
        &self,
        stream: &Stream,
        gate: u64,
        up: u64,
        d_f16: u64,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        m: usize,
        f: usize,
        f_pad: usize,
        two_term: bool,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (f * 2) as u32;
        let func = if two_term {
            &self.r6_swiglu_sep_fwht512_a4_2t
        } else {
            &self.r6_swiglu_sep_fwht512_a4_1t
        };
        let mut args = KernelArgs::new();
        args.p(gate).p(up).p(d_f16).p(a_hi).p(sa_hi).p(a_lo).p(sa_lo).p(row_dx)
            .i(m as i32).i(f as i32).i(f_pad as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(func, (m as u32, 1, 1), (512, 1, 1), smem, stream)
        } else {
            args.launch(func, (m as u32, 1, 1), (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r6_ternary_m1_16_omma(
        &self,
        stream: &Stream,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        w: &TernaryDev,
        y: u64,
        m: usize,
        two_term: bool,
        w2: bool,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(a_hi).p(sa_hi).p(a_lo).p(sa_lo).p(row_dx)
            .p(w.q.ptr()).p(w.g.ptr()).p(w.s.ptr()).p(w.r.ptr()).p(y)
            .i(m as i32).i(w.n as i32).i(w.k_pad as i32).i(w.s_stride as i32)
            .i(i32::from(use_pdl));
        let (func, grid, block) = match (two_term, w2) {
            (false, false) => (&self.r6_ternary_m1_16_omma_1t, (ceil_div(w.n, 32), 1, 1), (128, 1, 1)),
            (true, false)  => (&self.r6_ternary_m1_16_omma_2t, (ceil_div(w.n, 32), 1, 1), (128, 1, 1)),
            (false, true)  => (&self.r6_ternary_m1_16_omma_1t_w2, (ceil_div(w.n, 16), 1, 1), (64, 1, 1)),
            (true, true)   => (&self.r6_ternary_m1_16_omma_2t_w2, (ceil_div(w.n, 16), 1, 1), (64, 1, 1)),
        };
        if use_pdl {
            args.launch_pdl(func, grid, block, 0, stream)
        } else {
            args.launch(func, grid, block, 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r6_q4_lmhead_ef(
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
        let mut args = KernelArgs::new();
        args.p(x).p(q4).p(scales).p(y)
            .i(m as i32).i(n as i32).i(k as i32)
            .f(out_mult).f(softcap).i(out_mode).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 32), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r6_q4_lmhead_ef, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(&self.r6_q4_lmhead_ef, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r6_ternary_m1_v4_ku2(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        xsum: u64,
        w: &TernaryDev,
        y: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (1024 + w.k_pad + (w.k_pad >> 6) * 4 + (w.k_pad >> 4) * 2) as u32;
        let max_g = ceil_div(w.n, 16);
        let grid = (max_g.min(grid_cap.max(1)), 1, 1);
        let mut args = KernelArgs::new();
        args.p(xi).p(xs).p(xsum).p(w.q.ptr()).p(w.g.ptr()).p(w.s.ptr()).p(w.r.ptr()).p(y)
            .i(w.n as i32).i(w.k_pad as i32).i(w.s_stride as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.r6_ternary_m1_v4_ku2, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r6_ternary_m1_v4_ku2, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r6_swiglu_m1_v4_ku2(
        &self,
        stream: &Stream,
        xi_g: u64,
        xs_g: u64,
        xsm_g: u64,
        xi_u: u64,
        xs_u: u64,
        xsm_u: u64,
        wg: &TernaryDev,
        wu: &TernaryDev,
        out_mid: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let h_pad = wg.k_pad;
        let one = (h_pad + (h_pad >> 6) * 4 + (h_pad >> 4) * 2 + 15) & !15usize;
        let smem = (1024 + 2 * one) as u32;
        let max_g = ceil_div(wg.n, 16);
        let grid = (max_g.min(grid_cap.max(1)), 1, 1);
        let mut args = BigKernelArgs::new();
        args.p(xi_g).p(xs_g).p(xsm_g).p(xi_u).p(xs_u).p(xsm_u)
            .p(wg.q.ptr()).p(wg.g.ptr()).p(wg.s.ptr()).p(wg.r.ptr())
            .p(wu.q.ptr()).p(wu.g.ptr()).p(wu.s.ptr()).p(wu.r.ptr())
            .p(out_mid).i(wg.n as i32).i(h_pad as i32).i(wg.s_stride as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.r6_swiglu_m1_v4_ku2, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.r6_swiglu_m1_v4_ku2, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r7_ternary_m1_16_omma(
        &self,
        stream: &Stream,
        a_hi: u64,
        sa_hi: u64,
        a_lo: u64,
        sa_lo: u64,
        row_dx: u64,
        w: &TernaryDev,
        y: u64,
        m: usize,
        two_term: bool,
        use_w2_for_large_k: bool,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(a_hi).p(sa_hi).p(a_lo).p(sa_lo).p(row_dx)
            .p(w.q.ptr()).p(w.g.ptr()).p(w.s.ptr()).p(w.r.ptr()).p(y)
            .i(m as i32).i(w.n as i32).i(w.k_pad as i32).i(w.s_stride as i32)
            .i(i32::from(use_pdl));
        let (func, grid, block) = if !two_term {
            (&self.r7_omma_1t_w2_r2, (ceil_div(w.n, 32), 1, 1), (64, 1, 1))
        } else if use_w2_for_large_k && w.k_pad > 8192 {
            (&self.r7_omma_2t_w2_r2, (ceil_div(w.n, 32), 1, 1), (64, 1, 1))
        } else {
            (&self.r7_omma_2t_r2, (ceil_div(w.n, 64), 1, 1), (128, 1, 1))
        };
        if use_pdl {
            args.launch_pdl(func, grid, block, 0, stream)
        } else {
            args.launch(func, grid, block, 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r7_kv_q4_w1(
        &self,
        stream: &Stream,
        x: u64,
        q4: u64,
        scales: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(q4).p(scales).p(y).i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r7_kv_q4_w1, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r7_kv_q4_w1, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r8_kv_q4_sk4(
        &self,
        stream: &Stream,
        x: u64,
        q4: u64,
        scales: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(q4).p(scales).p(y).i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r8_kv_q4_sk4, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(&self.r8_kv_q4_sk4, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r8_kv_i8_sk4(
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
        args.p(x).p(w_i8).p(scales).p(y).i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r8_kv_i8_sk4, grid, (128, 1, 1), 0, stream)
        } else {
            args.launch(&self.r8_kv_i8_sk4, grid, (128, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r7_kv_i8_w1(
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
        args.p(x).p(w_i8).p(scales).p(y).i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r7_kv_i8_w1, grid, (32, 1, 1), 0, stream)
        } else {
            args.launch(&self.r7_kv_i8_w1, grid, (32, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn r7_q4_lmhead_ef_w8(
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
        let mut args = KernelArgs::new();
        args.p(x).p(q4).p(scales).p(y)
            .i(m as i32).i(n as i32).i(k as i32)
            .f(out_mult).f(softcap).i(out_mode).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 64), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.r7_q4_lmhead_ef_w8, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.r7_q4_lmhead_ef_w8, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_ternary_m1_dp4a_exact(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        xsum: u64,
        w: &TernaryDev,
        y: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let smem = (w.k_pad + (w.k_pad >> 6) * 4 + (w.k_pad >> 4) * 2) as u32;
        let max_g = ceil_div(w.n, 16);
        let grid = (max_g.min(grid_cap.max(1)), 1, 1);
        let mut args = KernelArgs::new();
        args.p(xi).p(xs).p(xsum).p(w.q.ptr()).p(w.g.ptr()).p(w.s.ptr()).p(w.r.ptr()).p(y)
            .i(w.n as i32).i(w.k_pad as i32).i(w.s_stride as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.w1_ternary_m1_dp4a_exact, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.w1_ternary_m1_dp4a_exact, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_qgate_m1_dp4a_exact(
        &self,
        stream: &Stream,
        xiq: u64,
        xsq: u64,
        xmq: u64,
        xig: u64,
        xsg: u64,
        xmg: u64,
        wq: &TernaryDev,
        wg: &TernaryDev,
        yq: u64,
        yg: u64,
        use_pdl: bool,
    ) -> EResult<()> {
        let k_pad = wq.k_pad;
        let smem = (k_pad + (k_pad >> 6) * 4 + (k_pad >> 4) * 2) as u32;
        let grid = (2 * ceil_div(wq.n, 16), 1, 1);
        let mut args = BigKernelArgs::new();
        args.p(xiq).p(xsq).p(xmq).p(xig).p(xsg).p(xmg)
            .p(wq.q.ptr()).p(wq.g.ptr()).p(wq.s.ptr()).p(wq.r.ptr()).p(yq)
            .p(wg.q.ptr()).p(wg.g.ptr()).p(wg.s.ptr()).p(wg.r.ptr()).p(yg)
            .i(wq.n as i32).i(k_pad as i32).i(wq.s_stride as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.w1_qgate_m1_dp4a_exact, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.w1_qgate_m1_dp4a_exact, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_swiglu_m1_dp4a_exact(
        &self,
        stream: &Stream,
        xi_g: u64,
        xs_g: u64,
        xsm_g: u64,
        xi_u: u64,
        xs_u: u64,
        xsm_u: u64,
        wg: &TernaryDev,
        wu: &TernaryDev,
        out_mid: u64,
        grid_cap: u32,
        use_pdl: bool,
    ) -> EResult<()> {
        let h_pad = wg.k_pad;
        let one = (h_pad + (h_pad >> 6) * 4 + (h_pad >> 4) * 2 + 15) & !15usize;
        let smem = (2 * one) as u32;
        let max_g = ceil_div(wg.n, 16);
        let grid = (max_g.min(grid_cap.max(1)), 1, 1);
        let mut args = BigKernelArgs::new();
        args.p(xi_g).p(xs_g).p(xsm_g).p(xi_u).p(xs_u).p(xsm_u)
            .p(wg.q.ptr()).p(wg.g.ptr()).p(wg.s.ptr()).p(wg.r.ptr())
            .p(wu.q.ptr()).p(wu.g.ptr()).p(wu.s.ptr()).p(wu.r.ptr())
            .p(out_mid).i(wg.n as i32).i(h_pad as i32).i(wg.s_stride as i32).i(i32::from(use_pdl));
        if use_pdl {
            args.launch_pdl(&self.w1_swiglu_m1_dp4a_exact, grid, (512, 1, 1), smem, stream)
        } else {
            args.launch(&self.w1_swiglu_m1_dp4a_exact, grid, (512, 1, 1), smem, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_ternary_m16_imma(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        w: &TernaryDev,
        part: u64,
        part_bytes: usize,
        counters: u64,
        y: u64,
        m: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let grid_x_sk8 = ceil_div(w.n, 128);
        let need_part = 8 * m * w.n * 4;
        if need_part <= part_bytes && grid_x_sk8 <= 1024 {
            let mut args = KernelArgs::new();
            args.p(xi).p(xs).p(w.q.ptr()).p(w.g.ptr()).p(w.s.ptr()).p(w.r.ptr())
                .p(part).p(counters).p(y)
                .i(m as i32).i(w.n as i32).i(w.k_pad as i32).i(w.s_stride as i32).i(i32::from(use_pdl));
            if use_pdl {
                args.launch_pdl(&self.w1_ternary_m16_imma_sk8, (grid_x_sk8, 8, 1), (256, 1, 1), 0, stream)
            } else {
                args.launch(&self.w1_ternary_m16_imma_sk8, (grid_x_sk8, 8, 1), (256, 1, 1), 0, stream)
            }
        } else {
            let grid_x = ceil_div(w.n, 32);
            let mut args = KernelArgs::new();
            args.p(xi).p(xs).p(w.q.ptr()).p(w.g.ptr()).p(w.s.ptr()).p(w.r.ptr()).p(y)
                .i(m as i32).i(w.n as i32).i(w.k_pad as i32).i(w.s_stride as i32).i(i32::from(use_pdl));
            if use_pdl {
                args.launch_pdl(&self.w1_ternary_m16_imma_sk1, (grid_x, 1, 1), (128, 1, 1), 0, stream)
            } else {
                args.launch(&self.w1_ternary_m16_imma_sk1, (grid_x, 1, 1), (128, 1, 1), 0, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_q4_lmhead_v8(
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
        let mut args = KernelArgs::new();
        args.p(x).p(q4).p(scales).p(y)
            .i(m as i32).i(n as i32).i(k as i32)
            .f(out_mult).f(softcap).i(out_mode).i(i32::from(use_pdl));
        let grid = (ceil_div(n, 128).min(96), 1, 1);
        let func = if m == 1 { &self.w1_q4_lmhead_v8_m1 } else { &self.w1_q4_lmhead_v8_smx };
        if use_pdl {
            args.launch_pdl(func, grid, (512, 1, 1), 0, stream)
        } else {
            args.launch(func, grid, (512, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_kv_q4_fused_sk8(
        &self,
        stream: &Stream,
        xk: u64,
        qk: u64,
        sk: u64,
        yk: u64,
        xv: u64,
        qv: u64,
        sv: u64,
        yv: u64,
        m: usize,
        n: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xk).p(qk).p(sk).p(yk).p(xv).p(qv).p(sv).p(yv)
            .i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (2 * ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.w1_kv_q4_fused_sk8, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.w1_kv_q4_fused_sk8, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_kv_i8_fused_sk8(
        &self,
        stream: &Stream,
        xk: u64,
        wk: u64,
        sk: u64,
        yk: u64,
        xv: u64,
        wv: u64,
        sv: u64,
        yv: u64,
        m: usize,
        n: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xk).p(wk).p(sk).p(yk).p(xv).p(wv).p(sv).p(yv)
            .i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (2 * ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.w1_kv_i8_fused_sk8, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.w1_kv_i8_fused_sk8, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1_kv_q4i8_fused_sk8(
        &self,
        stream: &Stream,
        x_q4: u64,
        w_q4: u64,
        s_q4: u64,
        y_q4: u64,
        x_i8: u64,
        w_i8: u64,
        s_i8: u64,
        y_i8: u64,
        m: usize,
        n: usize,
        k: usize,
        use_pdl: bool,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x_q4).p(w_q4).p(s_q4).p(y_q4).p(x_i8).p(w_i8).p(s_i8).p(y_i8)
            .i(m as i32).i(n as i32).i(k as i32).i(i32::from(use_pdl));
        let grid = (2 * ceil_div(n, 8), 1, 1);
        if use_pdl {
            args.launch_pdl(&self.w1_kv_q4i8_fused_sk8, grid, (256, 1, 1), 0, stream)
        } else {
            args.launch(&self.w1_kv_q4i8_fused_sk8, grid, (256, 1, 1), 0, stream)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1b_fwht512_kv_i8_rx1(
        &self,
        stream: &Stream,
        x: u64,
        dk: u64,
        dv: u64,
        ok: u64,
        sk: u64,
        ov: u64,
        sv: u64,
        m: usize,
        k: usize,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(x).p(dk).p(dv).p(ok).p(sk).p(ov).p(sv).i(m as i32).i(k as i32);
        args.launch(&self.w1b_fwht512_kv_i8_rx1, (m as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1b_fwht512_gkv(
        &self,
        stream: &Stream,
        x: u64,
        dg: u64,
        dk: u64,
        dv: u64,
        out_codes: u64,
        out_sc_swiz: u64,
        row_inv_dx: u64,
        ok: u64,
        sk: u64,
        ov: u64,
        sv: u64,
        m: usize,
        k: usize,
        k_pad: usize,
    ) -> EResult<()> {
        let m_pad = m.next_multiple_of(128) as u32;
        let smem = (k * 2) as u32;
        let mut args = BigKernelArgs::new();
        args.p(x).p(dg).p(dk).p(dv)
            .p(out_codes).p(out_sc_swiz).p(row_inv_dx)
            .p(ok).p(sk).p(ov).p(sv)
            .i(m as i32).i(k as i32).i(k_pad as i32);
        args.launch(&self.w1b_fwht512_gkv, (m_pad, 1, 1), (256, 1, 1), smem, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1b_q4_kv_imma_64x256_3s(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        w: u64,
        ws: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xi).p(xs).p(w).p(ws).p(y).i(m as i32).i(n as i32).i(k as i32);
        let grid = (ceil_div(n, 256), ceil_div(m, 64), 1);
        args.launch(&self.w1b_q4_kv_imma_64x256_3s, grid, (256, 1, 1), 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w1b_i8_kv_imma_64x64_3s(
        &self,
        stream: &Stream,
        xi: u64,
        xs: u64,
        w: u64,
        ws: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        let mut args = KernelArgs::new();
        args.p(xi).p(xs).p(w).p(ws).p(y).i(m as i32).i(n as i32).i(k as i32);
        let grid = (ceil_div(n, 64), ceil_div(m, 64), 1);
        args.launch(&self.w1b_i8_kv_imma_64x64_3s, grid, (256, 1, 1), 0, stream)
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

/// Native FP8 E4M3 + per-(pos, kv_head) FP32 scale KV cache for Loyal-Puli-30B.
/// Cuts 64K full KV from `832.0 MiB` -> `429.0 MiB` (plus removes `66 MiB` workspace!),
/// unlocking `ctx=65536 + df=true` with `>= 1.25 GiB` VRAM free (`max_chunk=1536`)!
pub struct PuliKvFp8 {
    pub swa_k: Vec<DeviceBuf>,
    pub swa_v: Vec<DeviceBuf>,
    pub swa_ks: Vec<DeviceBuf>,
    pub swa_vs: Vec<DeviceBuf>,
    pub full_k: Vec<DeviceBuf>,
    pub full_v: Vec<DeviceBuf>,
    pub full_ks: Vec<DeviceBuf>,
    pub full_vs: Vec<DeviceBuf>,
    pub slot_idx: Vec<usize>,
}

impl PuliKvFp8 {
    pub fn alloc(cfg: &MuseConfig, max_ctx: usize, swa_ring_cap: usize) -> EResult<Self> {
        let kv_width = cfg.num_kv_heads * cfg.head_dim; // 1 byte/elem FP8 E4M3!
        let sc_width = cfg.num_kv_heads * 4; // per-head FP32 scale
        let mut swa_k = Vec::new();
        let mut swa_v = Vec::new();
        let mut swa_ks = Vec::new();
        let mut swa_vs = Vec::new();
        let mut full_k = Vec::new();
        let mut full_v = Vec::new();
        let mut full_ks = Vec::new();
        let mut full_vs = Vec::new();
        let mut slot_idx = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            if cfg.is_sliding[l] {
                slot_idx.push(swa_k.len());
                swa_k.push(DeviceBuf::alloc(swa_ring_cap * kv_width)?);
                swa_v.push(DeviceBuf::alloc(swa_ring_cap * kv_width)?);
                swa_ks.push(DeviceBuf::alloc(swa_ring_cap * sc_width)?);
                swa_vs.push(DeviceBuf::alloc(swa_ring_cap * sc_width)?);
            } else {
                slot_idx.push(full_k.len());
                full_k.push(DeviceBuf::alloc(max_ctx * kv_width)?);
                full_v.push(DeviceBuf::alloc(max_ctx * kv_width)?);
                full_ks.push(DeviceBuf::alloc(max_ctx * sc_width)?);
                full_vs.push(DeviceBuf::alloc(max_ctx * sc_width)?);
            }
        }
        Ok(PuliKvFp8 {
            swa_k,
            swa_v,
            swa_ks,
            swa_vs,
            full_k,
            full_v,
            full_ks,
            full_vs,
            slot_idx,
        })
    }

    #[inline]
    pub fn layer_ptrs(&self, layer: usize, is_swa: bool) -> (u64, u64, u64, u64) {
        let idx = self.slot_idx[layer];
        if is_swa {
            (
                self.swa_k[idx].ptr(),
                self.swa_v[idx].ptr(),
                self.swa_ks[idx].ptr(),
                self.swa_vs[idx].ptr(),
            )
        } else {
            (
                self.full_k[idx].ptr(),
                self.full_v[idx].ptr(),
                self.full_ks[idx].ptr(),
                self.full_vs[idx].ptr(),
            )
        }
    }
}

/// Scratch buffers, compiled kernels, native FP8 KV, and captured 52-layer VRAM CUDA Graphs for Puli.
/// Attention-phase buffers alias `gate_buf` / `up_buf` (non-overlapping lifetimes) so
/// `max_chunk = 2048` (16K) / `1536` (64K + DFlash2) fits comfortably above the 1.0 GiB floor!
pub struct PuliState {
    pub weights: PuliWeights,
    pub kernels: PuliKernels,
    pub kv_fp8: PuliKvFp8,
    pub max_chunk: usize,
    pub use_ws512_m1: bool,
    pub use_r2_decode: bool,
    pub use_r2_prefill: bool,
    pub use_r3_decode: bool,
    pub use_r4_decode: bool,
    /// R5 mode: 0=off, 1=omma1t, 2=omma2t, 3=v4_omma1t, 4=v4_omma2t
    pub r5_mode: u8,
    /// R6 mode: 0=off, 1=omma1t, 2=omma2t, 3=omma1t_w2, 4=omma2t_w2, 5=v4_omma1t, 6=v4_omma2t
    pub r6_mode: u8,
    pub r6_exact_kvlm: bool,
    pub use_r7_decode: bool,
    pub use_w1_exact: bool,
    pub use_w1b_kv_imma: bool,
    pub m1_grid_cap: u32,
    pub gqa_splits: usize,
    q_bytes: usize,
    kv_bytes: usize,
    h_bytes: usize,
    au_codes_off: usize,
    au_scales_off: usize,
    au_row_off: usize,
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
    pub w_fp4_ws2: Option<DeviceBuf>,
    pub sw_kmaj_ws2: Option<DeviceBuf>,
    pub unpack_stream: Stream,
    pub ev_unpack_start: Event,
    pub ev_unpack_done: [Event; 2],
    pub ev_gemm_done: [Event; 2],
    pub use_2s_unpack: bool,
    pub xi_buf: DeviceBuf,
    pub xs_buf: DeviceBuf,
    pub xsum_buf: DeviceBuf,
    pub xi_buf2: DeviceBuf,
    pub xs_buf2: DeviceBuf,
    pub xsum_buf2: DeviceBuf,
    pub part_out: DeviceBuf,
    pub part_m: DeviceBuf,
    pub part_l: DeviceBuf,
    pub gqa_counters: DeviceBuf,
    pub w1_sk_counters: DeviceBuf,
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
    // Non-overlapping FFN gate+up fused TMA A_up aliases inside `up_buf` (0 extra VRAM!)
    pub fn au_codes_ptr(&self) -> u64 { self.up_buf.ptr() + self.au_codes_off as u64 }
    pub fn au_scales_ptr(&self) -> u64 { self.up_buf.ptr() + self.au_scales_off as u64 }
    pub fn au_row_scales_ptr(&self) -> u64 { self.up_buf.ptr() + self.au_row_off as u64 }
    // Non-overlapping 2-term activation pack offsets inside `a_codes` / `a_scales_kmaj` (M <= 16)
    pub fn a_lo_codes_ptr(&self) -> u64 { self.a_codes.ptr() + 262_144 }
    pub fn sa_lo_scales_ptr(&self) -> u64 { self.a_scales_kmaj.ptr() + 32_768 }

    pub fn alloc(
        weights: PuliWeights,
        cfg: &MuseConfig,
        max_chunk: usize,
        max_ctx: usize,
        max_verify_cols: usize,
        decode_splits: usize,
        swa_ring_cap: usize,
    ) -> EResult<Self> {
        let l2_pin_mb: usize = std::env::var("PULI_L2_PIN_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let _ = nemochonk_cuda::set_persisting_l2_cache_size(l2_pin_mb << 20);
        let kernels = PuliKernels::load()?;
        let kv_fp8 = PuliKvFp8::alloc(cfg, max_ctx, swa_ring_cap)?;
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let (vfree_c, _) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
        let max_chunk_64k = std::env::var("PULI_64K_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(
                // Keep >= 1.0 GiB free even when DFlash2 (~2.0 GiB) loads after PuliState::alloc!
                if vfree_c >= (3100usize << 20) { 2048 } else { 1536 },
            );
        let max_chunk = if max_ctx > 32768 {
            max_chunk.min(max_chunk_64k)
        } else {
            max_chunk
        };
        let q_bytes = max_chunk * q_dim * 2;
        let kv_bytes = max_chunk * kv_dim * 2;
        let h_bytes = max_chunk * h * 2;
        let f_bytes = max_chunk * f * 2;
        assert!(4 * q_bytes + 2 * kv_bytes <= f_bytes);
        assert!(q_bytes + 2 * h_bytes <= f_bytes);
        let m_pad = align_up(max_chunk, 128);
        let h_pad = align_up(h, 320);
        let f_pad = align_up(f, 320);
        let au_codes_off = 0usize;
        let au_codes_len = m_pad * (h_pad / 2);
        let au_scales_off = align_up(au_codes_off + au_codes_len, 1024);
        let au_scales_len = m_pad * (h_pad / 64) * 4;
        let au_row_off = align_up(au_scales_off + au_scales_len, 256);
        let au_row_len = m_pad * 4;
        assert!(au_row_off + au_row_len <= f_bytes);

        let opt_chunks = std::env::var("PULI_OPT_CHUNKS")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let md_chunk = if opt_chunks {
            std::env::var("PULI_NC_MD")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(3328)
        } else {
            PULI_N_CHUNK_LARGE_K
        };
        let mgu_chunk = if opt_chunks {
            std::env::var("PULI_NC_MGU")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4992)
        } else {
            PULI_N_CHUNK_SMALL_K
        };
        let o_chunk = if opt_chunks {
            std::env::var("PULI_NC_O")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(6656)
        } else {
            PULI_N_CHUNK_O
        };
        let max_w_fp4 = (2 * PULI_N_CHUNK_GU_FUSED * (h_pad / 2))
            .max(md_chunk * (f_pad / 2))
            .max(mgu_chunk * (h_pad / 2))
            .max(o_chunk * (align_up(q_dim, 320) / 2))
            .max(PULI_N_CHUNK_SMALL_K * (h_pad / 2));
        let max_sw = (2 * PULI_N_CHUNK_GU_FUSED * (h_pad / 64) * 4)
            .max(md_chunk * (f_pad / 64) * 4)
            .max(mgu_chunk * (h_pad / 64) * 4)
            .max(o_chunk * (align_up(q_dim, 320) / 64) * 4)
            .max(PULI_N_CHUNK_SMALL_K * (h_pad / 64) * 4);
        let use_2s_unpack = std::env::var("PULI_2S_UNPACK")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let (vfree_ws, _) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
        let alloc_ws2 = use_2s_unpack && vfree_ws >= ((1100usize << 20) + max_w_fp4 + max_sw);
        let w_fp4_ws2 = if alloc_ws2 {
            Some(DeviceBuf::alloc(max_w_fp4)?)
        } else {
            None
        };
        let sw_kmaj_ws2 = if alloc_ws2 {
            Some(DeviceBuf::alloc(max_sw)?)
        } else {
            None
        };
        let unpack_stream = Stream::new(1)?; // CU_STREAM_NON_BLOCKING
        let ev_unpack_start = Event::new()?;
        let ev_unpack_done = [Event::new()?, Event::new()?];
        let ev_gemm_done = [Event::new()?, Event::new()?];
        let cnt_bytes = (max_verify_cols.max(64) / 4) * cfg.num_kv_heads * 4;
        let gqa_counters = DeviceBuf::alloc(cnt_bytes)?;
        gqa_counters.copy_from_host(&vec![0u8; cnt_bytes])?;
        let w1_sk_counters = DeviceBuf::alloc(4096)?;
        w1_sk_counters.copy_from_host(&[0u8; 4096])?;
        let use_ws512_m1 = std::env::var("PULI_M1_WS512")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let use_r2_decode = std::env::var("PULI_R2_DECODE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let use_r2_prefill = std::env::var("PULI_R2_PREFILL")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let use_r3_decode = std::env::var("PULI_R3_DECODE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let use_r4_decode = std::env::var("PULI_R4_DECODE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let r5_mode: u8 = match std::env::var("PULI_R5_MODE").ok().as_deref() {
            Some("0") | Some("off") | Some("OFF") => 0,
            Some("omma1t") | Some("1") => 1,
            Some("omma2t") | Some("2") => 2,
            Some("v4_omma1t") | Some("3") => 3,
            Some("v4_omma2t") | Some("4") => 4,
            _ => 2,
        };
        let r6_mode: u8 = match std::env::var("PULI_R6_MODE").ok().as_deref() {
            Some("0") | Some("off") | Some("OFF") => 0,
            Some("omma1t") | Some("1") => 1,
            Some("omma2t") | Some("2") => 2,
            Some("omma1t_w2") | Some("3") => 3,
            Some("omma2t_w2") | Some("4") => 4,
            Some("v4_omma1t") | Some("5") => 5,
            Some("v4_omma2t") | Some("6") => 6,
            _ => 2,
        };
        let r6_exact_kvlm = std::env::var("PULI_R6_EXACT_KVLM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let use_r7_decode = std::env::var("PULI_R7_DECODE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let use_w1_exact = std::env::var("PULI_W1_EXACT")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let use_w1b_kv_imma = std::env::var("PULI_W1B_KV_IMMA")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let m1_grid_cap: u32 = std::env::var("PULI_M1_GRID")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(96);
        let gqa_splits: usize = std::env::var("PULI_GQA_SPLITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24)
            .clamp(1, decode_splits);
        Ok(PuliState {
            weights,
            kernels,
            kv_fp8,
            max_chunk,
            use_ws512_m1,
            use_r2_decode,
            use_r2_prefill,
            use_r3_decode,
            use_r4_decode,
            r5_mode,
            r6_mode,
            r6_exact_kvlm,
            use_r7_decode,
            use_w1_exact,
            use_w1b_kv_imma,
            m1_grid_cap,
            gqa_splits,
            q_bytes,
            kv_bytes,
            h_bytes,
            au_codes_off,
            au_scales_off,
            au_row_off,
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
            w_fp4_ws2,
            sw_kmaj_ws2,
            unpack_stream,
            ev_unpack_start,
            ev_unpack_done,
            ev_gemm_done,
            use_2s_unpack: alloc_ws2,
            xi_buf: DeviceBuf::alloc(64 * f_pad)?,
            xs_buf: DeviceBuf::alloc(64 * (f_pad / 64) * 4)?,
            xsum_buf: DeviceBuf::alloc(64 * (f_pad / 16) * 2)?,
            xi_buf2: DeviceBuf::alloc(64 * h_pad)?,
            xs_buf2: DeviceBuf::alloc(64 * (h_pad / 64) * 4)?,
            xsum_buf2: DeviceBuf::alloc(64 * (h_pad / 16) * 2)?,
            part_out: DeviceBuf::alloc(
                max_verify_cols.max(64) * cfg.num_q_heads * decode_splits * cfg.head_dim * 4,
            )?,
            part_m: DeviceBuf::alloc(max_verify_cols.max(64) * cfg.num_q_heads * decode_splits * 4)?,
            part_l: DeviceBuf::alloc(max_verify_cols.max(64) * cfg.num_q_heads * decode_splits * 4)?,
            gqa_counters,
            w1_sk_counters,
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

    #[test]
    fn r2_ilp_base3_and_q4_m7_and_fp8_kv_budget() {
        // 1. Astra ILP=4 parallel magic multipliers exact for ALL b in 0..243
        for b in 0u32..243 {
            let q1 = (b * 171) >> 9;
            let q2 = (b * 57) >> 9;
            let q3 = (b * 19) >> 9;
            let q4 = (b * 203) >> 14;
            assert_eq!(q1, b / 3);
            assert_eq!(q2, b / 9);
            assert_eq!(q3, b / 27);
            assert_eq!(q4, b / 81);
            let ys = [b - 3 * q1, q1 - 3 * q2, q2 - 3 * q3, q3 - 3 * q4, q4];
            for &y in &ys {
                assert!(y <= 2);
                assert!(y * 24 <= 48); // fits signed int8 without carry between packed bytes!
            }
        }
        // Verify 4-byte SWAR decode matches reference for all 243 bytes across all byte lanes
        for b in 0u32..243 {
            let bs = [b, (b * 7 + 3) % 243, (b * 13 + 5) % 243, (b * 31 + 11) % 243];
            let uw = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24);
            let lo = uw & 0x00ff_00ff;
            let hi = (uw >> 8) & 0x00ff_00ff;
            let q1l = ((lo * 171) >> 9) & 0x007f_007f;
            let q1h = ((hi * 171) >> 9) & 0x007f_007f;
            let q2l = ((lo * 57) >> 9) & 0x001f_001f;
            let q2h = ((hi * 57) >> 9) & 0x001f_001f;
            let q3l = ((lo * 19) >> 9) & 0x000f_000f;
            let q3h = ((hi * 19) >> 9) & 0x000f_000f;
            let q4l = ((lo * 203) >> 14) & 0x0003_0003;
            let q4h = ((hi * 203) >> 14) & 0x0003_0003;
            let y = [
                (lo - 3 * q1l) | ((hi - 3 * q1h) << 8),
                (q1l - 3 * q2l) | ((q1h - 3 * q2h) << 8),
                (q2l - 3 * q3l) | ((q2h - 3 * q3h) << 8),
                (q3l - 3 * q4l) | ((q3h - 3 * q4h) << 8),
                q4l | (q4h << 8),
            ];
            for (p, &yp) in y.iter().enumerate() {
                let mut want = 0u32;
                for (lane, &x) in bs.iter().enumerate() {
                    let mut v = x;
                    for _ in 0..p {
                        v /= 3;
                    }
                    want |= (v % 3) << (8 * lane);
                }
                assert_eq!(yp, want, "SWAR mismatch b={b} p={p}");
            }
        }
        // 2. Opus 5 bit-exact q4 -> bf16(q - 7) identity
        let bf16_f32 = |h: u16| f32::from_bits((h as u32) << 16);
        for q in 0u16..16 {
            assert_eq!(bf16_f32(0x4300 | q) - bf16_f32(0x4307), (q as i32 - 7) as f32);
        }
        // 3. FP8 KV 64K VRAM savings >= 440 MiB (clears R1's 7.3 MiB VramFloor gap by > 430 MiB!)
        let bf16_64k = 13 * 2 * 65536 * 2 * 128 * 2 + 39 * 2 * 2079 * 2 * 128 * 2;
        let fp8_64k = 13 * 2 * 65536 * 2 * (128 + 4) + 39 * 2 * 2079 * 2 * (128 + 4);
        let saved_mib = (bf16_64k - fp8_64k) as f64 / (1u64 << 20) as f64;
        assert!(saved_mib > 440.0, "expected >440 MiB FP8 KV savings, got {saved_mib:.1}");
    }
}
