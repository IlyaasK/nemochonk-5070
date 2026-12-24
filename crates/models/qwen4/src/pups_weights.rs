//! Zero-unpack direct-ternary weight loader for `LoyalAI/Pack-of-Pups` (`Qwen4-35B-A3B`).
//!
//! Layout (`pack.json` format v2 — ZERO unpacking to 112 GB BF16!):
//! - `shared.safetensors` (`1.683 GiB`): Q8 per-128 (`(q - 127) * f16_scale`) dense layers in VRAM
//! - `small.safetensors` (`0.055 GiB`): BF16 norms/routers/conv/A_log/dt_bias/inject + PLE I64 params in VRAM
//! - `embeddings.safetensors` (`0.962 GiB`): Q8 `embed_tokens` in CPU RAM (`2 KiB/tok`), Q8 `lm_head` in VRAM (`0.481 GiB`)
//! - `experts-*.safetensors` + `expert-steps-*.safetensors` (`8.110 GiB` raw / `8.164 GiB` row-aligned):
//!   all 10,240 ternary experts (`856,064 B = 836.0 KiB` each), auto-sized into VRAM respecting `MIN_FREE_VRAM`:
//!   - `10,240 / 10,240` (`100%`) VRAM-resident when `free >= 11.1 GiB` (single CUDA Graph decode!)
//!   - `~83–90%` VRAM + pinned DDR5 Zipfian LFU-LRU fallback on desktop hosts holding `~1.5 GiB`
//! - `lookup/{000..127}.tern` (`4.113 GiB`): SSD-resident, async `pread` (`464 B/tok`) hidden behind Layer 0!

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::ple::{PleHashParams, PLE_NUM_HEADS};
use crate::weights::ExpertLoc;
use nemochonk_cuda as cuda;
use nemochonk_cuda::{DeviceBuf, PinnedBuf};
use nemochonk_model::safetensors::{Checkpoint, Dtype};
use nemochonk_model::{ModelError, Result};
use nemochonk_quant_lowbit::lamq::f16_bits_to_f32;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const PUPS_NUM_TRITS_PER_BYTE: usize = 5;
pub const PUPS_STEP_GROUP: usize = 4;
pub const PUPS_SCALE_GROUP: usize = 256;
pub const PUPS_ROTATION_BLOCK: usize = 512;
pub const PUPS_EXPERTS_PER_SHARD: usize = 64;
pub const PUPS_ELASTIC_4K_BYTES: usize = 408 * (1 << 20);
const MADV_COLLAPSE_LINUX: libc::c_int = 25;

/// Pinned DDR5 cold-expert arena backed by 2 MiB THP (`MADV_HUGEPAGE` + `MADV_COLLAPSE` +
/// `cuMemHostRegister_v2`), falling back transparently to `PinnedBuf::alloc`.
pub struct ThpPinnedArena {
    ptr: *mut u8,
    len: usize,
    registered: bool,
    collapsed: bool,
}

unsafe impl Send for ThpPinnedArena {}
unsafe impl Sync for ThpPinnedArena {}

impl ThpPinnedArena {
    fn try_alloc_mmap(len: usize) -> Option<Self> {
        const TWO_MB: usize = 2 << 20;
        let aligned_len = len.next_multiple_of(TWO_MB);
        if cuda::check_ram_floor(aligned_len + TWO_MB).is_err() {
            return None;
        }
        let raw_len = aligned_len + TWO_MB;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let raw_addr = raw as usize;
        let aligned_addr = raw_addr.next_multiple_of(TWO_MB);
        let head = aligned_addr - raw_addr;
        let tail = raw_len - head - aligned_len;
        unsafe {
            if head > 0 {
                let _ = libc::munmap(raw, head);
            }
            if tail > 0 {
                let _ = libc::munmap((aligned_addr + aligned_len) as *mut libc::c_void, tail);
            }
            let _ = libc::madvise(
                aligned_addr as *mut libc::c_void,
                aligned_len,
                libc::MADV_HUGEPAGE,
            );
        }
        Some(ThpPinnedArena {
            ptr: aligned_addr as *mut u8,
            len: aligned_len,
            registered: false,
            collapsed: false,
        })
    }

    /// Collapse populated anonymous pages into 2 MiB THPs and pin via `libcuda.so.1` `cuMemHostRegister_v2`.
    fn finalize_collapse_and_register(&mut self) -> bool {
        if self.registered {
            return true;
        }
        let dbg = std::env::var("PUPS_THP_DEBUG").as_deref() == Ok("1");
        unsafe {
            let rc_col = libc::madvise(
                self.ptr as *mut libc::c_void,
                self.len,
                MADV_COLLAPSE_LINUX,
            );
            let col_err = if rc_col != 0 { *libc::__errno_location() } else { 0 };
            self.collapsed = rc_col == 0;
            let name = b"libcuda.so.1\0";
            let lib = libc::dlopen(name.as_ptr() as *const libc::c_char, libc::RTLD_NOW | libc::RTLD_NOLOAD);
            if lib.is_null() {
                if dbg { eprintln!("[thp] dlopen RTLD_NOLOAD failed rc_col={rc_col} errno={col_err}"); }
                return false;
            }
            let sym = b"cuMemHostRegister_v2\0";
            let fn_ptr = libc::dlsym(lib, sym.as_ptr() as *const libc::c_char);
            if fn_ptr.is_null() {
                if dbg { eprintln!("[thp] dlsym failed rc_col={rc_col} errno={col_err}"); }
                return false;
            }
            type FnReg = unsafe extern "C" fn(*mut libc::c_void, usize, libc::c_uint) -> libc::c_int;
            let cu_reg: FnReg = std::mem::transmute(fn_ptr);
            let rc = cu_reg(
                self.ptr as *mut libc::c_void,
                self.len,
                cuda::CU_MEMHOSTREGISTER_PORTABLE | cuda::CU_MEMHOSTREGISTER_DEVICEMAP,
            );
            if dbg {
                eprintln!("[thp] ptr={:p} len={} rc_col={} col_errno={} cu_reg_rc={}", self.ptr, self.len, rc_col, col_err, rc);
            }
            if rc == 0 {
                self.registered = true;
                true
            } else {
                false
            }
        }
    }
}

impl Drop for ThpPinnedArena {
    fn drop(&mut self) {
        if self.registered {
            unsafe {
                let name = b"libcuda.so.1\0";
                let lib = libc::dlopen(
                    name.as_ptr() as *const libc::c_char,
                    libc::RTLD_NOW | libc::RTLD_NOLOAD,
                );
                if !lib.is_null() {
                    let sym = b"cuMemHostUnregister\0";
                    let fn_ptr = libc::dlsym(lib, sym.as_ptr() as *const libc::c_char);
                    if !fn_ptr.is_null() {
                        type FnUnreg = unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int;
                        let cu_unreg: FnUnreg = std::mem::transmute(fn_ptr);
                        let _ = cu_unreg(self.ptr as *mut libc::c_void);
                    }
                }
            }
        }
        unsafe {
            let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

pub enum ExpertHostPool {
    Thp(ThpPinnedArena),
    Standard(PinnedBuf),
}

impl ExpertHostPool {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            ExpertHostPool::Thp(a) => unsafe { std::slice::from_raw_parts(a.ptr, a.len) },
            ExpertHostPool::Standard(b) => b.as_slice(),
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            ExpertHostPool::Thp(a) => unsafe { std::slice::from_raw_parts_mut(a.ptr, a.len) },
            ExpertHostPool::Standard(b) => b.as_mut_slice(),
        }
    }

    #[inline]
    pub fn is_thp(&self) -> bool {
        matches!(self, ExpertHostPool::Thp(a) if a.registered && a.collapsed)
    }

    #[inline]
    pub fn is_registered_mmap(&self) -> bool {
        matches!(self, ExpertHostPool::Thp(a) if a.registered)
    }
}

/// Parsed `pack.json` metadata (`format == "pack-of-pups"`, `version == 2`).
#[derive(Debug, Clone, Deserialize)]
pub struct PupsPackMeta {
    pub format: String,
    pub version: u32,
    pub files: Vec<String>,
    pub levels: [f32; 4],
    pub lookup_shape: [usize; 2],
    pub signs: BTreeMap<String, Vec<f32>>,
    pub shapes: BTreeMap<String, Vec<usize>>,
}

impl PupsPackMeta {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(model_dir.as_ref().join("pack.json"))?;
        let meta: PupsPackMeta = serde_json::from_str(&text)?;
        if meta.format != "pack-of-pups" {
            return Err(ModelError::Invalid(format!(
                "unexpected pack.json format {:?}",
                meta.format
            )));
        }
        Ok(meta)
    }

    /// Build exact 20-entry `step_lut[nnz * 4 + code]` (`nnz = 0..=4`, `code = 0..=3`),
    /// matching `unpack.py`: `clamp(1.0 + levels[code] / sqrt(max(nnz, 1)), 0.125, 2.0)`.
    pub fn build_step_lut(&self) -> [f32; 20] {
        let mut lut = [1.0f32; 20];
        for nnz in 0..5usize {
            let used = (nnz.max(1) as f32).sqrt();
            for c in 0..4usize {
                lut[nnz * 4 + c] = (1.0 + self.levels[c] / used).clamp(0.125, 2.0);
            }
        }
        lut
    }
}

/// Exact byte offsets inside one row-aligned `856,064 B` (`836.0 KiB`) Pack-of-Pups expert record.
/// Every row has `rem = 0` trit alignment and 4-byte (`gate`/`up`) or 8-byte (`down`) row stride!
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PupsExpertLayout {
    pub gate_trits: usize,
    pub gate_ratio: usize,
    pub gate_scale: usize,
    pub up_trits: usize,
    pub up_ratio: usize,
    pub up_scale: usize,
    pub down_trits: usize,
    pub down_ratio: usize,
    pub down_scale: usize,
    pub gu_trits_row_bytes: usize,
    pub gu_ratio_row_bytes: usize,
    pub gu_scale_row_elems: usize,
    pub dn_trits_row_bytes: usize,
    pub dn_ratio_row_bytes: usize,
    pub dn_scale_row_elems: usize,
    pub total_bytes: usize,
    pub h_dim: usize,
    pub i_dim: usize,
}

impl Qwen4PupsExpertLayout {
    pub fn for_config(c: &Qwen4Config) -> Self {
        let h = c.hidden_size; // 2048
        let i = c.moe_intermediate_size; // 512

        // Row byte widths aligned to 4 B (gate/up: 410->412) and 8 B (down: 103->104)
        let gu_trits_row_bytes = h.div_ceil(PUPS_NUM_TRITS_PER_BYTE).next_multiple_of(4);
        let gu_ratio_row_bytes = h / 16; // 2-bit per 4 weights = 128 B
        let gu_scale_row_elems = h / PUPS_SCALE_GROUP; // 8 F16 = 16 B
        let gu_trits_sz = i * gu_trits_row_bytes;
        let gu_ratio_sz = i * gu_ratio_row_bytes;
        let gu_scale_sz = i * gu_scale_row_elems * 2;

        let dn_trits_row_bytes = i.div_ceil(PUPS_NUM_TRITS_PER_BYTE).next_multiple_of(8);
        let dn_ratio_row_bytes = i / 16; // 32 B
        let dn_scale_row_elems = i / PUPS_SCALE_GROUP; // 2 F16 = 4 B
        let dn_trits_sz = h * dn_trits_row_bytes;
        let dn_ratio_sz = h * dn_ratio_row_bytes;
        let dn_scale_sz = h * dn_scale_row_elems * 2;

        let gate_trits = 0;
        let gate_ratio = gate_trits + gu_trits_sz;
        let gate_scale = gate_ratio + gu_ratio_sz;
        let up_trits = gate_scale + gu_scale_sz;
        let up_ratio = up_trits + gu_trits_sz;
        let up_scale = up_ratio + gu_ratio_sz;
        let down_trits = up_scale + gu_scale_sz;
        let down_ratio = down_trits + dn_trits_sz;
        let down_scale = down_ratio + dn_ratio_sz;
        let total_bytes = (down_scale + dn_scale_sz).next_multiple_of(256);

        Qwen4PupsExpertLayout {
            gate_trits,
            gate_ratio,
            gate_scale,
            up_trits,
            up_ratio,
            up_scale,
            down_trits,
            down_ratio,
            down_scale,
            gu_trits_row_bytes,
            gu_ratio_row_bytes,
            gu_scale_row_elems,
            dn_trits_row_bytes,
            dn_ratio_row_bytes,
            dn_scale_row_elems,
            total_bytes,
            h_dim: h,
            i_dim: i,
        }
    }
}

/// One Q8 group-128 linear projection (`(q - 127) * f16_scale`), stored directly in VRAM.
pub struct PupsQ8Linear {
    /// Raw `U8 [N * K]` codes (`0..=255`, zero-point 127).
    pub q: DeviceBuf,
    /// Raw `F16 [N * K / 128]` scales.
    pub s: DeviceBuf,
    pub k_dim: usize,
    pub n_dim: usize,
    /// Optional 128B-swizzled TMA 2D descriptor `[N, K]` (box `128x128` U8) for `q8_gemm_tma_128x128x128_3s`.
    pub tma_128: Option<Box<cuda::CUtensorMap>>,
}

pub struct Qwen4PupsGdnWeights {
    pub in_proj_qkv: PupsQ8Linear,
    pub in_proj_z: PupsQ8Linear,
    pub in_proj_a: DeviceBuf,
    pub in_proj_b: DeviceBuf,
    pub conv1d: DeviceBuf,
    pub a_log: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub norm: DeviceBuf,
    pub out_proj: PupsQ8Linear,
}

pub struct Qwen4PupsQsaWeights {
    pub q_proj: PupsQ8Linear,
    pub k_proj: PupsQ8Linear,
    pub v_proj: PupsQ8Linear,
    pub o_proj: PupsQ8Linear,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub index_qk_proj: PupsQ8Linear,
    pub idx_q_ln: DeviceBuf,
    pub idx_k_ln: DeviceBuf,
}

pub enum Qwen4PupsAttnWeights {
    Gdn(Qwen4PupsGdnWeights),
    Qsa(Qwen4PupsQsaWeights),
}

pub struct Qwen4PupsHcWeights {
    pub hc_norm: DeviceBuf,
    pub mix_down: PupsQ8Linear,
    pub mix_up: PupsQ8Linear,
    pub block_inject: Option<DeviceBuf>,
}

pub struct Qwen4PupsPleDenseWeights {
    pub key_proj: PupsQ8Linear,
    pub value_proj: PupsQ8Linear,
    pub conv1d: DeviceBuf,
    pub norm_query: DeviceBuf,
    pub norm_key: DeviceBuf,
    pub norm_conv: DeviceBuf,
    pub hash_params: PleHashParams,
}

pub struct Qwen4PupsMoeDenseWeights {
    pub router_gate: DeviceBuf, // [256, 2048] BF16
    pub shared_gate: DeviceBuf, // [1, 2048] BF16
    pub shared_gate_proj: PupsQ8Linear,
    pub shared_up_proj: PupsQ8Linear,
    pub shared_down_proj: PupsQ8Linear,
}

pub struct Qwen4PupsLayerWeights {
    pub attn_hc: Qwen4PupsHcWeights,
    pub mlp_hc: Qwen4PupsHcWeights,
    pub attn: Qwen4PupsAttnWeights,
    pub moe: Qwen4PupsMoeDenseWeights,
    pub ple: Option<Qwen4PupsPleDenseWeights>,
}

pub struct Qwen4PupsWeights {
    pub cfg: Qwen4Config,
    pub meta: PupsPackMeta,
    pub expert_layout: Qwen4PupsExpertLayout,
    pub layers: Vec<Qwen4PupsLayerWeights>,
    pub final_hc: Qwen4PupsHcWeights,
    /// Raw Q8 `embed_tokens` in CPU RAM (`508.6 MB` q + `7.95 MB` f16 s -> `2 KiB/tok` lookup!).
    pub embed_q_cpu: Vec<u8>,
    pub embed_s_cpu: Vec<u16>,
    /// Q8 `lm_head` in VRAM (`492.6 MiB` total, saves `478 MiB` vs BF16 & 2× faster decode!).
    pub lm_head: PupsQ8Linear,
    /// Precomputed GPU constant tables (`step_lut[20]`, `signs[2048]`, `signs[512]`).
    pub step_lut_dev: DeviceBuf,
    pub signs_2048_dev: DeviceBuf,
    pub signs_512_dev: DeviceBuf,
    /// Hot routed ternary experts permanently pinned in VRAM (`85–100%` of all 10,240!).
    pub vram_expert_pool: Option<DeviceBuf>,
    pub vram_hot_count: usize,
    /// Device indirect pointer table `[40 * 256] u64` (only populated when `vram_hot_count == 10,240` for CUDA Graph!).
    pub expert_ptrs_dev: Option<DeviceBuf>,
    /// Cold routed ternary experts in pinned DDR5 (`0` when 100% VRAM-resident!).
    pub ram_expert_pool: Option<ExpertHostPool>,
    pub ram_cold_count: usize,
    /// Extra zero-copy slack slots inside `ram_expert_pool` for batched post-prefill promotion (`0` CPU memcpy!).
    pub ram_free_slots: Vec<u32>,
    /// Elastic tail-slot lending metadata for 1-pass `pp4096` (`0` when disabled or 100% VRAM-resident).
    /// Each entry is `(global_expert_idx, vram_slot, ram_shadow_slot)`.
    pub elastic_lend_slots: usize,
    pub elastic_base_ptr: u64,
    pub elastic_shadow_map: Vec<(usize, u32, u32)>,
    pub elastic_active: bool,
    pub elastic_pending_refill: Vec<(usize, u32, u32)>, // (global_e, vram_slot, ram_shadow_slot) awaiting lazy refill
    /// Top-75% static-prior core pin mask per global expert (`#303`).
    pub static_core: Vec<bool>,
    /// Dynamic residence map per `(layer * 256 + expert)`.
    pub expert_locs: Vec<ExpertLoc>,
}

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Fast CPU 243-entry base-3 decode table: 5 digits in `0..=2`.
const fn build_digit5_lut() -> [[u8; 5]; 256] {
    let mut lut = [[0u8; 5]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = b;
        let mut d = 0usize;
        while d < 5 {
            lut[b][d] = (v % 3) as u8;
            v /= 3;
            d += 1;
        }
        b += 1;
    }
    lut
}

const DIGIT5_LUT: [[u8; 5]; 256] = build_digit5_lut();

/// Repack `num_rows` rows of width `n_cols` from a flat 5-trit-per-byte shard slice starting at
/// `start_row` into row-aligned `dst_trits` (`row_bytes` per row, `rem = 0` on every row!).
pub fn repack_trits_rows_aligned(
    src_flat: &[u8],
    start_row: usize,
    num_rows: usize,
    n_cols: usize,
    row_bytes: usize,
    dst_trits: &mut [u8],
) {
    debug_assert!(row_bytes * 5 >= n_cols);
    debug_assert_eq!(dst_trits.len(), num_rows * row_bytes);
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];

    let full_bytes = n_cols / 5;
    let tail_digits = n_cols % 5;

    for r in 0..num_rows {
        let flat_start = (start_row + r) * n_cols;
        let mut b_idx = flat_start / 5;
        let mut d_idx = flat_start % 5;
        let dst = &mut dst_trits[r * row_bytes..(r + 1) * row_bytes];
        dst.fill(0);

        if d_idx == 0 {
            let copy_len = n_cols.div_ceil(5);
            dst[..copy_len].copy_from_slice(&src_flat[b_idx..b_idx + copy_len]);
            if tail_digits != 0 {
                // Zero out any padding digits belonging to the NEXT row in the last byte!
                let mut cur = DIGIT5_LUT[dst[copy_len - 1] as usize];
                let mut cleaned = 0u8;
                for d in 0..tail_digits {
                    cleaned += cur[d] * POW3[d];
                }
                let _ = &mut cur;
                dst[copy_len - 1] = cleaned;
            }
            continue;
        }

        // General unaligned shift across 5-trit byte boundaries
        let mut cur = DIGIT5_LUT[src_flat[b_idx] as usize];
        let mut out_b = 0usize;
        let mut out_d = 0usize;
        let mut acc = 0u8;
        for _ in 0..n_cols {
            acc += cur[d_idx] * POW3[out_d];
            out_d += 1;
            if out_d == 5 {
                dst[out_b] = acc;
                out_b += 1;
                out_d = 0;
                acc = 0;
            }
            d_idx += 1;
            if d_idx == 5 {
                d_idx = 0;
                b_idx += 1;
                if b_idx < src_flat.len() {
                    cur = DIGIT5_LUT[src_flat[b_idx] as usize];
                }
            }
        }
        if out_d != 0 {
            dst[out_b] = acc;
        }
        let _ = full_bytes;
    }
}

/// Exact inverse decode of a row-aligned `repack_trits_rows_aligned` buffer for unit testing!
pub fn decode_trits_row_aligned_i8(row_bytes_slice: &[u8], n_cols: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n_cols);
    for &b in row_bytes_slice {
        let digits = DIGIT5_LUT[b as usize];
        for &d in &digits {
            if out.len() < n_cols {
                out.push(d as i8 - 1);
            }
        }
    }
    out
}

fn upload_bf16(
    ckpt: &Checkpoint,
    name: &str,
) -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
    let t = ckpt.tensor(name)?;
    if t.dtype != Dtype::Bf16 {
        return Err(ModelError::Invalid(format!(
            "expected BF16 for {name}, got {:?}",
            t.dtype
        ))
        .into());
    }
    let buf = DeviceBuf::alloc(t.data.len())?;
    buf.copy_from_host(t.data)?;
    Ok(buf)
}

fn read_i64_vec(ckpt: &Checkpoint, name: &str) -> Result<Vec<i64>> {
    let t = ckpt.tensor(name)?;
    if !t.data.len().is_multiple_of(8) {
        return Err(ModelError::Invalid(format!("{name} not 8-byte aligned")));
    }
    Ok(t.data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn load_q8_linear(
    ckpt: &Checkpoint,
    key: &str,
    meta: &PupsPackMeta,
) -> std::result::Result<PupsQ8Linear, Box<dyn std::error::Error>> {
    let shape = meta
        .shapes
        .get(key)
        .ok_or_else(|| ModelError::NotFound(format!("pack.json shape for {key}")))?;
    if shape.len() != 2 {
        return Err(ModelError::Invalid(format!("expected 2D shape for {key}, got {shape:?}")).into());
    }
    let n_dim = shape[0];
    let k_dim = shape[1];
    let qt = ckpt.tensor(&format!("{key}.q"))?;
    let st = ckpt.tensor(&format!("{key}.s"))?;
    if qt.data.len() != n_dim * k_dim {
        return Err(ModelError::Invalid(format!(
            "{key}.q bytes {} != {}*{}",
            qt.data.len(),
            n_dim,
            k_dim
        ))
        .into());
    }
    let q = DeviceBuf::alloc(qt.data.len())?;
    q.copy_from_host(qt.data)?;
    let s = DeviceBuf::alloc(st.data.len())?;
    s.copy_from_host(st.data)?;
    let tma_128 = if n_dim >= 128 && k_dim >= 128 && k_dim.is_multiple_of(128) {
        cuda::encode_tensor_map_2d_u8(
            q.ptr(),
            n_dim,
            k_dim,
            128,
            128,
            cuda::CU_TENSOR_MAP_SWIZZLE_128B,
        )
        .ok()
        .map(Box::new)
    } else {
        None
    };
    Ok(PupsQ8Linear {
        q,
        s,
        k_dim,
        n_dim,
        tma_128,
    })
}

fn load_pups_hc(
    small: &Checkpoint,
    shared: &Checkpoint,
    meta: &PupsPackMeta,
    prefix: &str,
    has_inject: bool,
) -> std::result::Result<Qwen4PupsHcWeights, Box<dyn std::error::Error>> {
    let block_inject = if has_inject {
        Some(upload_bf16(
            small,
            &format!("{prefix}.block_inject_weight.weight"),
        )?)
    } else {
        None
    };
    Ok(Qwen4PupsHcWeights {
        hc_norm: upload_bf16(small, &format!("{prefix}.hc_norm.weight"))?,
        mix_down: load_q8_linear(shared, &format!("{prefix}.input_mix_weight_down.weight"), meta)?,
        mix_up: load_q8_linear(shared, &format!("{prefix}.input_mix_weight_up.weight"), meta)?,
        block_inject,
    })
}

fn pack_pups_expert(
    exp_shards: &[Checkpoint],
    step_shards: &[Checkpoint],
    layer: usize,
    expert: usize,
    layout: &Qwen4PupsExpertLayout,
    dst: &mut [u8],
) -> Result<()> {
    let shard_idx = expert / PUPS_EXPERTS_PER_SHARD;
    let local_e = expert % PUPS_EXPERTS_PER_SHARD;
    let ec = &exp_shards[shard_idx];
    let sc = &step_shards[shard_idx];
    let gu_key = format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj");
    let dn_key = format!("model.language_model.layers.{layer}.mlp.experts.down_proj");

    let gu_trits = ec.tensor(&format!("{gu_key}.trits"))?;
    let gu_scale = ec.tensor(&format!("{gu_key}.scale"))?;
    let gu_ratio = sc.tensor(&format!("{gu_key}.ratio"))?;
    let dn_trits = ec.tensor(&format!("{dn_key}.trits"))?;
    let dn_scale = ec.tensor(&format!("{dn_key}.scale"))?;
    let dn_ratio = sc.tensor(&format!("{dn_key}.ratio"))?;

    let i = layout.i_dim;
    let h = layout.h_dim;
    let gu_r0_gate = local_e * (2 * i);
    let gu_r0_up = gu_r0_gate + i;
    let dn_r0 = local_e * h;

    // Gate [512, 2048]
    repack_trits_rows_aligned(
        gu_trits.data,
        gu_r0_gate,
        i,
        h,
        layout.gu_trits_row_bytes,
        &mut dst[layout.gate_trits..layout.gate_ratio],
    );
    let gu_rat_sz = i * layout.gu_ratio_row_bytes;
    let gu_sc_sz = i * layout.gu_scale_row_elems * 2;
    let g_rat_off = gu_r0_gate * layout.gu_ratio_row_bytes;
    let g_sc_off = gu_r0_gate * layout.gu_scale_row_elems * 2;
    dst[layout.gate_ratio..layout.gate_scale]
        .copy_from_slice(&gu_ratio.data[g_rat_off..g_rat_off + gu_rat_sz]);
    dst[layout.gate_scale..layout.up_trits]
        .copy_from_slice(&gu_scale.data[g_sc_off..g_sc_off + gu_sc_sz]);

    // Up [512, 2048]
    repack_trits_rows_aligned(
        gu_trits.data,
        gu_r0_up,
        i,
        h,
        layout.gu_trits_row_bytes,
        &mut dst[layout.up_trits..layout.up_ratio],
    );
    let u_rat_off = gu_r0_up * layout.gu_ratio_row_bytes;
    let u_sc_off = gu_r0_up * layout.gu_scale_row_elems * 2;
    dst[layout.up_ratio..layout.up_scale]
        .copy_from_slice(&gu_ratio.data[u_rat_off..u_rat_off + gu_rat_sz]);
    dst[layout.up_scale..layout.down_trits]
        .copy_from_slice(&gu_scale.data[u_sc_off..u_sc_off + gu_sc_sz]);

    // Down [2048, 512]
    repack_trits_rows_aligned(
        dn_trits.data,
        dn_r0,
        h,
        i,
        layout.dn_trits_row_bytes,
        &mut dst[layout.down_trits..layout.down_ratio],
    );
    let dn_rat_sz = h * layout.dn_ratio_row_bytes;
    let dn_sc_sz = h * layout.dn_scale_row_elems * 2;
    let d_rat_off = dn_r0 * layout.dn_ratio_row_bytes;
    let d_sc_off = dn_r0 * layout.dn_scale_row_elems * 2;
    dst[layout.down_ratio..layout.down_scale]
        .copy_from_slice(&dn_ratio.data[d_rat_off..d_rat_off + dn_rat_sz]);
    dst[layout.down_scale..layout.down_scale + dn_sc_sz]
        .copy_from_slice(&dn_scale.data[d_sc_off..d_sc_off + dn_sc_sz]);
    Ok(())
}

impl Qwen4PupsWeights {
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: &Qwen4Config,
        vram_hot_override: Option<usize>,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let dir = model_dir.as_ref();
        let meta = PupsPackMeta::load(dir)?;
        let expert_layout = Qwen4PupsExpertLayout::for_config(cfg);

        let small = Checkpoint::open_file(dir.join("small.safetensors"))?;
        let shared = Checkpoint::open_file(dir.join("shared.safetensors"))?;
        let emb_ckpt = Checkpoint::open_file(dir.join("embeddings.safetensors"))?;

        // 1. Q8 embed_tokens kept in CPU RAM (516 MB -> 2 KiB/tok CPU lookup!)
        let embed_q_cpu = emb_ckpt
            .tensor("model.language_model.embed_tokens.weight.q")?
            .data
            .to_vec();
        let embed_s_cpu: Vec<u16> = emb_ckpt
            .tensor("model.language_model.embed_tokens.weight.s")?
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // 2. Q8 lm_head & final HC mixer in VRAM
        let lm_head = load_q8_linear(&emb_ckpt, "lm_head.weight", &meta)?;
        let final_hc = load_pups_hc(
            &small,
            &shared,
            &meta,
            "model.language_model.hyper_connection_mixer",
            false,
        )?;

        // 3. Precomputed step_lut[20] and sign vectors
        let step_lut = meta.build_step_lut();
        let step_lut_dev = DeviceBuf::alloc(step_lut.len() * 4)?;
        let step_bytes = unsafe {
            std::slice::from_raw_parts(step_lut.as_ptr() as *const u8, step_lut.len() * 4)
        };
        step_lut_dev.copy_from_host(step_bytes)?;

        let upload_signs = |n: usize| -> std::result::Result<DeviceBuf, Box<dyn std::error::Error>> {
            let s = meta
                .signs
                .get(&n.to_string())
                .ok_or_else(|| ModelError::NotFound(format!("pack.json signs[{n}]")))?;
            let dev = DeviceBuf::alloc(s.len() * 4)?;
            let b = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            dev.copy_from_host(b)?;
            Ok(dev)
        };
        let signs_2048_dev = upload_signs(cfg.hidden_size)?;
        let signs_512_dev = upload_signs(cfg.moe_intermediate_size)?;

        // 4. All 40 dense/Q8 layer bodies in VRAM (~1.74 GiB)
        let ple_layer = cfg.ple_layer_idx();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("model.language_model.layers.{l}");
            let attn_hc = load_pups_hc(&small, &shared, &meta, &format!("{p}.attn_hyper_connection"), true)?;
            let mlp_hc = load_pups_hc(&small, &shared, &meta, &format!("{p}.mlp_hyper_connection"), true)?;
            let attn = match cfg.layer_kinds[l] {
                Qwen4LayerKind::Gdn => Qwen4PupsAttnWeights::Gdn(Qwen4PupsGdnWeights {
                    in_proj_qkv: load_q8_linear(&shared, &format!("{p}.linear_attn.in_proj_qkv.weight"), &meta)?,
                    in_proj_z: load_q8_linear(&shared, &format!("{p}.linear_attn.in_proj_z.weight"), &meta)?,
                    in_proj_a: upload_bf16(&small, &format!("{p}.linear_attn.in_proj_a.weight"))?,
                    in_proj_b: upload_bf16(&small, &format!("{p}.linear_attn.in_proj_b.weight"))?,
                    conv1d: upload_bf16(&small, &format!("{p}.linear_attn.conv1d.weight"))?,
                    a_log: upload_bf16(&small, &format!("{p}.linear_attn.A_log"))?,
                    dt_bias: upload_bf16(&small, &format!("{p}.linear_attn.dt_bias"))?,
                    norm: upload_bf16(&small, &format!("{p}.linear_attn.norm.weight"))?,
                    out_proj: load_q8_linear(&shared, &format!("{p}.linear_attn.out_proj.weight"), &meta)?,
                }),
                Qwen4LayerKind::Qsa => Qwen4PupsAttnWeights::Qsa(Qwen4PupsQsaWeights {
                    q_proj: load_q8_linear(&shared, &format!("{p}.self_attn.q_proj.weight"), &meta)?,
                    k_proj: load_q8_linear(&shared, &format!("{p}.self_attn.k_proj.weight"), &meta)?,
                    v_proj: load_q8_linear(&shared, &format!("{p}.self_attn.v_proj.weight"), &meta)?,
                    o_proj: load_q8_linear(&shared, &format!("{p}.self_attn.o_proj.weight"), &meta)?,
                    q_norm: upload_bf16(&small, &format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: upload_bf16(&small, &format!("{p}.self_attn.k_norm.weight"))?,
                    index_qk_proj: load_q8_linear(&shared, &format!("{p}.self_attn.indexer.index_qk_proj.weight"), &meta)?,
                    idx_q_ln: upload_bf16(&small, &format!("{p}.self_attn.indexer.q_layernorm.weight"))?,
                    idx_k_ln: upload_bf16(&small, &format!("{p}.self_attn.indexer.k_layernorm.weight"))?,
                }),
            };
            let moe = Qwen4PupsMoeDenseWeights {
                router_gate: upload_bf16(&small, &format!("{p}.mlp.gate.weight"))?,
                shared_gate: upload_bf16(&small, &format!("{p}.mlp.shared_expert_gate.weight"))?,
                shared_gate_proj: load_q8_linear(&shared, &format!("{p}.mlp.shared_expert.gate_proj.weight"), &meta)?,
                shared_up_proj: load_q8_linear(&shared, &format!("{p}.mlp.shared_expert.up_proj.weight"), &meta)?,
                shared_down_proj: load_q8_linear(&shared, &format!("{p}.mlp.shared_expert.down_proj.weight"), &meta)?,
            };
            let ple = if ple_layer == Some(l) && shared.has_tensor(&format!("{p}.ple.key_proj.weight.q")) {
                let mults = read_i64_vec(&small, &format!("{p}.ple.ple_embedding.layer_multipliers"))?;
                let offs = read_i64_vec(&small, &format!("{p}.ple.ple_embedding.ngram_heads_offsets"))?;
                let sizes = read_i64_vec(&small, &format!("{p}.ple.ple_embedding.ngram_heads_vocab_sizes"))?;
                let mut hash_params = PleHashParams::default();
                if mults.len() == 3 {
                    hash_params.multipliers.copy_from_slice(&mults);
                }
                if offs.len() == PLE_NUM_HEADS {
                    hash_params.head_offsets.copy_from_slice(&offs);
                }
                if sizes.len() == PLE_NUM_HEADS {
                    hash_params.head_vocab_sizes.copy_from_slice(&sizes);
                }
                hash_params.eos_reset_token = cfg.eos_token_id;
                Some(Qwen4PupsPleDenseWeights {
                    key_proj: load_q8_linear(&shared, &format!("{p}.ple.key_proj.weight"), &meta)?,
                    value_proj: load_q8_linear(&shared, &format!("{p}.ple.value_proj.weight"), &meta)?,
                    conv1d: upload_bf16(&small, &format!("{p}.ple.conv1d.weight"))?,
                    norm_query: upload_bf16(&small, &format!("{p}.ple.norm_query.weight"))?,
                    norm_key: upload_bf16(&small, &format!("{p}.ple.norm_key.weight"))?,
                    norm_conv: upload_bf16(&small, &format!("{p}.ple.norm_conv.weight"))?,
                    hash_params,
                })
            } else {
                None
            };
            layers.push(Qwen4PupsLayerWeights {
                attn_hc,
                mlp_hc,
                attn,
                moe,
                ple,
            });
        }

        // 5. Open all 4 expert + 4 expert-step shards
        let mut exp_shards = Vec::with_capacity(4);
        let mut step_shards = Vec::with_capacity(4);
        for s in 1..=4 {
            exp_shards.push(Checkpoint::open_file(
                dir.join(format!("experts-0000{s}-of-00004.safetensors")),
            )?);
            step_shards.push(Checkpoint::open_file(
                dir.join(format!("expert-steps-0000{s}-of-00004.safetensors")),
            )?);
        }

        // 6. Auto-size VRAM hot ternary experts respecting >= 1.0 GiB desktop safety floor!
        let total_experts = cfg.num_layers * cfg.num_experts;
        let rec_bytes = expert_layout.total_bytes;
        let vram_hot_count = if let Some(ov) = vram_hot_override {
            ov.min(total_experts)
        } else {
            let (free, _) = cuda::mem_get_info()?;
            // Exact `ctx=16384` budget: 160 MiB State + ~314 MiB Scratch (zero_routed_dev dropped +
            // work_4096_{a,b} aliased + wave-bounded MoE!) + ~64 MiB driver/cubin = ~538 MiB.
            // When PUPS_PREFILL_CHUNK > 2048 (e.g. 4096), reserve +190 MiB so >= 1.0 GiB floor holds!
            let pchunk_env: usize = std::env::var("PUPS_PREFILL_CHUNK")
                .or_else(|_| std::env::var("QWEN4_PREFILL_CHUNK"))
                .ok()
                .and_then(|s| s.parse().ok())
                .map(|v: usize| v.clamp(512, 4096))
                .unwrap_or(2048);
            let alias_scratch = std::env::var("PUPS_ALIAS_SCRATCH").as_deref() != Ok("0")
                && std::env::var("PUPS_MOE_OMMA").as_deref() != Ok("0")
                && std::env::var("PUPS_R1_FALLBACK").as_deref() != Ok("1");
            // Aliasing `qsa_part_out` (16 MiB) + `routed_f32` (16 MiB) onto `work_8192_b` frees 32 MiB
            // (+39 permanent VRAM experts!) at the exact same >= 1.041 GiB free VRAM floor.
            let base_res = if alias_scratch { 560 } else { 592 };
            let default_res = if pchunk_env > 2048 {
                base_res + 48 + ((pchunk_env - 2048) * 190) / 2048
            } else {
                base_res
            };
            let reserve_mib: usize = std::env::var("PUPS_RESERVE_MIB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default_res);
            let reserve = cuda::MIN_FREE_VRAM + reserve_mib * (1 << 20);
            let avail = free.saturating_sub(reserve);
            (avail / rec_bytes).min(total_experts)
        };
        let ram_cold_count = total_experts - vram_hot_count;

        let vram_expert_pool = if vram_hot_count > 0 {
            Some(DeviceBuf::alloc(vram_hot_count * rec_bytes)?)
        } else {
            None
        };
        let elastic_req_slots = PUPS_ELASTIC_4K_BYTES.div_ceil(rec_bytes); // 500 slots = 408.2 MiB
        let elastic_env_on = std::env::var("PUPS_ELASTIC_4K").as_deref() == Ok("1");
        let promo_slack = if ram_cold_count > 0 {
            let want = (cfg.num_layers * 4).min(160);
            let mavail = cuda::mem_available_bytes().unwrap_or(0);
            if mavail >= ((ram_cold_count + want) * rec_bytes + (4usize << 30)) as u64 {
                want
            } else {
                0
            }
        } else {
            0
        };
        let elastic_lend_slots = if elastic_env_on
            && ram_cold_count > 0
            && vram_hot_count > elastic_req_slots + 1024
        {
            let need = (ram_cold_count + promo_slack + elastic_req_slots) * rec_bytes + (4usize << 30);
            let mavail = cuda::mem_available_bytes().unwrap_or(0);
            if mavail >= need as u64 {
                elastic_req_slots
            } else {
                0
            }
        } else {
            0
        };
        let total_ram_slots = ram_cold_count + promo_slack + elastic_lend_slots;
        let use_thp = std::env::var("PUPS_THP_ARENA").as_deref() != Ok("0");
        let mut ram_expert_pool = if ram_cold_count > 0 {
            let arena_bytes = total_ram_slots * rec_bytes;
            if use_thp {
                if let Some(a) = ThpPinnedArena::try_alloc_mmap(arena_bytes) {
                    Some(ExpertHostPool::Thp(a))
                } else {
                    Some(ExpertHostPool::Standard(PinnedBuf::alloc(arena_bytes)?))
                }
            } else {
                Some(ExpertHostPool::Standard(PinnedBuf::alloc(arena_bytes)?))
            }
        } else {
            None
        };
        let ram_free_slots: Vec<u32> = (ram_cold_count..ram_cold_count + promo_slack)
            .map(|x| x as u32)
            .collect();
        let elastic_shadow_start = ram_cold_count + promo_slack;
        let elastic_vram_start = vram_hot_count.saturating_sub(elastic_lend_slots);
        let elastic_base_ptr = if elastic_lend_slots > 0 {
            vram_expert_pool.as_ref().unwrap().ptr()
                + (elastic_vram_start * rec_bytes) as u64
        } else {
            0
        };

        let per_layer_vram = vram_hot_count / cfg.num_layers;
        let extra_vram = vram_hot_count % cfg.num_layers;

        let mut expert_locs = vec![ExpertLoc::Vram(0); total_experts];
        let mut static_core = vec![false; total_experts];
        let mut elastic_shadow_map: Vec<(usize, u32, u32)> =
            Vec::with_capacity(elastic_lend_slots);
        let mut scratch = vec![0u8; rec_bytes];
        let load_stream = cuda::Stream::new(cuda::CU_STREAM_NON_BLOCKING)?;
        let mut vram_cursor = 0usize;
        let mut ram_cursor = 0usize;

        for l in 0..cfg.num_layers {
            let layer_vram_quota = per_layer_vram + usize::from(l < extra_vram);
            let core_quota = (layer_vram_quota * 3) / 4; // Top-75% static-prior core pin (#303)
            for e in 0..cfg.num_experts {
                let global_e = l * cfg.num_experts + e;
                if e < layer_vram_quota && vram_cursor < vram_hot_count {
                    pack_pups_expert(&exp_shards, &step_shards, l, e, &expert_layout, &mut scratch)?;
                    let base = vram_expert_pool.as_ref().unwrap().ptr()
                        + (vram_cursor * rec_bytes) as u64;
                    cuda::memcpy_h2d_async(base, scratch.as_ptr(), rec_bytes, Some(&load_stream))?;
                    load_stream.synchronize()?;
                    expert_locs[global_e] = ExpertLoc::Vram(vram_cursor as u32);
                    if e < core_quota {
                        static_core[global_e] = true;
                    }
                    // Keep permanent pinned shadow copy for tail slots -> 0.000 ms elastic 4K lending!
                    if elastic_lend_slots > 0 && vram_cursor >= elastic_vram_start {
                        let sh_slot = elastic_shadow_start + (vram_cursor - elastic_vram_start);
                        let pool = ram_expert_pool.as_mut().unwrap().as_mut_slice();
                        let dst = &mut pool[sh_slot * rec_bytes..(sh_slot + 1) * rec_bytes];
                        dst.copy_from_slice(&scratch);
                        elastic_shadow_map.push((global_e, vram_cursor as u32, sh_slot as u32));
                    }
                    vram_cursor += 1;
                } else {
                    let pool = ram_expert_pool.as_mut().unwrap().as_mut_slice();
                    let dst = &mut pool[ram_cursor * rec_bytes..(ram_cursor + 1) * rec_bytes];
                    pack_pups_expert(&exp_shards, &step_shards, l, e, &expert_layout, dst)?;
                    expert_locs[global_e] = ExpertLoc::Ram(ram_cursor as u32);
                    ram_cursor += 1;
                }
            }
        }

        // Collapse populated anonymous arena into 2 MiB THPs & register with CUDA Driver API!
        ram_expert_pool = match ram_expert_pool.take() {
            Some(ExpertHostPool::Thp(mut arena)) => {
                if arena.finalize_collapse_and_register() {
                    Some(ExpertHostPool::Thp(arena))
                } else {
                    // Transparent fallback: copy into standard `cuMemHostAlloc` pinned buffer.
                    let arena_bytes = total_ram_slots * rec_bytes;
                    let mut std_buf = PinnedBuf::alloc(arena_bytes)?;
                    let src = unsafe { std::slice::from_raw_parts(arena.ptr, arena_bytes) };
                    std_buf.as_mut_slice()[..arena_bytes].copy_from_slice(src);
                    drop(arena);
                    Some(ExpertHostPool::Standard(std_buf))
                }
            }
            other => other,
        };

        // If 100% of all 10,240 experts fit in VRAM, upload indirect pointer table for 1-graph CUDA Graph decode!
        let expert_ptrs_dev = if vram_hot_count == total_experts {
            let pool_base = vram_expert_pool.as_ref().unwrap().ptr();
            let mut ptrs = vec![0u64; total_experts];
            for (g, loc) in expert_locs.iter().enumerate() {
                if let ExpertLoc::Vram(vslot) = *loc {
                    ptrs[g] = pool_base + (vslot as usize * rec_bytes) as u64;
                }
            }
            let dev = DeviceBuf::alloc(total_experts * 8)?;
            let raw = unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, total_experts * 8) };
            dev.copy_from_host(raw)?;
            Some(dev)
        } else {
            None
        };

        Ok(Qwen4PupsWeights {
            cfg: cfg.clone(),
            meta,
            expert_layout,
            layers,
            final_hc,
            embed_q_cpu,
            embed_s_cpu,
            lm_head,
            step_lut_dev,
            signs_2048_dev,
            signs_512_dev,
            vram_expert_pool,
            vram_hot_count,
            expert_ptrs_dev,
            ram_expert_pool,
            ram_cold_count,
            ram_free_slots,
            elastic_lend_slots,
            elastic_base_ptr,
            elastic_shadow_map,
            elastic_active: false,
            elastic_pending_refill: Vec::new(),
            static_core,
            expert_locs,
        })
    }

    /// True if `ram_expert_pool` is backed by collapsed 2 MiB THP + CUDA pinned registration.
    #[inline]
    pub fn ram_pool_is_thp(&self) -> bool {
        self.ram_expert_pool.as_ref().is_some_and(|p| p.is_thp())
    }

    /// Update the shadow backup slot for a tail VRAM slot when post-prefill promotion swaps it!
    /// (Wait: we never allow promoting INTO an un-refilled elastic tail during lending; when idle,
    /// keeping `elastic_shadow_map` in sync ensures `lend_tail_for_4k` stays 100% exact!)
    #[inline]
    pub fn lend_tail_for_4k(&mut self) -> Option<u64> {
        if self.elastic_lend_slots == 0 || self.elastic_active || self.elastic_base_ptr == 0 {
            return None;
        }
        // Only borrow if no un-synced pending refill remains; flip all tail slots to their shadow RAM slot in ~1 us!
        if !self.elastic_pending_refill.is_empty() {
            return None;
        }
        for &(g, _vslot, sh_slot) in &self.elastic_shadow_map {
            self.expert_locs[g] = ExpertLoc::Ram(sh_slot);
        }
        self.elastic_active = true;
        Some(self.elastic_base_ptr)
    }

    /// Restore borrowed tail VRAM slots after a 1-pass `pp4096` chunk (keeping `expert_locs` 100% exact!).
    /// If `immediate_count` < `elastic_shadow_map.len()`, the remaining pairs stay in `elastic_pending_refill`
    /// as valid `ExpertLoc::Ram(sh_slot)` until lazily refilled.
    pub fn restore_tail_after_4k(
        &mut self,
        dma: &cuda::Stream,
        immediate_count: usize,
    ) -> std::result::Result<usize, Box<dyn std::error::Error>> {
        if !self.elastic_active {
            return Ok(0);
        }
        let rb = self.expert_layout.total_bytes;
        let pool_ptr = self.vram_expert_pool.as_ref().unwrap().ptr();
        let ram = self.ram_expert_pool.as_ref().unwrap().as_slice();
        let n_all = self.elastic_shadow_map.len();
        let n_now = immediate_count.min(n_all);
        for &(g, vslot, sh_slot) in &self.elastic_shadow_map[..n_now] {
            let dst = pool_ptr + (vslot as usize * rb) as u64;
            let src = &ram[sh_slot as usize * rb..(sh_slot as usize + 1) * rb];
            cuda::memcpy_h2d_async(dst, src.as_ptr(), rb, Some(dma))?;
            self.expert_locs[g] = ExpertLoc::Vram(vslot);
        }
        if n_now > 0 {
            dma.synchronize()?;
        }
        self.elastic_pending_refill.clear();
        for &(g, vslot, sh_slot) in &self.elastic_shadow_map[n_now..] {
            // Keep `expert_locs[g] = Ram(sh_slot)` until lazy refill completes!
            self.elastic_pending_refill.push((g, vslot, sh_slot));
        }
        self.elastic_active = false;
        Ok(n_now)
    }

    /// Refill up to `max_count` lazily pending elastic tail slots back into VRAM (100% exact).
    pub fn flush_pending_refill(
        &mut self,
        dma: &cuda::Stream,
        max_count: usize,
    ) -> std::result::Result<usize, Box<dyn std::error::Error>> {
        if self.elastic_pending_refill.is_empty() {
            return Ok(0);
        }
        let rb = self.expert_layout.total_bytes;
        let pool_ptr = self.vram_expert_pool.as_ref().unwrap().ptr();
        let ram = self.ram_expert_pool.as_ref().unwrap().as_slice();
        let n = max_count.min(self.elastic_pending_refill.len());
        let start = self.elastic_pending_refill.len() - n;
        for &(g, vslot, sh_slot) in &self.elastic_pending_refill[start..] {
            let dst = pool_ptr + (vslot as usize * rb) as u64;
            let src = &ram[sh_slot as usize * rb..(sh_slot as usize + 1) * rb];
            cuda::memcpy_h2d_async(dst, src.as_ptr(), rb, Some(dma))?;
            self.expert_locs[g] = ExpertLoc::Vram(vslot);
        }
        dma.synchronize()?;
        self.elastic_pending_refill.truncate(start);
        Ok(n)
    }

    /// Check if `vslot` is inside the elastic tail and return its shadow map index.
    #[inline]
    pub fn elastic_shadow_idx(&self, vslot: u32) -> Option<usize> {
        if self.elastic_lend_slots == 0 {
            return None;
        }
        let start = self.vram_hot_count.saturating_sub(self.elastic_lend_slots) as u32;
        if vslot >= start {
            Some((vslot - start) as usize)
        } else {
            None
        }
    }

    /// O(1) zero-copy shadow slot update after swapping `g_new` (whose bytes remain in `new_sh_slot`)
    /// into elastic tail `vslot`. Returns the retired old shadow slot to reuse as a free RAM slot!
    #[inline]
    pub fn rotate_shadow_slot(&mut self, vslot: u32, g_new: usize, new_sh_slot: u32) -> Option<u32> {
        let idx = self.elastic_shadow_idx(vslot)?;
        let old_sh = self.elastic_shadow_map[idx].2;
        self.elastic_shadow_map[idx] = (g_new, vslot, new_sh_slot);
        Some(old_sh)
    }

    /// CPU Q8 embedding row lookup (`2 KiB/tok` -> BF16 `[H]`).
    #[inline]
    pub fn embed_lookup_bf16(&self, token_id: u32, dst: &mut [u16]) {
        let h = self.cfg.hidden_size;
        debug_assert_eq!(dst.len(), h);
        let q_row = &self.embed_q_cpu[(token_id as usize) * h..(token_id as usize + 1) * h];
        let groups = h / 128;
        let s_row = &self.embed_s_cpu[(token_id as usize) * groups..(token_id as usize + 1) * groups];
        for g in 0..groups {
            let sc = f16_bits_to_f32(s_row[g]).max(1e-8);
            let qg = &q_row[g * 128..(g + 1) * 128];
            let dg = &mut dst[g * 128..(g + 1) * 128];
            for (o, &q) in dg.iter_mut().zip(qg.iter()) {
                *o = f32_to_bf16_rn(((q as i32) - 127) as f32 * sc);
            }
        }
    }

    #[inline]
    pub fn vram_expert_ptr(&self, vram_slot: u32) -> u64 {
        let rb = self.expert_layout.total_bytes;
        self.vram_expert_pool.as_ref().expect("vram_expert_pool").ptr()
            + ((vram_slot as usize) * rb) as u64
    }

    #[inline]
    pub fn ram_expert_slice(&self, ram_slot: u32) -> &[u8] {
        let rb = self.expert_layout.total_bytes;
        let pool = self.ram_expert_pool.as_ref().expect("ram_expert_pool").as_slice();
        let start = (ram_slot as usize) * rb;
        &pool[start..start + rb]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pups_expert_layout_is_836kib_aligned() {
        let spec_path = Path::new(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/hf_specs/nvidia__Qwen4-35B-A3B-NVFP4__config.json",
        );
        if !spec_path.exists() {
            return;
        }
        let cfg = Qwen4Config::from_json_str(&fs::read_to_string(spec_path).unwrap()).unwrap();
        let lay = Qwen4PupsExpertLayout::for_config(&cfg);
        assert_eq!(lay.gu_trits_row_bytes, 412);
        assert_eq!(lay.dn_trits_row_bytes, 104);
        assert_eq!(lay.total_bytes, 856_064); // 836.0 KiB, 256B aligned!
        assert_eq!(lay.total_bytes % 256, 0);
        // Every region starts & ends on an exact 32-byte boundary -> LDG.E.NA.EFL2.256 is 100% in-bounds!
        for off in [
            lay.gate_trits, lay.gate_ratio, lay.gate_scale,
            lay.up_trits, lay.up_ratio, lay.up_scale,
            lay.down_trits, lay.down_ratio, lay.down_scale,
            lay.total_bytes,
        ] {
            assert_eq!(off % 32, 0, "region offset {off} not 32B aligned");
        }
        // 40 * 256 * 856,064 = 8,766,095,360 B = 8.164 GiB
        assert_eq!(40usize * 256 * lay.total_bytes, 8_766_095_360);
    }

    #[test]
    fn pups_repack_trits_handles_all_mod5_alignments_bit_exact() {
        // Test both K=2048 (mod 5 = 3) and K=512 (mod 5 = 2) across 7 rows -> hits all 5 remainders!
        for &(rows, cols, row_bytes) in &[(7usize, 2048usize, 412usize), (7usize, 512usize, 104usize)] {
            let total = rows * cols;
            let mut trits = vec![0i8; total];
            for (i, t) in trits.iter_mut().enumerate() {
                *t = ((i * 11 + 5) % 3) as i8 - 1;
            }
            let flat_bytes = total.div_ceil(5);
            let mut packed = vec![0u8; flat_bytes];
            for (b, slot) in packed.iter_mut().enumerate().take(flat_bytes) {
                let mut val = 0u8;
                let mut mul = 1u8;
                for d in 0..5 {
                    let idx = b * 5 + d;
                    let digit = if idx < total { (trits[idx] + 1) as u8 } else { 0u8 };
                    val += digit * mul;
                    mul *= 3;
                }
                *slot = val;
            }
            let mut aligned = vec![0u8; rows * row_bytes];
            repack_trits_rows_aligned(&packed, 0, rows, cols, row_bytes, &mut aligned);
            for r in 0..rows {
                let dec = decode_trits_row_aligned_i8(&aligned[r * row_bytes..(r + 1) * row_bytes], cols);
                assert_eq!(&dec[..], &trits[r * cols..(r + 1) * cols], "mismatch rows={rows} cols={cols} r={r}");
            }
        }
    }

    #[test]
    fn pups_step_lut_matches_unpack_py_formula() {
        let meta = PupsPackMeta {
            format: "pack-of-pups".into(),
            version: 2,
            files: Vec::new(),
            levels: [-0.47871518, -0.108357966, 0.31025597, 0.8389428],
            lookup_shape: [1250028, 128],
            signs: BTreeMap::new(),
            shapes: BTreeMap::new(),
        };
        let lut = meta.build_step_lut();
        assert!((lut[4] - 0.5212848).abs() < 1e-5); // nnz=1, c=0
        assert!((lut[7] - 1.8389428).abs() < 1e-5); // nnz=1, c=3
        assert!((lut[16] - 0.7606424).abs() < 1e-5); // nnz=4, c=0
        assert!((lut[19] - 1.4194714).abs() < 1e-5); // nnz=4, c=3
        // nnz=0 uses clamped used=1 -> identical to nnz=1
        for c in 0..4 {
            assert_eq!(lut[c], lut[4 + c]);
        }
    }

    #[test]
    fn real_pack_of_pups_cpu_metadata_and_ple_smoke() {
        let dir = Path::new("/home/ilyaas/models/Pack-of-Pups");
        if !dir.join("pack.json").exists() {
            return;
        }
        assert_eq!(
            crate::exl3_weights::Qwen4WeightsFormat::detect(dir),
            crate::exl3_weights::Qwen4WeightsFormat::PackOfPups
        );
        let cfg = Qwen4Config::load(dir).unwrap();
        let meta = PupsPackMeta::load(dir).unwrap();
        assert_eq!(meta.version, 2);
        assert_eq!(meta.lookup_shape, [1_250_028, 128]);
        assert_eq!(meta.signs["2048"].len(), 2048);
        assert_eq!(meta.signs["512"].len(), 512);

        // Repack expert (layer=0, expert=0) and expert (layer=0, expert=65) strictly on CPU!
        let lay = Qwen4PupsExpertLayout::for_config(&cfg);
        let e0 = Checkpoint::open_file(dir.join("experts-00001-of-00004.safetensors")).unwrap();
        let s0 = Checkpoint::open_file(dir.join("expert-steps-00001-of-00004.safetensors")).unwrap();
        let e1 = Checkpoint::open_file(dir.join("experts-00002-of-00004.safetensors")).unwrap();
        let s1 = Checkpoint::open_file(dir.join("expert-steps-00002-of-00004.safetensors")).unwrap();
        let mut buf = vec![0u8; lay.total_bytes];
        let dummy_exp = [e0, e1];
        let dummy_stp = [s0, s1];
        pack_pups_expert(&dummy_exp, &dummy_stp, 0, 0, &lay, &mut buf).unwrap();
        let tr_g0 = decode_trits_row_aligned_i8(&buf[lay.gate_trits..lay.gate_trits + lay.gu_trits_row_bytes], cfg.hidden_size);
        assert_eq!(tr_g0.len(), cfg.hidden_size);
        assert!(tr_g0.iter().all(|&v| (-1..=1).contains(&v)));
        assert!(tr_g0.iter().any(|&v| v != 0));
        pack_pups_expert(&dummy_exp, &dummy_stp, 0, 65, &lay, &mut buf).unwrap();
        let tr_d0 = decode_trits_row_aligned_i8(&buf[lay.down_trits..lay.down_trits + lay.dn_trits_row_bytes], cfg.moe_intermediate_size);
        assert_eq!(tr_d0.len(), cfg.moe_intermediate_size);
        assert!(tr_d0.iter().any(|&v| v != 0));

        // Real ternary lookup PLE read (464 B/tok!)
        let ple = crate::ple::AsyncPleReader::open_pups(dir, PleHashParams::default()).unwrap();
        let mut st = crate::ple::PleNgramState::default();
        let h = ple.prefetch_async(&[3838, 374, 220, 16, 22], &mut st).unwrap();
        let vals = h.wait().unwrap();
        assert_eq!(vals.len(), 5 * crate::ple::PLE_EMBED_DIM);
        assert!(vals.iter().any(|&v| v != 0));
    }
}
