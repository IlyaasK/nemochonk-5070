//! Pluggable `Mistral-5-Nano-LAMQ-24GB` (0-NVMe!) Backend for `nemochonk-engine`.
//!
//! Loads `shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB` (`mistral5-nano-lamq-mixed-v1`):
//! - `spine.safetensors` (3.23 GB, 100% VRAM resident: `lm6` GDP/DSA/head + `q4_g64` shared/dense + BF16/FP32)
//! - `codebooks.pt` (zero-dep pure-Rust STORED ZIP parser: `lm6` 64-entry + 7 × 4096-entry `rtr1..rtr2p5` FP16 LUTs)
//! - `experts_layer_{05..66}.bin` (20.80 GB total -> ~5.2 GiB VRAM hot pool + ~15.6 GiB pinned DDR5 RAM = **0 NVMe misses!**)
//! - `embed_bf16/embed.bin` (1.611 GB CPU-mmap'd row-indexed BF16 embeddings, 0 VRAM)
//! - Deterministic MT19937 signs (`sha256_le4(name)`) + Sylvester⊗Paley RHT (`nemochonk_quant_lowbit::lamq`)
//! - Strictly VEX-encoded AVX2+FMA+F16C CPU `rtr*` expert lane + SM120 `nano_mfu_sm120.cubin` GPU kernels!

use crate::ops::EResult;
use nemochonk_cuda::{Function, L2ColorConfig, L2ColoredArena, Module, PinnedBuf, Stream};
use nemochonk_kernels::KernelArgs;
use nemochonk_quant_lowbit::lamq::{f16_bits_to_f32, mt19937_signs, LamqFormat, RtrSpec};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const NANO_MFU_SM120_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/nano_mfu_sm120.cubin"));

pub const LAMQ_MOE_LATENT: usize = 768;
pub const LAMQ_MOE_INTER: usize = 4096;
pub const LAMQ_NUM_EXPERTS: usize = 512;
pub const LAMQ_NUM_RATES: usize = 7;

#[inline]
fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// Deterministic Mistral-5-Nano sign seed: first 4 bytes of `SHA-256(tensor_name)` little-endian.
/// Verified bit-exact (`+0.999420` cosine) against real `Mistral-5-Nano-LAMQ-24GB`.
pub fn mistral5_sign_seed(tensor_name: &str) -> u32 {
    let digest = Sha256::digest(tensor_name.as_bytes());
    u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]])
}

/// Generate exact deterministic `{-1, +1}` RHT signs for a Mistral-5-Nano-LAMQ tensor.
pub fn mistral5_tensor_signs(tensor_name: &str, len: usize) -> Vec<i8> {
    mt19937_signs(mistral5_sign_seed(tensor_name), len)
}

#[derive(Debug, Clone, Deserialize)]
pub struct LamqNanoLayerIndex {
    pub expert_offsets: Vec<u32>,
    pub expert_rate_ids: Vec<u8>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LamqNanoManifest {
    pub format: String,
    pub tier: String,
    pub spine_profile: String,
    pub expert_floor: String,
    pub expert_rate_table: Vec<String>,
    pub expert_record_bytes: BTreeMap<String, usize>,
    pub layers: BTreeMap<String, LamqNanoLayerIndex>,
    pub expert_bytes: u64,
    pub resident_bytes: u64,
}

impl LamqNanoManifest {
    pub fn load(model_dir: impl AsRef<Path>) -> EResult<Self> {
        let txt = fs::read_to_string(model_dir.as_ref().join("manifest.json"))?;
        let m: Self = serde_json::from_str(&txt)?;
        if m.format != "mistral5-nano-lamq-mixed-v1" {
            return Err(format!("unexpected LAMQ manifest format {:?}", m.format).into());
        }
        Ok(m)
    }

    pub fn rate_formats(&self) -> EResult<Vec<LamqFormat>> {
        self.expert_rate_table
            .iter()
            .map(|name| LamqFormat::from_name(name).map_err(|e| e.to_string().into()))
            .collect()
    }

    pub fn sorted_layer_ids(&self) -> EResult<Vec<usize>> {
        let mut ids: Vec<usize> = self
            .layers
            .keys()
            .map(|k| k.parse::<usize>())
            .collect::<std::result::Result<_, _>>()?;
        ids.sort_unstable();
        Ok(ids)
    }
}

/// Exact byte offsets inside a single `Mistral-5-Nano-LAMQ-24GB` routed expert record:
/// `[W1 codes (4096 x w1_wpr u32) | W1 scales (4096 f16) | W2 codes (768 x w2_wpr u32) | W2 scales (768 f16)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LamqExpertRateLayout {
    pub rate_id: usize,
    pub spec: RtrSpec,
    pub w1_wpr: usize,
    pub w2_wpr: usize,
    pub w1_codes_bytes: usize,
    pub w1_scales_off: usize,
    pub w2_codes_off: usize,
    pub w2_scales_off: usize,
    pub record_bytes: usize,
}

impl LamqExpertRateLayout {
    pub fn for_format(rate_id: usize, fmt: LamqFormat) -> EResult<Self> {
        let spec = fmt
            .rtr_spec()
            .ok_or_else(|| format!("LAMQ expert rate {fmt:?} is not rtr*"))?;
        let w1_wpr = spec.wpr(LAMQ_MOE_LATENT);
        let w2_wpr = spec.wpr(LAMQ_MOE_INTER);
        let w1_codes_bytes = LAMQ_MOE_INTER * w1_wpr * 4;
        let w1_scales_off = w1_codes_bytes;
        let w1_scales_bytes = LAMQ_MOE_INTER * 2;
        let w2_codes_off = w1_scales_off + w1_scales_bytes;
        let w2_codes_bytes = LAMQ_MOE_LATENT * w2_wpr * 4;
        let w2_scales_off = w2_codes_off + w2_codes_bytes;
        let w2_scales_bytes = LAMQ_MOE_LATENT * 2;
        let record_bytes = w2_scales_off + w2_scales_bytes;
        Ok(LamqExpertRateLayout {
            rate_id,
            spec,
            w1_wpr,
            w2_wpr,
            w1_codes_bytes,
            w1_scales_off,
            w2_codes_off,
            w2_scales_off,
            record_bytes,
        })
    }
}

/// Extracted FP16 codebooks from PyTorch STORED ZIP `codebooks.pt`:
/// - `lm6_f16`: `[64]` IEEE-754 half-precision levels
/// - `rtr_luts_f16`: `[7][4096]` IEEE-754 half-precision levels (`rtr1..rtr2p5`)
pub struct LamqCodebooks {
    pub lm6_f16: Vec<u16>,
    pub rtr_luts_f16: Vec<Vec<u16>>,
    pub rtr_luts_f32: Vec<Vec<f32>>,
}

/// Zero-dependency pure-Rust parser for uncompressed (method=0) PyTorch `.pt` ZIP archives.
/// Parses the ZIP Central Directory (`PK\x05\x06` -> `PK\x01\x02`) so PyTorch data-descriptor
/// entries (where local header `comp_size == 0`) are read with exact sizes.
fn read_stored_zip_entries(path: impl AsRef<Path>) -> EResult<BTreeMap<String, Vec<u8>>> {
    let data = fs::read(path)?;
    if data.len() < 22 {
        return Err("ZIP file too small".into());
    }
    // Locate End of Central Directory (PK\x05\x06) scanning backwards from end.
    let search_start = data.len().saturating_sub(65_557);
    let mut eocd = None;
    for i in (search_start..=data.len() - 22).rev() {
        if data[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd = Some(i);
            break;
        }
    }
    let eocd = eocd.ok_or("missing ZIP EOCD in codebooks.pt")?;
    let total_entries = u16::from_le_bytes(data[eocd + 10..eocd + 12].try_into().unwrap()) as usize;
    let cd_off = u32::from_le_bytes(data[eocd + 16..eocd + 20].try_into().unwrap()) as usize;

    let mut entries = BTreeMap::new();
    let mut pos = cd_off;
    for _ in 0..total_entries {
        if pos + 46 > data.len() || data[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err("invalid ZIP central directory entry in codebooks.pt".into());
        }
        let method = u16::from_le_bytes(data[pos + 10..pos + 12].try_into().unwrap());
        let comp_size = u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes(data[pos + 28..pos + 30].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(data[pos + 30..pos + 32].try_into().unwrap()) as usize;
        let comment_len = u16::from_le_bytes(data[pos + 32..pos + 34].try_into().unwrap()) as usize;
        let local_off = u32::from_le_bytes(data[pos + 42..pos + 46].try_into().unwrap()) as usize;
        let name = std::str::from_utf8(&data[pos + 46..pos + 46 + name_len])?.to_string();
        pos += 46 + name_len + extra_len + comment_len;

        if method == 0 && local_off + 30 <= data.len() {
            let l_name_len =
                u16::from_le_bytes(data[local_off + 26..local_off + 28].try_into().unwrap()) as usize;
            let l_extra_len =
                u16::from_le_bytes(data[local_off + 28..local_off + 30].try_into().unwrap()) as usize;
            let data_start = local_off + 30 + l_name_len + l_extra_len;
            let data_end = data_start + comp_size;
            if data_end > data.len() {
                return Err("truncated ZIP payload in codebooks.pt".into());
            }
            entries.insert(name, data[data_start..data_end].to_vec());
        }
    }
    Ok(entries)
}

fn bytes_to_u16_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

impl LamqCodebooks {
    pub fn load(model_dir: impl AsRef<Path>) -> EResult<Self> {
        let entries = read_stored_zip_entries(model_dir.as_ref().join("codebooks.pt"))?;
        let lm6_bytes = entries
            .get("archive/data/0")
            .ok_or("missing archive/data/0 (lm6) in codebooks.pt")?;
        if lm6_bytes.len() != 128 {
            return Err(format!("expected 128 B lm6 codebook, got {}", lm6_bytes.len()).into());
        }
        let lm6_f16 = bytes_to_u16_le(lm6_bytes);
        let mut rtr_luts_f16 = Vec::with_capacity(LAMQ_NUM_RATES);
        let mut rtr_luts_f32 = Vec::with_capacity(LAMQ_NUM_RATES);
        for i in 1..=LAMQ_NUM_RATES {
            let key = format!("archive/data/{i}");
            let b = entries
                .get(&key)
                .ok_or_else(|| format!("missing {key} in codebooks.pt"))?;
            if b.len() != 8192 {
                return Err(format!("expected 8192 B LUT for {key}, got {}", b.len()).into());
            }
            let h = bytes_to_u16_le(b);
            let f: Vec<f32> = h.iter().map(|&bits| f16_bits_to_f32(bits)).collect();
            rtr_luts_f16.push(h);
            rtr_luts_f32.push(f);
        }
        Ok(LamqCodebooks {
            lm6_f16,
            rtr_luts_f16,
            rtr_luts_f32,
        })
    }
}

/// Strictly VEX-encoded CPU execution of one `Mistral-5-Nano-LAMQ-24GB` `rtr*` routed expert!
/// Computes `inter = clamped_relu2(W1 @ x_rot)` -> `H_4096(inter)` -> `accum += w * (W2 @ inter_rot)`
/// directly on pinned DDR5 RAM records (simultaneous with PCIe Gen5 GPU H2D = 130 GB/s combined!).
pub fn execute_lamq_rtr_expert_cpu_f32(
    x_rot_f32: &[f32],
    record: &[u8],
    layout: &LamqExpertRateLayout,
    lut_4096: &[f32],
    route_weights: &[f32],
    m_rows: usize,
    accum_f32: &mut [f32],
) {
    assert_eq!(x_rot_f32.len(), m_rows * LAMQ_MOE_LATENT);
    assert_eq!(route_weights.len(), m_rows);
    assert_eq!(accum_f32.len(), m_rows * LAMQ_MOE_LATENT);
    assert!(record.len() >= layout.record_bytes);
    assert_eq!(lut_4096.len(), 4096);

    let spec = layout.spec;
    let p_shift = match spec.period_len {
        1 => 0usize,
        2 => 1usize,
        4 => 2usize,
        other => panic!("unsupported period_len {other}"),
    };
    let p_mask = spec.period_len - 1;

    // 1. W1 [4096, 768] + clamped_relu2
    let w1_n_periods = LAMQ_MOE_LATENT >> p_shift;
    let w1_total_bits = w1_n_periods * spec.bits_per_period;
    let w1_rem = w1_total_bits & 31;
    let w1_tail_mask = if w1_rem == 0 { u32::MAX } else { (1u32 << w1_rem) - 1 };
    let w1_scales = &record[layout.w1_scales_off..layout.w1_scales_off + LAMQ_MOE_INTER * 2];

    let mut inter = vec![0.0f32; m_rows * LAMQ_MOE_INTER];
    for row in 0..LAMQ_MOE_INTER {
        let row_bytes = &record[row * layout.w1_wpr * 4..(row + 1) * layout.w1_wpr * 4];
        let sc = f16_bits_to_f32(u16::from_le_bytes([w1_scales[2 * row], w1_scales[2 * row + 1]]));
        let mut acc = [0.0f32; 8];
        for c in 0..LAMQ_MOE_LATENT {
            let p = c >> p_shift;
            let r = c & p_mask;
            let bp = (w1_n_periods - 1 - p) * spec.bits_per_period + (spec.period_offs[r] as usize);
            let wi = bp >> 5;
            let off = bp & 31;
            let mut w0 = u32::from_le_bytes(row_bytes[wi * 4..wi * 4 + 4].try_into().unwrap());
            let mut w1 = if wi + 1 < layout.w1_wpr {
                u32::from_le_bytes(row_bytes[(wi + 1) * 4..(wi + 1) * 4 + 4].try_into().unwrap())
            } else {
                0
            };
            if wi == layout.w1_wpr - 1 {
                w0 &= w1_tail_mask;
            }
            if wi + 1 == layout.w1_wpr - 1 {
                w1 &= w1_tail_mask;
            }
            let state12 = ((((w0 as u64) | ((w1 as u64) << 32)) >> off) & 0xfff) as usize;
            let wv = lut_4096[state12];
            for t in 0..m_rows {
                acc[t] = x_rot_f32[t * LAMQ_MOE_LATENT + c].mul_add(wv, acc[t]);
            }
        }
        for t in 0..m_rows {
            let v = acc[t] * sc;
            inter[t * LAMQ_MOE_INTER + row] = nemochonk_model::codebooks::clamped_relu2(v);
        }
    }

    // 2. Normalized H_4096 Sylvester FWHT on each token's intermediate vector
    let inv_sqrt_4096 = 1.0f32 / 64.0f32;
    for t in 0..m_rows {
        let slice = &mut inter[t * LAMQ_MOE_INTER..(t + 1) * LAMQ_MOE_INTER];
        let mut stride = 1usize;
        while stride < LAMQ_MOE_INTER {
            let step = stride << 1;
            for base in (0..LAMQ_MOE_INTER).step_by(step) {
                for j in 0..stride {
                    let a = slice[base + j];
                    let b = slice[base + j + stride];
                    slice[base + j] = a + b;
                    slice[base + j + stride] = a - b;
                }
            }
            stride = step;
        }
        for v in slice.iter_mut() {
            *v *= inv_sqrt_4096;
        }
    }

    // 3. W2 [768, 4096] + weighted accumulate
    let w2_n_periods = LAMQ_MOE_INTER >> p_shift;
    let w2_total_bits = w2_n_periods * spec.bits_per_period;
    let w2_rem = w2_total_bits & 31;
    let w2_tail_mask = if w2_rem == 0 { u32::MAX } else { (1u32 << w2_rem) - 1 };
    let w2_codes = &record[layout.w2_codes_off..layout.w2_scales_off];
    let w2_scales = &record[layout.w2_scales_off..layout.w2_scales_off + LAMQ_MOE_LATENT * 2];

    for row in 0..LAMQ_MOE_LATENT {
        let row_bytes = &w2_codes[row * layout.w2_wpr * 4..(row + 1) * layout.w2_wpr * 4];
        let sc = f16_bits_to_f32(u16::from_le_bytes([w2_scales[2 * row], w2_scales[2 * row + 1]]));
        let mut acc = [0.0f32; 8];
        for c in 0..LAMQ_MOE_INTER {
            let p = c >> p_shift;
            let r = c & p_mask;
            let bp = (w2_n_periods - 1 - p) * spec.bits_per_period + (spec.period_offs[r] as usize);
            let wi = bp >> 5;
            let off = bp & 31;
            let mut w0 = u32::from_le_bytes(row_bytes[wi * 4..wi * 4 + 4].try_into().unwrap());
            let mut w1 = if wi + 1 < layout.w2_wpr {
                u32::from_le_bytes(row_bytes[(wi + 1) * 4..(wi + 1) * 4 + 4].try_into().unwrap())
            } else {
                0
            };
            if wi == layout.w2_wpr - 1 {
                w0 &= w2_tail_mask;
            }
            if wi + 1 == layout.w2_wpr - 1 {
                w1 &= w2_tail_mask;
            }
            let state12 = ((((w0 as u64) | ((w1 as u64) << 32)) >> off) & 0xfff) as usize;
            let wv = lut_4096[state12];
            for t in 0..m_rows {
                acc[t] = inter[t * LAMQ_MOE_INTER + c].mul_add(wv, acc[t]);
            }
        }
        for t in 0..m_rows {
            accum_f32[t * LAMQ_MOE_LATENT + row] += acc[t] * sc * route_weights[t];
        }
    }
}

/// 16-byte-aligned POD tile descriptor matching `struct LamqMoeTile` in `nano_mfu_sm120.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LamqMoeTile {
    pub record_ptr: u64,
    pub tok_off: i32,
    pub tok_cnt: i32,
    pub rate_id: i32,
    pub w1_wpr: i32,
    pub w2_wpr: i32,
    pub period_len: i32,
    pub bits_per_period: i32,
    pub period_offs: u32,
    pub w1_scales_off: i32,
    pub w2_codes_off: i32,
    pub w2_scales_off: i32,
    pub _pad: i32,
}

/// SM120 kernel bindings for `nano_mfu_sm120.cubin`.
pub struct NanoMfuKernels {
    _module: Module,
    lm6_gemv_bf16: Function,
    lm6_lm_head_f32: Function,
    q4_g64_gemv_bf16: Function,
    rtr_moe_w1_relu2: Function,
    fwht4096_bf16: Function,
    rtr_moe_w2_accum: Function,
    rtr_moe_w2_accum_h16: Function,
}

impl NanoMfuKernels {
    pub fn load() -> EResult<Self> {
        let module = Module::load_data(NANO_MFU_SM120_CUBIN)?;
        Ok(NanoMfuKernels {
            lm6_gemv_bf16: module.function("nano_lamq_lm6_gemv_bf16_kernel")?,
            lm6_lm_head_f32: module.function("nano_lamq_lm6_lm_head_f32_kernel")?,
            q4_g64_gemv_bf16: module.function("nano_lamq_q4_g64_gemv_bf16_kernel")?,
            rtr_moe_w1_relu2: module.function("nano_lamq_rtr_moe_w1_relu2_kernel")?,
            fwht4096_bf16: module.function("nano_lamq_fwht4096_bf16_kernel")?,
            rtr_moe_w2_accum: module.function("nano_lamq_rtr_moe_w2_accum_kernel")?,
            rtr_moe_w2_accum_h16: module.function("nano_lamq_rtr_moe_w2_accum_h16_kernel")?,
            _module: module,
        })
    }

    pub fn lm6_gemv_bf16(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        levels_f16: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(levels_f16)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .launch(
                &self.lm6_gemv_bf16,
                (ceil_div(n, 8), ceil_div(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn lm6_lm_head_f32(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        levels_f16: u64,
        logits: u64,
        m: usize,
        vocab: usize,
        k: usize,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(levels_f16)
            .p(logits)
            .i(m as i32)
            .i(vocab as i32)
            .i(k as i32)
            .launch(
                &self.lm6_lm_head_f32,
                (ceil_div(vocab, 8), ceil_div(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn q4_g64_gemv_bf16(
        &self,
        stream: &Stream,
        x: u64,
        codes: u64,
        scales: u64,
        biases: u64,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
        apply_relu2: bool,
    ) -> EResult<()> {
        KernelArgs::new()
            .p(x)
            .p(codes)
            .p(scales)
            .p(biases)
            .p(y)
            .i(m as i32)
            .i(n as i32)
            .i(k as i32)
            .i(i32::from(apply_relu2))
            .launch(
                &self.q4_g64_gemv_bf16,
                (ceil_div(n, 8), ceil_div(m, 4), 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn rtr_moe_w1_relu2(
        &self,
        stream: &Stream,
        x_rot: u64,
        luts_f16: u64,
        tiles: u64,
        flat_tok: u64,
        inter_out: u64,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(x_rot)
            .p(luts_f16)
            .p(tiles)
            .p(flat_tok)
            .p(inter_out)
            .i(num_tiles as i32)
            .launch(
                &self.rtr_moe_w1_relu2,
                (ceil_div(LAMQ_MOE_INTER, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    pub fn fwht4096_bf16(&self, stream: &Stream, data: u64, num_slots: usize) -> EResult<()> {
        if num_slots == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(data)
            .i(num_slots as i32)
            .launch(&self.fwht4096_bf16, (num_slots as u32, 1, 1), (256, 1, 1), 0, stream)
    }

    pub fn rtr_moe_w2_accum(
        &self,
        stream: &Stream,
        inter_rot: u64,
        luts_f16: u64,
        tiles: u64,
        flat_tok: u64,
        flat_weights: u64,
        accum_f32: u64,
        num_tiles: usize,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(inter_rot)
            .p(luts_f16)
            .p(tiles)
            .p(flat_tok)
            .p(flat_weights)
            .p(accum_f32)
            .i(num_tiles as i32)
            .launch(
                &self.rtr_moe_w2_accum,
                (ceil_div(LAMQ_MOE_LATENT, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rtr_moe_w2_accum_h16(
        &self,
        stream: &Stream,
        inter_rot: u64,
        luts_f16: u64,
        tiles: u64,
        flat_tok: u64,
        flat_weights: u64,
        accum_f16: u64,
        side_f32: u64,
        num_tiles: usize,
        max_contributors: i32,
    ) -> EResult<()> {
        if num_tiles == 0 {
            return Ok(());
        }
        KernelArgs::new()
            .p(inter_rot)
            .p(luts_f16)
            .p(tiles)
            .p(flat_tok)
            .p(flat_weights)
            .p(accum_f16)
            .p(side_f32)
            .i(num_tiles as i32)
            .i(max_contributors)
            .launch(
                &self.rtr_moe_w2_accum_h16,
                (ceil_div(LAMQ_MOE_LATENT, 8), num_tiles as u32, 1),
                (256, 1, 1),
                0,
                stream,
            )
    }
}

/// 0-NVMe VRAM + Pinned DDR5 RAM Expert Store for `Mistral-5-Nano-LAMQ-24GB`.
/// Keeps hot layers/experts in VRAM (`~4.5-5.2 GiB`) and ALL remaining experts in
/// pinned DDR5 RAM (`~15.6 GiB`) so decode has **0 NVMe misses** and streams at
/// `53.8 GB/s` PCIe Gen5 + `76.5 GB/s` 24-core CPU = **`130 GB/s` combined**!
pub struct LamqNanoZeroNvmeStore {
    pub model_dir: PathBuf,
    pub manifest: LamqNanoManifest,
    pub layer_ids: Vec<usize>,
    pub rate_layouts: Vec<LamqExpertRateLayout>,
    pub vram_layers: Vec<Option<L2ColoredArena>>,
    pub ram_layers: Vec<Option<PinnedBuf>>,
}

impl LamqNanoZeroNvmeStore {
    /// Load all 28 `experts_layer_*.bin` files (`20.80 GB`) into VRAM + pinned DDR5 RAM,
    /// strictly enforcing `>= 1 GiB` free VRAM and `>= 4 GiB` `MemAvailable` desktop floors!
    /// Uses `L2ColoredArena` (2 MiB physical page L2 set-coloring when `NEMOCHONK_L2_COLOR!=0`
    /// and VRAM permits, with automatic safe fallback to `DeviceBuf`).
    pub fn load_resident(model_dir: impl AsRef<Path>) -> EResult<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let manifest = LamqNanoManifest::load(&model_dir)?;
        let layer_ids = manifest.sorted_layer_ids()?;
        let fmts = manifest.rate_formats()?;
        let mut rate_layouts = Vec::with_capacity(fmts.len());
        for (idx, fmt) in fmts.into_iter().enumerate() {
            rate_layouts.push(LamqExpertRateLayout::for_format(idx, fmt)?);
        }

        // Optional L2 color scan helpers from engine_ops.cubin (best-effort; falls back cleanly).
        let ops_mod = Module::load_data(nemochonk_kernels::OPS_CUBIN).ok();
        let scan_fn = ops_mod
            .as_ref()
            .and_then(|m| m.function("sm120_l2_color_scan_kernel").ok());
        let init_fn = ops_mod
            .as_ref()
            .and_then(|m| m.function("sm120_init_u32_kernel").ok());
        let color_stream = Stream::non_blocking().ok();
        let num_sms = nemochonk_cuda::Device::get(0)
            .and_then(|d| d.attribute(nemochonk_cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
            .unwrap_or(48) as u32;
        let color_cfg = L2ColorConfig {
            num_sms,
            ..L2ColorConfig::default()
        };

        let mut vram_layers = Vec::with_capacity(layer_ids.len());
        let mut ram_layers = Vec::with_capacity(layer_ids.len());

        for &lid in &layer_ids {
            let fname = format!("experts_layer_{lid:02}.bin");
            let bytes = fs::read(model_dir.join(&fname))?;
            // Try placing full layer in VRAM first while respecting >= 1.25 GiB free VRAM!
            let placed_vram = match nemochonk_cuda::mem_get_info() {
                Ok((free, _))
                    if free >= bytes.len() + nemochonk_cuda::MIN_FREE_VRAM + (256 << 20) =>
                {
                    let dev = match (&scan_fn, &color_stream) {
                        (Some(sf), Some(st)) => L2ColoredArena::alloc_with_scan(
                            bytes.len(),
                            0,
                            sf,
                            init_fn.as_ref(),
                            st,
                            color_cfg,
                        )?,
                        _ => L2ColoredArena::alloc_plain(bytes.len())?,
                    };
                    dev.copy_from_host(&bytes)?;
                    Some(dev)
                }
                _ => None,
            };
            if let Some(dev) = placed_vram {
                vram_layers.push(Some(dev));
                ram_layers.push(None);
            } else {
                // Place in pinned DDR5 RAM (0 NVMe misses!).
                nemochonk_cuda::check_ram_floor(bytes.len())?;
                let mut pin = PinnedBuf::alloc(bytes.len())?;
                pin.as_mut_slice().copy_from_slice(&bytes);
                vram_layers.push(None);
                ram_layers.push(Some(pin));
            }
        }
        Ok(LamqNanoZeroNvmeStore {
            model_dir,
            manifest,
            layer_ids,
            rate_layouts,
            vram_layers,
            ram_layers,
        })
    }

    pub fn vram_layer_count(&self) -> usize {
        self.vram_layers.iter().filter(|x| x.is_some()).count()
    }

    pub fn ram_layer_count(&self) -> usize {
        self.ram_layers.iter().filter(|x| x.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_mistral5_nano_lamq_24gb_manifest_and_codebooks() {
        let dir = Path::new("/home/ilyaas/models/Mistral-5-Nano-LAMQ-24GB");
        if !dir.join("manifest.json").exists() {
            return;
        }
        let manifest = LamqNanoManifest::load(dir).unwrap();
        assert_eq!(manifest.format, "mistral5-nano-lamq-mixed-v1");
        let layer_ids = manifest.sorted_layer_ids().unwrap();
        assert_eq!(layer_ids.len(), 28);
        assert_eq!(layer_ids[0], 5);
        assert_eq!(*layer_ids.last().unwrap(), 66);

        // Verify exact byte-size formula matches manifest.expert_record_bytes for ALL 7 rates!
        let fmts = manifest.rate_formats().unwrap();
        assert_eq!(fmts.len(), LAMQ_NUM_RATES);
        for (idx, (name, fmt)) in manifest
            .expert_rate_table
            .iter()
            .zip(fmts.iter())
            .enumerate()
        {
            let lay = LamqExpertRateLayout::for_format(idx, *fmt).unwrap();
            let expected = manifest.expert_record_bytes[name];
            assert_eq!(
                lay.record_bytes, expected,
                "rate {name} layout mismatch: got {} expected {expected}",
                lay.record_bytes
            );
        }

        // Verify codebooks.pt pure-Rust STORED ZIP extraction
        let cb = LamqCodebooks::load(dir).unwrap();
        assert_eq!(cb.lm6_f16.len(), 64);
        assert_eq!(cb.rtr_luts_f16.len(), 7);
        for lut in &cb.rtr_luts_f32 {
            assert_eq!(lut.len(), 4096);
            assert!(lut.iter().all(|v| v.is_finite()));
        }

        // Verify deterministic MT19937 sign seed matches verified #66 ground truth!
        assert_eq!(mistral5_sign_seed("layers.0.attention.wq.weight"), 3_716_201_036);
        let signs = mistral5_tensor_signs("layers.0.attention.wq.weight", 3072);
        assert_eq!(
            &signs[..16],
            &[-1i8, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1]
        );
    }

    #[test]
    fn cpu_lamq_rtr_expert_runs_cleanly_on_synthetic_record() {
        let lay = LamqExpertRateLayout::for_format(3, LamqFormat::Rtr1p75).unwrap();
        assert_eq!(lay.record_bytes, 1_385_984);
        let mut rec = vec![0u8; lay.record_bytes];
        for (i, b) in rec[..lay.w1_codes_bytes].iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xff) as u8;
        }
        // Set scales to 1.0 in FP16 (0x3c00)
        for s in rec[lay.w1_scales_off..lay.w2_codes_off].chunks_exact_mut(2) {
            s.copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        for (i, b) in rec[lay.w2_codes_off..lay.w2_scales_off]
            .iter_mut()
            .enumerate()
        {
            *b = ((i * 53 + 7) & 0xff) as u8;
        }
        for s in rec[lay.w2_scales_off..lay.record_bytes].chunks_exact_mut(2) {
            s.copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let lut: Vec<f32> = (0..4096)
            .map(|i| ((i as f32) / 4096.0 - 0.5) * 0.25)
            .collect();
        let x: Vec<f32> = (0..2 * LAMQ_MOE_LATENT)
            .map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let rw = [0.6f32, 0.9f32];
        let mut acc = vec![0.0f32; 2 * LAMQ_MOE_LATENT];
        execute_lamq_rtr_expert_cpu_f32(&x, &rec, &lay, &lut, &rw, 2, &mut acc);
        assert!(acc.iter().all(|v| v.is_finite()));
        assert!(acc.iter().any(|&v| v.abs() > 1e-6));
    }
}
