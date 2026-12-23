//! Bare-metal Apple M1 Pro (G13S / Borealis Vulkan 1.4) engine for
//! **`prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp`** (Qwen3.8-27B hybrid GDN + Full-Attn + FWHT_1024 + MTP).
//!
//! Features:
//! - Lossless in-RAM repack of all 401 `PTQ1_0` linear matrices -> 128-bit `uvec4` `PQ2` (~1.6s on 8 P-cores).
//! - Single-command-buffer per-token execution with fused `AddResid+RMSNorm` & `SwiGLU+FWHT_1024`.
//! - Column-stable `T_BATCH = 1..4` `pq2_gemv` (single weight pass for MTP verification -> bit-exact greedy parity!).
//! - Native G13S `8×8×8` `VK_KHR_cooperative_matrix` FP16->FP32 prefill GEMM (`pq2_gemm_cm`) for `T >= 5`.
//! - Full `blk.64.*` (`Q4_0`) MTP speculative draft head with exact GDN state snapshot & replay rollback.

use crate::gguf::{GgufFile, GgufValue};
use crate::shaders;
use crate::vk::{CmdRunner, ComputePipeline, UnifiedBuffer, VkContext};
use bytemuck::{Pod, Zeroable};
use half::f16;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

// ============================================================================
// Push-constant structs (matching shaders/*.comp byte-for-byte, <= 128 B each)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormPush {
    x_addr: u64,
    resid_addr: u64,
    w_addr: u64,
    y_addr: u64,
    h: u32,
    eps: f32,
    scale_out: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Fwht1024Push {
    x_addr: u64,
    y_addr: u64,
    signs_addr: u64,
    up_addr: u64,
    h: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pq2GemvPush {
    codes_addr: u64,
    scales_addr: u64,
    x_addr: u64,
    y_addr: u64,
    n: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pq2GemmCmPush {
    codes_addr: u64,
    scales_addr: u64,
    x_addr: u64,
    y_addr: u64,
    t: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvPush {
    w_addr: u64,
    x_addr: u64,
    y_addr: u64,
    n: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedPush {
    embd_addr: u64,
    ids_addr: u64,
    out_addr: u64,
    h: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwiGluPush {
    gate_addr: u64,
    up_addr: u64,
    out_addr: u64,
    f: u32,
    stride_in: u32,
    t: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnConvPush {
    x_addr: u64,
    w_addr: u64,
    state_addr: u64,
    out_addr: u64,
    t: u32,
    d: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnRecPush {
    qkv_addr: u64,
    alpha_addr: u64,
    beta_addr: u64,
    ssm_a_addr: u64,
    dt_bias_addr: u64,
    state_addr: u64,
    out_addr: u64,
    t: u32,
    hv: u32,
    hk: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnWyPrepPush {
    qkv_addr: u64,
    alpha_addr: u64,
    beta_addr: u64,
    ssm_a_addr: u64,
    dt_bias_addr: u64,
    wy_w_addr: u64,
    wy_u0_addr: u64,
    wy_qg_addr: u64,
    wy_ke_addr: u64,
    wy_a_addr: u64,
    wy_gend_addr: u64,
    t: u32,
    hv: u32,
    hk: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnWyStatePush {
    wy_w_addr: u64,
    wy_u0_addr: u64,
    wy_qg_addr: u64,
    wy_ke_addr: u64,
    wy_a_addr: u64,
    wy_gend_addr: u64,
    state_addr: u64,
    out_addr: u64,
    t: u32,
    hv: u32,
    num_chunks: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnNormPush {
    o_addr: u64,
    z_addr: u64,
    norm_addr: u64,
    out_addr: u64,
    hv: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Qwen35QkPrepPush {
    qg_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    gate_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    hq: u32,
    hkv: u32,
    d: u32,
    rope_dim: u32,
    pos_base: u32,
    rope_theta: f32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GqaDecodePush {
    q_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    gate_addr: u64,
    out_addr: u64,
    hq: u32,
    hkv: u32,
    d: u32,
    pos_base: u32,
    window: u32,
    kv_ring_cap: u32,
    gate_stride: u32,
    scale: f32,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GqaPrefillPush {
    q_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    gate_addr: u64,
    out_addr: u64,
    t: u32,
    hq: u32,
    hkv: u32,
    pos_base: u32,
    gate_stride: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormFwhtPush {
    x_addr: u64,
    resid_addr: u64,
    w_addr: u64,
    signs_addr: u64,
    y_norm_addr: u64,
    y_rot_addr: u64,
    h: u32,
    eps: f32,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnNormFwhtPush {
    o_addr: u64,
    z_addr: u64,
    norm_addr: u64,
    signs_addr: u64,
    y_rot_addr: u64,
    hv: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyVec4Push {
    src_addr: u64,
    dst_addr: u64,
    num_vec4: u32,
    _pad: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastOnly,
    All,
}

// ============================================================================
// Pure-Rust CPU FP32 Reference Helpers & Lossless PTQ1_0 -> PQ2 Repacker
// ============================================================================

#[inline]
pub fn decode_ptq1_0_trits(blk: &[u8], trits: &mut [i8; 128]) -> u16 {
    for m in 0..16usize {
        let mut v = blk[m] as u32;
        for n in 0..5usize {
            let w = v * 3;
            trits[16 * n + m] = ((w >> 8) as i8) - 1;
            v = w & 0xFF;
        }
    }
    for m in 0..8usize {
        let mut v = blk[16 + m] as u32;
        for n in 0..5usize {
            let w = v * 3;
            trits[80 + 8 * n + m] = ((w >> 8) as i8) - 1;
            v = w & 0xFF;
        }
    }
    for h in 0..2usize {
        let mut v = blk[24 + h] as u32;
        for n in 0..4usize {
            let w = v * 3;
            trits[120 + 2 * n + h] = ((w >> 8) as i8) - 1;
            v = w & 0xFF;
        }
    }
    u16::from_le_bytes([blk[26], blk[27]])
}

pub fn repack_ptq1_0_to_pq2_tiled16(
    src: &[u8],
    n: usize,
    k: usize,
    codes_dst: &mut [u8],
    scales_dst: &mut [u8],
) {
    assert_eq!(n % 16, 0, "PQ2 tiled16 requires N % 16 == 0, got N={n}");
    assert_eq!(k % 128, 0, "PQ2 tiled16 requires K % 128 == 0, got K={k}");
    let nb = k / 128;
    let v4_per_row = k / 64;
    let n_tiles = n / 16;
    debug_assert_eq!(src.len(), n * nb * 28);
    debug_assert_eq!(codes_dst.len(), n_tiles * v4_per_row * 16 * 16);
    debug_assert_eq!(scales_dst.len(), n_tiles * nb * 16 * 2);

    let tile_src_bytes = 16 * nb * 28;
    let tile_codes_bytes = v4_per_row * 16 * 16;
    let tile_scales_bytes = nb * 16 * 2;

    src.par_chunks(tile_src_bytes)
        .zip(codes_dst.par_chunks_mut(tile_codes_bytes))
        .zip(scales_dst.par_chunks_mut(tile_scales_bytes))
        .for_each(|((s_tile, c_tile), d_tile)| {
            let mut trits = [0i8; 128];
            for lane in 0..16usize {
                for ib in 0..nb {
                    let s_off = (lane * nb + ib) * 28;
                    let d_bits = decode_ptq1_0_trits(&s_tile[s_off..s_off + 28], &mut trits);

                    let d_off = (ib * 16 + lane) * 2;
                    d_tile[d_off..d_off + 2].copy_from_slice(&d_bits.to_le_bytes());

                    // First 64 weights -> v4i = 2*ib, Second 64 weights -> v4i = 2*ib + 1
                    for half in 0..2usize {
                        let v4i = ib * 2 + half;
                        let c_off = (v4i * 16 + lane) * 16;
                        let c_dst = &mut c_tile[c_off..c_off + 16];
                        let t_base = half * 64;
                        for (j, slot) in c_dst.iter_mut().enumerate().take(16usize) {
                            let base = t_base + j * 4;
                            let d0 = (trits[base] + 1) as u8;
                            let d1 = (trits[base + 1] + 1) as u8;
                            let d2 = (trits[base + 2] + 1) as u8;
                            let d3 = (trits[base + 3] + 1) as u8;
                            *slot = d0 | (d1 << 2) | (d2 << 4) | (d3 << 6);
                        }
                    }
                }
            }
        });
}

pub fn cpu_dequant_ptq1_0_block(blk: &[u8], out: &mut [f32; 128]) {
    let mut trits = [0i8; 128];
    let d_bits = decode_ptq1_0_trits(blk, &mut trits);
    let d = f16::from_bits(d_bits).to_f32();
    for i in 0..128 {
        out[i] = d * (trits[i] as f32);
    }
}

pub fn cpu_ref_ptq1_0_gemv(w_bytes: &[u8], x: &[f32], n_rows: usize, k: usize) -> Vec<f32> {
    let nb = k / 128;
    let mut y = vec![0.0f32; n_rows];
    let mut blk_f = [0.0f32; 128];
    for (row, out_y) in y.iter_mut().enumerate().take(n_rows) {
        let mut acc = 0.0f64;
        for ib in 0..nb {
            let off = (row * nb + ib) * 28;
            cpu_dequant_ptq1_0_block(&w_bytes[off..off + 28], &mut blk_f);
            let x_slice = &x[ib * 128..(ib + 1) * 128];
            for i in 0..128 {
                acc += (blk_f[i] as f64) * (x_slice[i] as f64);
            }
        }
        *out_y = acc as f32;
    }
    y
}

pub fn cpu_ref_fwht_1024(x: &[f32], signs: Option<&[i32]>, inverse: bool, gdn_v_perm: bool) -> Vec<f32> {
    let h = x.len();
    assert_eq!(h % 1024, 0);
    let mut buf = vec![0.0f32; h];
    for i in 0..h {
        let src_i = if gdn_v_perm {
            let head_g = i / 128;
            let d = i % 128;
            let k = head_g / 3;
            let r = head_g % 3;
            (r * 16 + k) * 128 + d
        } else {
            i
        };
        let mut v = x[src_i];
        if !inverse {
            if let Some(s) = signs {
                v *= s[i] as f32;
            }
        }
        buf[i] = v;
    }
    for blk in 0..(h / 1024) {
        let chunk = &mut buf[blk * 1024..(blk + 1) * 1024];
        let mut step = 1usize;
        while step < 1024 {
            let mut i = 0;
            while i < 1024 {
                for j in 0..step {
                    let a = chunk[i + j];
                    let b = chunk[i + j + step];
                    chunk[i + j] = a + b;
                    chunk[i + j + step] = a - b;
                }
                i += step * 2;
            }
            step <<= 1;
        }
        for v in chunk.iter_mut() {
            *v *= 0.03125;
        }
    }
    if inverse {
        if let Some(s) = signs {
            for i in 0..h {
                buf[i] *= s[i] as f32;
            }
        }
    }
    buf
}

// ============================================================================
// Lightweight GGUF Byte-Level BPE Tokenizer
// ============================================================================

pub struct GgufBpeTokenizer {
    pub vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    pub eos_id: u32,
    pub bos_id: u32,
}

impl GgufBpeTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab: Vec<String> = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect(),
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, s) in vocab.iter().enumerate() {
            token_to_id.insert(s.clone(), i as u32);
        }
        let mut merges = HashMap::new();
        if let Some(GgufValue::Array(arr)) = gguf.metadata.get("tokenizer.ggml.merges") {
            merges.reserve(arr.len());
            for (rank, v) in arr.iter().enumerate() {
                if let Some(s) = v.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let mut bs: Vec<u8> = Vec::new();
        for b in b'!'..=b'~' { bs.push(b); }
        for b in 0xA1u8..=0xACu8 { bs.push(b); }
        for b in 0xAEu8..=0xFFu8 { bs.push(b); }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_unicode = ['\0'; 256];
        let mut unicode_to_byte = HashMap::with_capacity(256);
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            let ch = char::from_u32(c).unwrap();
            byte_to_unicode[b as usize] = ch;
            unicode_to_byte.insert(ch, b);
        }

        let eos_id = gguf.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32;
        let bos_id = gguf.meta_u64("tokenizer.ggml.bos_token_id").unwrap_or(248044) as u32;

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            byte_to_unicode,
            unicode_to_byte,
            eos_id,
            bos_id,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"];
        let mut rest = text;
        while !rest.is_empty() {
            let mut next_special: Option<(usize, &str)> = None;
            for &sp in &specials {
                if let Some(pos) = rest.find(sp) {
                    if next_special.map(|(p, _)| pos < p).unwrap_or(true) {
                        next_special = Some((pos, sp));
                    }
                }
            }
            if let Some((pos, sp)) = next_special {
                if pos > 0 {
                    self.encode_plain(&rest[..pos], &mut out);
                }
                if let Some(&id) = self.token_to_id.get(sp) {
                    out.push(id);
                }
                rest = &rest[pos + sp.len()..];
            } else {
                self.encode_plain(rest, &mut out);
                break;
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        // Split digits individually (Qwen3.5/3.8 |\p{N}| rule!) and words/spaces cleanly
        let mut pieces: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_ascii_digit() {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                pieces.push(ch.to_string());
            } else if ch == '\n' {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                pieces.push("\n".to_string());
            } else if ch == ' ' {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                cur.push(' ');
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }
        for piece in pieces {
            let mut word: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_unicode[b as usize].to_string())
                .collect();
            if word.is_empty() {
                continue;
            }
            loop {
                if word.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = usize::MAX;
                for i in 0..word.len() - 1 {
                    if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                        if r < best_rank {
                            best_rank = r;
                            best_idx = i;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
                word[best_idx] = merged;
                word.remove(best_idx + 1);
            }
            for tok in word {
                if let Some(&id) = self.token_to_id.get(&tok) {
                    out.push(id);
                }
            }
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        let s = match self.vocab.get(id as usize) {
            Some(v) => v,
            None => return String::new(),
        };
        if s.starts_with("<|") && s.ends_with("|>") {
            return s.clone();
        }
        let mut bytes = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&id| self.decode_token(id)).collect()
    }
}

// ============================================================================
// Ternary-Bonsai-2.5-27B Vulkan 1.4 Engine (PQ2 + CoopMat Prefill + MTP!)
// ============================================================================

#[derive(Debug, Clone)]
pub struct BonsaiConfig {
    pub n_trunk_layers: usize,
    pub has_mtp: bool,
    pub h: usize,
    pub ff: usize,
    pub vocab: usize,
    pub full_attn_interval: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub gdn_hk: usize,
    pub gdn_hv: usize,
    pub gdn_d: usize,
    pub max_ctx: usize,
}

#[derive(Clone, Copy, Default)]
struct Pq2Mat {
    codes: u64,
    scales: u64,
}

#[derive(Clone, Copy)]
struct TrunkLayerAddrs {
    is_full_attn: bool,
    attn_norm: u64,
    post_attn_norm: u64,
    attn_qkv: Pq2Mat,
    attn_gate: Pq2Mat,
    ssm_alpha: u64,
    ssm_beta: u64,
    ssm_conv1d: u64,
    ssm_a: u64,
    ssm_dt_bias: u64,
    ssm_norm: u64,
    ssm_out: Pq2Mat,
    attn_q: Pq2Mat,
    attn_k: Pq2Mat,
    attn_v: Pq2Mat,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: Pq2Mat,
    ffn_gate: Pq2Mat,
    ffn_up: Pq2Mat,
    ffn_down: Pq2Mat,
    #[allow(dead_code)]
    attn_gate_ptq_off: usize,
    #[allow(dead_code)]
    attn_q_ptq_off: usize,
    #[allow(dead_code)]
    ffn_up_ptq_off: usize,
    #[allow(dead_code)]
    ffn_down_ptq_off: usize,
    state_idx: usize,
}

#[derive(Clone, Copy)]
struct MtpAddrs {
    enorm: u64,
    hnorm: u64,
    eh_proj: Pq2Mat,
    attn_norm: u64,
    attn_q: Pq2Mat,
    attn_k: Pq2Mat,
    attn_v: Pq2Mat,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: Pq2Mat,
    post_attn_norm: u64,
    ffn_gate: Pq2Mat,
    ffn_up: Pq2Mat,
    ffn_down: Pq2Mat,
    shared_head_norm: u64,
}

struct BonsaiPipelines {
    rmsnorm: ComputePipeline,
    rmsnorm_fwht_1024: ComputePipeline,
    fwht_1024: ComputePipeline,
    pq2_gemv: [ComputePipeline; 4], // T_BATCH = 1, 2, 3, 4
    pq2_gemm_cm: Option<ComputePipeline>,
    pq2_gemm_cm8: Option<ComputePipeline>,
    ptq1_0_embed: ComputePipeline,
    q4_0_gemv: ComputePipeline,
    f32_gemv: ComputePipeline,
    swiglu: ComputePipeline,
    gdn_conv1d_silu: ComputePipeline,
    gdn_recurrence: ComputePipeline,
    gdn_wy_prep: Option<ComputePipeline>,
    gdn_wy_state: Option<ComputePipeline>,
    gdn_norm_fwht: ComputePipeline,
    qwen35_qk_prep: ComputePipeline,
    gqa_decode: ComputePipeline,
    gqa_prefill: ComputePipeline,
    copy_vec4: ComputePipeline,
}

pub struct MtpGenStats {
    pub tokens: Vec<u32>,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

pub struct TernaryBonsaiEngine {
    pub ctx: Arc<VkContext>,
    pub cfg: BonsaiConfig,
    pub tokenizer: GgufBpeTokenizer,
    pub gguf: GgufFile,
    runner: CmdRunner,
    pipes: BonsaiPipelines,
    amx: nemochonk_amx_m1::AmxExecutor,
    pub use_amx_prefill: bool,

    _pq2_weights_buf: UnifiedBuffer,
    _misc_weights_buf: UnifiedBuffer,
    signs_buf: UnifiedBuffer,
    signs_5120_addr: u64,
    signs_6144_addr: u64,
    signs_17408_addr: u64,

    token_embd_addr: u64,
    output_mat: Pq2Mat,
    output_norm_addr: u64,
    layers: Vec<TrunkLayerAddrs>,
    mtp: Option<MtpAddrs>,

    // Live states + MTP rollback backup & saved GDN inputs for exact rollback
    gdn_conv_states: UnifiedBuffer,
    gdn_ssm_states: UnifiedBuffer,
    gdn_conv_backup: UnifiedBuffer,
    gdn_ssm_backup: UnifiedBuffer,
    // Saved raw qkv/alpha/beta for up to 4 speculative tokens across all 48 GDN layers (~8 MB total!)
    gdn_spec_qkv: UnifiedBuffer,
    gdn_spec_alpha: UnifiedBuffer,
    gdn_spec_beta: UnifiedBuffer,

    kv_k_cache: UnifiedBuffer,
    kv_v_cache: UnifiedBuffer,

    max_batch: usize,
    ids_buf: UnifiedBuffer,
    h_buf: UnifiedBuffer,
    h_norm_buf: UnifiedBuffer,
    h_rot_buf: UnifiedBuffer,
    qkv_buf: UnifiedBuffer,
    qkv_conv_buf: UnifiedBuffer,
    z_gate_buf: UnifiedBuffer,
    q_buf: UnifiedBuffer,
    k_buf: UnifiedBuffer,
    v_buf: UnifiedBuffer,
    alpha_buf: UnifiedBuffer,
    beta_buf: UnifiedBuffer,
    attn_out_buf: UnifiedBuffer,
    proj_out_buf: UnifiedBuffer,
    ffn_gate_buf: UnifiedBuffer,
    ffn_up_buf: UnifiedBuffer,
    ffn_mid_buf: UnifiedBuffer,
    mtp_concat_buf: UnifiedBuffer,
    mtp_h_buf: UnifiedBuffer,
    mtp_e_buf: UnifiedBuffer,
    logits_buf: UnifiedBuffer,
    wy_scratch_buf: UnifiedBuffer,
    wy_off_u0: usize,
    wy_off_qg: usize,
    wy_off_ke: usize,
    wy_off_a: usize,
    wy_off_gend: usize,
    pub pos: usize,
    pub mtp_pos: usize,
}

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

#[inline]
fn pq2_slices(buf: &UnifiedBuffer, mat: Pq2Mat, n_start: usize, n_len: usize, k: usize) -> (&[u8], &[u16]) {
    debug_assert!(n_start.is_multiple_of(16) && n_len.is_multiple_of(16) && k.is_multiple_of(128));
    let base = buf.addr();
    let v4_per_row = k / 64;
    let k_blocks = k / 128;
    let t_start = n_start / 16;
    let t_len = n_len / 16;
    let c_off = (mat.codes - base) as usize + t_start * v4_per_row * 256;
    let c_len = t_len * v4_per_row * 256;
    let s_off = (mat.scales - base) as usize + t_start * k_blocks * 32;
    let s_len = t_len * k_blocks * 16;
    let raw = buf.as_slice();
    let codes = &raw[c_off..c_off + c_len];
    let scales = unsafe { std::slice::from_raw_parts(raw.as_ptr().add(s_off) as *const u16, s_len) };
    (codes, scales)
}

impl TernaryBonsaiEngine {
    pub fn load(ctx: Arc<VkContext>, gguf_path: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let gguf = GgufFile::open(gguf_path.as_ref())?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;

        let block_count = gguf.meta_u64("qwen35.block_count").unwrap_or(65) as usize;
        let nextn = gguf.meta_u64("qwen35.nextn_predict_layers").unwrap_or(1) as usize;
        let n_trunk_layers = block_count - nextn;
        let cfg = BonsaiConfig {
            n_trunk_layers,
            has_mtp: nextn > 0 && gguf.tensors.contains_key("blk.64.nextn.eh_proj.weight"),
            h: gguf.meta_u64("qwen35.embedding_length").unwrap_or(5120) as usize,
            ff: gguf.meta_u64("qwen35.feed_forward_length").unwrap_or(17408) as usize,
            vocab: tokenizer.vocab.len(),
            full_attn_interval: gguf.meta_u64("qwen35.full_attention_interval").unwrap_or(4) as usize,
            n_head: gguf.meta_u64("qwen35.attention.head_count").unwrap_or(24) as usize,
            n_head_kv: gguf.meta_u64("qwen35.attention.head_count_kv").unwrap_or(4) as usize,
            head_dim: gguf.meta_u64("qwen35.attention.key_length").unwrap_or(256) as usize,
            rope_dim: gguf.meta_u64("qwen35.rope.dimension_count").unwrap_or(64) as usize,
            rope_theta: gguf.meta_f32("qwen35.rope.freq_base").unwrap_or(1e7),
            rms_eps: gguf.meta_f32("qwen35.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            gdn_hk: gguf.meta_u64("qwen35.ssm.group_count").unwrap_or(16) as usize,
            gdn_hv: gguf.meta_u64("qwen35.ssm.time_step_rank").unwrap_or(48) as usize,
            gdn_d: gguf.meta_u64("qwen35.ssm.state_size").unwrap_or(128) as usize,
            max_ctx,
        };

        let sign_values: Vec<i32> = match gguf.metadata.get("prism.hadamard.sign_values") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| match *v {
                    GgufValue::I32(x) => x,
                    GgufValue::I64(x) => x as i32,
                    GgufValue::I8(x) => x as i32,
                    _ => 1,
                })
                .collect(),
            _ => return Err("GGUF missing prism.hadamard.sign_values".into()),
        };

        // (name, ggml_type, n_blocks, codes_off, scales_off, n_rows, k_cols)
        let mut pq2_plan: Vec<(String, u32, usize, usize, usize, usize, usize)> = Vec::new();
        let mut pq2_total = 0usize;
        let mut misc_plan: Vec<(String, usize, usize)> = Vec::new();
        let mut misc_total = 0usize;

        for name in &gguf.tensor_order {
            let info = &gguf.tensors[name];
            let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
            if info.ggml_type == 143 && name != "token_embd.weight" {
                let k_cols = info.dims[0] as usize;
                let n_rows = n_elems / k_cols;
                let n_blocks = n_elems / 128;
                let codes_off = align_up(pq2_total, 256);
                let scales_off = align_up(codes_off + n_blocks * 32, 256);
                pq2_total = align_up(scales_off + n_blocks * 2, 256);
                pq2_plan.push((name.clone(), 143, n_blocks, codes_off, scales_off, n_rows, k_cols));
            } else if info.ggml_type == 2 {
                // Q4_0 -> 128-bit coalesced Q4p (16 B codes + 2 B fp16 scale per 32 weights)
                let k_cols = info.dims[0] as usize;
                let n_rows = n_elems / k_cols;
                let n_blocks = n_elems / 32;
                let codes_off = align_up(pq2_total, 256);
                let scales_off = align_up(codes_off + n_blocks * 16, 256);
                pq2_total = align_up(scales_off + n_blocks * 2, 256);
                pq2_plan.push((name.clone(), 2, n_blocks, codes_off, scales_off, n_rows, k_cols));
            } else {
                let byte_len = match info.ggml_type {
                    0 => n_elems * 4,
                    143 => (n_elems / 128) * 28,
                    other => return Err(format!("Unsupported GGML type {other} for {name}")),
                };
                let dst_off = align_up(misc_total, 256);
                misc_total = align_up(dst_off + byte_len, 256);
                misc_plan.push((name.clone(), dst_off, byte_len));
            }
        }

        eprintln!(
            "[vk_agx] Repacking {} matrices (PTQ1_0->PQ2-Tiled16 + Q4_0->Q4p: {:.2} GiB) + misc ({:.2} MiB)...",
            pq2_plan.len(),
            pq2_total as f64 / (1024.0 * 1024.0 * 1024.0),
            misc_total as f64 / (1024.0 * 1024.0)
        );
        let mut pq2_weights_buf = ctx.alloc_buffer(pq2_total)?;
        let mut misc_weights_buf = ctx.alloc_buffer(misc_total)?;
        let pq2_base = pq2_weights_buf.addr();
        let misc_base = misc_weights_buf.addr();

        let mut pq2_map: HashMap<String, Pq2Mat> = HashMap::with_capacity(pq2_plan.len());
        {
            let dst_all = pq2_weights_buf.as_mut_slice();
            for (name, gtype, n_blocks, codes_off, scales_off, n_rows, k_cols) in &pq2_plan {
                let (head, tail) = dst_all.split_at_mut(*scales_off);
                if *gtype == 143 {
                    let src = gguf.tensor_slice(name, n_blocks * 28)?;
                    let c_dst = &mut head[*codes_off..*codes_off + n_blocks * 32];
                    let d_dst = &mut tail[0..n_blocks * 2];
                    repack_ptq1_0_to_pq2_tiled16(src, *n_rows, *k_cols, c_dst, d_dst);
                } else {
                    let src = gguf.tensor_slice(name, n_blocks * 18)?;
                    let c_dst = &mut head[*codes_off..*codes_off + n_blocks * 16];
                    let d_dst = &mut tail[0..n_blocks * 2];
                    for b in 0..*n_blocks {
                        let s = &src[b * 18..(b + 1) * 18];
                        d_dst[b * 2..b * 2 + 2].copy_from_slice(&s[0..2]);
                        c_dst[b * 16..b * 16 + 16].copy_from_slice(&s[2..18]);
                    }
                }
                pq2_map.insert(
                    name.clone(),
                    Pq2Mat {
                        codes: pq2_base + *codes_off as u64,
                        scales: pq2_base + *scales_off as u64,
                    },
                );
            }
        }

        let mut misc_map: HashMap<String, u64> = HashMap::with_capacity(misc_plan.len());
        {
            let dst_all = misc_weights_buf.as_mut_slice();
            for (name, dst_off, byte_len) in &misc_plan {
                let src = gguf.tensor_slice(name, *byte_len)?;
                dst_all[*dst_off..*dst_off + *byte_len].copy_from_slice(src);
                misc_map.insert(name.clone(), misc_base + *dst_off as u64);
            }
        }

        let mut signs_buf = ctx.alloc_buffer(sign_values.len() * 4)?;
        signs_buf
            .as_mut_slice()
            .copy_from_slice(bytemuck::cast_slice(&sign_values));
        let signs_5120_addr = signs_buf.addr_at(0);
        let signs_6144_addr = signs_buf.addr_at(5120 * 4);
        let signs_17408_addr = signs_buf.addr_at((5120 + 6144) * 4);

        let get_pq2 = |name: &str| -> Result<Pq2Mat, String> {
            pq2_map.get(name).copied().ok_or_else(|| format!("missing PQ2 `{name}`"))
        };
        let get_misc = |name: &str| -> Result<u64, String> {
            misc_map.get(name).copied().ok_or_else(|| format!("missing misc `{name}`"))
        };
        let get_raw_off = |name: &str| -> Result<usize, String> {
            gguf.tensors
                .get(name)
                .map(|ti| ti.offset as usize)
                .ok_or_else(|| format!("missing GGUF tensor `{name}`"))
        };

        let token_embd_addr = get_misc("token_embd.weight")?;
        let output_mat = get_pq2("output.weight")?;
        let output_norm_addr = get_misc("output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_idx = 0usize;
        let mut attn_idx = 0usize;
        for il in 0..cfg.n_trunk_layers {
            let is_full_attn = (il + 1) % cfg.full_attn_interval == 0;
            if is_full_attn {
                layers.push(TrunkLayerAddrs {
                    is_full_attn: true,
                    attn_norm: get_misc(&format!("blk.{il}.attn_norm.weight"))?,
                    post_attn_norm: get_misc(&format!("blk.{il}.post_attention_norm.weight"))?,
                    attn_qkv: Pq2Mat::default(),
                    attn_gate: Pq2Mat::default(),
                    ssm_alpha: 0,
                    ssm_beta: 0,
                    ssm_conv1d: 0,
                    ssm_a: 0,
                    ssm_dt_bias: 0,
                    ssm_norm: 0,
                    ssm_out: Pq2Mat::default(),
                    attn_q: get_pq2(&format!("blk.{il}.attn_q.weight"))?,
                    attn_k: get_pq2(&format!("blk.{il}.attn_k.weight"))?,
                    attn_v: get_pq2(&format!("blk.{il}.attn_v.weight"))?,
                    attn_q_norm: get_misc(&format!("blk.{il}.attn_q_norm.weight"))?,
                    attn_k_norm: get_misc(&format!("blk.{il}.attn_k_norm.weight"))?,
                    attn_output: get_pq2(&format!("blk.{il}.attn_output.weight"))?,
                    ffn_gate: get_pq2(&format!("blk.{il}.ffn_gate.weight"))?,
                    ffn_up: get_pq2(&format!("blk.{il}.ffn_up.weight"))?,
                    ffn_down: get_pq2(&format!("blk.{il}.ffn_down.weight"))?,
                    attn_gate_ptq_off: 0,
                    attn_q_ptq_off: get_raw_off(&format!("blk.{il}.attn_q.weight"))?,
                    ffn_up_ptq_off: get_raw_off(&format!("blk.{il}.ffn_up.weight"))?,
                    ffn_down_ptq_off: get_raw_off(&format!("blk.{il}.ffn_down.weight"))?,
                    state_idx: attn_idx,
                });
                attn_idx += 1;
            } else {
                layers.push(TrunkLayerAddrs {
                    is_full_attn: false,
                    attn_norm: get_misc(&format!("blk.{il}.attn_norm.weight"))?,
                    post_attn_norm: get_misc(&format!("blk.{il}.post_attention_norm.weight"))?,
                    attn_qkv: get_pq2(&format!("blk.{il}.attn_qkv.weight"))?,
                    attn_gate: get_pq2(&format!("blk.{il}.attn_gate.weight"))?,
                    ssm_alpha: get_misc(&format!("blk.{il}.ssm_alpha.weight"))?,
                    ssm_beta: get_misc(&format!("blk.{il}.ssm_beta.weight"))?,
                    ssm_conv1d: get_misc(&format!("blk.{il}.ssm_conv1d.weight"))?,
                    ssm_a: get_misc(&format!("blk.{il}.ssm_a"))?,
                    ssm_dt_bias: get_misc(&format!("blk.{il}.ssm_dt.bias"))?,
                    ssm_norm: get_misc(&format!("blk.{il}.ssm_norm.weight"))?,
                    ssm_out: get_pq2(&format!("blk.{il}.ssm_out.weight"))?,
                    attn_q: Pq2Mat::default(),
                    attn_k: Pq2Mat::default(),
                    attn_v: Pq2Mat::default(),
                    attn_q_norm: 0,
                    attn_k_norm: 0,
                    attn_output: Pq2Mat::default(),
                    ffn_gate: get_pq2(&format!("blk.{il}.ffn_gate.weight"))?,
                    ffn_up: get_pq2(&format!("blk.{il}.ffn_up.weight"))?,
                    ffn_down: get_pq2(&format!("blk.{il}.ffn_down.weight"))?,
                    attn_gate_ptq_off: get_raw_off(&format!("blk.{il}.attn_gate.weight"))?,
                    attn_q_ptq_off: 0,
                    ffn_up_ptq_off: get_raw_off(&format!("blk.{il}.ffn_up.weight"))?,
                    ffn_down_ptq_off: get_raw_off(&format!("blk.{il}.ffn_down.weight"))?,
                    state_idx: gdn_idx,
                });
                gdn_idx += 1;
            }
        }

        let mtp = if cfg.has_mtp {
            Some(MtpAddrs {
                enorm: get_misc("blk.64.nextn.enorm.weight")?,
                hnorm: get_misc("blk.64.nextn.hnorm.weight")?,
                eh_proj: get_pq2("blk.64.nextn.eh_proj.weight")?,
                attn_norm: get_misc("blk.64.attn_norm.weight")?,
                attn_q: get_pq2("blk.64.attn_q.weight")?,
                attn_k: get_pq2("blk.64.attn_k.weight")?,
                attn_v: get_pq2("blk.64.attn_v.weight")?,
                attn_q_norm: get_misc("blk.64.attn_q_norm.weight")?,
                attn_k_norm: get_misc("blk.64.attn_k_norm.weight")?,
                attn_output: get_pq2("blk.64.attn_output.weight")?,
                post_attn_norm: get_misc("blk.64.post_attention_norm.weight")?,
                ffn_gate: get_pq2("blk.64.ffn_gate.weight")?,
                ffn_up: get_pq2("blk.64.ffn_up.weight")?,
                ffn_down: get_pq2("blk.64.ffn_down.weight")?,
                shared_head_norm: get_misc("blk.64.nextn.shared_head_norm.weight")?,
            })
        } else {
            None
        };

        let pq2_gemv = [
            ctx.create_pipeline(shaders::PQ2_GEMV_SPV, &[(0, 1)])?,
            ctx.create_pipeline(shaders::PQ2_GEMV_SPV, &[(0, 2)])?,
            ctx.create_pipeline(shaders::PQ2_GEMV_SPV, &[(0, 3)])?,
            ctx.create_pipeline(shaders::PQ2_GEMV_SPV, &[(0, 4)])?,
        ];
        let pq2_gemm_cm = if ctx.caps.has_coopmat {
            Some(ctx.create_pipeline(shaders::PQ2_GEMM_CM_SPV, &[])?)
        } else {
            None
        };
        let pq2_gemm_cm8 = if ctx.caps.has_coopmat {
            Some(ctx.create_pipeline(shaders::PQ2_GEMM_CM8_SPV, &[])?)
        } else {
            None
        };

        let pipes = BonsaiPipelines {
            rmsnorm: ctx.create_pipeline(shaders::RMSNORM_SPV, &[])?,
            rmsnorm_fwht_1024: ctx.create_pipeline(shaders::RMSNORM_FWHT_1024_SPV, &[])?,
            fwht_1024: ctx.create_pipeline(shaders::FWHT_1024_SPV, &[])?,
            pq2_gemv,
            pq2_gemm_cm,
            pq2_gemm_cm8,
            ptq1_0_embed: ctx.create_pipeline(shaders::PTQ1_0_EMBED_SPV, &[])?,
            q4_0_gemv: ctx.create_pipeline(shaders::Q4_0_GEMV_SPV, &[])?,
            f32_gemv: ctx.create_pipeline(shaders::F32_GEMV_SPV, &[])?,
            swiglu: ctx.create_pipeline(shaders::SWIGLU_SPV, &[])?,
            gdn_conv1d_silu: ctx.create_pipeline(shaders::GDN_CONV1D_SILU_SPV, &[])?,
            gdn_recurrence: ctx.create_pipeline(shaders::GDN_RECURRENCE_SPV, &[])?,
            gdn_wy_prep: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::GDN_WY_PREP_SPV, &[])?)
            } else {
                None
            },
            gdn_wy_state: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::GDN_WY_STATE_SPV, &[])?)
            } else {
                None
            },
            gdn_norm_fwht: ctx.create_pipeline(shaders::GDN_NORM_FWHT_SPV, &[])?,
            qwen35_qk_prep: ctx.create_pipeline(shaders::QWEN35_QK_PREP_SPV, &[])?,
            gqa_decode: ctx.create_pipeline(shaders::GQA_DECODE_SPV, &[])?,
            gqa_prefill: ctx.create_pipeline(shaders::GQA_PREFILL_SPV, &[])?,
            copy_vec4: ctx.create_pipeline(shaders::COPY_VEC4_SPV, &[])?,
        };

        let runner = ctx.new_cmd_runner()?;

        let n_gdn = gdn_idx;
        let n_attn = attn_idx + usize::from(mtp.is_some());
        let conv_bytes = n_gdn * 3 * 10240 * 4;
        let ssm_bytes = n_gdn * cfg.gdn_hv * cfg.gdn_d * cfg.gdn_d * 4;
        let mut gdn_conv_states = ctx.alloc_buffer(conv_bytes)?;
        let mut gdn_ssm_states = ctx.alloc_buffer(ssm_bytes)?;
        let mut gdn_conv_backup = ctx.alloc_buffer(conv_bytes)?;
        let mut gdn_ssm_backup = ctx.alloc_buffer(ssm_bytes)?;
        let gdn_spec_qkv = ctx.alloc_buffer(n_gdn * 4 * 10240 * 4)?;
        let gdn_spec_alpha = ctx.alloc_buffer(n_gdn * 4 * 48 * 4)?;
        let gdn_spec_beta = ctx.alloc_buffer(n_gdn * 4 * 48 * 4)?;

        let kv_layer_bytes = max_ctx * cfg.n_head_kv * cfg.head_dim * 4;
        let mut kv_k_cache = ctx.alloc_buffer(n_attn * kv_layer_bytes)?;
        let mut kv_v_cache = ctx.alloc_buffer(n_attn * kv_layer_bytes)?;
        gdn_conv_states.zero();
        gdn_ssm_states.zero();
        gdn_conv_backup.zero();
        gdn_ssm_backup.zero();
        kv_k_cache.zero();
        kv_v_cache.zero();

        let max_batch = 512usize;
        let ids_buf = ctx.alloc_buffer(max_batch * 4)?;
        let h_buf = ctx.alloc_buffer(max_batch * cfg.h * 4)?;
        let h_norm_buf = ctx.alloc_buffer(max_batch * cfg.h * 4)?;
        let h_rot_buf = ctx.alloc_buffer(max_batch * cfg.ff * 4)?;
        let qkv_buf = ctx.alloc_buffer(max_batch * 12288 * 4)?;
        let qkv_conv_buf = ctx.alloc_buffer(max_batch * 10240 * 4)?;
        let z_gate_buf = ctx.alloc_buffer(max_batch * 6144 * 4)?;
        let q_buf = ctx.alloc_buffer(max_batch * 6144 * 4)?;
        let k_buf = ctx.alloc_buffer(max_batch * 1024 * 4)?;
        let v_buf = ctx.alloc_buffer(max_batch * 1024 * 4)?;
        let alpha_buf = ctx.alloc_buffer(max_batch * 48 * 4)?;
        let beta_buf = ctx.alloc_buffer(max_batch * 48 * 4)?;
        let attn_out_buf = ctx.alloc_buffer(max_batch * 6144 * 4)?;
        let proj_out_buf = ctx.alloc_buffer(max_batch * cfg.h * 4)?;
        let ffn_gate_buf = ctx.alloc_buffer(max_batch * cfg.ff * 4)?;
        let ffn_up_buf = ctx.alloc_buffer(max_batch * cfg.ff * 4)?;
        let ffn_mid_buf = ctx.alloc_buffer(max_batch * cfg.ff * 4)?;
        let mtp_concat_buf = ctx.alloc_buffer(max_batch * 10240 * 4)?;
        let mtp_h_buf = ctx.alloc_buffer(max_batch * cfg.h * 4)?;
        let mtp_e_buf = ctx.alloc_buffer(max_batch * cfg.h * 4)?;
        let logits_buf = ctx.alloc_buffer(4 * cfg.vocab * 4)?;
        let max_wy_chunks = max_batch.div_ceil(64) * cfg.gdn_hv;
        let wy_sz_64x128 = align_up(max_wy_chunks * 64 * 128 * 2, 256);
        let wy_sz_64x64 = align_up(max_wy_chunks * 64 * 64 * 2, 256);
        let wy_sz_gend = align_up(max_wy_chunks * 4, 256);
        let wy_off_u0 = wy_sz_64x128;
        let wy_off_qg = wy_off_u0 + wy_sz_64x128;
        let wy_off_ke = wy_off_qg + wy_sz_64x128;
        let wy_off_a = wy_off_ke + wy_sz_64x128;
        let wy_off_gend = wy_off_a + wy_sz_64x64;
        let wy_scratch_buf = ctx.alloc_buffer(wy_off_gend + wy_sz_gend)?;

        let amx = nemochonk_amx_m1::AmxExecutor::new_p_clusters();
        let use_amx_prefill = nemochonk_amx_m1::is_amx_available();

        eprintln!(
            "[vk_agx] Loaded & repacked Ternary-Bonsai-2.5-27B ({} trunk: {} GDN + {} FullAttn, MTP={}, CoopMat={}, Dual-AMX={}) in {:.2}s",
            cfg.n_trunk_layers,
            n_gdn,
            attn_idx,
            mtp.is_some(),
            pipes.pq2_gemm_cm.is_some(),
            use_amx_prefill,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            ctx,
            cfg,
            tokenizer,
            gguf,
            runner,
            pipes,
            amx,
            use_amx_prefill,
            _pq2_weights_buf: pq2_weights_buf,
            _misc_weights_buf: misc_weights_buf,
            signs_buf,
            signs_5120_addr,
            signs_6144_addr,
            signs_17408_addr,
            token_embd_addr,
            output_mat,
            output_norm_addr,
            layers,
            mtp,
            gdn_conv_states,
            gdn_ssm_states,
            gdn_conv_backup,
            gdn_ssm_backup,
            gdn_spec_qkv,
            gdn_spec_alpha,
            gdn_spec_beta,
            kv_k_cache,
            kv_v_cache,
            max_batch,
            ids_buf,
            h_buf,
            h_norm_buf,
            h_rot_buf,
            qkv_buf,
            qkv_conv_buf,
            z_gate_buf,
            q_buf,
            k_buf,
            v_buf,
            alpha_buf,
            beta_buf,
            attn_out_buf,
            proj_out_buf,
            ffn_gate_buf,
            ffn_up_buf,
            ffn_mid_buf,
            mtp_concat_buf,
            mtp_h_buf,
            mtp_e_buf,
            logits_buf,
            wy_scratch_buf,
            wy_off_u0,
            wy_off_qg,
            wy_off_ke,
            wy_off_a,
            wy_off_gend,
            pos: 0,
            mtp_pos: 0,
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_pq2_cm_strided(
        &self,
        mat: Pq2Mat,
        x_addr: u64,
        y_addr: u64,
        n: u32,
        k: u32,
        t: u32,
        y_stride: u32,
    ) {
        let cm_pipe = self.pipes.pq2_gemm_cm.as_ref().expect("CoopMat pipeline missing");
        self.runner.dispatch(
            cm_pipe,
            &Pq2GemmCmPush { codes_addr: mat.codes, scales_addr: mat.scales, x_addr, y_addr, t, n, k, _pad: y_stride },
            t.div_ceil(64), n.div_ceil(64), 1,
        );
    }

    #[inline]
    fn dispatch_pq2(&self, mat: Pq2Mat, x_addr: u64, y_addr: u64, n: u32, k: u32, t: u32) {
        if t == 1 {
            self.runner.dispatch(
                &self.pipes.pq2_gemv[0],
                &Pq2GemvPush { codes_addr: mat.codes, scales_addr: mat.scales, x_addr, y_addr, n, k, _pad0: 0, _pad1: 0 },
                n.div_ceil(32), 1, 1,
            );
        } else if t <= 4 {
            self.runner.dispatch(
                &self.pipes.pq2_gemv[(t - 1) as usize],
                &Pq2GemvPush { codes_addr: mat.codes, scales_addr: mat.scales, x_addr, y_addr, n, k, _pad0: 0, _pad1: 0 },
                n.div_ceil(32), 1, 1,
            );
        } else if let Some(ref cm_pipe) = self.pipes.pq2_gemm_cm {
            self.runner.dispatch(
                cm_pipe,
                &Pq2GemmCmPush { codes_addr: mat.codes, scales_addr: mat.scales, x_addr, y_addr, t, n, k, _pad: 0 },
                t.div_ceil(64), n.div_ceil(64), 1,
            );
        } else {
            self.runner.dispatch(
                &self.pipes.pq2_gemv[0],
                &Pq2GemvPush { codes_addr: mat.codes, scales_addr: mat.scales, x_addr, y_addr, n, k, _pad0: 0, _pad1: 0 },
                n.div_ceil(32), t, 1,
            );
        }
    }

    #[inline]
    fn dispatch_copy(&self, src: u64, dst: u64, bytes: usize) {
        let num_vec4 = (bytes / 16) as u32;
        self.runner.dispatch(
            &self.pipes.copy_vec4,
            &CopyVec4Push { src_addr: src, dst_addr: dst, num_vec4, _pad: 0 },
            num_vec4.div_ceil(256), 1, 1,
        );
    }

    pub fn h_norm_addr(&self) -> u64 {
        self.h_norm_buf.addr()
    }

    pub fn reset_state(&mut self) {
        self.gdn_conv_states.zero();
        self.gdn_ssm_states.zero();
        self.kv_k_cache.zero();
        self.kv_v_cache.zero();
        self.pos = 0;
        self.mtp_pos = 0;
    }

    /// Execute `T` tokens (`1 <= T <= max_batch`) through all 64 trunk layers in ONE command buffer.
    /// If `save_gdn_spec` is true (`T <= 4`), backs up GDN states & saves raw GDN inputs for exact rollback!
    pub fn forward_trunk_ex(
        &mut self,
        token_ids: &[u32],
        logits_mode: LogitsMode,
        save_gdn_spec: bool,
    ) -> Result<(f64, Option<f64>), String> {
        let t = token_ids.len();
        assert!(t >= 1 && t <= self.max_batch);
        assert!(self.pos + t <= self.cfg.max_ctx, "KV context overflow");
        if save_gdn_spec {
            assert!(t <= 4);
        }

        let ids_u32 = unsafe {
            std::slice::from_raw_parts_mut(self.ids_buf.as_mut_slice().as_mut_ptr() as *mut u32, t)
        };
        ids_u32.copy_from_slice(token_ids);

        let h = self.cfg.h as u32;
        let ff = self.cfg.ff as u32;
        let t_u32 = t as u32;
        let kv_layer_bytes = self.cfg.max_ctx * self.cfg.n_head_kv * self.cfg.head_dim * 4;

        let t_total = std::time::Instant::now();
        let use_het = t >= 64 && self.use_amx_prefill && self.pipes.pq2_gemm_cm.is_some();

        self.runner.begin()?;

        if save_gdn_spec {
            self.dispatch_copy(self.gdn_conv_states.addr(), self.gdn_conv_backup.addr(), self.gdn_conv_states.size);
            self.dispatch_copy(self.gdn_ssm_states.addr(), self.gdn_ssm_backup.addr(), self.gdn_ssm_states.size);
            self.runner.barrier();
        }

        // 0. Embedding + Inverse FWHT_1024
        self.runner.dispatch(
            &self.pipes.ptq1_0_embed,
            &EmbedPush { embd_addr: self.token_embd_addr, ids_addr: self.ids_buf.addr(), out_addr: self.h_buf.addr(), h, _pad: 0 },
            h / 128, t_u32, 1,
        );
        self.runner.barrier();
        self.runner.dispatch(
            &self.pipes.fwht_1024,
            &Fwht1024Push { x_addr: self.h_buf.addr(), y_addr: self.h_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h, flags: 1 },
            h / 1024, t_u32, 1,
        );
        self.runner.barrier();

        for il in 0..self.layers.len() {
            let layer = self.layers[il];
            let resid_addr = if il > 0 { self.proj_out_buf.addr() } else { 0u64 };
            let mut nf = if il > 0 { 4u32 } else { 0u32 };
            if !layer.is_full_attn {
                nf |= 8u32; // GDN needs FP32 h_norm_buf for ssm_alpha / ssm_beta f32_gemv!
            }
            self.runner.dispatch(
                &self.pipes.rmsnorm_fwht_1024,
                &RmsNormFwhtPush {
                    x_addr: self.h_buf.addr(),
                    resid_addr,
                    w_addr: layer.attn_norm,
                    signs_addr: self.signs_5120_addr,
                    y_norm_addr: self.h_norm_buf.addr(),
                    y_rot_addr: self.h_rot_buf.addr(),
                    h,
                    eps: self.cfg.rms_eps,
                    flags: nf,
                    _pad: 0,
                },
                t_u32, 1, 1,
            );
            self.runner.barrier();

            if !layer.is_full_attn {
                let qkv_dst = if save_gdn_spec {
                    self.gdn_spec_qkv.addr_at(layer.state_idx * 4 * 10240 * 4)
                } else {
                    self.qkv_buf.addr()
                };
                let alpha_dst = if save_gdn_spec {
                    self.gdn_spec_alpha.addr_at(layer.state_idx * 4 * 48 * 4)
                } else {
                    self.alpha_buf.addr()
                };
                let beta_dst = if save_gdn_spec {
                    self.gdn_spec_beta.addr_at(layer.state_idx * 4 * 48 * 4)
                } else {
                    self.beta_buf.addr()
                };

                if use_het {
                    // Heterogeneous GDN: GPU attn_qkv[0..7680] (46.9%) || Dual-AMX PQ2-Tiled16 attn_qkv[7680..10240] + attn_gate[0..6144] (53.1%)!
                    self.runner.submit_and_wait()?;
                    let h_us = h as usize;
                    let n_qkv_gpu = 7680usize;
                    let n_qkv_amx = 10240 - n_qkv_gpu;

                    self.runner.begin()?;
                    self.dispatch_pq2_cm_strided(layer.attn_qkv, self.h_rot_buf.addr(), qkv_dst, n_qkv_gpu as u32, h, t_u32, 10240);
                    self.runner.dispatch(
                        &self.pipes.f32_gemv,
                        &GemvPush { w_addr: layer.ssm_alpha, x_addr: self.h_norm_buf.addr(), y_addr: alpha_dst, n: 48, k: h, _pad0: 0, _pad1: 0 },
                        48u32.div_ceil(4), t_u32, 1,
                    );
                    self.runner.dispatch(
                        &self.pipes.f32_gemv,
                        &GemvPush { w_addr: layer.ssm_beta, x_addr: self.h_norm_buf.addr(), y_addr: beta_dst, n: 48, k: h, _pad0: 0, _pad1: 0 },
                        48u32.div_ceil(4), t_u32, 1,
                    );
                    let t_g0 = self.runner.submit_async()?;

                    let (c_qkv, s_qkv) = pq2_slices(&self._pq2_weights_buf, layer.attn_qkv, n_qkv_gpu, n_qkv_amx, h_us);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t * h_us],
                        h_us,
                        c_qkv,
                        s_qkv,
                        &mut self.qkv_buf.as_f32_mut_slice()[n_qkv_gpu..],
                        10240,
                        t,
                        n_qkv_amx,
                        h_us,
                    );
                    let (c_gate, s_gate) = pq2_slices(&self._pq2_weights_buf, layer.attn_gate, 0, 6144, h_us);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t * h_us],
                        h_us,
                        c_gate,
                        s_gate,
                        &mut self.z_gate_buf.as_f32_mut_slice()[..t * 6144],
                        6144,
                        t,
                        6144,
                        h_us,
                    );
                    self.runner.wait_fence(t_g0)?;
                    self.runner.begin()?;
                } else {
                    self.dispatch_pq2(layer.attn_qkv, self.h_rot_buf.addr(), qkv_dst, 10240, h, t_u32);
                    self.dispatch_pq2(layer.attn_gate, self.h_rot_buf.addr(), self.z_gate_buf.addr(), 6144, h, t_u32);
                    self.runner.dispatch(
                        &self.pipes.f32_gemv,
                        &GemvPush { w_addr: layer.ssm_alpha, x_addr: self.h_norm_buf.addr(), y_addr: alpha_dst, n: 48, k: h, _pad0: 0, _pad1: 0 },
                        48u32.div_ceil(4), t_u32, 1,
                    );
                    self.runner.dispatch(
                        &self.pipes.f32_gemv,
                        &GemvPush { w_addr: layer.ssm_beta, x_addr: self.h_norm_buf.addr(), y_addr: beta_dst, n: 48, k: h, _pad0: 0, _pad1: 0 },
                        48u32.div_ceil(4), t_u32, 1,
                    );
                    self.runner.barrier();
                }

                let conv_state_off = layer.state_idx * 3 * 10240 * 4;
                let conv_state_addr = self.gdn_conv_states.addr_at(conv_state_off);
                if t >= 16 {
                    self.runner.dispatch(
                        &self.pipes.gdn_conv1d_silu,
                        &GdnConvPush { x_addr: qkv_dst, w_addr: layer.ssm_conv1d, state_addr: conv_state_addr, out_addr: self.qkv_conv_buf.addr(), t: t_u32, d: 10240, _pad0: 1, _pad1: 0 },
                        10240u32.div_ceil(256), t_u32.div_ceil(8), 1,
                    );
                    self.runner.barrier();
                    self.runner.dispatch(
                        &self.pipes.gdn_conv1d_silu,
                        &GdnConvPush { x_addr: qkv_dst, w_addr: layer.ssm_conv1d, state_addr: conv_state_addr, out_addr: self.qkv_conv_buf.addr(), t: t_u32, d: 10240, _pad0: 2, _pad1: 0 },
                        10240u32.div_ceil(256), 1, 1,
                    );
                } else {
                    self.runner.dispatch(
                        &self.pipes.gdn_conv1d_silu,
                        &GdnConvPush { x_addr: qkv_dst, w_addr: layer.ssm_conv1d, state_addr: conv_state_addr, out_addr: self.qkv_conv_buf.addr(), t: t_u32, d: 10240, _pad0: 0, _pad1: 0 },
                        10240u32.div_ceil(256), 1, 1,
                    );
                }
                self.runner.barrier();

                let ssm_state_off = layer.state_idx * self.cfg.gdn_hv * self.cfg.gdn_d * self.cfg.gdn_d * 4;
                if t >= 64 {
                    if let (Some(wy_prep), Some(wy_state)) = (&self.pipes.gdn_wy_prep, &self.pipes.gdn_wy_state) {
                        let num_chunks = t_u32.div_ceil(64);
                        let wy_w = self.wy_scratch_buf.addr();
                        let wy_u0 = self.wy_scratch_buf.addr_at(self.wy_off_u0);
                        let wy_qg = self.wy_scratch_buf.addr_at(self.wy_off_qg);
                        let wy_ke = self.wy_scratch_buf.addr_at(self.wy_off_ke);
                        let wy_a = self.wy_scratch_buf.addr_at(self.wy_off_a);
                        let wy_gend = self.wy_scratch_buf.addr_at(self.wy_off_gend);
                        self.runner.dispatch(
                            wy_prep,
                            &GdnWyPrepPush {
                                qkv_addr: self.qkv_conv_buf.addr(),
                                alpha_addr: alpha_dst,
                                beta_addr: beta_dst,
                                ssm_a_addr: layer.ssm_a,
                                dt_bias_addr: layer.ssm_dt_bias,
                                wy_w_addr: wy_w,
                                wy_u0_addr: wy_u0,
                                wy_qg_addr: wy_qg,
                                wy_ke_addr: wy_ke,
                                wy_a_addr: wy_a,
                                wy_gend_addr: wy_gend,
                                t: t_u32,
                                hv: self.cfg.gdn_hv as u32,
                                hk: self.cfg.gdn_hk as u32,
                                _pad: 0,
                            },
                            num_chunks, self.cfg.gdn_hv as u32, 1,
                        );
                        self.runner.barrier();
                        self.runner.dispatch(
                            wy_state,
                            &GdnWyStatePush {
                                wy_w_addr: wy_w,
                                wy_u0_addr: wy_u0,
                                wy_qg_addr: wy_qg,
                                wy_ke_addr: wy_ke,
                                wy_a_addr: wy_a,
                                wy_gend_addr: wy_gend,
                                state_addr: self.gdn_ssm_states.addr_at(ssm_state_off),
                                out_addr: self.attn_out_buf.addr(),
                                t: t_u32,
                                hv: self.cfg.gdn_hv as u32,
                                num_chunks,
                                _pad: 0,
                            },
                            self.cfg.gdn_hv as u32, 8, 1,
                        );
                    } else {
                        self.runner.dispatch(
                            &self.pipes.gdn_recurrence,
                            &GdnRecPush { qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: alpha_dst, beta_addr: beta_dst, ssm_a_addr: layer.ssm_a, dt_bias_addr: layer.ssm_dt_bias, state_addr: self.gdn_ssm_states.addr_at(ssm_state_off), out_addr: self.attn_out_buf.addr(), t: t_u32, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0 },
                            self.cfg.gdn_hv as u32, 2, 1,
                        );
                    }
                } else {
                    self.runner.dispatch(
                        &self.pipes.gdn_recurrence,
                        &GdnRecPush { qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: alpha_dst, beta_addr: beta_dst, ssm_a_addr: layer.ssm_a, dt_bias_addr: layer.ssm_dt_bias, state_addr: self.gdn_ssm_states.addr_at(ssm_state_off), out_addr: self.attn_out_buf.addr(), t: t_u32, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0 },
                        self.cfg.gdn_hv as u32, 2, 1,
                    );
                }
                self.runner.barrier();

                self.runner.dispatch(
                    &self.pipes.gdn_norm_fwht,
                    &GdnNormFwhtPush {
                        o_addr: self.attn_out_buf.addr(),
                        z_addr: self.z_gate_buf.addr(),
                        norm_addr: layer.ssm_norm,
                        signs_addr: self.signs_6144_addr,
                        y_rot_addr: self.h_rot_buf.addr(),
                        hv: self.cfg.gdn_hv as u32,
                        eps: self.cfg.rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    6, t_u32, 1,
                );
                self.runner.barrier();

                if use_het {
                    // Heterogeneous ssm_out [5120, 6144]: GPU [0..2304] (45%) || Dual-AMX PQ2-Tiled16 [2304..5120] (55%)!
                    self.runner.submit_and_wait()?;
                    let h_us = h as usize;
                    let n_o_gpu = 2304usize;
                    let n_o_amx = h_us - n_o_gpu;
                    self.runner.begin()?;
                    self.dispatch_pq2_cm_strided(layer.ssm_out, self.h_rot_buf.addr(), self.proj_out_buf.addr(), n_o_gpu as u32, 6144, t_u32, h);
                    let t_go = self.runner.submit_async()?;

                    let (c_o, s_o) = pq2_slices(&self._pq2_weights_buf, layer.ssm_out, n_o_gpu, n_o_amx, 6144);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t * 6144],
                        6144,
                        c_o,
                        s_o,
                        &mut self.proj_out_buf.as_f32_mut_slice()[n_o_gpu..],
                        h_us,
                        t,
                        n_o_amx,
                        6144,
                    );
                    self.runner.wait_fence(t_go)?;
                    self.runner.begin()?;
                } else {
                    self.dispatch_pq2(layer.ssm_out, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, 6144, t_u32);
                    self.runner.barrier();
                }
            } else {
                if use_het {
                    // Heterogeneous Full-Attn: GPU attn_q[0..4608] + k + v (46.4%) || Dual-AMX PQ2-Tiled16 attn_q[4608..12288] (53.6%)!
                    self.runner.submit_and_wait()?;
                    let h_us = h as usize;
                    let n_q_gpu = 4608usize;
                    let n_q_amx = 12288 - n_q_gpu;
                    self.runner.begin()?;
                    self.dispatch_pq2_cm_strided(layer.attn_q, self.h_rot_buf.addr(), self.qkv_buf.addr(), n_q_gpu as u32, h, t_u32, 12288);
                    self.dispatch_pq2(layer.attn_k, self.h_rot_buf.addr(), self.k_buf.addr(), 1024, h, t_u32);
                    self.dispatch_pq2(layer.attn_v, self.h_rot_buf.addr(), self.v_buf.addr(), 1024, h, t_u32);
                    let t_gq = self.runner.submit_async()?;

                    let (c_q, s_q) = pq2_slices(&self._pq2_weights_buf, layer.attn_q, n_q_gpu, n_q_amx, h_us);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t * h_us],
                        h_us,
                        c_q,
                        s_q,
                        &mut self.qkv_buf.as_f32_mut_slice()[n_q_gpu..],
                        12288,
                        t,
                        n_q_amx,
                        h_us,
                    );
                    self.runner.wait_fence(t_gq)?;
                    self.runner.begin()?;
                } else {
                    self.dispatch_pq2(layer.attn_q, self.h_rot_buf.addr(), self.qkv_buf.addr(), 12288, h, t_u32);
                    self.dispatch_pq2(layer.attn_k, self.h_rot_buf.addr(), self.k_buf.addr(), 1024, h, t_u32);
                    self.dispatch_pq2(layer.attn_v, self.h_rot_buf.addr(), self.v_buf.addr(), 1024, h, t_u32);
                    self.runner.barrier();
                }

                let kv_off = layer.state_idx * kv_layer_bytes;
                let k_cache_addr = self.kv_k_cache.addr_at(kv_off);
                let v_cache_addr = self.kv_v_cache.addr_at(kv_off);

                self.runner.dispatch(
                    &self.pipes.qwen35_qk_prep,
                    &Qwen35QkPrepPush {
                        qg_addr: self.qkv_buf.addr(), k_in_addr: self.k_buf.addr(), v_in_addr: self.v_buf.addr(),
                        q_norm_addr: layer.attn_q_norm, k_norm_addr: layer.attn_k_norm,
                        q_out_addr: self.q_buf.addr(), gate_out_addr: self.z_gate_buf.addr(),
                        k_cache_addr, v_cache_addr,
                        hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32, d: self.cfg.head_dim as u32,
                        rope_dim: self.cfg.rope_dim as u32, pos_base: self.pos as u32,
                        rope_theta: self.cfg.rope_theta, eps: self.cfg.rms_eps, _pad: 0,
                    },
                    (self.cfg.n_head + 2 * self.cfg.n_head_kv) as u32, t_u32, 1,
                );
                self.runner.barrier();

                if t >= 16 && self.cfg.head_dim == 256 && self.cfg.n_head == self.cfg.n_head_kv * 6 {
                    self.runner.dispatch(
                        &self.pipes.gqa_prefill,
                        &GqaPrefillPush {
                            q_addr: self.q_buf.addr(), k_cache_addr, v_cache_addr,
                            gate_addr: self.z_gate_buf.addr(), out_addr: self.attn_out_buf.addr(),
                            t: t_u32, hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32,
                            pos_base: self.pos as u32,
                            gate_stride: (self.cfg.n_head * self.cfg.head_dim) as u32,
                            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(), _pad0: 0, _pad1: 0,
                        },
                        self.cfg.n_head_kv as u32, t_u32.div_ceil(2), 1,
                    );
                } else {
                    self.runner.dispatch(
                        &self.pipes.gqa_decode,
                        &GqaDecodePush {
                            q_addr: self.q_buf.addr(), k_cache_addr, v_cache_addr,
                            gate_addr: self.z_gate_buf.addr(), out_addr: self.attn_out_buf.addr(),
                            hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32, d: self.cfg.head_dim as u32,
                            pos_base: self.pos as u32, window: 0, kv_ring_cap: 0,
                            gate_stride: (self.cfg.n_head * self.cfg.head_dim) as u32,
                            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(), flags: 0, _pad: 0,
                        },
                        self.cfg.n_head as u32, t_u32, 1,
                    );
                }
                self.runner.barrier();

                self.runner.dispatch(
                    &self.pipes.fwht_1024,
                    &Fwht1024Push { x_addr: self.attn_out_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_6144_addr, up_addr: 0, h: 6144, flags: 4 },
                    6, t_u32, 1,
                );
                self.runner.barrier();

                if use_het {
                    // Heterogeneous attn_output [5120, 6144]: GPU [0..2304] (45%) || Dual-AMX PQ2-Tiled16 [2304..5120] (55%)!
                    self.runner.submit_and_wait()?;
                    let h_us = h as usize;
                    let n_o_gpu = 2304usize;
                    let n_o_amx = h_us - n_o_gpu;
                    self.runner.begin()?;
                    self.dispatch_pq2_cm_strided(layer.attn_output, self.h_rot_buf.addr(), self.proj_out_buf.addr(), n_o_gpu as u32, 6144, t_u32, h);
                    let t_go = self.runner.submit_async()?;

                    let (c_o, s_o) = pq2_slices(&self._pq2_weights_buf, layer.attn_output, n_o_gpu, n_o_amx, 6144);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t * 6144],
                        6144,
                        c_o,
                        s_o,
                        &mut self.proj_out_buf.as_f32_mut_slice()[n_o_gpu..],
                        h_us,
                        t,
                        n_o_amx,
                        6144,
                    );
                    self.runner.wait_fence(t_go)?;
                    self.runner.begin()?;
                } else {
                    self.dispatch_pq2(layer.attn_output, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, 6144, t_u32);
                    self.runner.barrier();
                }
            }

            self.runner.dispatch(
                &self.pipes.rmsnorm_fwht_1024,
                &RmsNormFwhtPush {
                    x_addr: self.h_buf.addr(),
                    resid_addr: self.proj_out_buf.addr(),
                    w_addr: layer.post_attn_norm,
                    signs_addr: self.signs_5120_addr,
                    y_norm_addr: 0,
                    y_rot_addr: self.h_rot_buf.addr(),
                    h,
                    eps: self.cfg.rms_eps,
                    flags: 4,
                    _pad: 0,
                },
                t_u32, 1, 1,
            );
            self.runner.barrier();

            if use_het {
                // Heterogeneous GPU CoopMat (45.8%) + Turbo PQ2-Tiled16 NEON Dual-AMX (54.2%)!
                self.runner.submit_and_wait()?;

                // 1. ffn_gate[0..15872] (GPU = 45.6%) || ffn_gate[15872..17408] + ffn_up[0..17408] (Dual-AMX = 54.4%!)
                let h_us = h as usize;
                let ff_us = ff as usize;
                let n_g_gpu = 15872usize;
                let n_g_amx = ff_us - n_g_gpu;

                self.runner.begin()?;
                self.dispatch_pq2_cm_strided(layer.ffn_gate, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), n_g_gpu as u32, h, t_u32, ff);
                let t_g1 = self.runner.submit_async()?;

                let (c_g, s_g) = pq2_slices(&self._pq2_weights_buf, layer.ffn_gate, n_g_gpu, n_g_amx, h_us);
                nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                    &self.amx,
                    &self.h_rot_buf.as_u16_slice()[..t * h_us],
                    h_us,
                    c_g,
                    s_g,
                    &mut self.ffn_gate_buf.as_f32_mut_slice()[n_g_gpu..],
                    ff_us,
                    t,
                    n_g_amx,
                    h_us,
                );
                let (c_up, s_up) = pq2_slices(&self._pq2_weights_buf, layer.ffn_up, 0, ff_us, h_us);
                nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                    &self.amx,
                    &self.h_rot_buf.as_u16_slice()[..t * h_us],
                    h_us,
                    c_up,
                    s_up,
                    &mut self.ffn_up_buf.as_f32_mut_slice()[..t * ff_us],
                    ff_us,
                    t,
                    ff_us,
                    h_us,
                );
                self.runner.wait_fence(t_g1)?;

                // 2. Fused SwiGLU + FWHT_1024 -> h_rot_buf [T, 17408] FP16
                self.runner.begin()?;
                self.runner.dispatch(
                    &self.pipes.fwht_1024,
                    &Fwht1024Push { x_addr: self.ffn_gate_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_17408_addr, up_addr: self.ffn_up_buf.addr(), h: ff, flags: 4 | 8 },
                    ff / 1024, t_u32, 1,
                );
                self.runner.submit_and_wait()?;

                // 3. ffn_down split: GPU [0..2304] (45%) || Dual-AMX PQ2-Tiled16 [2304..5120] (55%, L2-blocked KC=2048!)
                let n_dn_gpu = 2304usize;
                let n_dn_amx = h_us - n_dn_gpu;

                self.runner.begin()?;
                self.dispatch_pq2_cm_strided(layer.ffn_down, self.h_rot_buf.addr(), self.proj_out_buf.addr(), n_dn_gpu as u32, ff, t_u32, h);
                let t_g2 = self.runner.submit_async()?;

                let (c_dn, s_dn) = pq2_slices(&self._pq2_weights_buf, layer.ffn_down, n_dn_gpu, n_dn_amx, ff_us);
                nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                    &self.amx,
                    &self.h_rot_buf.as_u16_slice()[..t * ff_us],
                    ff_us,
                    c_dn,
                    s_dn,
                    &mut self.proj_out_buf.as_f32_mut_slice()[n_dn_gpu..],
                    h_us,
                    t,
                    n_dn_amx,
                    ff_us,
                );
                self.runner.wait_fence(t_g2)?;

                // Re-open command buffer for next layer's pre-attn norm or final output_norm
                self.runner.begin()?;
            } else {
                self.dispatch_pq2(layer.ffn_gate, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), ff, h, t_u32);
                self.dispatch_pq2(layer.ffn_up, self.h_rot_buf.addr(), self.ffn_up_buf.addr(), ff, h, t_u32);
                self.runner.barrier();

                self.runner.dispatch(
                    &self.pipes.fwht_1024,
                    &Fwht1024Push { x_addr: self.ffn_gate_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_17408_addr, up_addr: self.ffn_up_buf.addr(), h: ff, flags: 4 | 8 },
                    ff / 1024, t_u32, 1,
                );
                self.runner.barrier();

                self.dispatch_pq2(layer.ffn_down, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, ff, t_u32);
                self.runner.barrier();
            }
        }

        // Final output_norm fused with layer 63's FFN residual add + FWHT_1024 -> h_norm_buf & h_rot_buf!
        self.runner.dispatch(
            &self.pipes.rmsnorm_fwht_1024,
            &RmsNormFwhtPush {
                x_addr: self.h_buf.addr(),
                resid_addr: self.proj_out_buf.addr(),
                w_addr: self.output_norm_addr,
                signs_addr: self.signs_5120_addr,
                y_norm_addr: self.h_norm_buf.addr(),
                y_rot_addr: self.h_rot_buf.addr(),
                h,
                eps: self.cfg.rms_eps,
                flags: 4 | 8,
                _pad: 0,
            },
            t_u32, 1, 1,
        );
        self.runner.barrier();

        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::LastOnly => {
                let last_rot_addr = self.h_rot_buf.addr_at((t - 1) * (h as usize) * 2);
                self.dispatch_pq2(self.output_mat, last_rot_addr, self.logits_buf.addr(), self.cfg.vocab as u32, h, 1);
                self.runner.barrier();
            }
            LogitsMode::All => {
                assert!(t <= 4);
                self.dispatch_pq2(self.output_mat, self.h_rot_buf.addr(), self.logits_buf.addr(), self.cfg.vocab as u32, h, t_u32);
                self.runner.barrier();
            }
        }

        let timing = self.runner.submit_and_wait()?;
        self.pos += t;
        if use_het {
            Ok((t_total.elapsed().as_secs_f64(), None))
        } else {
            Ok(timing)
        }
    }

    pub fn forward_trunk(&mut self, token_ids: &[u32], compute_logits: bool) -> Result<(f64, Option<f64>), String> {
        let mode = if !compute_logits {
            LogitsMode::None
        } else if token_ids.len() == 1 {
            LogitsMode::All
        } else {
            LogitsMode::LastOnly
        };
        self.forward_trunk_ex(token_ids, mode, false)
    }

    /// Exact GDN state rollback when speculative verification accepts `n_keep < t_verified` tokens (`1 <= n_keep < 4`).
    fn rollback_gdn_to(&mut self, n_keep: usize) -> Result<(), String> {
        self.runner.begin()?;
        self.dispatch_copy(self.gdn_conv_backup.addr(), self.gdn_conv_states.addr(), self.gdn_conv_states.size);
        self.dispatch_copy(self.gdn_ssm_backup.addr(), self.gdn_ssm_states.addr(), self.gdn_ssm_states.size);
        self.runner.barrier();

        for layer in &self.layers {
            if layer.is_full_attn {
                continue;
            }
            let qkv_src = self.gdn_spec_qkv.addr_at(layer.state_idx * 4 * 10240 * 4);
            let alpha_src = self.gdn_spec_alpha.addr_at(layer.state_idx * 4 * 48 * 4);
            let beta_src = self.gdn_spec_beta.addr_at(layer.state_idx * 4 * 48 * 4);
            let conv_off = layer.state_idx * 3 * 10240 * 4;
            let ssm_off = layer.state_idx * self.cfg.gdn_hv * self.cfg.gdn_d * self.cfg.gdn_d * 4;

            self.runner.dispatch(
                &self.pipes.gdn_conv1d_silu,
                &GdnConvPush { x_addr: qkv_src, w_addr: layer.ssm_conv1d, state_addr: self.gdn_conv_states.addr_at(conv_off), out_addr: self.qkv_conv_buf.addr(), t: n_keep as u32, d: 10240, _pad0: 0, _pad1: 0 },
                10240u32.div_ceil(256), 1, 1,
            );
            self.runner.barrier();
            self.runner.dispatch(
                &self.pipes.gdn_recurrence,
                &GdnRecPush { qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: alpha_src, beta_addr: beta_src, ssm_a_addr: layer.ssm_a, dt_bias_addr: layer.ssm_dt_bias, state_addr: self.gdn_ssm_states.addr_at(ssm_off), out_addr: self.attn_out_buf.addr(), t: n_keep as u32, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0 },
                self.cfg.gdn_hv as u32, 2, 1,
            );
            self.runner.barrier();
        }
        self.runner.submit_and_wait()?;
        Ok(())
    }

    /// Run `blk.64.*` MTP draft layer over `T` `(next_token_ids[0..T], h_in_addr[0..T])` pairs
    /// starting at KV position `pos_start`. Writes `h_mtp` to `self.mtp_h_buf` and (if `compute_logits`)
    /// writes logits for the LAST token to `self.logits_buf[0..vocab]`.
    pub fn forward_mtp(
        &mut self,
        next_toks: &[u32],
        h_in_addr: u64,
        pos_start: usize,
        compute_logits: bool,
    ) -> Result<(), String> {
        let mtp = self.mtp.ok_or("Model has no MTP layer")?;
        let t = next_toks.len();
        assert!(t >= 1 && t <= self.max_batch);
        assert!(pos_start + t <= self.cfg.max_ctx);

        let ids_u32 = unsafe {
            std::slice::from_raw_parts_mut(self.ids_buf.as_mut_slice().as_mut_ptr() as *mut u32, t)
        };
        ids_u32.copy_from_slice(next_toks);

        let h = self.cfg.h as u32;
        let ff = self.cfg.ff as u32;
        let t_u32 = t as u32;
        let kv_layer_bytes = self.cfg.max_ctx * self.cfg.n_head_kv * self.cfg.head_dim * 4;
        let mtp_kv_idx = self.cfg.n_trunk_layers / self.cfg.full_attn_interval; // 16
        let k_cache_addr = self.kv_k_cache.addr_at(mtp_kv_idx * kv_layer_bytes);
        let v_cache_addr = self.kv_v_cache.addr_at(mtp_kv_idx * kv_layer_bytes);

        self.runner.begin()?;

        // 1. Embed `next_toks` + inverse FWHT_1024 -> mtp_e_buf [T, 5120]
        self.runner.dispatch(
            &self.pipes.ptq1_0_embed,
            &EmbedPush { embd_addr: self.token_embd_addr, ids_addr: self.ids_buf.addr(), out_addr: self.mtp_e_buf.addr(), h, _pad: 0 },
            h / 128, t_u32, 1,
        );
        self.runner.barrier();
        self.runner.dispatch(
            &self.pipes.fwht_1024,
            &Fwht1024Push { x_addr: self.mtp_e_buf.addr(), y_addr: self.mtp_e_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h, flags: 1 },
            h / 1024, t_u32, 1,
        );
        self.runner.barrier();

        // 2. Per-row concat = [RMSNorm(e, enorm), RMSNorm(h_in, hnorm)] -> mtp_concat_buf [T, 10240]
        for r in 0..t {
            let e_row = self.mtp_e_buf.addr_at(r * (h as usize) * 4);
            let h_row = h_in_addr + (r * (h as usize) * 4) as u64;
            let dst_e = self.mtp_concat_buf.addr_at(r * 10240 * 4);
            let dst_h = self.mtp_concat_buf.addr_at((r * 10240 + 5120) * 4);
            self.runner.dispatch(
                &self.pipes.rmsnorm,
                &RmsNormPush { x_addr: e_row, resid_addr: 0, w_addr: mtp.enorm, y_addr: dst_e, h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 0 },
                1, 1, 1,
            );
            self.runner.dispatch(
                &self.pipes.rmsnorm,
                &RmsNormPush { x_addr: h_row, resid_addr: 0, w_addr: mtp.hnorm, y_addr: dst_h, h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 0 },
                1, 1, 1,
            );
        }
        self.runner.barrier();

        // 3. cur = eh_proj @ concat (Q4p [5120, 10240], NO Hadamard!) -> mtp_h_buf [T, 5120]
        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.eh_proj.codes, scales_addr: mtp.eh_proj.scales, x_addr: self.mtp_concat_buf.addr(), y_addr: self.mtp_h_buf.addr(), n: h, k: 10240, _pad0: 0, _pad1: 0 },
            h.div_ceil(8), t_u32, 1,
        );
        self.runner.barrier();

        // 4. Full-Attention block (`blk.64.*` Q4p, NO Hadamard!)
        self.runner.dispatch(
            &self.pipes.rmsnorm,
            &RmsNormPush { x_addr: self.mtp_h_buf.addr(), resid_addr: 0, w_addr: mtp.attn_norm, y_addr: self.h_buf.addr(), h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 0 },
            t_u32, 1, 1,
        );
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.attn_q.codes, scales_addr: mtp.attn_q.scales, x_addr: self.h_buf.addr(), y_addr: self.qkv_buf.addr(), n: 12288, k: h, _pad0: 0, _pad1: 0 },
            12288u32.div_ceil(8), t_u32, 1,
        );
        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.attn_k.codes, scales_addr: mtp.attn_k.scales, x_addr: self.h_buf.addr(), y_addr: self.k_buf.addr(), n: 1024, k: h, _pad0: 0, _pad1: 0 },
            1024u32.div_ceil(8), t_u32, 1,
        );
        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.attn_v.codes, scales_addr: mtp.attn_v.scales, x_addr: self.h_buf.addr(), y_addr: self.v_buf.addr(), n: 1024, k: h, _pad0: 0, _pad1: 0 },
            1024u32.div_ceil(8), t_u32, 1,
        );
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.qwen35_qk_prep,
            &Qwen35QkPrepPush {
                qg_addr: self.qkv_buf.addr(), k_in_addr: self.k_buf.addr(), v_in_addr: self.v_buf.addr(),
                q_norm_addr: mtp.attn_q_norm, k_norm_addr: mtp.attn_k_norm,
                q_out_addr: self.q_buf.addr(), gate_out_addr: self.z_gate_buf.addr(),
                k_cache_addr, v_cache_addr,
                hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32, d: self.cfg.head_dim as u32,
                rope_dim: self.cfg.rope_dim as u32, pos_base: pos_start as u32,
                rope_theta: self.cfg.rope_theta, eps: self.cfg.rms_eps, _pad: 0,
            },
            (self.cfg.n_head + 2 * self.cfg.n_head_kv) as u32, t_u32, 1,
        );
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.gqa_decode,
            &GqaDecodePush {
                q_addr: self.q_buf.addr(), k_cache_addr, v_cache_addr,
                gate_addr: self.z_gate_buf.addr(), out_addr: self.attn_out_buf.addr(),
                hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32, d: self.cfg.head_dim as u32,
                pos_base: pos_start as u32, window: 0, kv_ring_cap: 0,
                gate_stride: (self.cfg.n_head * self.cfg.head_dim) as u32,
                scale: 1.0 / (self.cfg.head_dim as f32).sqrt(), flags: 0, _pad: 0,
            },
            self.cfg.n_head as u32, t_u32, 1,
        );
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.attn_output.codes, scales_addr: mtp.attn_output.scales, x_addr: self.attn_out_buf.addr(), y_addr: self.proj_out_buf.addr(), n: h, k: 6144, _pad0: 0, _pad1: 0 },
            h.div_ceil(8), t_u32, 1,
        );
        self.runner.barrier();

        // Fused residual add + post_attn_norm -> h_buf
        self.runner.dispatch(
            &self.pipes.rmsnorm,
            &RmsNormPush { x_addr: self.mtp_h_buf.addr(), resid_addr: self.proj_out_buf.addr(), w_addr: mtp.post_attn_norm, y_addr: self.h_buf.addr(), h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 4 },
            t_u32, 1, 1,
        );
        self.runner.barrier();

        // FFN (`blk.64.*` Q4p, NO Hadamard!)
        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.ffn_gate.codes, scales_addr: mtp.ffn_gate.scales, x_addr: self.h_buf.addr(), y_addr: self.ffn_gate_buf.addr(), n: ff, k: h, _pad0: 0, _pad1: 0 },
            ff.div_ceil(8), t_u32, 1,
        );
        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.ffn_up.codes, scales_addr: mtp.ffn_up.scales, x_addr: self.h_buf.addr(), y_addr: self.ffn_up_buf.addr(), n: ff, k: h, _pad0: 0, _pad1: 0 },
            ff.div_ceil(8), t_u32, 1,
        );
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.swiglu,
            &SwiGluPush { gate_addr: self.ffn_gate_buf.addr(), up_addr: self.ffn_up_buf.addr(), out_addr: self.ffn_mid_buf.addr(), f: ff, stride_in: ff, t: t_u32, flags: 0 },
            (t_u32 * ff).div_ceil(256), 1, 1,
        );
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.q4_0_gemv,
            &Pq2GemvPush { codes_addr: mtp.ffn_down.codes, scales_addr: mtp.ffn_down.scales, x_addr: self.ffn_mid_buf.addr(), y_addr: self.proj_out_buf.addr(), n: h, k: ff, _pad0: 0, _pad1: 0 },
            h.div_ceil(8), t_u32, 1,
        );
        self.runner.barrier();

        // 5. Fused residual add + shared_head_norm -> mtp_h_buf [T, 5120]
        self.runner.dispatch(
            &self.pipes.rmsnorm,
            &RmsNormPush { x_addr: self.mtp_h_buf.addr(), resid_addr: self.proj_out_buf.addr(), w_addr: mtp.shared_head_norm, y_addr: self.mtp_h_buf.addr(), h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 4 },
            t_u32, 1, 1,
        );
        self.runner.barrier();

        // 6. Optional shared folded LM head on last row
        if compute_logits {
            let last_h = self.mtp_h_buf.addr_at((t - 1) * (h as usize) * 4);
            self.runner.dispatch(
                &self.pipes.fwht_1024,
                &Fwht1024Push { x_addr: last_h, y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h, flags: 4 },
                h / 1024, 1, 1,
            );
            self.runner.barrier();
            self.dispatch_pq2(self.output_mat, self.h_rot_buf.addr(), self.logits_buf.addr(), self.cfg.vocab as u32, h, 1);
            self.runner.barrier();
        }

        self.runner.submit_and_wait()?;
        self.mtp_pos = pos_start + t;
        Ok(())
    }

    /// Prefill prompt in chunks of up to 64 tokens (using native CoopMat `8×8×8` FP16->FP32!),
    /// optionally populating MTP's KV cache for positions `0..prompt.len()-1`.
    pub fn prefill_prompt(&mut self, prompt_ids: &[u32], populate_mtp: bool) -> Result<(u32, f64), String> {
        self.reset_state();
        let t0 = std::time::Instant::now();
        let n = prompt_ids.len();
        assert!(n >= 1);

        // Save trunk h_norm for MTP prefill if requested
        let mut trunk_h_all: Vec<f32> = if populate_mtp { Vec::with_capacity(n * self.cfg.h) } else { Vec::new() };

        let mut offset = 0usize;
        while offset < n {
            let end = (offset + self.max_batch).min(n);
            let chunk = &prompt_ids[offset..end];
            let is_last = end == n;
            let mode = if is_last { LogitsMode::LastOnly } else { LogitsMode::None };
            self.forward_trunk_ex(chunk, mode, false)?;
            if populate_mtp {
                let slice = &self.h_norm_buf.as_f32_slice()[..chunk.len() * self.cfg.h];
                trunk_h_all.extend_from_slice(slice);
            }
            offset = end;
        }

        let (first_tok, _) = self.argmax_col(0);

        if populate_mtp && self.mtp.is_some() {
            // Populate MTP KV cache for positions 0..n-2 using pairs (prompt[i+1], h_trunk[i]).
            // Position n-1 will be run paired with (first_tok, h_trunk[n-1]) during drafting!
            if n > 1 {
                let mut m_off = 0usize;
                let m_total = n - 1;
                while m_off < m_total {
                    let m_end = (m_off + self.max_batch).min(m_total);
                    let cnt = m_end - m_off;
                    self.h_norm_buf.as_f32_mut_slice()[..cnt * self.cfg.h]
                        .copy_from_slice(&trunk_h_all[m_off * self.cfg.h..m_end * self.cfg.h]);
                    self.forward_mtp(&prompt_ids[m_off + 1..m_end + 1], self.h_norm_buf.addr(), m_off, false)?;
                    m_off = m_end;
                }
            }
            // Leave last trunk h_norm at h_norm_buf[0..h] for MTP step-0!
            self.h_norm_buf.as_f32_mut_slice()[..self.cfg.h]
                .copy_from_slice(&trunk_h_all[(n - 1) * self.cfg.h..n * self.cfg.h]);
        }

        Ok((first_tok, t0.elapsed().as_secs_f64()))
    }

    /// Greedy generation with exact `blk.64` MTP speculative decoding (`k_draft in 1..=3`, or `0` for plain decode).
    pub fn generate_greedy(&mut self, prompt_ids: &[u32], max_tokens: usize, k_draft: usize) -> Result<MtpGenStats, String> {
        let use_mtp = k_draft > 0 && self.mtp.is_some();
        let k_draft = k_draft.min(3);
        let (mut next_tok, prefill_secs) = self.prefill_prompt(prompt_ids, use_mtp)?;

        let mut generated = vec![next_tok];
        let mut rounds = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;

        let t_dec = std::time::Instant::now();
        if !use_mtp {
            while generated.len() < max_tokens && next_tok != self.tokenizer.eos_id {
                self.forward_trunk_ex(&[next_tok], LogitsMode::All, false)?;
                next_tok = self.argmax_col(0).0;
                generated.push(next_tok);
                rounds += 1;
            }
        } else {
            // At start of each round:
            // - `next_tok` is the latest committed token (predicted from trunk pos `self.pos - 1`).
            // - `self.h_norm_buf[0..h]` holds `h_trunk[self.pos - 1]`.
            // - MTP KV cache is populated through `0..self.pos - 2` (`self.mtp_pos == self.pos - 1`).
            let mut h_last_trunk = self.h_norm_buf.as_f32_slice()[..self.cfg.h].to_vec();

            while generated.len() < max_tokens && next_tok != self.tokenizer.eos_id {
                rounds += 1;
                let rem = max_tokens - generated.len();
                let k = k_draft.min(rem);

                // 1. Draft `k` tokens sequentially using blk.64 MTP starting at `pos - 1`
                let mtp_start_pos = self.pos - 1;
                let mut drafts = Vec::with_capacity(k);
                let mut cur_tok = next_tok;
                self.h_norm_buf.as_f32_mut_slice()[..self.cfg.h].copy_from_slice(&h_last_trunk);
                let mut cur_h_addr = self.h_norm_buf.addr();

                for step in 0..k {
                    self.forward_mtp(&[cur_tok], cur_h_addr, mtp_start_pos + step, true)?;
                    let (d_tok, _) = self.argmax_col(0);
                    drafts.push(d_tok);
                    cur_tok = d_tok;
                    cur_h_addr = self.mtp_h_buf.addr();
                }
                total_drafted += k;

                // 2. Verify `[next_tok, d_1, ..., d_k]` (`T = k + 1`) in ONE trunk weight pass!
                let mut verify_ids = Vec::with_capacity(k + 1);
                verify_ids.push(next_tok);
                verify_ids.extend_from_slice(&drafts);
                let pos_before = self.pos;
                self.forward_trunk_ex(&verify_ids, LogitsMode::All, true)?;

                // 3. Greedy acceptance
                let mut accepted = 0usize;
                let mut bonus_tok = self.argmax_col(0).0;
                for (j, &draft_j) in drafts.iter().enumerate().take(k) {
                    let target_j = self.argmax_col(j).0;
                    if target_j == draft_j {
                        accepted += 1;
                        bonus_tok = self.argmax_col(j + 1).0;
                    } else {
                        bonus_tok = target_j;
                        break;
                    }
                }
                total_accepted += accepted;
                let n_commit = accepted + 1; // number of trunk inputs committed (`0..n_commit`)

                // Save committed trunk h_norm rows `[0..n_commit]` BEFORE rollback/MTP overwrites scratch!
                let committed_h: Vec<f32> = self.h_norm_buf.as_f32_slice()[..n_commit * self.cfg.h].to_vec();
                h_last_trunk.copy_from_slice(&committed_h[(n_commit - 1) * self.cfg.h..n_commit * self.cfg.h]);

                // 4. Emit accepted drafts + bonus token (stopping at EOS or max_tokens)
                for &draft_j in drafts.iter().take(accepted) {
                    if generated.len() < max_tokens {
                        generated.push(draft_j);
                        if draft_j == self.tokenizer.eos_id {
                            break;
                        }
                    }
                }
                if generated.len() < max_tokens && *generated.last().unwrap() != self.tokenizer.eos_id {
                    generated.push(bonus_tok);
                }
                next_tok = *generated.last().unwrap();

                // 5. Exact state reconciliation (if partial acceptance!)
                if accepted < k {
                    self.rollback_gdn_to(n_commit)?;
                    self.pos = pos_before + n_commit;
                }

                // 6. Advance MTP KV cache cleanly over newly committed positions `[pos_before..pos_before + accepted)`!
                // Note: MTP pos `mtp_start_pos = pos_before - 1` was ALREADY written with true `(verify_ids[0], h_trunk[pos_before-1])`!
                // Positions `pos_before .. pos_before + accepted - 1` need true `(drafts[j], committed_h[j])`?
                // Actually: pos `pos_before + j` pairs `next_tok = drafts[j]` (Wait: `verify_ids[j+1] = drafts[j]`, or if j=accepted-1, `drafts[accepted-1]`!) with `committed_h[j]`!
                if accepted > 0 && generated.len() < max_tokens && next_tok != self.tokenizer.eos_id {
                    self.h_norm_buf.as_f32_mut_slice()[..accepted * self.cfg.h]
                        .copy_from_slice(&committed_h[..accepted * self.cfg.h]);
                    self.forward_mtp(&drafts[..accepted], self.h_norm_buf.addr(), pos_before, false)?;
                }
            }
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();

        Ok(MtpGenStats {
            tokens: generated,
            prefill_secs,
            decode_secs,
            rounds,
            total_drafted,
            total_accepted,
        })
    }

    pub fn logits_for_col(&self, col: usize) -> &[f32] {
        let v = self.cfg.vocab;
        &self.logits_buf.as_f32_slice()[col * v..(col + 1) * v]
    }

    pub fn argmax_col(&self, col: usize) -> (u32, f32) {
        let row = self.logits_for_col(col);
        let mut best_i = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in row.iter().enumerate() {
            if val > best_v {
                best_v = val;
                best_i = i as u32;
            }
        }
        (best_i, best_v)
    }

    pub fn topk_col(&self, col: usize, k: usize) -> Vec<(u32, f32)> {
        let row = self.logits_for_col(col);
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for (i, &val) in row.iter().enumerate() {
            if top.len() < k || val > top.last().unwrap().1 {
                top.push((i as u32, val));
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        top
    }

    pub fn verify_kernels_vs_cpu(&mut self) -> Result<(), String> {
        let h = self.cfg.h;
        let n_check = 256usize;

        let signs_5120: Vec<i32> = bytemuck::cast_slice(&self.signs_buf.as_slice()[0..h * 4]).to_vec();
        let signs_6144: Vec<i32> = bytemuck::cast_slice(&self.signs_buf.as_slice()[h * 4..(h + 6144) * 4]).to_vec();
        let x_in: Vec<f32> = (0..6144).map(|i| ((i as f32 * 0.137).sin()) * 0.5).collect();

        // 1. FWHT_1024 forward
        self.h_norm_buf.as_f32_mut_slice()[..h].copy_from_slice(&x_in[..h]);
        self.runner.begin()?;
        self.runner.dispatch(
            &self.pipes.fwht_1024,
            &Fwht1024Push { x_addr: self.h_norm_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h: h as u32, flags: 0 },
            (h / 1024) as u32, 1, 1,
        );
        self.runner.submit_and_wait()?;
        let gpu_fwht = self.h_rot_buf.as_f32_slice()[..h].to_vec();
        let cpu_fwht = cpu_ref_fwht_1024(&x_in[..h], Some(&signs_5120), false, false);
        let max_fwht_err = gpu_fwht.iter().zip(cpu_fwht.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[verify] FWHT_1024 forward (5120) max_abs_err = {max_fwht_err:.3e}");
        if max_fwht_err > 1e-5 { return Err(format!("FWHT_1024 forward mismatch: {max_fwht_err}")); }

        // 2. FWHT_1024 gdn_v_perm
        self.attn_out_buf.as_f32_mut_slice()[..6144].copy_from_slice(&x_in[..6144]);
        self.runner.begin()?;
        self.runner.dispatch(
            &self.pipes.fwht_1024,
            &Fwht1024Push { x_addr: self.attn_out_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_6144_addr, up_addr: 0, h: 6144, flags: 2 },
            6, 1, 1,
        );
        self.runner.submit_and_wait()?;
        let gpu_gdn = self.h_rot_buf.as_f32_slice()[..6144].to_vec();
        let cpu_gdn = cpu_ref_fwht_1024(&x_in[..6144], Some(&signs_6144), false, true);
        let max_gdn_err = gpu_gdn.iter().zip(cpu_gdn.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[verify] FWHT_1024 gdn_v_perm (6144) max_abs_err = {max_gdn_err:.3e}");
        if max_gdn_err > 1e-5 { return Err(format!("FWHT_1024 gdn_v_perm mismatch: {max_gdn_err}")); }

        // 3. PQ2 GEMV (T=1) & PQ2 CoopMat GEMM (T=32) vs CPU FP32 PTQ1_0 reference on REAL `blk.0.ffn_gate.weight`
        let cpu_fwht_f16: Vec<u16> = cpu_fwht.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        self.h_rot_buf.as_u16_mut_slice()[..h].copy_from_slice(&cpu_fwht_f16);
        let gate_mat = self.layers[0].ffn_gate;
        self.runner.begin()?;
        self.dispatch_pq2(gate_mat, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), n_check as u32, h as u32, 1);
        self.runner.submit_and_wait()?;
        let gpu_y = self.ffn_gate_buf.as_f32_slice()[..n_check].to_vec();

        let nb = h / 128;
        let w_bytes = self.gguf.tensor_slice("blk.0.ffn_gate.weight", n_check * nb * 28)?;
        let cpu_y = cpu_ref_ptq1_0_gemv(w_bytes, &cpu_fwht, n_check, h);
        let max_gemv_err = gpu_y.iter().zip(cpu_y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[verify] PQ2 GEMV (T=1) vs CPU PTQ1_0 FP32 ref (blk.0.ffn_gate 256x5120) max_abs_err = {max_gemv_err:.3e}");
        if max_gemv_err > 5e-3 { return Err(format!("PQ2 GEMV mismatch: {max_gemv_err}")); }

        // Test PQ2 CoopMat GEMM (T=32, row 0 & row 31 = cpu_fwht_f16)
        if self.pipes.pq2_gemm_cm.is_some() {
            for r in 0..32usize {
                self.h_rot_buf.as_u16_mut_slice()[r * h..(r + 1) * h].copy_from_slice(&cpu_fwht_f16);
            }
            self.runner.begin()?;
            self.dispatch_pq2(gate_mat, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), n_check as u32, h as u32, 32);
            self.runner.submit_and_wait()?;
            let cm_y0 = self.ffn_gate_buf.as_f32_slice()[..n_check].to_vec();
            let cm_y31 = self.ffn_gate_buf.as_f32_slice()[31 * n_check..32 * n_check].to_vec();
            let err0 = cm_y0.iter().zip(cpu_y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err31 = cm_y31.iter().zip(cpu_y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("[verify] PQ2 CoopMat GEMM (T=32) vs CPU FP32 ref: row0={err0:.3e}, row31={err31:.3e}");
            if err0 > 5e-3 || err31 > 5e-3 { return Err(format!("PQ2 CoopMat GEMM mismatch: {err0}, {err31}")); }
        }

        // 4. Embed + inv FWHT_1024
        let tok_id = 9707u32;
        unsafe { *(self.ids_buf.as_mut_slice().as_mut_ptr() as *mut u32) = tok_id; }
        self.runner.begin()?;
        self.runner.dispatch(
            &self.pipes.ptq1_0_embed,
            &EmbedPush { embd_addr: self.token_embd_addr, ids_addr: self.ids_buf.addr(), out_addr: self.h_buf.addr(), h: h as u32, _pad: 0 },
            (h / 128) as u32, 1, 1,
        );
        self.runner.barrier();
        self.runner.dispatch(
            &self.pipes.fwht_1024,
            &Fwht1024Push { x_addr: self.h_buf.addr(), y_addr: self.h_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h: h as u32, flags: 1 },
            (h / 1024) as u32, 1, 1,
        );
        self.runner.submit_and_wait()?;
        let gpu_emb = self.h_buf.as_f32_slice()[..h].to_vec();

        let emb_info = self.gguf.tensors.get("token_embd.weight").unwrap();
        let row_bytes = nb * 28;
        let emb_row_off = emb_info.offset as usize + (tok_id as usize) * row_bytes;
        let emb_row = &self.gguf.raw_data()[emb_row_off..emb_row_off + row_bytes];
        let mut cpu_emb_rot = vec![0.0f32; h];
        let mut blk_f = [0.0f32; 128];
        for ib in 0..nb {
            cpu_dequant_ptq1_0_block(&emb_row[ib * 28..(ib + 1) * 28], &mut blk_f);
            cpu_emb_rot[ib * 128..(ib + 1) * 128].copy_from_slice(&blk_f);
        }
        let cpu_emb = cpu_ref_fwht_1024(&cpu_emb_rot, Some(&signs_5120), true, false);
        let max_emb_err = gpu_emb.iter().zip(cpu_emb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[verify] PTQ1_0 Embed + inv FWHT_1024 (tok {tok_id}) max_abs_err = {max_emb_err:.3e}");
        if max_emb_err > 1e-5 { return Err(format!("PTQ1_0 Embed mismatch: {max_emb_err}")); }

        Ok(())
    }

    pub fn profile_stages(&mut self) -> Result<(), String> {
        let h = self.cfg.h as u32;
        let ff = self.cfg.ff as u32;
        let vocab = self.cfg.vocab as u32;

        // 1. Cold DRAM PQ2 GEMV on output.weight [248320, 5120] = 337.72 MB
        let out_bytes = (vocab as f64) * ((h / 128) as f64) * 34.0;
        let mut best_out_s = f64::INFINITY;
        for _ in 0..5 {
            self.runner.begin()?;
            self.dispatch_pq2(self.output_mat, self.h_rot_buf.addr(), self.logits_buf.addr(), vocab, h, 1);
            let (w, g) = self.runner.submit_and_wait()?;
            best_out_s = best_out_s.min(g.unwrap_or(w));
        }
        println!(
            "[prof] PQ2 output.weight [248320x5120] (337.7 MB): {:.3} ms -> {:.1} GB/s ({:.1}% of 200)",
            best_out_s * 1e3, out_bytes / (best_out_s * 1e9), out_bytes / (best_out_s * 2e9)
        );

        // 2. All 64 layers' FFN PQ2 GEMVs at T=1, 2, 3, 4 (MTP verify!)
        let ffn_bytes = 64.0 * 3.0 * (17408.0 * 40.0 * 34.0);
        for t in [1u32, 2u32, 3u32, 4u32] {
            let mut best_s = f64::INFINITY;
            for _ in 0..3 {
                self.runner.begin()?;
                for l in &self.layers {
                    self.dispatch_pq2(l.ffn_gate, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), ff, h, t);
                    self.dispatch_pq2(l.ffn_up, self.h_rot_buf.addr(), self.ffn_up_buf.addr(), ff, h, t);
                    self.dispatch_pq2(l.ffn_down, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, ff, t);
                }
                let (w, g) = self.runner.submit_and_wait()?;
                best_s = best_s.min(g.unwrap_or(w));
            }
            println!(
                "[prof] 64x FFN PQ2 (T={}, 4.546 GB): {:.3} ms -> {:.1} GB/s ({:.1}% of 200)",
                t, best_s * 1e3, ffn_bytes / (best_s * 1e9), ffn_bytes / (best_s * 2e9)
            );
        }

        // 2b. MTP 1-step (blk.64 Q4p + shared output.weight) + GDN backup timing
        if self.mtp.is_some() {
            self.reset_state();
            let mut best_mtp = f64::INFINITY;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                self.forward_mtp(&[9707], self.h_norm_buf.addr(), 0, true)?;
                best_mtp = best_mtp.min(t0.elapsed().as_secs_f64());
            }
            let mut best_bkp = f64::INFINITY;
            for _ in 0..3 {
                self.runner.begin()?;
                self.dispatch_copy(self.gdn_conv_states.addr(), self.gdn_conv_backup.addr(), self.gdn_conv_states.size);
                self.dispatch_copy(self.gdn_ssm_states.addr(), self.gdn_ssm_backup.addr(), self.gdn_ssm_states.size);
                let (w, g) = self.runner.submit_and_wait()?;
                best_bkp = best_bkp.min(g.unwrap_or(w));
            }
            println!(
                "[prof] MTP 1-step (blk.64 Q4_0 + LM head): {:.3} ms | GDN state backup ({:.1} MB): {:.3} ms ({:.1} GB/s)",
                best_mtp * 1e3,
                (self.gdn_conv_states.size + self.gdn_ssm_states.size) as f64 / 1e6,
                best_bkp * 1e3,
                2.0 * (self.gdn_conv_states.size + self.gdn_ssm_states.size) as f64 / (best_bkp * 1e9)
            );
        }

        // 2c. Full T=1 vs T=4 single-CB trunk time + per-category T=1 breakdown!
        self.reset_state();
        let (t1_w, t1_g) = self.forward_trunk_ex(&[9707], LogitsMode::All, false)?;
        let (t4_w, t4_g) = self.forward_trunk_ex(&[9707, 1, 2, 3], LogitsMode::All, true)?;
        println!(
            "[prof] Full 64L Trunk: T=1 {:.3} ms (gpu {:.3} ms) | T=4+backup {:.3} ms (gpu {:.3} ms)",
            t1_w * 1e3, t1_g.unwrap_or(t1_w) * 1e3, t4_w * 1e3, t4_g.unwrap_or(t4_w) * 1e3
        );
        // Breakdown of non-FFN categories at T=1:
        // (a) 48x GDN + 16x FullAttn PQ2 projections
        self.runner.begin()?;
        for l in &self.layers {
            if l.is_full_attn {
                self.dispatch_pq2(l.attn_q, self.h_rot_buf.addr(), self.qkv_buf.addr(), 12288, h, 1);
                self.dispatch_pq2(l.attn_k, self.h_rot_buf.addr(), self.k_buf.addr(), 1024, h, 1);
                self.dispatch_pq2(l.attn_v, self.h_rot_buf.addr(), self.v_buf.addr(), 1024, h, 1);
                self.dispatch_pq2(l.attn_output, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, 6144, 1);
            } else {
                self.dispatch_pq2(l.attn_qkv, self.h_rot_buf.addr(), self.qkv_buf.addr(), 10240, h, 1);
                self.dispatch_pq2(l.attn_gate, self.h_rot_buf.addr(), self.z_gate_buf.addr(), 6144, h, 1);
                self.dispatch_pq2(l.ssm_out, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, 6144, 1);
            }
        }
        let (w_a, g_a) = self.runner.submit_and_wait()?;
        // (b) 48x f32_gemv (ssm_alpha + ssm_beta)
        self.runner.begin()?;
        for l in &self.layers {
            if !l.is_full_attn {
                self.runner.dispatch(&self.pipes.f32_gemv, &GemvPush { w_addr: l.ssm_alpha, x_addr: self.h_norm_buf.addr(), y_addr: self.alpha_buf.addr(), n: 48, k: h, _pad0: 0, _pad1: 0 }, 48, 1, 1);
                self.runner.dispatch(&self.pipes.f32_gemv, &GemvPush { w_addr: l.ssm_beta, x_addr: self.h_norm_buf.addr(), y_addr: self.beta_buf.addr(), n: 48, k: h, _pad0: 0, _pad1: 0 }, 48, 1, 1);
            }
        }
        let (w_f32, g_f32) = self.runner.submit_and_wait()?;
        // (c) 128x RMSNorm + 176x FWHT_1024 (with barriers!)
        self.runner.begin()?;
        for l in &self.layers {
            self.runner.dispatch(&self.pipes.rmsnorm, &RmsNormPush { x_addr: self.h_buf.addr(), resid_addr: 0, w_addr: l.attn_norm, y_addr: self.h_norm_buf.addr(), h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 0 }, 1, 1, 1);
            self.runner.barrier();
            self.runner.dispatch(&self.pipes.fwht_1024, &Fwht1024Push { x_addr: self.h_norm_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h, flags: 4 }, h / 1024, 1, 1);
            self.runner.barrier();
            self.runner.dispatch(&self.pipes.rmsnorm, &RmsNormPush { x_addr: self.h_buf.addr(), resid_addr: self.proj_out_buf.addr(), w_addr: l.post_attn_norm, y_addr: self.h_norm_buf.addr(), h, eps: self.cfg.rms_eps, scale_out: 1.0, flags: 4 }, 1, 1, 1);
            self.runner.barrier();
            self.runner.dispatch(&self.pipes.fwht_1024, &Fwht1024Push { x_addr: self.h_norm_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_5120_addr, up_addr: 0, h, flags: 4 }, h / 1024, 1, 1);
            self.runner.barrier();
        }
        let (w_nf, g_nf) = self.runner.submit_and_wait()?;
        // (d) 48x GDN (conv+rec+norm_fwht) & 64x (SwiGLU+FWHT)
        self.runner.begin()?;
        for l in &self.layers {
            if !l.is_full_attn {
                let conv_off = l.state_idx * 3 * 10240 * 4;
                let ssm_off = l.state_idx * self.cfg.gdn_hv * self.cfg.gdn_d * self.cfg.gdn_d * 4;
                self.runner.dispatch(&self.pipes.gdn_conv1d_silu, &GdnConvPush { x_addr: self.qkv_buf.addr(), w_addr: l.ssm_conv1d, state_addr: self.gdn_conv_states.addr_at(conv_off), out_addr: self.qkv_conv_buf.addr(), t: 1, d: 10240, _pad0: 0, _pad1: 0 }, 10240u32.div_ceil(256), 1, 1);
                self.runner.barrier();
                self.runner.dispatch(&self.pipes.gdn_recurrence, &GdnRecPush { qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: self.alpha_buf.addr(), beta_addr: self.beta_buf.addr(), ssm_a_addr: l.ssm_a, dt_bias_addr: l.ssm_dt_bias, state_addr: self.gdn_ssm_states.addr_at(ssm_off), out_addr: self.attn_out_buf.addr(), t: 1, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0 }, self.cfg.gdn_hv as u32, 2, 1);
                self.runner.barrier();
                self.runner.dispatch(&self.pipes.gdn_norm_fwht, &GdnNormFwhtPush { o_addr: self.attn_out_buf.addr(), z_addr: self.z_gate_buf.addr(), norm_addr: l.ssm_norm, signs_addr: self.signs_6144_addr, y_rot_addr: self.h_rot_buf.addr(), hv: self.cfg.gdn_hv as u32, eps: self.cfg.rms_eps, _pad0: 0, _pad1: 0 }, 6, 1, 1);
                self.runner.barrier();
            }
        }
        let (w_gdn, g_gdn) = self.runner.submit_and_wait()?;
        self.runner.begin()?;
        for _ in 0..self.layers.len() {
            self.runner.dispatch(&self.pipes.fwht_1024, &Fwht1024Push { x_addr: self.ffn_gate_buf.addr(), y_addr: self.h_rot_buf.addr(), signs_addr: self.signs_17408_addr, up_addr: self.ffn_up_buf.addr(), h: ff, flags: 4 | 8 }, ff / 1024, 1, 1);
            self.runner.barrier();
        }
        let (w_sw, g_sw) = self.runner.submit_and_wait()?;
        println!(
            "[prof] T=1 Breakdown: Attn/GDN PQ2={:.2} ms ({:.1} GB/s) | 96x f32_gemv={:.2} ms | 128x(RMSNorm+FWHT+bar)={:.2} ms | 48x GDN={:.2} ms | 64x SwiGLU+FWHT={:.2} ms",
            g_a.unwrap_or(w_a) * 1e3, 1.917 / g_a.unwrap_or(w_a),
            g_f32.unwrap_or(w_f32) * 1e3,
            g_nf.unwrap_or(w_nf) * 1e3,
            g_gdn.unwrap_or(w_gdn) * 1e3,
            g_sw.unwrap_or(w_sw) * 1e3,
        );

        // 3. CoopMat PQ2 Prefill GEMM at T=512 (64x FFN = 17.52 TFLOPs!): GPU-only vs GPU+Dual-AMX!
        if self.pipes.pq2_gemm_cm.is_some() {
            let t_pp = 512u32;
            let flops = 64.0 * 3.0 * 2.0 * (t_pp as f64) * 17408.0 * 5120.0;
            let mut best_cm_s = f64::INFINITY;
            for _ in 0..2 {
                self.runner.begin()?;
                for l in &self.layers {
                    self.dispatch_pq2(l.ffn_gate, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), ff, h, t_pp);
                    self.dispatch_pq2(l.ffn_up, self.h_rot_buf.addr(), self.ffn_up_buf.addr(), ff, h, t_pp);
                    self.dispatch_pq2(l.ffn_down, self.h_rot_buf.addr(), self.proj_out_buf.addr(), h, ff, t_pp);
                }
                let (w, g) = self.runner.submit_and_wait()?;
                best_cm_s = best_cm_s.min(g.unwrap_or(w));
            }
            println!(
                "[prof] 64x FFN PQ2 CoopMat GPU-only (T=512): {:.3} ms -> {:.2} TFLOPS ({:.1}% of 4.93 TF G13S MMA ceiling)",
                best_cm_s * 1e3, flops / (best_cm_s * 1e12), (flops / (best_cm_s * 1e12)) / 4.93 * 100.0
            );

            // 2b-cm8: Test pq2_gemm_cm8 (BM=8, BN=64, BK=64) at T=4!
            if let Some(ref cm8) = self.pipes.pq2_gemm_cm8 {
                let mut best_cm8 = f64::INFINITY;
                for _ in 0..3 {
                    self.runner.begin()?;
                    for l in &self.layers {
                        self.runner.dispatch(cm8, &Pq2GemmCmPush { codes_addr: l.ffn_gate.codes, scales_addr: l.ffn_gate.scales, x_addr: self.h_rot_buf.addr(), y_addr: self.ffn_gate_buf.addr(), t: 4, n: ff, k: h, _pad: 0 }, ff.div_ceil(64), 1, 1);
                        self.runner.dispatch(cm8, &Pq2GemmCmPush { codes_addr: l.ffn_up.codes, scales_addr: l.ffn_up.scales, x_addr: self.h_rot_buf.addr(), y_addr: self.ffn_up_buf.addr(), t: 4, n: ff, k: h, _pad: 0 }, ff.div_ceil(64), 1, 1);
                        self.runner.dispatch(cm8, &Pq2GemmCmPush { codes_addr: l.ffn_down.codes, scales_addr: l.ffn_down.scales, x_addr: self.h_rot_buf.addr(), y_addr: self.proj_out_buf.addr(), t: 4, n: h, k: ff, _pad: 0 }, h.div_ceil(64), 1, 1);
                    }
                    let (w, g) = self.runner.submit_and_wait()?;
                    best_cm8 = best_cm8.min(g.unwrap_or(w));
                }
                println!(
                    "[prof] 64x FFN PQ2 CoopMat8 (T=4, 4.546 GB): {:.3} ms -> {:.1} GB/s ({:.1}% of 200)",
                    best_cm8 * 1e3, ffn_bytes / (best_cm8 * 1e9), ffn_bytes / (best_cm8 * 2e9)
                );
            }

            // 3b. Isolate 48x GDN recurrence (T=512) & 16x GQA decode (T=512)
            self.runner.begin()?;
            for l in &self.layers {
                if !l.is_full_attn {
                    let ssm_off = l.state_idx * self.cfg.gdn_hv * self.cfg.gdn_d * self.cfg.gdn_d * 4;
                    self.runner.dispatch(
                        &self.pipes.gdn_recurrence,
                        &GdnRecPush { qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: self.alpha_buf.addr(), beta_addr: self.beta_buf.addr(), ssm_a_addr: l.ssm_a, dt_bias_addr: l.ssm_dt_bias, state_addr: self.gdn_ssm_states.addr_at(ssm_off), out_addr: self.attn_out_buf.addr(), t: t_pp, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0 },
                        self.cfg.gdn_hv as u32, 2, 1,
                    );
                }
            }
            let (wg512, gg512) = self.runner.submit_and_wait()?;
            println!("[prof] 48x GDN sequential recurrence (T=512): {:.1} ms", gg512.unwrap_or(wg512) * 1e3);

            if let (Some(wy_prep), Some(wy_state)) = (&self.pipes.gdn_wy_prep, &self.pipes.gdn_wy_state) {
                let num_chunks = t_pp.div_ceil(64);
                let wy_w = self.wy_scratch_buf.addr();
                let wy_u0 = self.wy_scratch_buf.addr_at(self.wy_off_u0);
                let wy_qg = self.wy_scratch_buf.addr_at(self.wy_off_qg);
                let wy_ke = self.wy_scratch_buf.addr_at(self.wy_off_ke);
                let wy_a = self.wy_scratch_buf.addr_at(self.wy_off_a);
                let wy_gend = self.wy_scratch_buf.addr_at(self.wy_off_gend);
                self.runner.begin()?;
                for l in &self.layers {
                    if !l.is_full_attn {
                        let ssm_off = l.state_idx * self.cfg.gdn_hv * self.cfg.gdn_d * self.cfg.gdn_d * 4;
                        self.runner.dispatch(
                            wy_prep,
                            &GdnWyPrepPush {
                                qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: self.alpha_buf.addr(), beta_addr: self.beta_buf.addr(),
                                ssm_a_addr: l.ssm_a, dt_bias_addr: l.ssm_dt_bias,
                                wy_w_addr: wy_w, wy_u0_addr: wy_u0, wy_qg_addr: wy_qg, wy_ke_addr: wy_ke, wy_a_addr: wy_a, wy_gend_addr: wy_gend,
                                t: t_pp, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0,
                            },
                            num_chunks, self.cfg.gdn_hv as u32, 1,
                        );
                        self.runner.barrier();
                        self.runner.dispatch(
                            wy_state,
                            &GdnWyStatePush {
                                wy_w_addr: wy_w, wy_u0_addr: wy_u0, wy_qg_addr: wy_qg, wy_ke_addr: wy_ke, wy_a_addr: wy_a, wy_gend_addr: wy_gend,
                                state_addr: self.gdn_ssm_states.addr_at(ssm_off), out_addr: self.attn_out_buf.addr(),
                                t: t_pp, hv: self.cfg.gdn_hv as u32, num_chunks, _pad: 0,
                            },
                            self.cfg.gdn_hv as u32, 8, 1,
                        );
                        self.runner.barrier();
                    }
                }
                let (wwy, gwy) = self.runner.submit_and_wait()?;
                let wy_ms = gwy.unwrap_or(wwy) * 1e3;
                // Also isolate prep vs state!
                self.runner.begin()?;
                for l in &self.layers {
                    if !l.is_full_attn {
                        self.runner.dispatch(
                            wy_prep,
                            &GdnWyPrepPush {
                                qkv_addr: self.qkv_conv_buf.addr(), alpha_addr: self.alpha_buf.addr(), beta_addr: self.beta_buf.addr(),
                                ssm_a_addr: l.ssm_a, dt_bias_addr: l.ssm_dt_bias,
                                wy_w_addr: wy_w, wy_u0_addr: wy_u0, wy_qg_addr: wy_qg, wy_ke_addr: wy_ke, wy_a_addr: wy_a, wy_gend_addr: wy_gend,
                                t: t_pp, hv: self.cfg.gdn_hv as u32, hk: self.cfg.gdn_hk as u32, _pad: 0,
                            },
                            num_chunks, self.cfg.gdn_hv as u32, 1,
                        );
                        self.runner.barrier();
                    }
                }
                let (wpr, gpr) = self.runner.submit_and_wait()?;
                println!(
                    "[prof] 48x GDN Chunkwise WY C=64 (T=512): {:.1} ms (prep={:.1} ms, state={:.1} ms, {:.2}x vs seq!)",
                    wy_ms, gpr.unwrap_or(wpr) * 1e3, wy_ms - gpr.unwrap_or(wpr) * 1e3, (gg512.unwrap_or(wg512) * 1e3) / wy_ms
                );
            }

            // 3b2. Isolate 16x gqa_decode (T=512) & 128x rmsnorm_fwht_1024 (T=512)!
            let kv_layer_bytes = self.cfg.max_ctx * self.cfg.n_head_kv * self.cfg.head_dim * 4;
            self.runner.begin()?;
            for l in &self.layers {
                if l.is_full_attn {
                    let kv_off = l.state_idx * kv_layer_bytes;
                    self.runner.dispatch(
                        &self.pipes.gqa_decode,
                        &GqaDecodePush {
                            q_addr: self.q_buf.addr(), k_cache_addr: self.kv_k_cache.addr_at(kv_off), v_cache_addr: self.kv_v_cache.addr_at(kv_off),
                            gate_addr: self.z_gate_buf.addr(), out_addr: self.attn_out_buf.addr(),
                            hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32, d: self.cfg.head_dim as u32,
                            pos_base: 0, window: 0, kv_ring_cap: 0,
                            gate_stride: (self.cfg.n_head * self.cfg.head_dim) as u32,
                            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(), flags: 0, _pad: 0,
                        },
                        self.cfg.n_head as u32, t_pp, 1,
                    );
                }
            }
            let (wgq, ggq) = self.runner.submit_and_wait()?;
            self.runner.begin()?;
            for l in &self.layers {
                if l.is_full_attn {
                    let kv_off = l.state_idx * kv_layer_bytes;
                    self.runner.dispatch(
                        &self.pipes.gqa_prefill,
                        &GqaPrefillPush {
                            q_addr: self.q_buf.addr(), k_cache_addr: self.kv_k_cache.addr_at(kv_off), v_cache_addr: self.kv_v_cache.addr_at(kv_off),
                            gate_addr: self.z_gate_buf.addr(), out_addr: self.attn_out_buf.addr(),
                            t: t_pp, hq: self.cfg.n_head as u32, hkv: self.cfg.n_head_kv as u32,
                            pos_base: 0, gate_stride: (self.cfg.n_head * self.cfg.head_dim) as u32,
                            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(), _pad0: 0, _pad1: 0,
                        },
                        self.cfg.n_head_kv as u32, t_pp.div_ceil(2), 1,
                    );
                }
            }
            let (wgqp, ggqp) = self.runner.submit_and_wait()?;
            println!(
                "[prof] 16x GQA (T=512): decode_vec4={:.1} ms -> prefill_12x={:.1} ms ({:.2}x!)",
                ggq.unwrap_or(wgq) * 1e3, ggqp.unwrap_or(wgqp) * 1e3, ggq.unwrap_or(wgq) / ggqp.unwrap_or(wgqp)
            );

            // 3c. Heterogeneous GPU CoopMat + Turbo PQ2-Tiled16 NEON Dual-AMX 64x FFN (T=512)!
            if nemochonk_amx_m1::is_amx_available() {
                let h_us = h as usize;
                let ff_us = ff as usize;
                let t_us = t_pp as usize;
                let n_dn_gpu = 2560usize;
                let n_dn_amx = h_us - n_dn_gpu;
                let t0 = std::time::Instant::now();
                for il in 0..self.layers.len() {
                    let l = self.layers[il];
                    self.runner.begin()?;
                    self.dispatch_pq2_cm_strided(l.ffn_gate, self.h_rot_buf.addr(), self.ffn_gate_buf.addr(), ff, h, t_pp, ff);
                    let tg = self.runner.submit_async()?;
                    let (c_up, s_up) = pq2_slices(&self._pq2_weights_buf, l.ffn_up, 0, ff_us, h_us);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t_us * h_us],
                        h_us,
                        c_up,
                        s_up,
                        &mut self.ffn_up_buf.as_f32_mut_slice()[..t_us * ff_us],
                        ff_us,
                        t_us,
                        ff_us,
                        h_us,
                    );
                    self.runner.wait_fence(tg)?;

                    self.runner.begin()?;
                    self.dispatch_pq2_cm_strided(l.ffn_down, self.h_rot_buf.addr(), self.proj_out_buf.addr(), n_dn_gpu as u32, ff, t_pp, h);
                    let tg2 = self.runner.submit_async()?;
                    let (c_dn, s_dn) = pq2_slices(&self._pq2_weights_buf, l.ffn_down, n_dn_gpu, n_dn_amx, ff_us);
                    nemochonk_amx_m1::ternary_pq2_tiled16_gemm_f16_to_f32_strided(
                        &self.amx,
                        &self.h_rot_buf.as_u16_slice()[..t_us * ff_us],
                        ff_us,
                        c_dn,
                        s_dn,
                        &mut self.proj_out_buf.as_f32_mut_slice()[n_dn_gpu..],
                        h_us,
                        t_us,
                        n_dn_amx,
                        ff_us,
                    );
                    self.runner.wait_fence(tg2)?;
                }
                let het_s = t0.elapsed().as_secs_f64();
                println!(
                    "[prof] 64x FFN GPU+Dual-AMX-PQ2-Tiled16 (T=512): {:.3} ms -> {:.2} TFLOPS ({:.1}% of 4.93 TF GPU ceiling, {:.2}x vs GPU-only!)",
                    het_s * 1e3, flops / (het_s * 1e12), (flops / (het_s * 1e12)) / 4.93 * 100.0, best_cm_s / het_s
                );
            }
        }

        Ok(())
    }
}
