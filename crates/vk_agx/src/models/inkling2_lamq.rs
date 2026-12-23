//! Bare-metal Apple M1 Pro (G13S / Borealis Vulkan 1.4) inference engine for
//! **Inkling-2-Mini-LAMQ-8.9GB** (Looped-48 Sparse MoE, 128 experts, top-8, 200K vocab).
//!
//! Architecture & M1 Pro Optimizations:
//! - **100% Unified-Memory Resident (`~8.0 GiB` GPU + `208 MiB` host embed)**: fits cleanly
//!   inside the default 15.45 GiB Borealis GPU heap with zero paging or staging copies.
//! - **Single-Command-Buffer 48-Visit Forward Pass**: GPU-resident 128-entry `ExpertDesc`
//!   tables dispatch all 8 active MoE experts (`rtr*` + `nvfp4`) in ONE indirect compute
//!   dispatch with **ZERO CPU-GPU router syncs across all 48 visits**!
//! - **FP16 Shared-Memory LUT (`8 KiB`) + Multi-Row Reuse**: `lamq_rtr_gemv` and
//!   `lamq_moe_gemv` load the 4096-entry FP16 trellis LUT + FP32 input vector once per
//!   256-thread workgroup and reuse them across `8 * ROWS_PER_SG` output rows.

use crate::safetensors::{DType, SafetensorsCheckpoint};
use crate::shaders;
use crate::vk::{CmdRunner, ComputePipeline, UnifiedBuffer, VkContext};
use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const SWA_RING_CAP: usize = 1032;
const MAX_BATCH: usize = 512;

// ============================================================================
// 1. LAMQ Metadata, Sylvester ⊗ Paley RHT & Exact CPU FP32 Reference Decoders
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LamqFormat {
    Rtr1,
    Rtr1p25,
    Rtr1p5,
    Rtr1p75,
    Rtr2,
    Rtr2p25,
    Rtr2p5,
    Rtr2p75,
    Rtr3,
    Rtr3p5,
    Rtr4,
    Rtr5,
    Nvfp4,
    Lm4,
    Lm5,
    Lm6,
    Lm8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtrSpec {
    pub period_len: usize,
    pub bits_per_period: usize,
    pub k_seq: [u8; 4],
    pub period_offs: [u8; 4],
}

impl RtrSpec {
    /// Pack 4-column bit offsets `(o1, o2, o3, step4)` into one u32:
    ///   c = 4q+3 -> offset 0
    ///   c = 4q+2 -> offset o1
    ///   c = 4q+1 -> offset o2
    ///   c = 4q+0 -> offset o3
    ///   advance by step4 (<= 20, o3 + 12 <= 27 <= 32 for ALL 12 LAMQ RTR formats!).
    #[inline]
    pub const fn pack4(self) -> u32 {
        let (o1, o2, o3, step4) = match self.period_len {
            1 => {
                let k = self.k_seq[0] as u32;
                (k, 2 * k, 3 * k, 4 * k)
            }
            2 => {
                let k0 = self.k_seq[0] as u32;
                let k1 = self.k_seq[1] as u32;
                (k1, k1 + k0, 2 * k1 + k0, 2 * (k0 + k1))
            }
            4 => {
                let k0 = self.k_seq[0] as u32;
                let k1 = self.k_seq[1] as u32;
                let k2 = self.k_seq[2] as u32;
                let k3 = self.k_seq[3] as u32;
                (k3, k3 + k2, k3 + k2 + k1, k0 + k1 + k2 + k3)
            }
            _ => (0, 0, 0, 0),
        };
        o1 | (o2 << 8) | (o3 << 16) | (step4 << 24)
    }

    #[inline]
    pub const fn tail_mask(self, n_cols: usize) -> u32 {
        let total_bits = (n_cols / self.period_len) * self.bits_per_period;
        let rem = total_bits & 31;
        if rem == 0 {
            u32::MAX
        } else {
            (1u32 << rem) - 1
        }
    }

    #[inline]
    pub const fn wpr(self, n_cols: usize) -> usize {
        let total_bits = (n_cols / self.period_len) * self.bits_per_period;
        total_bits.div_ceil(32)
    }
}

impl LamqFormat {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "rtr1" => Ok(Self::Rtr1),
            "rtr1p25" => Ok(Self::Rtr1p25),
            "rtr1p5" => Ok(Self::Rtr1p5),
            "rtr1p75" => Ok(Self::Rtr1p75),
            "rtr2" => Ok(Self::Rtr2),
            "rtr2p25" => Ok(Self::Rtr2p25),
            "rtr2p5" => Ok(Self::Rtr2p5),
            "rtr2p75" => Ok(Self::Rtr2p75),
            "rtr3" => Ok(Self::Rtr3),
            "rtr3p5" => Ok(Self::Rtr3p5),
            "rtr4" => Ok(Self::Rtr4),
            "rtr5" => Ok(Self::Rtr5),
            "nvfp4" => Ok(Self::Nvfp4),
            "lm4" => Ok(Self::Lm4),
            "lm5" => Ok(Self::Lm5),
            "lm6" => Ok(Self::Lm6),
            "lm8" => Ok(Self::Lm8),
            other => Err(format!("unknown LAMQ format {other:?}")),
        }
    }

    pub const fn rtr_spec(self) -> Option<RtrSpec> {
        match self {
            Self::Rtr1 => Some(RtrSpec { period_len: 1, bits_per_period: 1, k_seq: [1, 0, 0, 0], period_offs: [0, 0, 0, 0] }),
            Self::Rtr1p25 => Some(RtrSpec { period_len: 4, bits_per_period: 5, k_seq: [1, 1, 1, 2], period_offs: [4, 3, 2, 0] }),
            Self::Rtr1p5 => Some(RtrSpec { period_len: 2, bits_per_period: 3, k_seq: [1, 2, 0, 0], period_offs: [2, 0, 0, 0] }),
            Self::Rtr1p75 => Some(RtrSpec { period_len: 4, bits_per_period: 7, k_seq: [1, 2, 2, 2], period_offs: [6, 4, 2, 0] }),
            Self::Rtr2 => Some(RtrSpec { period_len: 1, bits_per_period: 2, k_seq: [2, 0, 0, 0], period_offs: [0, 0, 0, 0] }),
            Self::Rtr2p25 => Some(RtrSpec { period_len: 4, bits_per_period: 9, k_seq: [2, 2, 2, 3], period_offs: [7, 5, 3, 0] }),
            Self::Rtr2p5 => Some(RtrSpec { period_len: 2, bits_per_period: 5, k_seq: [2, 3, 0, 0], period_offs: [3, 0, 0, 0] }),
            Self::Rtr2p75 => Some(RtrSpec { period_len: 4, bits_per_period: 11, k_seq: [2, 3, 3, 3], period_offs: [9, 6, 3, 0] }),
            Self::Rtr3 => Some(RtrSpec { period_len: 1, bits_per_period: 3, k_seq: [3, 0, 0, 0], period_offs: [0, 0, 0, 0] }),
            Self::Rtr3p5 => Some(RtrSpec { period_len: 2, bits_per_period: 7, k_seq: [3, 4, 0, 0], period_offs: [4, 0, 0, 0] }),
            Self::Rtr4 => Some(RtrSpec { period_len: 1, bits_per_period: 4, k_seq: [4, 0, 0, 0], period_offs: [0, 0, 0, 0] }),
            Self::Rtr5 => Some(RtrSpec { period_len: 1, bits_per_period: 5, k_seq: [5, 0, 0, 0], period_offs: [0, 0, 0, 0] }),
            _ => None,
        }
    }

    pub const fn lm_bits(self) -> Option<usize> {
        match self {
            Self::Lm4 => Some(4),
            Self::Lm5 => Some(5),
            Self::Lm6 => Some(6),
            Self::Lm8 => Some(8),
            _ => None,
        }
    }

    pub const fn to_amx_rtr(self) -> Option<nemochonk_amx_m1::RtrFormat> {
        use nemochonk_amx_m1::RtrFormat as A;
        match self {
            Self::Rtr1 => Some(A::Rtr1),
            Self::Rtr1p25 => Some(A::Rtr1p25),
            Self::Rtr1p5 => Some(A::Rtr1p5),
            Self::Rtr1p75 => Some(A::Rtr1p75),
            Self::Rtr2 => Some(A::Rtr2),
            Self::Rtr2p25 => Some(A::Rtr2p25),
            Self::Rtr2p5 => Some(A::Rtr2p5),
            Self::Rtr2p75 => Some(A::Rtr2p75),
            Self::Rtr3 => Some(A::Rtr3),
            Self::Rtr3p5 => Some(A::Rtr3p5),
            Self::Rtr4 => Some(A::Rtr4),
            Self::Rtr5 => Some(A::Rtr5),
            _ => None,
        }
    }
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 1;
    }
    true
}

pub fn hadamard_factors(n: usize) -> Result<(usize, usize), String> {
    let mut a = 1usize;
    let mut b = n;
    while b.is_multiple_of(2) && b > 1 {
        a <<= 1;
        b >>= 1;
    }
    if b == 1 {
        return Ok((a, 1));
    }
    for &p in &[12usize, 20, 24, 28, 44, 48, 60, 68, 72, 80, 84, 108] {
        if (p - 1) % 4 == 3 && is_prime(p - 1) && n.is_multiple_of(p) && (n / p).is_power_of_two() {
            return Ok((n / p, p));
        }
    }
    Err(format!("unsupported RHT dimension n={n}"))
}

pub fn paley_matrix_i8(p: usize) -> Result<Vec<i8>, String> {
    if p == 1 {
        return Ok(vec![1i8]);
    }
    let q = p.saturating_sub(1);
    if q % 4 != 3 || !is_prime(q) {
        return Err(format!("invalid Paley size p={p}"));
    }
    let mut chi = vec![-1i8; q];
    chi[0] = 0;
    for x in 1..q {
        chi[(x * x) % q] = 1;
    }
    let mut mat = vec![0i8; p * p];
    for i in 0..p {
        mat[i * p + i] = 1;
    }
    for j in 1..p {
        mat[j] = 1;
        mat[j * p] = -1;
    }
    for r in 0..q {
        for c in 0..q {
            if r == c {
                continue;
            }
            let diff = (c + q - r) % q;
            mat[(r + 1) * p + (c + 1)] = chi[diff];
        }
    }
    Ok(mat)
}

fn fwht_inplace(v: &mut [f32]) {
    let n = v.len();
    let mut stride = 1usize;
    while stride < n {
        let step = stride << 1;
        for base in (0..n).step_by(step) {
            for j in 0..stride {
                let a = v[base + j];
                let b = v[base + j + stride];
                v[base + j] = a + b;
                v[base + j + stride] = a - b;
            }
        }
        stride = step;
    }
}

fn rht_cpu_f32(x: &[f32], signs: Option<&[i8]>, is_output: bool) -> Result<Vec<f32>, String> {
    let n = x.len();
    let (a, b) = hadamard_factors(n)?;
    let mut buf: Vec<f32> = if !is_output {
        match signs {
            Some(s) => x.iter().zip(s.iter()).map(|(&xv, &sv)| xv * sv as f32).collect(),
            None => x.to_vec(),
        }
    } else {
        x.to_vec()
    };
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    let mut out = if b == 1 {
        fwht_inplace(&mut buf);
        for v in &mut buf {
            *v *= inv_sqrt;
        }
        buf
    } else {
        let paley = paley_matrix_i8(b)?;
        let mut tmp = vec![0.0f32; n];
        for r in 0..a {
            for c in 0..b {
                let mut acc = 0.0f32;
                if is_output {
                    for k in 0..b {
                        acc += buf[r * b + k] * paley[k * b + c] as f32;
                    }
                } else {
                    for k in 0..b {
                        acc += buf[r * b + k] * paley[c * b + k] as f32;
                    }
                }
                tmp[r * b + c] = acc;
            }
        }
        let mut col = vec![0.0f32; a];
        for c in 0..b {
            for r in 0..a {
                col[r] = tmp[r * b + c];
            }
            fwht_inplace(&mut col);
            for r in 0..a {
                tmp[r * b + c] = col[r] * inv_sqrt;
            }
        }
        tmp
    };
    if is_output {
        if let Some(s) = signs {
            for (v, &sv) in out.iter_mut().zip(s.iter()) {
                *v *= sv as f32;
            }
        }
    }
    Ok(out)
}

fn decode_rtr_row_f32(words: &[u32], scale: f32, lut: &[f32], spec: RtrSpec, n_cols: usize) -> Vec<f32> {
    let n_periods = n_cols / spec.period_len;
    let total_bits = n_periods * spec.bits_per_period;
    let rem_bits = total_bits & 31;
    let tail_mask = if rem_bits == 0 { u32::MAX } else { (1u32 << rem_bits) - 1 };
    let wpr = words.len();
    let mut out = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        let p = c / spec.period_len;
        let r = c % spec.period_len;
        let bp = (n_periods - 1 - p) * spec.bits_per_period + spec.period_offs[r] as usize;
        let wi = bp >> 5;
        let off = bp & 31;
        let mut w0 = if wi < wpr { words[wi] } else { 0 };
        if wi + 1 == wpr {
            w0 &= tail_mask;
        }
        let state12 = if off <= 20 {
            (w0 >> off) & 0xFFF
        } else {
            let mut w1 = if wi + 1 < wpr { words[wi + 1] } else { 0 };
            if wi + 2 == wpr {
                w1 &= tail_mask;
            }
            ((w0 >> off) | (w1 << (32 - off))) & 0xFFF
        };
        out.push(lut[state12 as usize] * scale);
    }
    out
}

fn decode_lm_row_f32(codes: &[u8], scale: f32, levels: &[f32], bits: usize, n_cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_cols);
    match bits {
        8 => {
            for &b in codes.iter().take(n_cols) {
                out.push(levels[b as usize] * scale);
            }
        }
        5 => {
            for c in 0..n_cols {
                let bp = c * 5;
                let bi = bp >> 3;
                let sh = bp & 7;
                let b0 = codes[bi] as u32;
                let b1 = if bi + 1 < codes.len() { codes[bi + 1] as u32 } else { 0 };
                let idx = ((b0 | (b1 << 8)) >> sh) & 0x1F;
                out.push(levels[idx as usize] * scale);
            }
        }
        4 => {
            for c in 0..n_cols {
                let b = codes[c >> 1];
                let idx = if (c & 1) != 0 { (b >> 4) & 0xF } else { b & 0xF };
                out.push(levels[idx as usize] * scale);
            }
        }
        6 => {
            for c in 0..n_cols {
                let g = c >> 2;
                let r = c & 3;
                let v = (codes[g * 3] as u32)
                    | ((codes[g * 3 + 1] as u32) << 8)
                    | ((codes[g * 3 + 2] as u32) << 16);
                let idx = (v >> (6 * r)) & 0x3F;
                out.push(levels[idx as usize] * scale);
            }
        }
        _ => unreachable!(),
    }
    out
}

fn e4m3fn_lamq_to_f32(s: u8) -> f32 {
    if (s & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (s & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((s >> 3) & 0xF) as i32;
    let m = (s & 0x7) as f32;
    if e == 0 {
        sign * m * (1.0 / 512.0)
    } else {
        sign * (1.0 + m * 0.125) * 2.0f32.powi(e - 7)
    }
}

const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn read_u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

fn read_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect()
}

fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn read_i8_vec(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

fn read_i16_pairs(bytes: &[u8]) -> Vec<(i16, usize)> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| (i16::from_le_bytes([c[0], c[1]]), i16::from_le_bytes([c[2], c[3]]) as usize))
        .collect()
}

// ============================================================================
// 2. Inkling-2 HuggingFace ByteLevel BPE Tokenizer (`tokenizer.json`)
// ============================================================================

fn build_byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1u32..=0xAC {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFF {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

pub struct Inkling2Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
}

impl Inkling2Tokenizer {
    pub fn load(path: impl AsRef<Path>, vocab_size: usize) -> Result<Self, String> {
        let txt = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read tokenizer.json: {e}"))?;
        let root: Value = serde_json::from_str(&txt).map_err(|e| format!("parse tokenizer: {e}"))?;

        let mut vocab = HashMap::with_capacity(vocab_size);
        let mut id_to_piece = vec![String::new(); vocab_size];

        if let Some(obj) = root.pointer("/model/vocab").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(id) = v.as_u64() {
                    let id = id as usize;
                    vocab.insert(k.clone(), id as u32);
                    if id < id_to_piece.len() {
                        id_to_piece[id] = k.clone();
                    }
                }
            }
        }

        let mut special_tokens = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_u64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) {
                    let id = id as usize;
                    vocab.insert(content.to_string(), id as u32);
                    if id < id_to_piece.len() {
                        id_to_piece[id] = content.to_string();
                    }
                    if !content.is_empty() {
                        special_tokens.push((content.to_string(), id as u32));
                    }
                }
            }
        }
        special_tokens.sort_by_key(|b| std::cmp::Reverse(b.0.len()));

        let mut merges = HashMap::new();
        if let Some(arr) = root.pointer("/model/merges").and_then(|v| v.as_array()) {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(pair) = m.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                } else if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let (b2u, u2b) = build_byte_unicode();
        Ok(Self {
            vocab,
            id_to_piece,
            merges,
            special_tokens,
            b2u,
            u2b,
        })
    }

    /// Split non-special text into o200k/h200k-style chunks (digits separate from leading space!).
    fn pretokenize(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        while i < n {
            let b = bytes[i];
            if b == b'\n' || b == b'\r' {
                let start = i;
                while i < n && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
                out.push(&text[start..i]);
            } else if b.is_ascii_digit() {
                let start = i;
                let mut cnt = 0;
                while i < n && bytes[i].is_ascii_digit() && cnt < 3 {
                    i += 1;
                    cnt += 1;
                }
                out.push(&text[start..i]);
            } else if b == b' ' {
                // Keep leading space attached to letters or punctuation, NOT to digits or trailing space!
                if i + 1 < n && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] >= 0x80) {
                    let start = i;
                    i += 1;
                    while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                        i += 1;
                    }
                    out.push(&text[start..i]);
                } else if i + 1 < n
                    && !bytes[i + 1].is_ascii_whitespace()
                    && !bytes[i + 1].is_ascii_digit()
                {
                    let start = i;
                    i += 1;
                    while i < n
                        && !bytes[i].is_ascii_whitespace()
                        && !bytes[i].is_ascii_alphanumeric()
                        && bytes[i] < 0x80
                    {
                        i += 1;
                    }
                    out.push(&text[start..i]);
                } else {
                    let start = i;
                    while i < n && bytes[i] == b' ' {
                        if i + 1 < n && bytes[i + 1] != b' ' && i > start {
                            break;
                        }
                        i += 1;
                    }
                    out.push(&text[start..i]);
                }
            } else if b.is_ascii_alphabetic() || b >= 0x80 {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    i += 1;
                }
                out.push(&text[start..i]);
            } else {
                let start = i;
                while i < n
                    && !bytes[i].is_ascii_whitespace()
                    && !bytes[i].is_ascii_alphanumeric()
                    && bytes[i] < 0x80
                {
                    i += 1;
                }
                out.push(&text[start..i]);
            }
        }
        out
    }

    fn bpe_piece(&self, chunk: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.b2u[b as usize].to_string())
            .collect();
        while syms.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..syms.len() - 1 {
                if let Some(&r) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", syms[best_idx], syms[best_idx + 1]);
            syms[best_idx] = merged;
            syms.remove(best_idx + 1);
        }
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut best_pos = rest.len();
            let mut best_tok: Option<(&str, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if pos < best_pos {
                        best_pos = pos;
                        best_tok = Some((sp.as_str(), *id));
                    }
                }
            }
            if best_pos > 0 {
                for chunk in Self::pretokenize(&rest[..best_pos]) {
                    self.bpe_piece(chunk, &mut out);
                }
            }
            if let Some((sp, id)) = best_tok {
                out.push(id);
                rest = &rest[best_pos + sp.len()..];
            } else {
                break;
            }
        }
        out
    }

    pub fn decode_token(&self, id: u32) -> String {
        let piece = self.id_to_piece.get(id as usize).map(|s| s.as_str()).unwrap_or("");
        if piece.starts_with("<|") && piece.ends_with("|>") {
            return piece.to_string();
        }
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.u2b.get(&ch) {
                bytes.push(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        let mut out = String::new();
        for &id in ids {
            let piece = self.id_to_piece.get(id as usize).map(|s| s.as_str()).unwrap_or("");
            if piece.starts_with("<|") && piece.ends_with("|>") {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                out.push_str(piece);
            } else {
                for ch in piece.chars() {
                    if let Some(&b) = self.u2b.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        if !bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }
}

// ============================================================================
// 3. Host-RAM LAMQ Embedding Decoder (`embed_packed.safetensors`)
// ============================================================================

enum HostEmbedCodes {
    Lm { bits: usize, row_bytes: usize, codes: Vec<u8>, levels: Vec<f32> },
    Rtr { format: LamqFormat, spec: RtrSpec, wpr: usize, codes: Vec<u32> },
}

struct HostEmbedBucket {
    codes: HostEmbedCodes,
    scales_f16: Vec<u16>,
    signs_in: Vec<i8>,
}

struct LamqHostEmbed {
    hidden_size: usize,
    vocab_size: usize,
    buckets: Vec<HostEmbedBucket>,
    vocab_to_bucket: Vec<(u8, u32)>,
    luts_f32: HashMap<LamqFormat, Vec<f32>>,
    paley_a: usize,
    paley_b: usize,
    paley_mat: Vec<i8>,
}

impl LamqHostEmbed {
    fn load(dir: &Path, hidden_size: usize, vocab_size: usize) -> Result<Self, String> {
        let meta_val: Value = serde_json::from_str(
            &fs::read_to_string(dir.join("embed_meta.json"))
                .map_err(|e| format!("read embed_meta.json: {e}"))?,
        )
        .map_err(|e| format!("parse embed_meta.json: {e}"))?;
        let luts_ckpt = SafetensorsCheckpoint::open_file(dir.join("luts.safetensors"))?;
        let emb_ckpt = SafetensorsCheckpoint::open_file(dir.join("embed_packed.safetensors"))?;

        let mut luts_f32 = HashMap::new();
        for name in [
            "rtr1", "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4",
            "rtr5",
        ] {
            if let Ok((_, data)) = luts_ckpt.tensor(name) {
                let fmt = LamqFormat::from_name(name)?;
                let lut: Vec<f32> = read_u16_vec(data)
                    .into_iter()
                    .map(|u| f16::from_bits(u).to_f32())
                    .collect();
                luts_f32.insert(fmt, lut);
            }
        }

        let (_, order_bytes) = emb_ckpt.tensor("order")?;
        let order = read_i32_vec(order_bytes);
        if order.len() != vocab_size {
            return Err(format!("embed order len {} != vocab_size {vocab_size}", order.len()));
        }

        let arr = meta_val.as_array().ok_or("embed_meta.json not an array")?;
        let mut buckets = Vec::with_capacity(arr.len());
        let mut vocab_to_bucket = vec![(0u8, 0u32); vocab_size];
        let mut offset = 0usize;

        for b in arr {
            let kb = b["kb"].as_u64().ok_or("missing kb")? as usize;
            let opt = b["opt"].as_str().ok_or("missing opt")?;
            let rows = b["rows"].as_u64().ok_or("missing rows")? as usize;
            let fmt = LamqFormat::from_name(opt)?;
            let pref = format!("b{kb}");
            let (_, codes_bytes) = emb_ckpt.tensor(&format!("{pref}_codes"))?;
            let (_, scales_bytes) = emb_ckpt.tensor(&format!("{pref}_scales"))?;
            let (_, signs_bytes) = emb_ckpt.tensor(&format!("{pref}_signs_in"))?;

            let codes = if let Some(bits) = fmt.lm_bits() {
                let (_, lvl_bytes) = emb_ckpt.tensor(&format!("{pref}_levels"))?;
                HostEmbedCodes::Lm {
                    bits,
                    row_bytes: codes_bytes.len() / rows,
                    codes: codes_bytes.to_vec(),
                    levels: read_f32_vec(lvl_bytes),
                }
            } else if let Some(spec) = fmt.rtr_spec() {
                HostEmbedCodes::Rtr {
                    format: fmt,
                    spec,
                    wpr: spec.wpr(hidden_size),
                    codes: read_u32_vec(codes_bytes),
                }
            } else {
                return Err(format!("unsupported embed bucket format {opt:?}"));
            };

            for local in 0..rows {
                let tid = order[offset + local] as usize;
                if tid < vocab_size {
                    vocab_to_bucket[tid] = (buckets.len() as u8, local as u32);
                }
            }
            offset += rows;
            buckets.push(HostEmbedBucket {
                codes,
                scales_f16: read_u16_vec(scales_bytes),
                signs_in: read_i8_vec(signs_bytes),
            });
        }

        let (paley_a, paley_b) = hadamard_factors(hidden_size)?;
        let paley_mat = paley_matrix_i8(paley_b)?;
        Ok(Self {
            hidden_size,
            vocab_size,
            buckets,
            vocab_to_bucket,
            luts_f32,
            paley_a,
            paley_b,
            paley_mat,
        })
    }

    fn decode_row_f32(&self, token_id: u32) -> Vec<f32> {
        let tid = (token_id as usize).min(self.vocab_size - 1);
        let (kb, local) = self.vocab_to_bucket[tid];
        let b = &self.buckets[kb as usize];
        let r = local as usize;
        let scale = f16::from_bits(b.scales_f16[r]).to_f32();
        let h = self.hidden_size;

        let u = match &b.codes {
            HostEmbedCodes::Lm { bits, row_bytes, codes, levels } => {
                decode_lm_row_f32(&codes[r * row_bytes..(r + 1) * row_bytes], scale, levels, *bits, h)
            }
            HostEmbedCodes::Rtr { format, spec, wpr, codes } => {
                let lut = &self.luts_f32[format];
                decode_rtr_row_f32(&codes[r * wpr..(r + 1) * wpr], scale, lut, *spec, h)
            }
        };

        let inv_sqrt = 1.0f32 / (h as f32).sqrt();
        let mut out = if self.paley_b == 1 {
            let mut v = u;
            fwht_inplace(&mut v);
            for x in &mut v {
                *x *= inv_sqrt;
            }
            v
        } else {
            let a = self.paley_a;
            let pb = self.paley_b;
            let mut tmp = vec![0.0f32; h];
            for row in 0..a {
                let urow = &u[row * pb..(row + 1) * pb];
                let trow = &mut tmp[row * pb..(row + 1) * pb];
                for (c, slot) in trow.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (k, &uv) in urow.iter().enumerate() {
                        acc += uv * (self.paley_mat[k * pb + c] as f32);
                    }
                    *slot = acc;
                }
            }
            let mut col = vec![0.0f32; a];
            for c in 0..pb {
                for row in 0..a {
                    col[row] = tmp[row * pb + c];
                }
                fwht_inplace(&mut col);
                for row in 0..a {
                    tmp[row * pb + c] = col[row] * inv_sqrt;
                }
            }
            tmp
        };

        for (v, &s) in out.iter_mut().zip(b.signs_in.iter()) {
            *v *= s as f32;
        }
        out
    }
}

// ============================================================================
// 4. Config, Virtual Visit Schedule & GPU Push-Constant Structs
// ============================================================================

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub num_routed_experts: usize,
    pub route_scale: f32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub rms_norm_eps: f32,
    pub log_scaling_n_floor: f32,
    pub log_scaling_alpha: f32,
    pub final_logit_softcapping: f32,
    pub eos_token_id: u32,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
}

#[derive(Debug, Clone, Copy)]
struct VirtualVisit {
    physical_layer: usize,
    is_local: bool,
    kv_slot: usize,
    is_boundary: bool,
}

impl Inkling2Config {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        let root: Value = serde_json::from_str(&txt).map_err(|e| format!("parse config: {e}"))?;
        let tc = &root["text_config"];
        let lc = &tc["loop_config"];
        let local_layer_ids: Vec<usize> = tc["local_layer_ids"]
            .as_array()
            .ok_or("missing local_layer_ids")?
            .iter()
            .filter_map(|v| v.as_u64().map(|u| u as usize))
            .collect();
        Ok(Self {
            vocab_size: tc["vocab_size"].as_u64().unwrap_or(200064) as usize,
            unpadded_vocab_size: tc["unpadded_vocab_size"].as_u64().unwrap_or(200058) as usize,
            hidden_size: tc["hidden_size"].as_u64().unwrap_or(2304) as usize,
            intermediate_size: tc["intermediate_size"].as_u64().unwrap_or(1152) as usize,
            num_hidden_layers: tc["num_hidden_layers"].as_u64().unwrap_or(24) as usize,
            num_attention_heads: tc["num_attention_heads"].as_u64().unwrap_or(24) as usize,
            num_key_value_heads: tc["num_key_value_heads"].as_u64().unwrap_or(8) as usize,
            head_dim: tc["head_dim"].as_u64().unwrap_or(128) as usize,
            d_rel: tc["d_rel"].as_u64().unwrap_or(16) as usize,
            rel_extent: tc["rel_extent"].as_u64().unwrap_or(1024) as usize,
            local_layer_ids,
            sliding_window_size: tc["sliding_window_size"].as_u64().unwrap_or(1024) as usize,
            n_layers_per_attn_res_block: tc["n_layers_per_attn_res_block"].as_u64().unwrap_or(6) as usize,
            attn_res_normalize_values: tc["attn_res_normalize_values"].as_bool().unwrap_or(true),
            num_routed_experts: tc["n_routed_experts"].as_u64().unwrap_or(128) as usize,
            route_scale: tc["route_scale"].as_f64().unwrap_or(8.0) as f32,
            mlp_gate_softcap: tc["mlp_gate_softcap"].as_f64().unwrap_or(4.0) as f32,
            mlp_up_softcap: tc["mlp_up_softcap"].as_f64().unwrap_or(25.0) as f32,
            qk_l2_clip_threshold: tc["qk_l2_clip_threshold"].as_f64().unwrap_or(22.627416997969522) as f32,
            rel_l2_clip_threshold: tc["rel_l2_clip_threshold"].as_f64().unwrap_or(8.0) as f32,
            rms_norm_eps: tc["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            log_scaling_n_floor: tc["log_scaling_n_floor"].as_f64().unwrap_or(8192.0) as f32,
            log_scaling_alpha: tc["log_scaling_alpha"].as_f64().unwrap_or(0.1) as f32,
            final_logit_softcapping: tc["final_logit_softcapping"].as_f64().unwrap_or(30.0) as f32,
            eos_token_id: root["eos_token_id"].as_u64().unwrap_or(200006) as u32,
            core_start: lc["core_start"].as_u64().unwrap_or(6) as usize,
            core_end: lc["core_end"].as_u64().unwrap_or(18) as usize,
            num_passes: lc["num_passes"].as_u64().unwrap_or(3) as usize,
            gate_rank: lc["gate_rank"].as_u64().unwrap_or(64) as usize,
        })
    }

    fn is_local(&self, l: usize) -> bool {
        self.local_layer_ids.contains(&l)
    }

    fn is_core(&self, l: usize) -> bool {
        l >= self.core_start && l < self.core_end
    }

    fn sconv_stride(&self) -> usize {
        2 * self.num_key_value_heads * self.head_dim + 2 * self.hidden_size
    }

    fn schedule(&self) -> Vec<VirtualVisit> {
        let mut raw = Vec::new();
        for l in 0..self.core_start {
            raw.push(l);
        }
        for _ in 0..self.num_passes {
            for l in self.core_start..self.core_end {
                raw.push(l);
            }
        }
        for l in self.core_end..self.num_hidden_layers {
            raw.push(l);
        }
        let mut lslot = 0usize;
        let mut gslot = 0usize;
        raw.into_iter()
            .map(|l| {
                let is_local = self.is_local(l);
                let kv_slot = if is_local {
                    let s = lslot;
                    lslot += 1;
                    s
                } else {
                    let s = gslot;
                    gslot += 1;
                    s
                };
                VirtualVisit {
                    physical_layer: l,
                    is_local,
                    kv_slot,
                    is_boundary: l.is_multiple_of(self.n_layers_per_attn_res_block),
                }
            })
            .collect()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExpertDesc {
    codes_addr: u64,
    scales_addr: u64,
    lut_addr: u64,
    wpr: u32,
    period_len: u32,
    tail_mask: u32,
    pack4: u32,
    outer_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyVec4Push {
    src_addr: u64,
    dst_addr: u64,
    num_vec4: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Bf16GemvPush {
    x_addr: u64,
    w_addr: u64,
    y_addr: u64,
    t: u32,
    m: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LamqRhtPush {
    x_addr: u64,
    signs_addr: u64,
    paley_addr: u64,
    out_addr: u64,
    expert_ids_addr: u64,
    desc_addr: u64,
    rows: u32,
    a: u32,
    b: u32,
    is_output: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LamqRtrPush {
    x_addr: u64,
    codes_addr: u64,
    scales_addr: u64,
    lut_addr: u64,
    y_addr: u64,
    order_addr: u64,
    t: u32,
    m: u32,
    n: u32,
    wpr: u32,
    tail_mask: u32,
    pack4: u32,
    y_stride: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LamqLmPush {
    x_addr: u64,
    codes_addr: u64,
    scales_addr: u64,
    levels_addr: u64,
    y_addr: u64,
    order_addr: u64,
    t: u32,
    m: u32,
    n: u32,
    row_bytes: u32,
    bits: u32,
    y_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LamqNvfp4Push {
    x_addr: u64,
    codes_addr: u64,
    scales_addr: u64,
    y_addr: u64,
    t: u32,
    m: u32,
    n: u32,
    outer_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeGroupPush {
    expert_ids_addr: u64,
    tiles_addr: u64,
    routes: u32,
    max_tiles: u32,
    tile_cap: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LamqMoeTiledPush {
    x_rot_addr: u64,
    tiles_addr: u64,
    desc_addr: u64,
    y_rtr_addr: u64,
    m: u32,
    n: u32,
    x_is_per_route: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LamqMoePush {
    x_raw_addr: u64,
    x_rot_addr: u64,
    expert_ids_addr: u64,
    desc_addr: u64,
    y_rtr_addr: u64,
    y_nvfp4_addr: u64,
    t: u32,
    m: u32,
    n: u32,
    x_is_per_route: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormPush {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    rows: u32,
    dim: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnResPush {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    s4: u64,
    s5: u64,
    partial_addend_addr: u64,
    queries_addr: u64,
    out_addr: u64,
    num_sources: u32,
    rows: u32,
    dim: u32,
    normalize_values: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CtrlNormPush {
    dest_addr: u64,
    msg_addr: u64,
    out_addr: u64,
    rows: u32,
    dim: u32,
    dest_broadcast: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CtrlMixPush {
    hidden_addr: u64,
    gain_w_addr: u64,
    forget_w_addr: u64,
    dest_addr: u64,
    msg_addr: u64,
    out_addr: u64,
    rows: u32,
    dim: u32,
    rank: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SconvPush {
    x_addr: u64,
    state_in_addr: u64,
    w_addr: u64,
    dyn_addr: u64,
    out_addr: u64,
    state_out_addr: u64,
    raw_out_addr: u64,
    attn_in_addr: u64,
    partial_in_addr: u64,
    tokens: u32,
    width: u32,
    head_dim: u32,
    state_stride: u32,
    is_dynamic: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SconvCommitPush {
    initial_state_addr: u64,
    raw_inputs_addr: u64,
    dst_state_addr: u64,
    visits: u32,
    verify_tokens: u32,
    state_stride: u32,
    committed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsparkMixPush {
    taps_addr: u64,
    weight_addr: u64,
    out_addr: u64,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    rows: u32,
    tap_row_stride: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsparkRopeKvPush {
    in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    rows: u32,
    start_pos: u32,
    n_q: u32,
    n_kv: u32,
    ring_cap: u32,
    mode: u32,
    eps: f32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsparkAttnPush {
    q_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    out_addr: u64,
    block_size: u32,
    frontier: u32,
    n_q: u32,
    n_kv: u32,
    window_size: u32,
    ring_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DsparkOpsPush {
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    p4: u64,
    mode: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    f0: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnPrepPush {
    q_addr: u64,
    r_addr: u64,
    k_addr: u64,
    v_addr: u64,
    q_scale_addr: u64,
    rel_scale_addr: u64,
    q_out_addr: u64,
    r_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    tokens: u32,
    start_pos: u32,
    n_q: u32,
    n_kv: u32,
    qk_clip: f32,
    rel_clip: f32,
    eps: f32,
    is_global: u32,
    log_n_floor: f32,
    log_alpha: f32,
    ring_cap: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RelProjPush {
    r_out_addr: u64,
    rel_proj_addr: u64,
    rel_logits_addr: u64,
    rows: u32,
    n_q: u32,
    rel_extent: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnPush {
    q_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    rel_logits_addr: u64,
    gate_addr: u64,
    sink_addr: u64,
    out_addr: u64,
    t: u32,
    start_pos: u32,
    n_q: u32,
    n_kv: u32,
    window_size: u32,
    rel_extent: u32,
    ring_cap: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeRoutePush {
    logits_addr: u64,
    bias_addr: u64,
    out_ids_addr: u64,
    out_weights_addr: u64,
    rows: u32,
    route_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeMidFusedPush {
    moe_u_addr: u64,
    w13_addr: u64,
    gu_signs_out_addr: u64,
    dn_signs_in_addr: u64,
    paley_72_addr: u64,
    paley_72_t_addr: u64,
    expert_ids_addr: u64,
    gu_descs_addr: u64,
    dn_descs_addr: u64,
    gammas_addr: u64,
    mid_out_addr: u64,
    rht_out_addr: u64,
    routes: u32,
    gate_cap: f32,
    up_cap: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeCombinePush {
    route_out_addr: u64,
    out_addr: u64,
    tokens: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeadSoftcapPush {
    logits_addr: u64,
    vocab_size: u32,
    vocab_padded: u32,
    t: u32,
    out_mult: f32,
    softcap: f32,
    _pad: u32,
}

// ============================================================================
// 5. GPU Weight Structures (100% Unified-Memory Resident)
// ============================================================================

struct LamqLinear {
    format: LamqFormat,
    m: usize,
    n: usize,
    out_rot: bool,
    row_bytes: usize,
    codes: UnifiedBuffer,
    scales: UnifiedBuffer,
    levels: Option<UnifiedBuffer>,
    signs_in: UnifiedBuffer,
    signs_out: Option<UnifiedBuffer>,
}

struct LamqHeadBucket {
    format: LamqFormat,
    rows: usize,
    row_bytes: usize,
    codes: UnifiedBuffer,
    scales: UnifiedBuffer,
    levels: Option<UnifiedBuffer>,
    signs_in: UnifiedBuffer,
    order: UnifiedBuffer,
}

struct ControllerWeights {
    down: UnifiedBuffer,
    gain: UnifiedBuffer,
    forget: UnifiedBuffer,
}

enum AttnKind {
    Local {
        attn_norm: UnifiedBuffer,
        k_sconv_w: UnifiedBuffer,
        v_sconv_w: UnifiedBuffer,
    },
    Global {
        q_input_norm: UnifiedBuffer,
        k_input_norm: UnifiedBuffer,
        v_input_norm: UnifiedBuffer,
        k_sconv_static: UnifiedBuffer,
        v_sconv_static: UnifiedBuffer,
        k_sconv_weight_proj: UnifiedBuffer,
        v_sconv_weight_proj: UnifiedBuffer,
    },
}

#[derive(Copy, Clone)]
struct HostExpertInfo {
    fmt: nemochonk_amx_m1::RtrFormat,
    codes_ptr: *const u32,
    codes_len: usize,
    scales_ptr: *const u16,
    lut_f16_ptr: *const u16,
    wpr_pad: usize,
}

// SAFETY: pointers inside `HostExpertInfo` point to immutable unified-memory buffers kept alive by `LayerMoe` & `luts_f16`.
unsafe impl Send for HostExpertInfo {}
unsafe impl Sync for HostExpertInfo {}

struct LayerMoe {
    /// Kept alive so BDA pointers inside `gu_descs` / `dn_descs` stay valid!
    _bucket_bufs: Vec<UnifiedBuffer>,
    gu_descs: UnifiedBuffer, // [128] ExpertDesc
    dn_descs: UnifiedBuffer, // [128] ExpertDesc
    gu_host: Vec<Option<HostExpertInfo>>,
    dn_host: Vec<Option<HostExpertInfo>>,
    gu_signs_in: UnifiedBuffer,
    gu_signs_out: UnifiedBuffer,
    dn_signs_in: UnifiedBuffer,
    dn_signs_out: UnifiedBuffer,
    /// Saved first NVFP4 expert info (if any) for `verify_kernels_vs_cpu`!
    sample_nvfp4: Option<(u64, u64, f32, usize, usize)>,
}

struct LayerWeights {
    attn_kind: AttnKind,
    q_proj: LamqLinear,
    k_proj: LamqLinear,
    v_proj: LamqLinear,
    r_proj: LamqLinear,
    gate_proj: LamqLinear,
    o_proj: LamqLinear,
    sink_proj: UnifiedBuffer,
    q_scale: UnifiedBuffer,
    rel_scale: UnifiedBuffer,
    rel_proj: UnifiedBuffer,
    attn_sconv_w: UnifiedBuffer,
    mlp_sconv_w: UnifiedBuffer,
    mlp_norm: UnifiedBuffer,
    gate_w: UnifiedBuffer,
    gate_bias: UnifiedBuffer,
    controllers: Option<[ControllerWeights; 4]>,
    moe: LayerMoe,
}

struct Pipelines {
    copy_vec4: ComputePipeline,
    bf16_gemv: ComputePipeline,
    bf16_gemm8: ComputePipeline,
    lamq_rht: ComputePipeline,
    lamq_rht_p72_f16: ComputePipeline,
    // FMT_FAST = 0 (generic), 1 (rtr2), 2 (rtr4), 3 (rtr3), 4 (rtr2p5), 5 (rtr3p5), all X_IS_F16=1!
    lamq_rtr_gemv_128: [ComputePipeline; 6], // WG_SG=8, SPLIT_K=4 -> 2 tiles/WG = 64 rows/WG
    lamq_rtr_gemv_256: [ComputePipeline; 6], // WG_SG=6, SPLIT_K=1 -> 6 tiles/WG = 192 rows/WG
    lamq_rtr_gemm8: ComputePipeline,
    lamq_rtr_gemm_cm: Option<ComputePipeline>,
    lamq_lm_gemv: ComputePipeline,
    lamq_lm_gemv_f16: ComputePipeline,
    lamq_lm_gemm4: ComputePipeline,
    lamq_lm_gemm_cm: Option<ComputePipeline>,
    lamq_nvfp4_gemv: ComputePipeline,
    lamq_moe_rtr: ComputePipeline,    // WG_SG=8, SPLIT_K=2, X_IS_F16=1, N_TILES_PER_WG=2
    lamq_moe_rtr_p1: ComputePipeline, // WG_SG=8, SPLIT_K=2, X_IS_F16=1, N_TILES_PER_WG=1 (A/B prof)
    lamq_moe_nvfp4: ComputePipeline,
    lamq_moe_tiled: ComputePipeline,
    lamq_moe_tiled_cm: Option<ComputePipeline>,
    lamq_moe_tiled_cm64: Option<ComputePipeline>,
    lamq_moe_nvfp4_tiled_cm: Option<ComputePipeline>,
    lamq_moe_nvfp4_tiled_cm64: Option<ComputePipeline>,
    moe_group: ComputePipeline,
    rmsnorm: ComputePipeline,
    attn_res: ComputePipeline,
    ctrl_norm: ComputePipeline,
    ctrl_mix: ComputePipeline,
    sconv: ComputePipeline,
    sconv_commit: ComputePipeline,
    attn_prep: ComputePipeline,
    rel_proj: ComputePipeline,
    attn: ComputePipeline,
    attn_t4: ComputePipeline,
    moe_route: ComputePipeline,
    moe_mid_fused: ComputePipeline,
    moe_mid_fused_f16: ComputePipeline,
    moe_combine: ComputePipeline,
    head_softcap: ComputePipeline,
    dspark_mix: ComputePipeline,
    dspark_rope_kv: ComputePipeline,
    dspark_attn: ComputePipeline,
    dspark_ops: ComputePipeline,
}

struct DsparkLayer {
    dflare_norm: UnifiedBuffer,
    input_layernorm: UnifiedBuffer,
    post_attention_layernorm: UnifiedBuffer,
    q_norm: UnifiedBuffer,
    k_norm: UnifiedBuffer,
    k_norm_ctx: UnifiedBuffer,
    qkv_proj: UnifiedBuffer,
    kv_proj_ctx: UnifiedBuffer,
    o_proj: UnifiedBuffer,
    gate_up_proj: UnifiedBuffer,
    down_proj: UnifiedBuffer,
}

struct DsparkState {
    intermediate_size: usize,
    markov_rank: usize,
    block_size: usize,
    sliding_window: usize,
    rope_theta: f32,
    rms_norm_eps: f32,
    local_layers: [bool; 3],
    ring_caps: [usize; 3],
    target_layer_ids: [usize; 4],
    fuse_alpha: [[f32; 4]; 4],
    norm: UnifiedBuffer,
    mask_embed: UnifiedBuffer, // [H] FP32
    markov_w1: UnifiedBuffer,  // [vocab, R] BF16
    rnn_proj_w: UnifiedBuffer, // [3*R, 2*R+2*H] BF16
    rnn_proj_b: UnifiedBuffer, // [3*R] BF16
    markov_dflare_norm: UnifiedBuffer,
    fold_weight: UnifiedBuffer, // [unpadded_vocab, R] BF16
    fold_bias: UnifiedBuffer,   // [unpadded_vocab] FP32
    layers: Vec<DsparkLayer>,
    // KV caches (FP16) & scratch
    k_cache: Vec<UnifiedBuffer>,
    v_cache: Vec<UnifiedBuffer>,
    ctx_mixed: UnifiedBuffer,
    ctx_kv: UnifiedBuffer,
    f_rnn_batch: UnifiedBuffer,
    last_f_rnn: UnifiedBuffer,
    blk_x: UnifiedBuffer,
    blk_norm: UnifiedBuffer,
    blk_qkv: UnifiedBuffer,
    blk_q: UnifiedBuffer,
    blk_attn: UnifiedBuffer,
    blk_sub: UnifiedBuffer,
    blk_gu: UnifiedBuffer,
    blk_mid: UnifiedBuffer,
    base_logits: UnifiedBuffer, // [7, vocab_size] FP32
    rnn_state: [UnifiedBuffer; 2],
    rnn_in: UnifiedBuffer,
    rnn_proj: UnifiedBuffer,
    rnn_latent: UnifiedBuffer,
    bias_logits: UnifiedBuffer,
    step_logits: UnifiedBuffer,
}

// ============================================================================
// 6. Helper Upload Functions (Safetensors -> UnifiedBuffer)
// ============================================================================

fn upload_raw(ctx: &Arc<VkContext>, bytes: &[u8]) -> Result<UnifiedBuffer, String> {
    let mut buf = ctx.alloc_buffer(bytes.len().max(16))?;
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    Ok(buf)
}

const RTR_WPR_PAD: usize = 3;

/// Transpose `[M, wpr]` u32 RTR codes into pre-masked, zero-padded Row-Tiled-32
/// `[ceil_div(M, 32), wpr + 3, 32]` u32 for 100% coalesced, branchless software-pipelined loads!
fn upload_rtr_row_tiled_32(
    ctx: &Arc<VkContext>,
    raw_bytes: &[u8],
    m: usize,
    wpr: usize,
    tail_mask: u32,
) -> Result<UnifiedBuffer, String> {
    let n_tiles = m.div_ceil(32);
    let wpr_pad = wpr + RTR_WPR_PAD;
    let total_words = n_tiles * wpr_pad * 32;
    let mut buf = ctx.alloc_buffer((total_words * 4).max(16))?;
    buf.zero();
    let dst: &mut [u32] = bytemuck::cast_slice_mut(&mut buf.as_mut_slice()[..total_words * 4]);
    let src: &[u32] = bytemuck::cast_slice(&raw_bytes[..m * wpr * 4]);
    let last_w = wpr - 1;
    for tile in 0..n_tiles {
        let tile_dst = &mut dst[tile * wpr_pad * 32..(tile + 1) * wpr_pad * 32];
        let m0 = tile * 32;
        let m_cnt = (m - m0).min(32);
        for lane in 0..m_cnt {
            let row = &src[(m0 + lane) * wpr..(m0 + lane + 1) * wpr];
            for (w, &val) in row.iter().enumerate() {
                tile_dst[w * 32 + lane] = if w == last_w { val & tail_mask } else { val };
            }
        }
    }
    Ok(buf)
}

/// Transpose `[count, M, wpr]` u32 RTR experts into pre-masked, zero-padded `[count, ceil_div(M, 32), wpr + 3, 32]` u32.
fn upload_rtr_experts_row_tiled_32(
    ctx: &Arc<VkContext>,
    raw_bytes: &[u8],
    count: usize,
    m: usize,
    wpr: usize,
    tail_mask: u32,
) -> Result<(UnifiedBuffer, usize), String> {
    use rayon::prelude::*;
    let n_tiles = m.div_ceil(32);
    let wpr_pad = wpr + RTR_WPR_PAD;
    let exp_words = n_tiles * wpr_pad * 32;
    let exp_stride_bytes = exp_words * 4;
    let total_words = count * exp_words;
    let mut buf = ctx.alloc_buffer((total_words * 4).max(16))?;
    let dst_all: &mut [u32] = bytemuck::cast_slice_mut(&mut buf.as_mut_slice()[..total_words * 4]);
    let src_all: &[u32] = bytemuck::cast_slice(&raw_bytes[..count * m * wpr * 4]);
    let last_w = wpr - 1;
    dst_all.par_chunks_mut(exp_words).enumerate().for_each(|(e, dst)| {
        let src = &src_all[e * m * wpr..(e + 1) * m * wpr];
        for tile in 0..n_tiles {
            let tile_dst = &mut dst[tile * wpr_pad * 32..(tile + 1) * wpr_pad * 32];
            tile_dst.fill(0);
            let m0 = tile * 32;
            let m_cnt = (m - m0).min(32);
            for lane in 0..m_cnt {
                let row = &src[(m0 + lane) * wpr..(m0 + lane + 1) * wpr];
                for (w, &val) in row.iter().enumerate() {
                    tile_dst[w * 32 + lane] = if w == last_w { val & tail_mask } else { val };
                }
            }
        }
    });
    Ok((buf, exp_stride_bytes))
}

fn upload_bf16_converted(
    ctx: &Arc<VkContext>,
    ckpt: &SafetensorsCheckpoint,
    name: &str,
) -> Result<UnifiedBuffer, String> {
    let (meta, data) = ckpt.tensor(name)?;
    match meta.dtype {
        DType::BF16 => upload_raw(ctx, data),
        DType::F32 => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for &chunk in data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            upload_raw(ctx, &out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(data.len());
            for &chunk in data.as_chunks::<2>().0 {
                let v = f16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            upload_raw(ctx, &out)
        }
        other => Err(format!("tensor {name} unsupported dtype {other:?} for BF16")),
    }
}

fn upload_f32_converted(
    ctx: &Arc<VkContext>,
    ckpt: &SafetensorsCheckpoint,
    name: &str,
) -> Result<UnifiedBuffer, String> {
    let (meta, data) = ckpt.tensor(name)?;
    match meta.dtype {
        DType::F32 => upload_raw(ctx, data),
        DType::BF16 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &chunk in data.as_chunks::<2>().0 {
                let v = bf16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&v.to_le_bytes());
            }
            upload_raw(ctx, &out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &chunk in data.as_chunks::<2>().0 {
                let v = f16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&v.to_le_bytes());
            }
            upload_raw(ctx, &out)
        }
        other => Err(format!("tensor {name} unsupported dtype {other:?} for F32")),
    }
}

fn load_lamq_linear(
    ctx: &Arc<VkContext>,
    ckpt: &SafetensorsCheckpoint,
    linears_meta: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<LamqLinear, String> {
    let lm = linears_meta
        .get(key)
        .ok_or_else(|| format!("missing linear meta {key}"))?;
    let fmt_str = lm["fmt"].as_str().ok_or("missing fmt")?;
    let safe = lm["safe"].as_str().ok_or("missing safe")?;
    let m = lm["m"].as_u64().ok_or("missing m")? as usize;
    let n = lm["n"].as_u64().ok_or("missing n")? as usize;
    let out_rot = lm["out_rot"].as_bool().unwrap_or(true);
    let format = LamqFormat::from_name(fmt_str)?;
    let pref = format!("lin_{safe}");

    let (_, codes_bytes) = ckpt.tensor(&format!("{pref}_codes"))?;
    let row_bytes = codes_bytes.len() / m;
    let codes = if let Some(spec) = format.rtr_spec() {
        upload_rtr_row_tiled_32(ctx, codes_bytes, m, spec.wpr(n), spec.tail_mask(n))?
    } else {
        upload_raw(ctx, codes_bytes)?
    };
    let (_, scales_bytes) = ckpt.tensor(&format!("{pref}_scales"))?;
    let scales = upload_raw(ctx, scales_bytes)?;
    let levels = if format.lm_bits().is_some() {
        Some(upload_f32_converted(ctx, ckpt, &format!("{pref}_levels"))?)
    } else {
        None
    };
    let (_, sin_bytes) = ckpt.tensor(&format!("{pref}_signs_in"))?;
    let signs_in = upload_raw(ctx, sin_bytes)?;
    let signs_out = if out_rot {
        let (_, sout_bytes) = ckpt.tensor(&format!("{pref}_signs_out"))?;
        Some(upload_raw(ctx, sout_bytes)?)
    } else {
        None
    };
    Ok(LamqLinear {
        format,
        m,
        n,
        out_rot,
        row_bytes,
        codes,
        scales,
        levels,
        signs_in,
        signs_out,
    })
}

// ============================================================================
// 7. Complete M1 Pro Borealis Inkling-2-Mini-LAMQ Engine
// ============================================================================

pub struct GenerateStats {
    pub tokens: Vec<u32>,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

pub struct Inkling2LamqEngine {
    pub ctx: Arc<VkContext>,
    pub cfg: Inkling2Config,
    pub tokenizer: Inkling2Tokenizer,
    schedule: Vec<VirtualVisit>,
    host_embed: LamqHostEmbed,
    pipes: Pipelines,
    runner: CmdRunner,
    amx: nemochonk_amx_m1::AmxExecutor,
    pub use_amx_prefill: bool,

    // Global weights
    luts_f16: HashMap<LamqFormat, UnifiedBuffer>,
    luts_cpu_f32: HashMap<LamqFormat, Vec<f32>>,
    paley_12: UnifiedBuffer,
    paley_12_t: UnifiedBuffer,
    paley_72: UnifiedBuffer,
    paley_72_t: UnifiedBuffer,
    paley_72_f16: UnifiedBuffer,
    paley_72_t_f16: UnifiedBuffer,
    embed_norm: UnifiedBuffer,
    final_norm: UnifiedBuffer,
    attn_res_attn_q: Vec<UnifiedBuffer>,
    attn_res_mlp_q: Vec<UnifiedBuffer>,
    attn_res_out_q: UnifiedBuffer,
    loop_msg_q: Vec<UnifiedBuffer>,
    head_buckets: Vec<LamqHeadBucket>,
    layers: Vec<LayerWeights>,

    // Persistent KV + SConv state
    max_ctx: usize,
    pos: usize,
    local_k: Vec<UnifiedBuffer>,
    local_v: Vec<UnifiedBuffer>,
    global_k: Vec<UnifiedBuffer>,
    global_v: Vec<UnifiedBuffer>,
    sconv_state: [UnifiedBuffer; 2],
    sconv_cur: usize,
    sconv_raw_verify: UnifiedBuffer,
    taps: UnifiedBuffer,
    dspark: Option<DsparkState>,

    // Scratch buffers (FP32, sized for MAX_BATCH = 64)
    embed_in: UnifiedBuffer,
    partial: UnifiedBuffer,
    blocks: [UnifiedBuffer; 5],
    prelude_block0: UnifiedBuffer,
    prelude_partial: UnifiedBuffer,
    msg_bank: [UnifiedBuffer; 2],
    streams_f32: UnifiedBuffer,   // [3, MAX_BATCH, H]
    messages_f32: UnifiedBuffer,  // [4, MAX_BATCH, H]
    ctrl_norm: UnifiedBuffer,     // [3, MAX_BATCH, 2*H]
    ctrl_hidden: UnifiedBuffer,   // [MAX_BATCH, 64]
    ctrl_out: UnifiedBuffer,      // [3, MAX_BATCH, H]
    x_norm: UnifiedBuffer,        // [3, MAX_BATCH, H]
    rht_in_buf: UnifiedBuffer,    // [MAX_BATCH * 8, 3072]
    lin_u_buf: UnifiedBuffer,     // [MAX_BATCH, 3072]
    q_buf: UnifiedBuffer,         // [MAX_BATCH, 3072]
    r_buf: UnifiedBuffer,         // [MAX_BATCH, 384]
    gate_buf: UnifiedBuffer,      // [MAX_BATCH, 3072]
    sink_buf: UnifiedBuffer,      // [MAX_BATCH, 24]
    k_proj_buf: UnifiedBuffer,    // [MAX_BATCH, 1024]
    v_proj_buf: UnifiedBuffer,    // [MAX_BATCH, 1024]
    k_dyn_buf: UnifiedBuffer,     // [MAX_BATCH, 32]
    v_dyn_buf: UnifiedBuffer,     // [MAX_BATCH, 32]
    k_conv_buf: UnifiedBuffer,    // [MAX_BATCH, 1024]
    v_conv_buf: UnifiedBuffer,    // [MAX_BATCH, 1024]
    q_prep: UnifiedBuffer,        // [MAX_BATCH, 3072]
    r_prep: UnifiedBuffer,        // [MAX_BATCH, 384]
    rel_logits: UnifiedBuffer,    // [MAX_BATCH, 24 * 1024]
    attn_out: UnifiedBuffer,      // [MAX_BATCH, 3072]
    attn_proj: UnifiedBuffer,     // [MAX_BATCH, H]
    attn_conv: UnifiedBuffer,     // [MAX_BATCH, H]
    router_logits: UnifiedBuffer, // [MAX_BATCH, 128]
    expert_ids: UnifiedBuffer,    // [MAX_BATCH, 8] i32
    expert_weights: UnifiedBuffer,// [MAX_BATCH, 8] f32
    moe_tiles: UnifiedBuffer,     // [192] MoeTile (48 B each)
    moe_u: UnifiedBuffer,         // [MAX_BATCH * 8, 2304]
    w13_out: UnifiedBuffer,       // [MAX_BATCH * 8, 2304]
    mid_buf: UnifiedBuffer,       // [MAX_BATCH * 8, 1152]
    w2_out: UnifiedBuffer,        // [MAX_BATCH * 8, 2304]
    mlp_raw: UnifiedBuffer,       // [MAX_BATCH, H]
    logits_f32: UnifiedBuffer,    // [MAX_BATCH, vocab_size]
}

#[allow(clippy::too_many_arguments)]
fn amx_run_lamq_linear(
    amx: &nemochonk_amx_m1::AmxExecutor,
    luts_f16: &HashMap<LamqFormat, UnifiedBuffer>,
    lin: &LamqLinear,
    x_f32: &[f32],
    out_f32: &mut [f32],
    ldc: usize,
    rows: usize,
    n_start: usize,
    n_len: usize,
) {
    let scales_all: &[u16] = bytemuck::cast_slice(lin.scales.as_slice());
    let scales = &scales_all[n_start..n_start + n_len];
    if let (Some(spec), Some(amx_fmt)) = (lin.format.rtr_spec(), lin.format.to_amx_rtr()) {
        debug_assert!(n_start.is_multiple_of(32));
        let codes_u32: &[u32] = bytemuck::cast_slice(lin.codes.as_slice());
        let lut_f16: &[u16] = bytemuck::cast_slice(luts_f16[&lin.format].as_slice());
        let wpr_pad = spec.wpr(lin.n) + RTR_WPR_PAD;
        nemochonk_amx_m1::lamq_rtr_tiled32_gemm_f32_to_f32_strided(
            amx,
            amx_fmt,
            x_f32,
            lin.n,
            codes_u32,
            wpr_pad,
            n_start / 32,
            scales,
            lut_f16,
            out_f32,
            ldc,
            rows,
            n_len,
            lin.n,
        );
    } else if let Some(bits) = lin.format.lm_bits() {
        let codes_u32: &[u32] = bytemuck::cast_slice(lin.codes.as_slice());
        let levels_f32: &[f32] = bytemuck::cast_slice(lin.levels.as_ref().unwrap().as_slice());
        nemochonk_amx_m1::lamq_lm_gemm_f32_to_f32_strided(
            amx,
            bits,
            x_f32,
            lin.n,
            codes_u32,
            n_start,
            scales,
            levels_f32,
            out_f32,
            ldc,
            rows,
            n_len,
            lin.n,
        );
    }
}

impl Inkling2LamqEngine {
    pub fn load(ctx: Arc<VkContext>, model_dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let dir = model_dir.as_ref();
        let cfg = Inkling2Config::load(dir)?;
        let schedule = cfg.schedule();
        let tokenizer = Inkling2Tokenizer::load(dir.join("tokenizer.json"), cfg.vocab_size)?;

        let manifest: Value = serde_json::from_str(
            &fs::read_to_string(dir.join("manifest.json"))
                .map_err(|e| format!("read manifest.json: {e}"))?,
        )
        .map_err(|e| format!("parse manifest.json: {e}"))?;
        if manifest["format"].as_str() != Some("inkling2-packed-v1") {
            return Err(format!("unexpected LAMQ manifest format: {:?}", manifest["format"]));
        }
        let mut fmt_ids: HashMap<String, i16> = HashMap::new();
        if let Some(obj) = manifest["fmt_ids"].as_object() {
            for (k, v) in obj {
                if let Some(id) = v.as_i64() {
                    fmt_ids.insert(k.clone(), id as i16);
                }
            }
        }

        // 1. Compile all Vulkan 1.4 pipelines
        let pipes = Pipelines {
            copy_vec4: ctx.create_pipeline(shaders::COPY_VEC4_SPV, &[])?,
            bf16_gemv: ctx.create_pipeline(shaders::BF16_GEMV_SPV, &[(0, 1)])?,
            bf16_gemm8: ctx.create_pipeline(shaders::BF16_GEMV_SPV, &[(0, 8)])?,
            lamq_rht: ctx.create_pipeline(shaders::LAMQ_RHT_SPV, &[])?,
            lamq_rht_p72_f16: ctx.create_pipeline(shaders::LAMQ_RHT_P72_F16_SPV, &[])?,
            lamq_rtr_gemv_128: [
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 8), (2, 4), (3, 0), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 8), (2, 4), (3, 1), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 8), (2, 4), (3, 2), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 8), (2, 4), (3, 3), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 8), (2, 4), (3, 4), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 8), (2, 4), (3, 5), (4, 1)])?,
            ],
            lamq_rtr_gemv_256: [
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 6), (2, 1), (3, 0), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 6), (2, 1), (3, 1), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 6), (2, 1), (3, 2), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 6), (2, 1), (3, 3), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 6), (2, 1), (3, 4), (4, 1)])?,
                ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 1), (1, 6), (2, 1), (3, 5), (4, 1)])?,
            ],
            lamq_rtr_gemm8: ctx.create_pipeline(shaders::LAMQ_RTR_GEMV_SPV, &[(0, 8), (1, 8), (2, 1), (3, 0), (4, 0)])?,
            lamq_rtr_gemm_cm: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::LAMQ_RTR_GEMM_CM_SPV, &[(0, 1)])?)
            } else {
                None
            },
            lamq_lm_gemv: ctx.create_pipeline(shaders::LAMQ_LM_GEMV_SPV, &[(0, 1), (1, 0)])?,
            lamq_lm_gemv_f16: ctx.create_pipeline(shaders::LAMQ_LM_GEMV_SPV, &[(0, 1), (1, 1)])?,
            lamq_lm_gemm4: ctx.create_pipeline(shaders::LAMQ_LM_GEMV_SPV, &[(0, 4), (1, 0)])?,
            lamq_lm_gemm_cm: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::LAMQ_LM_GEMM_CM_SPV, &[(0, 1)])?)
            } else {
                None
            },
            lamq_nvfp4_gemv: ctx.create_pipeline(shaders::LAMQ_NVFP4_GEMV_SPV, &[])?,
            lamq_moe_rtr: ctx.create_pipeline(shaders::LAMQ_MOE_GEMV_SPV, &[(0, 8), (1, 4), (2, 1), (3, 1)])?,
            lamq_moe_rtr_p1: ctx.create_pipeline(shaders::LAMQ_MOE_GEMV_SPV, &[(0, 8), (1, 2), (2, 1), (3, 1)])?,
            lamq_moe_nvfp4: ctx.create_pipeline(shaders::LAMQ_MOE_NVFP4_SPV, &[])?,
            lamq_moe_tiled: ctx.create_pipeline(shaders::LAMQ_MOE_TILED_SPV, &[(0, 1)])?,
            lamq_moe_tiled_cm: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::LAMQ_MOE_TILED_CM_SPV, &[(0, 0), (1, 1)])?)
            } else {
                None
            },
            lamq_moe_tiled_cm64: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::LAMQ_MOE_TILED_CM_SPV, &[(0, 1), (1, 1)])?)
            } else {
                None
            },
            lamq_moe_nvfp4_tiled_cm: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::LAMQ_MOE_NVFP4_TILED_CM_SPV, &[(0, 0)])?)
            } else {
                None
            },
            lamq_moe_nvfp4_tiled_cm64: if ctx.caps.has_coopmat {
                Some(ctx.create_pipeline(shaders::LAMQ_MOE_NVFP4_TILED_CM_SPV, &[(0, 1)])?)
            } else {
                None
            },
            moe_group: ctx.create_pipeline(shaders::INKLING2_MOE_GROUP_SPV, &[])?,
            rmsnorm: ctx.create_pipeline(shaders::INKLING2_RMSNORM_SPV, &[])?,
            attn_res: ctx.create_pipeline(shaders::INKLING2_ATTN_RES_SPV, &[])?,
            ctrl_norm: ctx.create_pipeline(shaders::INKLING2_CTRL_NORM_SPV, &[])?,
            ctrl_mix: ctx.create_pipeline(shaders::INKLING2_CTRL_MIX_SPV, &[])?,
            sconv: ctx.create_pipeline(shaders::INKLING2_SCONV_SPV, &[])?,
            sconv_commit: ctx.create_pipeline(shaders::INKLING2_SCONV_COMMIT_SPV, &[])?,
            attn_prep: ctx.create_pipeline(shaders::INKLING2_ATTN_PREP_SPV, &[])?,
            rel_proj: ctx.create_pipeline(shaders::INKLING2_REL_PROJ_SPV, &[])?,
            attn: ctx.create_pipeline(shaders::INKLING2_ATTN_SPV, &[(0, 1)])?,
            attn_t4: ctx.create_pipeline(shaders::INKLING2_ATTN_SPV, &[(0, 4)])?,
            moe_route: ctx.create_pipeline(shaders::INKLING2_MOE_ROUTE_SPV, &[])?,
            moe_mid_fused: ctx.create_pipeline(shaders::INKLING2_MOE_MID_FUSED_SPV, &[(0, 0)])?,
            moe_mid_fused_f16: ctx.create_pipeline(shaders::INKLING2_MOE_MID_FUSED_SPV, &[(0, 1)])?,
            moe_combine: ctx.create_pipeline(shaders::INKLING2_MOE_COMBINE_SPV, &[])?,
            head_softcap: ctx.create_pipeline(shaders::HEAD_SOFTCAP_SPV, &[])?,
            dspark_mix: ctx.create_pipeline(shaders::DSPARK_MIX_RMSNORM_SPV, &[])?,
            dspark_rope_kv: ctx.create_pipeline(shaders::DSPARK_ROPE_KV_STORE_SPV, &[])?,
            dspark_attn: ctx.create_pipeline(shaders::DSPARK_NONCAUSAL_ATTN_SPV, &[])?,
            dspark_ops: ctx.create_pipeline(shaders::DSPARK_OPS_SPV, &[])?,
        };
        let runner = ctx.new_cmd_runner()?;

        // 2. Host-RAM embed decoder
        let host_embed = LamqHostEmbed::load(dir, cfg.hidden_size, cfg.vocab_size)?;

        // 3. Shared FP16 LUTs & Paley matrices
        let luts_ckpt = SafetensorsCheckpoint::open_file(dir.join("luts.safetensors"))?;
        let mut luts_f16 = HashMap::new();
        let mut luts_cpu_f32 = HashMap::new();
        for name in [
            "rtr1", "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4",
            "rtr5",
        ] {
            if let Ok((_, data)) = luts_ckpt.tensor(name) {
                let fmt = LamqFormat::from_name(name)?;
                luts_f16.insert(fmt, upload_raw(&ctx, data)?);
                luts_cpu_f32.insert(
                    fmt,
                    read_u16_vec(data).into_iter().map(|u| f16::from_bits(u).to_f32()).collect(),
                );
            }
        }
        let p12 = paley_matrix_i8(12)?;
        let p72 = paley_matrix_i8(72)?;
        let transpose_i8 = |m: &[i8], b: usize| -> Vec<i8> {
            let mut t = vec![0i8; b * b];
            for r in 0..b {
                for c in 0..b {
                    t[c * b + r] = m[r * b + c];
                }
            }
            t
        };
        let p12_t = transpose_i8(&p12, 12);
        let p72_t = transpose_i8(&p72, 72);
        let to_f32 = |m: &[i8]| -> Vec<f32> { m.iter().map(|&v| v as f32).collect() };
        let to_f16 = |m: &[i8]| -> Vec<u16> { m.iter().map(|&v| f16::from_f32(v as f32).to_bits()).collect() };
        let paley_12 = upload_raw(&ctx, bytemuck::cast_slice(&to_f32(&p12)))?;
        let paley_12_t = upload_raw(&ctx, bytemuck::cast_slice(&to_f32(&p12_t)))?;
        let paley_72 = upload_raw(&ctx, bytemuck::cast_slice(&to_f32(&p72)))?;
        let paley_72_t = upload_raw(&ctx, bytemuck::cast_slice(&to_f32(&p72_t)))?;
        let paley_72_f16 = upload_raw(&ctx, bytemuck::cast_slice(&to_f16(&p72)))?;
        let paley_72_t_f16 = upload_raw(&ctx, bytemuck::cast_slice(&to_f16(&p72_t)))?;

        // 4. Bucketed LM head (`head_packed.safetensors`)
        let head_meta: Value = serde_json::from_str(
            &fs::read_to_string(dir.join("head_meta.json"))
                .map_err(|e| format!("read head_meta.json: {e}"))?,
        )
        .map_err(|e| format!("parse head_meta.json: {e}"))?;
        let head_ckpt = SafetensorsCheckpoint::open_file(dir.join("head_packed.safetensors"))?;
        let (_, head_order_all) = head_ckpt.tensor("order")?;
        let mut head_buckets = Vec::new();
        let mut row_off = 0usize;
        for b in head_meta.as_array().ok_or("head_meta not array")? {
            let kb = b["kb"].as_u64().ok_or("missing kb")? as usize;
            let opt = b["opt"].as_str().ok_or("missing opt")?;
            let rows = b["rows"].as_u64().ok_or("missing rows")? as usize;
            let format = LamqFormat::from_name(opt)?;
            let pref = format!("b{kb}");
            let (_, codes_bytes) = head_ckpt.tensor(&format!("{pref}_codes"))?;
            let row_bytes = codes_bytes.len() / rows;
            let codes = if let Some(spec) = format.rtr_spec() {
                upload_rtr_row_tiled_32(
                    &ctx,
                    codes_bytes,
                    rows,
                    spec.wpr(cfg.hidden_size),
                    spec.tail_mask(cfg.hidden_size),
                )?
            } else {
                upload_raw(&ctx, codes_bytes)?
            };
            let (_, scales_bytes) = head_ckpt.tensor(&format!("{pref}_scales"))?;
            let scales = upload_raw(&ctx, scales_bytes)?;
            let levels = if format.lm_bits().is_some() {
                Some(upload_f32_converted(&ctx, &head_ckpt, &format!("{pref}_levels"))?)
            } else {
                None
            };
            let (_, sin_bytes) = head_ckpt.tensor(&format!("{pref}_signs_in"))?;
            let signs_in = upload_raw(&ctx, sin_bytes)?;
            let order = upload_raw(&ctx, &head_order_all[row_off * 4..(row_off + rows) * 4])?;
            row_off += rows;
            head_buckets.push(LamqHeadBucket {
                format,
                rows,
                row_bytes,
                codes,
                scales,
                levels,
                signs_in,
                order,
            });
        }

        // 5. Steering weights (`steering.safetensors`)
        let steer = SafetensorsCheckpoint::open_file(dir.join("steering.safetensors"))?;
        let embed_norm = upload_bf16_converted(&ctx, &steer, "model.embed_tokens.embed_norm.weight")?;
        let final_norm = upload_bf16_converted(&ctx, &steer, "model.norm.weight")?;
        let attn_res_out_q = upload_f32_converted(&ctx, &steer, "model.final_input.query")?;
        let mut attn_res_attn_q = Vec::with_capacity(cfg.num_hidden_layers - 1);
        for l in 1..cfg.num_hidden_layers {
            attn_res_attn_q.push(upload_f32_converted(
                &ctx,
                &steer,
                &format!("model.layers.{l}.attention_input.query"),
            )?);
        }
        let mut attn_res_mlp_q = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            attn_res_mlp_q.push(upload_f32_converted(
                &ctx,
                &steer,
                &format!("model.layers.{l}.mlp_input.query"),
            )?);
        }
        let core_len = cfg.core_end - cfg.core_start;
        let (_, mq_bytes) = steer.tensor("model.message_input.query")?;
        let per_core_bytes = 4 * cfg.hidden_size * 4;
        let mut loop_msg_q = Vec::with_capacity(core_len);
        for k in 0..core_len {
            loop_msg_q.push(upload_raw(&ctx, &mq_bytes[k * per_core_bytes..(k + 1) * per_core_bytes])?);
        }

        // 6. All 24 packed layers 100% resident in unified memory + 128-entry GPU ExpertDesc tables!
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut total_gpu_bytes = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let lmeta: Value = serde_json::from_str(
                &fs::read_to_string(dir.join(format!("layer_{l:02}_meta.json")))
                    .map_err(|e| format!("read layer_{l:02}_meta.json: {e}"))?,
            )
            .map_err(|e| format!("parse layer_{l:02}_meta.json: {e}"))?;
            let lckpt = SafetensorsCheckpoint::open_file(dir.join(format!("layer_{l:02}_packed.safetensors")))?;
            let lin_map = lmeta["linears"].as_object().ok_or("missing linears")?;
            let p = format!("model.layers.{l}");

            let attn_kind = if cfg.is_local(l) {
                AttnKind::Local {
                    attn_norm: upload_bf16_converted(&ctx, &steer, &format!("{p}.input_layernorm.weight"))?,
                    k_sconv_w: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.k_proj.sconv.conv1d.weight"))?,
                    v_sconv_w: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.v_proj.sconv.conv1d.weight"))?,
                }
            } else {
                AttnKind::Global {
                    q_input_norm: upload_bf16_converted(&ctx, &steer, &format!("{p}.q_input_layernorm.weight"))?,
                    k_input_norm: upload_bf16_converted(&ctx, &steer, &format!("{p}.k_input_layernorm.weight"))?,
                    v_input_norm: upload_bf16_converted(&ctx, &steer, &format!("{p}.v_input_layernorm.weight"))?,
                    k_sconv_static: upload_f32_converted(&ctx, &steer, &format!("{p}.self_attn.k_proj.sconv.static_weight"))?,
                    v_sconv_static: upload_f32_converted(&ctx, &steer, &format!("{p}.self_attn.v_proj.sconv.static_weight"))?,
                    k_sconv_weight_proj: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.k_proj.sconv.weight_proj.weight"))?,
                    v_sconv_weight_proj: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.v_proj.sconv.weight_proj.weight"))?,
                }
            };

            let q_proj = load_lamq_linear(&ctx, &lckpt, lin_map, "self_attn.q_proj.linear")?;
            let k_proj = load_lamq_linear(&ctx, &lckpt, lin_map, "self_attn.k_proj.linear")?;
            let v_proj = load_lamq_linear(&ctx, &lckpt, lin_map, "self_attn.v_proj.linear")?;
            let r_proj = load_lamq_linear(&ctx, &lckpt, lin_map, "self_attn.relative_position_bias.linear")?;
            let gate_proj = load_lamq_linear(&ctx, &lckpt, lin_map, "self_attn.o_proj.gate_proj")?;
            let o_proj = load_lamq_linear(&ctx, &lckpt, lin_map, "self_attn.o_proj.linear")?;
            let sink_proj = upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.sink_proj.weight"))?;

            let controllers = if cfg.is_core(l) {
                let upload_bf16_transposed = |name: &str, rows: usize, cols: usize| -> Result<UnifiedBuffer, String> {
                    let (meta, data) = steer.tensor(name)?;
                    let mut src_u16 = Vec::with_capacity(rows * cols);
                    match meta.dtype {
                        DType::BF16 => {
                            for &c in data.as_chunks::<2>().0 {
                                src_u16.push(u16::from_le_bytes(c));
                            }
                        }
                        DType::F32 => {
                            for &c in data.as_chunks::<4>().0 {
                                src_u16.push(bf16::from_f32(f32::from_le_bytes(c)).to_bits());
                            }
                        }
                        other => return Err(format!("tensor {name} unsupported dtype {other:?} for BF16 transpose")),
                    }
                    let mut dst_u16 = vec![0u16; rows * cols];
                    for r in 0..rows {
                        for c in 0..cols {
                            dst_u16[c * rows + r] = src_u16[r * cols + c];
                        }
                    }
                    upload_raw(&ctx, bytemuck::cast_slice(&dst_u16))
                };
                let load_c = |cname: &str| -> Result<ControllerWeights, String> {
                    Ok(ControllerWeights {
                        down: upload_bf16_converted(&ctx, &steer, &format!("{p}.{cname}.down_proj.weight"))?,
                        gain: upload_bf16_transposed(
                            &format!("{p}.{cname}.message_gate_proj.weight"),
                            cfg.hidden_size,
                            cfg.gate_rank,
                        )?,
                        forget: upload_bf16_transposed(
                            &format!("{p}.{cname}.forget_gate_proj.weight"),
                            cfg.hidden_size,
                            cfg.gate_rank,
                        )?,
                    })
                };
                Some([
                    load_c("q_message_gate")?,
                    load_c("k_message_gate")?,
                    load_c("v_message_gate")?,
                    load_c("mlp_message_gate")?,
                ])
            } else {
                None
            };

            // Build GPU-resident 128-entry ExpertDesc tables for `gu` and `dn`!
            let mut bucket_bufs = Vec::new();
            let mut sample_nvfp4 = None;
            let mut build_side = |side: &str, m_out: usize, n_in: usize| -> Result<(UnifiedBuffer, Vec<Option<HostExpertInfo>>), String> {
                let (_, map_bytes) = lckpt.tensor(&format!("{side}_map"))?;
                let map_pairs = read_i16_pairs(map_bytes);
                let side_meta = lmeta["experts"][side]
                    .as_object()
                    .ok_or_else(|| format!("layer {l} missing experts.{side}"))?;

                struct BucketAddr {
                    fmt: LamqFormat,
                    codes_base: u64,
                    scales_base: u64,
                    codes_host: *const u8,
                    scales_host: *const u8,
                    codes_stride: usize,
                    scales_stride: usize,
                    outer: Vec<f32>,
                }
                let mut by_fid: BTreeMap<i16, BucketAddr> = BTreeMap::new();
                for (fmt_name, cnt_v) in side_meta {
                    let cnt = cnt_v.as_u64().unwrap_or(0) as usize;
                    if cnt == 0 {
                        continue;
                    }
                    let fid = *fmt_ids
                        .get(fmt_name)
                        .ok_or_else(|| format!("missing fmt_id for {fmt_name}"))?;
                    let fmt = LamqFormat::from_name(fmt_name)?;
                    let (_, cb) = lckpt.tensor(&format!("{side}_{fmt_name}_codes"))?;
                    let (_, sb) = lckpt.tensor(&format!("{side}_{fmt_name}_scales"))?;
                    total_gpu_bytes += cb.len() + sb.len();
                    let (cbuf, codes_stride) = if let Some(spec) = fmt.rtr_spec() {
                        upload_rtr_experts_row_tiled_32(
                            &ctx,
                            cb,
                            cnt,
                            m_out,
                            spec.wpr(n_in),
                            spec.tail_mask(n_in),
                        )?
                    } else {
                        (upload_raw(&ctx, cb)?, cb.len() / cnt)
                    };
                    let sbuf = upload_raw(&ctx, sb)?;
                    let c_addr = cbuf.addr();
                    let s_addr = sbuf.addr();
                    let c_host = cbuf.as_slice().as_ptr();
                    let s_host = sbuf.as_slice().as_ptr();
                    let outer = if fmt == LamqFormat::Nvfp4 {
                        let (_, ob) = lckpt.tensor(&format!("{side}_{fmt_name}_outer"))?;
                        read_f32_vec(ob)
                    } else {
                        Vec::new()
                    };
                    if fmt == LamqFormat::Nvfp4 && sample_nvfp4.is_none() && !outer.is_empty() {
                        sample_nvfp4 = Some((c_addr, s_addr, outer[0], m_out, n_in));
                    }
                    bucket_bufs.push(cbuf);
                    bucket_bufs.push(sbuf);
                    by_fid.insert(
                        fid,
                        BucketAddr {
                            fmt,
                            codes_base: c_addr,
                            scales_base: s_addr,
                            codes_host: c_host,
                            scales_host: s_host,
                            codes_stride,
                            scales_stride: sb.len() / cnt,
                            outer,
                        },
                    );
                }

                let mut descs = Vec::with_capacity(cfg.num_routed_experts);
                let mut host_infos = Vec::with_capacity(cfg.num_routed_experts);
                for &(fid, loc) in &map_pairs {
                    let b = by_fid
                        .get(&fid)
                        .ok_or_else(|| format!("layer {l} {side} missing fid {fid}"))?;
                    let codes_addr = b.codes_base + (loc * b.codes_stride) as u64;
                    let scales_addr = b.scales_base + (loc * b.scales_stride) as u64;
                    let desc = if b.fmt == LamqFormat::Nvfp4 {
                        host_infos.push(None);
                        ExpertDesc {
                            codes_addr,
                            scales_addr,
                            lut_addr: 0,
                            wpr: (n_in / 2) as u32,
                            period_len: 0,
                            tail_mask: 0,
                            pack4: 0,
                            outer_scale: b.outer[loc],
                            _pad: 0,
                        }
                    } else {
                        let spec = b.fmt.rtr_spec().ok_or("unsupported expert fmt")?;
                        let wpr_pad = spec.wpr(n_in) + RTR_WPR_PAD;
                        let amx_fmt = b.fmt.to_amx_rtr().ok_or("missing amx rtr fmt")?;
                        host_infos.push(Some(HostExpertInfo {
                            fmt: amx_fmt,
                            codes_ptr: unsafe { b.codes_host.add(loc * b.codes_stride) as *const u32 },
                            codes_len: b.codes_stride / 4,
                            scales_ptr: unsafe { b.scales_host.add(loc * b.scales_stride) as *const u16 },
                            lut_f16_ptr: luts_f16[&b.fmt].as_slice().as_ptr() as *const u16,
                            wpr_pad,
                        }));
                        ExpertDesc {
                            codes_addr,
                            scales_addr,
                            lut_addr: luts_f16[&b.fmt].addr(),
                            wpr: wpr_pad as u32,
                            period_len: spec.period_len as u32,
                            tail_mask: spec.tail_mask(n_in),
                            pack4: spec.pack4(),
                            outer_scale: 1.0,
                            _pad: 0,
                        }
                    };
                    descs.push(desc);
                }
                Ok((upload_raw(&ctx, bytemuck::cast_slice(&descs))?, host_infos))
            };

            let (gu_descs, gu_host) = build_side("gu", 2 * cfg.intermediate_size, cfg.hidden_size)?;
            let (dn_descs, dn_host) = build_side("dn", cfg.hidden_size, cfg.intermediate_size)?;
            let gu_signs_in = upload_raw(&ctx, lckpt.tensor("gu_signs_in")?.1)?;
            let gu_signs_out = upload_raw(&ctx, lckpt.tensor("gu_signs_out")?.1)?;
            let dn_signs_in = upload_raw(&ctx, lckpt.tensor("dn_signs_in")?.1)?;
            let dn_signs_out = upload_raw(&ctx, lckpt.tensor("dn_signs_out")?.1)?;

            layers.push(LayerWeights {
                attn_kind,
                q_proj,
                k_proj,
                v_proj,
                r_proj,
                gate_proj,
                o_proj,
                sink_proj,
                q_scale: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.q_proj.norm.scale"))?,
                rel_scale: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.relative_position_bias.norm.scale"))?,
                rel_proj: upload_bf16_converted(&ctx, &steer, &format!("{p}.self_attn.relative_position_bias.proj"))?,
                attn_sconv_w: upload_bf16_converted(&ctx, &steer, &format!("{p}.post_attention_convolution.conv1d.weight"))?,
                mlp_sconv_w: upload_bf16_converted(&ctx, &steer, &format!("{p}.post_mlp_convolution.conv1d.weight"))?,
                mlp_norm: upload_bf16_converted(&ctx, &steer, &format!("{p}.post_attention_layernorm.weight"))?,
                gate_w: upload_bf16_converted(&ctx, &steer, &format!("{p}.mlp.gate.weight"))?,
                gate_bias: upload_f32_converted(&ctx, &steer, &format!("{p}.mlp.gate.e_score_correction_bias"))?,
                controllers,
                moe: LayerMoe {
                    _bucket_bufs: bucket_bufs,
                    gu_descs,
                    dn_descs,
                    gu_host,
                    dn_host,
                    gu_signs_in,
                    gu_signs_out,
                    dn_signs_in,
                    dn_signs_out,
                    sample_nvfp4,
                },
            });
        }

        // 7. Allocate KV caches (FP16) and SConv states (double-buffered FP32)
        let n_local = schedule.iter().filter(|v| v.is_local).count();
        let n_global = schedule.iter().filter(|v| !v.is_local).count();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let local_bytes = SWA_RING_CAP * kv_dim * 2;
        let global_bytes = max_ctx * kv_dim * 2;
        let mut local_k = Vec::with_capacity(n_local);
        let mut local_v = Vec::with_capacity(n_local);
        for _ in 0..n_local {
            let mut k = ctx.alloc_buffer(local_bytes)?;
            let mut v = ctx.alloc_buffer(local_bytes)?;
            k.zero();
            v.zero();
            local_k.push(k);
            local_v.push(v);
        }
        let mut global_k = Vec::with_capacity(n_global);
        let mut global_v = Vec::with_capacity(n_global);
        for _ in 0..n_global {
            let mut k = ctx.alloc_buffer(global_bytes)?;
            let mut v = ctx.alloc_buffer(global_bytes)?;
            k.zero();
            v.zero();
            global_k.push(k);
            global_v.push(v);
        }

        let sconv_total_bytes = schedule.len() * 3 * cfg.sconv_stride() * 4;
        let mut sc0 = ctx.alloc_buffer(sconv_total_bytes)?;
        let mut sc1 = ctx.alloc_buffer(sconv_total_bytes)?;
        sc0.zero();
        sc1.zero();

        // 8. Scratch buffers
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let r_dim = cfg.num_attention_heads * cfg.d_rel;
        let mh4 = MAX_BATCH * h * 4;

        let blocks = [
            ctx.alloc_buffer(mh4)?,
            ctx.alloc_buffer(mh4)?,
            ctx.alloc_buffer(mh4)?,
            ctx.alloc_buffer(mh4)?,
            ctx.alloc_buffer(mh4)?,
        ];
        let msg_bank = [ctx.alloc_buffer(mh4)?, ctx.alloc_buffer(mh4)?];

        println!(
            "[inkling2-lamq] Loaded 24 packed layers ({} visits, {:.2} GiB MoE+dense GPU) in {:.2}s (max_ctx={max_ctx})",
            schedule.len(),
            total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        let sconv_raw_verify = ctx.alloc_buffer(schedule.len() * 8 * cfg.sconv_stride() * 4)?;
        let taps = ctx.alloc_buffer(4 * MAX_BATCH * cfg.hidden_size * 4)?;
        let v_pad = cfg.vocab_size;

        let amx = nemochonk_amx_m1::AmxExecutor::new_p_clusters();
        let use_amx_prefill = nemochonk_amx_m1::is_amx_available();

        let mut engine = Self {
            ctx: ctx.clone(),
            cfg,
            tokenizer,
            schedule,
            host_embed,
            pipes,
            runner,
            amx,
            use_amx_prefill,
            luts_f16,
            luts_cpu_f32,
            paley_12,
            paley_12_t,
            paley_72,
            paley_72_t,
            paley_72_f16,
            paley_72_t_f16,
            embed_norm,
            final_norm,
            attn_res_attn_q,
            attn_res_mlp_q,
            attn_res_out_q,
            loop_msg_q,
            head_buckets,
            layers,
            max_ctx,
            pos: 0,
            local_k,
            local_v,
            global_k,
            global_v,
            sconv_state: [sc0, sc1],
            sconv_cur: 0,
            sconv_raw_verify,
            taps,
            dspark: None,
            embed_in: ctx.alloc_buffer(mh4)?,
            partial: ctx.alloc_buffer(mh4)?,
            blocks,
            prelude_block0: ctx.alloc_buffer(mh4)?,
            prelude_partial: ctx.alloc_buffer(mh4)?,
            msg_bank,
            streams_f32: ctx.alloc_buffer(3 * mh4)?,
            messages_f32: ctx.alloc_buffer(4 * mh4)?,
            ctrl_norm: ctx.alloc_buffer(3 * 2 * mh4)?,
            ctrl_hidden: ctx.alloc_buffer(MAX_BATCH * 64 * 4)?,
            ctrl_out: ctx.alloc_buffer(3 * mh4)?,
            x_norm: ctx.alloc_buffer(3 * mh4)?,
            rht_in_buf: ctx.alloc_buffer(MAX_BATCH * 8 * q_dim * 4)?,
            lin_u_buf: ctx.alloc_buffer(MAX_BATCH * 5 * q_dim * 4)?,
            q_buf: ctx.alloc_buffer(MAX_BATCH * q_dim * 4)?,
            r_buf: ctx.alloc_buffer(MAX_BATCH * r_dim * 4)?,
            gate_buf: ctx.alloc_buffer(MAX_BATCH * q_dim * 4)?,
            sink_buf: ctx.alloc_buffer(MAX_BATCH * 24 * 4)?,
            k_proj_buf: ctx.alloc_buffer(MAX_BATCH * kv_dim * 4)?,
            v_proj_buf: ctx.alloc_buffer(MAX_BATCH * kv_dim * 4)?,
            k_dyn_buf: ctx.alloc_buffer(MAX_BATCH * 32 * 4)?,
            v_dyn_buf: ctx.alloc_buffer(MAX_BATCH * 32 * 4)?,
            k_conv_buf: ctx.alloc_buffer(MAX_BATCH * kv_dim * 4)?,
            v_conv_buf: ctx.alloc_buffer(MAX_BATCH * kv_dim * 4)?,
            q_prep: ctx.alloc_buffer(MAX_BATCH * q_dim * 4)?,
            r_prep: ctx.alloc_buffer(MAX_BATCH * r_dim * 4)?,
            rel_logits: ctx.alloc_buffer(MAX_BATCH * 24 * 1024 * 4)?,
            attn_out: ctx.alloc_buffer(MAX_BATCH * q_dim * 4)?,
            attn_proj: ctx.alloc_buffer(mh4)?,
            attn_conv: ctx.alloc_buffer(mh4)?,
            router_logits: ctx.alloc_buffer(MAX_BATCH * 128 * 4)?,
            expert_ids: ctx.alloc_buffer(MAX_BATCH * 8 * 4)?,
            expert_weights: ctx.alloc_buffer(MAX_BATCH * 8 * 4)?,
            moe_tiles: ctx.alloc_buffer(256 * 272)?,
            moe_u: ctx.alloc_buffer(MAX_BATCH * 8 * 2 * f * 4)?,
            w13_out: ctx.alloc_buffer(MAX_BATCH * 8 * 2 * f * 4)?,
            mid_buf: ctx.alloc_buffer(MAX_BATCH * 8 * f * 4)?,
            w2_out: ctx.alloc_buffer(MAX_BATCH * 8 * h * 4)?,
            mlp_raw: ctx.alloc_buffer(mh4)?,
            logits_f32: ctx.alloc_buffer(64 * v_pad * 4)?,
        };

        let mtp_path = dir.join("mtp.safetensors");
        if mtp_path.exists() {
            engine.load_dspark(&mtp_path)?;
        }
        Ok(engine)
    }

    pub fn reset_state(&mut self) {
        self.pos = 0;
        self.sconv_cur = 0;
        self.sconv_state[0].zero();
        self.sconv_state[1].zero();
    }

    #[inline]
    fn paley_addr(&self, b: usize, is_output: bool) -> u64 {
        match (b, is_output) {
            (12, false) => self.paley_12.addr(),
            (12, true) => self.paley_12_t.addr(),
            (72, false) => self.paley_72.addr(),
            (72, true) => self.paley_72_t.addr(),
            _ => 0,
        }
    }

    fn rec_copy(&self, src: u64, dst: u64, bytes: usize) {
        let n_vec4 = (bytes / 16) as u32;
        self.runner.dispatch(
            &self.pipes.copy_vec4,
            &CopyVec4Push {
                src_addr: src,
                dst_addr: dst,
                num_vec4: n_vec4,
                _pad: 0,
            },
            n_vec4.div_ceil(256),
            1,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_rht_ex(
        &self,
        x_addr: u64,
        signs_addr: u64,
        out_addr: u64,
        rows: usize,
        dim: usize,
        is_output: bool,
        out_f16: bool,
        expert_ids_addr: u64,
        desc_addr: u64,
    ) {
        let (a, b) = hadamard_factors(dim).unwrap();
        let flags = u32::from(is_output) | if out_f16 { 2u32 } else { 0u32 };
        let use_fast_p72 = b == 72 && (a == 16 || a == 32) && (out_f16 || desc_addr != 0 || rows >= 2);
        let (pipe, paley_addr) = if use_fast_p72 {
            (
                &self.pipes.lamq_rht_p72_f16,
                if is_output { self.paley_72_t_f16.addr() } else { self.paley_72_f16.addr() },
            )
        } else {
            (&self.pipes.lamq_rht, self.paley_addr(b, is_output))
        };
        self.runner.dispatch(
            pipe,
            &LamqRhtPush {
                x_addr,
                signs_addr,
                paley_addr,
                out_addr,
                expert_ids_addr,
                desc_addr,
                rows: rows as u32,
                a: a as u32,
                b: b as u32,
                is_output: flags,
            },
            rows as u32,
            1,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_rht(
        &self,
        x_addr: u64,
        signs_addr: u64,
        out_addr: u64,
        rows: usize,
        dim: usize,
        is_output: bool,
        expert_ids_addr: u64,
        desc_addr: u64,
    ) {
        self.rec_rht_ex(x_addr, signs_addr, out_addr, rows, dim, is_output, false, expert_ids_addr, desc_addr);
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_rtr_dispatch(
        &self,
        x_addr: u64,
        codes_addr: u64,
        scales_addr: u64,
        lut_addr: u64,
        y_addr: u64,
        order_addr: u64,
        rows: usize,
        m: usize,
        n: usize,
        spec: RtrSpec,
        y_stride: usize,
    ) {
        let step4 = spec.pack4() >> 24;
        let fmt_idx = match step4 {
            8 => 1usize,
            16 => 2,
            12 => 3,
            10 => 4,
            14 => 5,
            _ => 0,
        };
        let (pipe, gx, gy) = if let Some(cm) = self.pipes.lamq_rtr_gemm_cm.as_ref().filter(|_| rows >= 32) {
            (cm, rows.div_ceil(64) as u32, m.div_ceil(64) as u32)
        } else if rows >= 2 {
            (&self.pipes.lamq_rtr_gemm8, m.div_ceil(256) as u32, rows.div_ceil(8) as u32)
        } else if m <= 3072 {
            (&self.pipes.lamq_rtr_gemv_128[fmt_idx], m.div_ceil(64) as u32, rows as u32)
        } else {
            (&self.pipes.lamq_rtr_gemv_256[fmt_idx], m.div_ceil(192) as u32, rows as u32)
        };
        self.runner.dispatch(
            pipe,
            &LamqRtrPush {
                x_addr,
                codes_addr,
                scales_addr,
                lut_addr,
                y_addr,
                order_addr,
                t: rows as u32,
                m: m as u32,
                n: n as u32,
                wpr: (spec.wpr(n) + RTR_WPR_PAD) as u32,
                tail_mask: spec.tail_mask(n),
                pack4: spec.pack4(),
                y_stride: y_stride as u32,
                _pad: 0,
            },
            gx,
            gy,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_lm_dispatch(
        &self,
        x_addr: u64,
        codes_addr: u64,
        scales_addr: u64,
        levels_addr: u64,
        y_addr: u64,
        order_addr: u64,
        rows: usize,
        m: usize,
        n: usize,
        row_bytes: usize,
        bits: usize,
        y_stride: usize,
    ) {
        let (pipe, gx, gy) = if let Some(cm) = self
            .pipes
            .lamq_lm_gemm_cm
            .as_ref()
            .filter(|_| rows >= 32 && (n & 31) == 0)
        {
            (cm, rows.div_ceil(64) as u32, m.div_ceil(64) as u32)
        } else if rows >= 4 {
            (&self.pipes.lamq_lm_gemm4, m.div_ceil(8) as u32, rows.div_ceil(4) as u32)
        } else if rows == 1 {
            (&self.pipes.lamq_lm_gemv_f16, m.div_ceil(8) as u32, 1)
        } else {
            (&self.pipes.lamq_lm_gemv, m.div_ceil(8) as u32, rows as u32)
        };
        self.runner.dispatch(
            pipe,
            &LamqLmPush {
                x_addr,
                codes_addr,
                scales_addr,
                levels_addr,
                y_addr,
                order_addr,
                t: rows as u32,
                m: m as u32,
                n: n as u32,
                row_bytes: row_bytes as u32,
                bits: bits as u32,
                y_stride: y_stride as u32,
            },
            gx,
            gy,
            1,
        );
    }

    fn rec_lamq_linear(&self, lin: &LamqLinear, x_addr: u64, dst_addr: u64, rows: usize) {
        let out_f16 = rows == 1 || (rows >= 32 && self.pipes.lamq_rtr_gemm_cm.is_some());
        self.rec_rht_ex(x_addr, lin.signs_in.addr(), self.rht_in_buf.addr(), rows, lin.n, false, out_f16, 0, 0);
        self.runner.barrier();

        let mat_dst = if lin.out_rot { self.lin_u_buf.addr() } else { dst_addr };
        if let Some(spec) = lin.format.rtr_spec() {
            self.rec_rtr_dispatch(
                self.rht_in_buf.addr(),
                lin.codes.addr(),
                lin.scales.addr(),
                self.luts_f16[&lin.format].addr(),
                mat_dst,
                0,
                rows,
                lin.m,
                lin.n,
                spec,
                lin.m,
            );
        } else if let Some(bits) = lin.format.lm_bits() {
            let lvl = lin.levels.as_ref().unwrap().addr();
            self.rec_lm_dispatch(
                self.rht_in_buf.addr(),
                lin.codes.addr(),
                lin.scales.addr(),
                lvl,
                mat_dst,
                0,
                rows,
                lin.m,
                lin.n,
                lin.row_bytes,
                bits,
                lin.m,
            );
        }
        self.runner.barrier();

        if lin.out_rot {
            let s_out = lin.signs_out.as_ref().unwrap().addr();
            self.rec_rht(self.lin_u_buf.addr(), s_out, dst_addr, rows, lin.m, true, 0, 0);
            self.runner.barrier();
        }
    }

    /// Execute 5 independent LAMQ attention projections (Q, R, Gate, K, V) in PARALLEL with only 3 barriers!
    fn rec_lamq_attn_qrgkv(
        &self,
        lw: &LayerWeights,
        x_q: u64,
        x_k: u64,
        x_v: u64,
        rows: usize,
    ) {
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let slot_bytes = (rows * q_dim * 4) as u64;
        let items: [(&LamqLinear, u64, u64); 5] = [
            (&lw.q_proj, x_q, self.q_buf.addr()),
            (&lw.r_proj, x_q, self.r_buf.addr()),
            (&lw.gate_proj, x_q, self.gate_buf.addr()),
            (&lw.k_proj, x_k, self.k_proj_buf.addr()),
            (&lw.v_proj, x_v, self.v_proj_buf.addr()),
        ];

        // Phase 1: All 5 RHT-in + sink_proj in parallel!
        let out_f16 = rows == 1 || (rows >= 32 && self.pipes.lamq_rtr_gemm_cm.is_some());
        for (i, &(lin, x_addr, _)) in items.iter().enumerate() {
            let r_dst = self.rht_in_buf.addr() + (i as u64) * slot_bytes;
            self.rec_rht_ex(x_addr, lin.signs_in.addr(), r_dst, rows, lin.n, false, out_f16, 0, 0);
        }
        self.rec_bf16_gemv(x_q, lw.sink_proj.addr(), self.sink_buf.addr(), rows, self.cfg.num_attention_heads, self.cfg.hidden_size);
        self.runner.barrier();

        // Phase 2: All 5 RTR/LM matmuls in parallel!
        for (i, &(lin, _, dst_addr)) in items.iter().enumerate() {
            let r_src = self.rht_in_buf.addr() + (i as u64) * slot_bytes;
            let mat_dst = if lin.out_rot {
                self.lin_u_buf.addr() + (i as u64) * slot_bytes
            } else {
                dst_addr
            };
            if let Some(spec) = lin.format.rtr_spec() {
                self.rec_rtr_dispatch(
                    r_src,
                    lin.codes.addr(),
                    lin.scales.addr(),
                    self.luts_f16[&lin.format].addr(),
                    mat_dst,
                    0,
                    rows,
                    lin.m,
                    lin.n,
                    spec,
                    lin.m,
                );
            } else if let Some(bits) = lin.format.lm_bits() {
                let lvl = lin.levels.as_ref().unwrap().addr();
                self.rec_lm_dispatch(
                    r_src,
                    lin.codes.addr(),
                    lin.scales.addr(),
                    lvl,
                    mat_dst,
                    0,
                    rows,
                    lin.m,
                    lin.n,
                    lin.row_bytes,
                    bits,
                    lin.m,
                );
            }
        }
        self.runner.barrier();

        // Phase 3: All 5 RHT-out in parallel!
        for (i, &(lin, _, dst_addr)) in items.iter().enumerate() {
            if lin.out_rot {
                let u_src = self.lin_u_buf.addr() + (i as u64) * slot_bytes;
                let s_out = lin.signs_out.as_ref().unwrap().addr();
                self.rec_rht(u_src, s_out, dst_addr, rows, lin.m, true, 0, 0);
            }
        }
        self.runner.barrier();
    }

    fn rec_bf16_gemv(&self, x_addr: u64, w_addr: u64, y_addr: u64, t: usize, m: usize, k: usize) {
        let (pipe, gy) = if t >= 4 && k.is_multiple_of(8) {
            (&self.pipes.bf16_gemm8, t.div_ceil(8) as u32)
        } else {
            (&self.pipes.bf16_gemv, t as u32)
        };
        self.runner.dispatch(
            pipe,
            &Bf16GemvPush {
                x_addr,
                w_addr,
                y_addr,
                t: t as u32,
                m: m as u32,
                k: k as u32,
                _pad: 0,
            },
            m.div_ceil(4) as u32,
            gy,
            1,
        );
    }

    fn rec_head_project(&self, hidden_addr: u64, dst_logits_addr: u64, rows: usize) {
        let h = self.cfg.hidden_size;
        let v_pad = self.cfg.vocab_size;
        let head_slot_bytes = (rows * h * 4) as u64;
        let out_f16 = rows == 1 || (rows >= 32 && self.pipes.lamq_rtr_gemm_cm.is_some());
        for (bi, b) in self.head_buckets.iter().enumerate() {
            let r_dst = self.rht_in_buf.addr() + (bi as u64) * head_slot_bytes;
            self.rec_rht_ex(hidden_addr, b.signs_in.addr(), r_dst, rows, h, false, out_f16, 0, 0);
        }
        self.runner.barrier();

        for (bi, b) in self.head_buckets.iter().enumerate() {
            let r_src = self.rht_in_buf.addr() + (bi as u64) * head_slot_bytes;
            if let Some(spec) = b.format.rtr_spec() {
                self.rec_rtr_dispatch(
                    r_src,
                    b.codes.addr(),
                    b.scales.addr(),
                    self.luts_f16[&b.format].addr(),
                    dst_logits_addr,
                    b.order.addr(),
                    rows,
                    b.rows,
                    h,
                    spec,
                    v_pad,
                );
            } else if let Some(bits) = b.format.lm_bits() {
                let lvl = b.levels.as_ref().unwrap().addr();
                self.rec_lm_dispatch(
                    r_src,
                    b.codes.addr(),
                    b.scales.addr(),
                    lvl,
                    dst_logits_addr,
                    b.order.addr(),
                    rows,
                    b.rows,
                    h,
                    b.row_bytes,
                    bits,
                    v_pad,
                );
            }
        }
        self.runner.barrier();
    }

    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    fn load_dspark(&mut self, mtp_path: &Path) -> Result<(), String> {
        let t0 = Instant::now();
        let ckpt = SafetensorsCheckpoint::open_file(mtp_path)?;
        let h = self.cfg.hidden_size;
        let f = 9216usize;
        let r = 256usize;
        let blk = 8usize;
        let swa = 1024usize;
        let n_kv = self.cfg.num_key_value_heads;
        let kv_dim = n_kv * self.cfg.head_dim;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let v_unpad = self.cfg.unpadded_vocab_size;
        let v_pad = self.cfg.vocab_size;

        let norm = upload_bf16_converted(&self.ctx, &ckpt, "norm.weight")?;
        let mask_embed = upload_f32_converted(&self.ctx, &ckpt, "mask_embed")?;

        // fuse_weight [4, 4] BF16 -> row-wise softmax FP32
        let (_, fw_bytes) = ckpt.tensor("fuse_weight")?;
        let fw_f32: Vec<f32> = fw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect();
        let mut fuse_alpha = [[0.0f32; 4]; 4];
        for (ri, row) in fuse_alpha.iter_mut().enumerate() {
            let sl = &fw_f32[ri * 4..(ri + 1) * 4];
            let m = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..4 {
                row[j] = (sl[j] - m).exp();
                sum += row[j];
            }
            for x in row.iter_mut() {
                *x /= sum;
            }
        }

        let markov_w1 = upload_bf16_converted(&self.ctx, &ckpt, "markov_head.markov_w1.weight")?;
        let rnn_proj_w = upload_bf16_converted(&self.ctx, &ckpt, "markov_head.rnn_proj.weight")?;
        let rnn_proj_b = upload_bf16_converted(&self.ctx, &ckpt, "markov_head.rnn_proj.bias")?;
        let markov_dflare_norm = upload_bf16_converted(&self.ctx, &ckpt, "markov_head.dflare_norm.weight")?;

        // Fold hidden_out.weight [H, R] & hidden_out.bias [H] with LAMQ LM head on GPU!
        let (_, ho_w_bytes) = ckpt.tensor("markov_head.hidden_out.weight")?;
        let ho_w_bf16: Vec<f32> = ho_w_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect();
        let mut ho_t = vec![0.0f32; r * h];
        for row in 0..h {
            for col in 0..r {
                ho_t[col * h + row] = ho_w_bf16[row * r + col];
            }
        }
        let (_, ho_b_bytes) = ckpt.tensor("markov_head.hidden_out.bias")?;
        let ho_b_f32: Vec<f32> = ho_b_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect();

        // Fold bias [1, H] -> fold_bias [v_unpad] FP32
        let mut fold_bias_buf = self.ctx.alloc_buffer(v_unpad * 4)?;
        {
            let dst: &mut [f32] = bytemuck::cast_slice_mut(&mut self.embed_in.as_mut_slice()[..h * 4]);
            dst.copy_from_slice(&ho_b_f32);
            self.runner.begin()?;
            self.rec_head_project(self.embed_in.addr(), self.logits_f32.addr(), 1);
            self.runner.submit_and_wait()?;
            let src: &[f32] = bytemuck::cast_slice(&self.logits_f32.as_slice()[..v_unpad * 4]);
            let fb: &mut [f32] = bytemuck::cast_slice_mut(&mut fold_bias_buf.as_mut_slice()[..v_unpad * 4]);
            fb.copy_from_slice(src);
        }

        // Fold weight [R, H] -> [R, v_unpad] -> transpose to fold_weight [v_unpad, R] BF16!
        let mut fold_w_buf = self.ctx.alloc_buffer(v_unpad * r * 2)?;
        {
            let fw_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut fold_w_buf.as_mut_slice()[..v_unpad * r * 2]);
            let mut col0 = 0usize;
            while col0 < r {
                let chunk = (r - col0).min(64);
                let dst: &mut [f32] = bytemuck::cast_slice_mut(&mut self.embed_in.as_mut_slice()[..chunk * h * 4]);
                dst.copy_from_slice(&ho_t[col0 * h..(col0 + chunk) * h]);
                self.runner.begin()?;
                self.rec_head_project(self.embed_in.addr(), self.logits_f32.addr(), chunk);
                self.runner.submit_and_wait()?;
                let src: &[f32] = bytemuck::cast_slice(&self.logits_f32.as_slice()[..chunk * v_pad * 4]);
                for c in 0..chunk {
                    let row_src = &src[c * v_pad..c * v_pad + v_unpad];
                    for (v_idx, &val) in row_src.iter().enumerate() {
                        fw_u16[v_idx * r + col0 + c] = bf16::from_f32(val).to_bits();
                    }
                }
                col0 += chunk;
            }
        }

        let upload_stacked = |names: &[String]| -> Result<UnifiedBuffer, String> {
            let mut combined = Vec::new();
            for nm in names {
                let (meta, data) = ckpt.tensor(nm)?;
                match meta.dtype {
                    DType::BF16 => combined.extend_from_slice(data),
                    DType::F32 => {
                        for &c in data.as_chunks::<4>().0 {
                            combined.extend_from_slice(&bf16::from_f32(f32::from_le_bytes(c)).to_bits().to_le_bytes());
                        }
                    }
                    other => return Err(format!("dspark {nm}: unsupported dtype {other:?}")),
                }
            }
            upload_raw(&self.ctx, &combined)
        };

        let mut layers = Vec::with_capacity(3);
        for l in 0..3 {
            let p = format!("layers.{l}");
            layers.push(DsparkLayer {
                dflare_norm: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.dflare_norm.weight"))?,
                input_layernorm: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.self_attn.k_norm.weight"))?,
                k_norm_ctx: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.self_attn.k_norm_ctx.weight"))?,
                qkv_proj: upload_stacked(&[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ])?,
                kv_proj_ctx: upload_stacked(&[
                    format!("{p}.self_attn.k_proj_ctx.weight"),
                    format!("{p}.self_attn.v_proj_ctx.weight"),
                ])?,
                o_proj: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.self_attn.o_proj.weight"))?,
                gate_up_proj: upload_stacked(&[
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                ])?,
                down_proj: upload_bf16_converted(&self.ctx, &ckpt, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let local_layers = [true, false, true];
        let ring_caps = [swa + blk, 0, swa + blk];
        let mut k_cache = Vec::with_capacity(3);
        let mut v_cache = Vec::with_capacity(3);
        for &rc in &ring_caps {
            let cap = if rc > 0 { rc } else { self.max_ctx };
            let mut kc = self.ctx.alloc_buffer(cap * kv_dim * 2)?;
            let mut vc = self.ctx.alloc_buffer(cap * kv_dim * 2)?;
            kc.zero();
            vc.zero();
            k_cache.push(kc);
            v_cache.push(vc);
        }

        let rs0 = self.ctx.alloc_buffer(r * 4)?;
        let rs1 = self.ctx.alloc_buffer(r * 4)?;

        println!(
            "[inkling2-lamq] Loaded 3-layer DSpark drafter + folded 200K Markov head in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        self.dspark = Some(DsparkState {
            intermediate_size: f,
            markov_rank: r,
            block_size: blk,
            sliding_window: swa,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            local_layers,
            ring_caps,
            target_layer_ids: [5, 23, 41, 48],
            fuse_alpha,
            norm,
            mask_embed,
            markov_w1,
            rnn_proj_w,
            rnn_proj_b,
            markov_dflare_norm,
            fold_weight: fold_w_buf,
            fold_bias: fold_bias_buf,
            layers,
            k_cache,
            v_cache,
            ctx_mixed: self.ctx.alloc_buffer(MAX_BATCH * h * 4)?,
            ctx_kv: self.ctx.alloc_buffer(MAX_BATCH * 2 * kv_dim * 4)?,
            f_rnn_batch: self.ctx.alloc_buffer(MAX_BATCH * h * 4)?,
            last_f_rnn: self.ctx.alloc_buffer(h * 4)?,
            blk_x: self.ctx.alloc_buffer(blk * h * 4)?,
            blk_norm: self.ctx.alloc_buffer(blk * h * 4)?,
            blk_qkv: self.ctx.alloc_buffer(blk * (q_dim + 2 * kv_dim) * 4)?,
            blk_q: self.ctx.alloc_buffer(blk * q_dim * 4)?,
            blk_attn: self.ctx.alloc_buffer(blk * q_dim * 4)?,
            blk_sub: self.ctx.alloc_buffer(blk * h * 4)?,
            blk_gu: self.ctx.alloc_buffer(blk * 2 * f * 4)?,
            blk_mid: self.ctx.alloc_buffer(blk * f * 4)?,
            base_logits: self.ctx.alloc_buffer((blk - 1) * v_pad * 4)?,
            rnn_state: [rs0, rs1],
            rnn_in: self.ctx.alloc_buffer((2 * r + 2 * h) * 4)?,
            rnn_proj: self.ctx.alloc_buffer(3 * r * 4)?,
            rnn_latent: self.ctx.alloc_buffer(r * 4)?,
            bias_logits: self.ctx.alloc_buffer(v_unpad * 4)?,
            step_logits: self.ctx.alloc_buffer(v_unpad * 4)?,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_attn_res(
        &self,
        srcs: &[u64],
        partial_addend: u64,
        queries: u64,
        out: u64,
        rows: usize,
        num_q: usize,
    ) {
        let mut p = [0u64; 6];
        for (i, &a) in srcs.iter().take(6).enumerate() {
            p[i] = a;
        }
        self.runner.dispatch(
            &self.pipes.attn_res,
            &AttnResPush {
                s0: p[0],
                s1: p[1],
                s2: p[2],
                s3: p[3],
                s4: p[4],
                s5: p[5],
                partial_addend_addr: partial_addend,
                queries_addr: queries,
                out_addr: out,
                num_sources: srcs.len() as u32,
                rows: rows as u32,
                dim: self.cfg.hidden_size as u32,
                normalize_values: u32::from(self.cfg.attn_res_normalize_values),
            },
            rows as u32,
            num_q as u32,
            1,
        );
    }

    /// Execute ONE full 48-visit Looped-MoE + 200K LM-Head forward pass in a SINGLE command buffer!
    pub fn forward_tokens(&mut self, tokens: &[u32], capture_all_logits: bool) -> Result<(f64, Option<f64>), String> {
        self.forward_tokens_ex(tokens, capture_all_logits, false, false)
    }

    pub fn forward_tokens_ex(
        &mut self,
        tokens: &[u32],
        capture_all_logits: bool,
        capture_taps: bool,
        record_verify_sconv: bool,
    ) -> Result<(f64, Option<f64>), String> {
        let m = tokens.len();
        if m == 0 || m > MAX_BATCH {
            return Err(format!("invalid batch size {m} (1..={MAX_BATCH})"));
        }
        if capture_all_logits && m > 8 {
            return Err(format!("capture_all_logits requires m <= 8 (got {m})"));
        }
        if self.pos + m > self.max_ctx {
            return Err(format!("context overflow: pos {} + {} > {}", self.pos, m, self.max_ctx));
        }

        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.head_dim;
        let kv_dim = n_kv * head_dim;
        let mh4 = m * h * 4;
        let state_stride = self.cfg.sconv_stride();
        let visit_state_bytes = 3 * state_stride * 4;
        let s_in_root = self.sconv_state[self.sconv_cur].addr();
        let s_out_root = self.sconv_state[1 - self.sconv_cur].addr();
        let start_pos = self.pos;
        let tap_ids = self.dspark.as_ref().map(|d| d.target_layer_ids).unwrap_or([5, 23, 41, 48]);

        let t_total = Instant::now();
        // Keep single-CB on GPU for T <= 256 (0 fence-drain overhead); enable Dual-AMX on Dense `qrgkv` at T >= 512!
        let use_het = false;
        let _ = (&self.amx, self.use_amx_prefill, &amx_run_lamq_linear);

        // 0. Host-RAM embed lookup (~40 us/tok) -> write directly into unified memory!
        {
            let dst: &mut [f32] = bytemuck::cast_slice_mut(&mut self.embed_in.as_mut_slice()[..mh4]);
            for (i, &tid) in tokens.iter().enumerate() {
                let row = self.host_embed.decode_row_f32(tid);
                dst[i * h..(i + 1) * h].copy_from_slice(&row);
            }
        }

        self.runner.begin()?;

        // Embed RMSNorm -> partial
        self.runner.dispatch(
            &self.pipes.rmsnorm,
            &RmsNormPush {
                x_addr: self.embed_in.addr(),
                w_addr: self.embed_norm.addr(),
                out_addr: self.partial.addr(),
                rows: m as u32,
                dim: h as u32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            },
            m as u32,
            1,
            1,
        );
        self.runner.barrier();

        let mut num_blocks = 0usize;
        let mut has_prelude = false;
        let mut has_msg = false;

        for visit_idx in 0..self.schedule.len() {
            let v = self.schedule[visit_idx];
            let l = v.physical_layer;
            let lw = &self.layers[l];

            // Loop pass boundary transitions
            if l == self.cfg.core_start {
                if !has_prelude {
                    self.rec_copy(self.blocks[0].addr(), self.prelude_block0.addr(), mh4);
                    self.rec_copy(self.partial.addr(), self.prelude_partial.addr(), mh4);
                    self.runner.barrier();
                    has_prelude = true;
                } else {
                    self.rec_copy(self.blocks[2].addr(), self.msg_bank[0].addr(), mh4);
                    self.rec_copy(self.partial.addr(), self.msg_bank[1].addr(), mh4);
                    self.rec_copy(self.prelude_block0.addr(), self.blocks[0].addr(), mh4);
                    self.rec_copy(self.prelude_partial.addr(), self.partial.addr(), mh4);
                    self.runner.barrier();
                    num_blocks = 1;
                    has_msg = true;
                }
            } else if l == self.cfg.core_end {
                has_msg = false;
            }

            if capture_taps {
                for (ti, &tid) in tap_ids[..3].iter().enumerate() {
                    if visit_idx == tid {
                        let dst = self.taps.addr() + (ti * mh4) as u64;
                        self.rec_copy(self.partial.addr(), dst, mh4);
                        self.runner.barrier();
                    }
                }
            }

            // 1. Attention input streams via Block Attention Residuals
            let n_attn_q = if v.is_local { 1 } else { 3 };
            if num_blocks > 0 {
                let mut srcs = Vec::with_capacity(num_blocks + 1);
                for blk in self.blocks.iter().take(num_blocks) {
                    srcs.push(blk.addr());
                }
                srcs.push(self.partial.addr());
                self.rec_attn_res(
                    &srcs,
                    0,
                    self.attn_res_attn_q[l - 1].addr(),
                    self.streams_f32.addr(),
                    m,
                    n_attn_q,
                );
                self.runner.barrier();
            }

            // 2. Optional Cross-Pass MessageController (passes 2 & 3 on core layers 6..18)
            let mut active_streams = self.streams_f32.addr();
            if has_msg {
                let core_idx = l - self.cfg.core_start;
                self.rec_attn_res(
                    &[self.msg_bank[0].addr(), self.msg_bank[1].addr()],
                    0,
                    self.loop_msg_q[core_idx].addr(),
                    self.messages_f32.addr(),
                    m,
                    4,
                );
                self.runner.barrier();

                self.runner.dispatch(
                    &self.pipes.ctrl_norm,
                    &CtrlNormPush {
                        dest_addr: self.streams_f32.addr(),
                        msg_addr: self.messages_f32.addr(),
                        out_addr: self.ctrl_norm.addr(),
                        rows: m as u32,
                        dim: h as u32,
                        dest_broadcast: u32::from(v.is_local),
                        _pad: 0,
                    },
                    m as u32,
                    3,
                    1,
                );
                self.runner.barrier();

                let ctrls = lw.controllers.as_ref().unwrap();
                for (s, ctrl) in ctrls.iter().enumerate().take(3) {
                    let norm_s = self.ctrl_norm.addr() + (s * m * 2 * h * 4) as u64;
                    let dest_s = self.streams_f32.addr() + (if v.is_local { 0 } else { s } * mh4) as u64;
                    let msg_s = self.messages_f32.addr() + (s * mh4) as u64;
                    let out_s = self.ctrl_out.addr() + (s * mh4) as u64;
                    self.rec_bf16_gemv(norm_s, ctrl.down.addr(), self.ctrl_hidden.addr(), m, self.cfg.gate_rank, 2 * h);
                    self.runner.barrier();
                    self.runner.dispatch(
                        &self.pipes.ctrl_mix,
                        &CtrlMixPush {
                            hidden_addr: self.ctrl_hidden.addr(),
                            gain_w_addr: ctrl.gain.addr(),
                            forget_w_addr: ctrl.forget.addr(),
                            dest_addr: dest_s,
                            msg_addr: msg_s,
                            out_addr: out_s,
                            rows: m as u32,
                            dim: h as u32,
                            rank: self.cfg.gate_rank as u32,
                            _pad: 0,
                        },
                        h.div_ceil(256) as u32,
                        m as u32,
                        1,
                    );
                    self.runner.barrier();
                }
                active_streams = self.ctrl_out.addr();
            }

            // 3. Attention input RMSNorm
            let (x_q, x_k, x_v) = match &lw.attn_kind {
                AttnKind::Local { attn_norm, .. } => {
                    if !has_msg {
                        let src = if num_blocks == 0 { self.partial.addr() } else { active_streams };
                        self.runner.dispatch(
                            &self.pipes.rmsnorm,
                            &RmsNormPush {
                                x_addr: src,
                                w_addr: attn_norm.addr(),
                                out_addr: self.x_norm.addr(),
                                rows: m as u32,
                                dim: h as u32,
                                eps: self.cfg.rms_norm_eps,
                                _pad: 0,
                            },
                            m as u32,
                            1,
                            1,
                        );
                        self.runner.barrier();
                        let p0 = self.x_norm.addr();
                        (p0, p0, p0)
                    } else {
                        for s in 0..3 {
                            self.runner.dispatch(
                                &self.pipes.rmsnorm,
                                &RmsNormPush {
                                    x_addr: active_streams + (s * mh4) as u64,
                                    w_addr: attn_norm.addr(),
                                    out_addr: self.x_norm.addr() + (s * mh4) as u64,
                                    rows: m as u32,
                                    dim: h as u32,
                                    eps: self.cfg.rms_norm_eps,
                                    _pad: 0,
                                },
                                m as u32,
                                1,
                                1,
                            );
                        }
                        self.runner.barrier();
                        let p0 = self.x_norm.addr();
                        (p0, p0 + mh4 as u64, p0 + (2 * mh4) as u64)
                    }
                }
                AttnKind::Global { q_input_norm, k_input_norm, v_input_norm, .. } => {
                    let norms = [q_input_norm.addr(), k_input_norm.addr(), v_input_norm.addr()];
                    for (s, &nw) in norms.iter().enumerate() {
                        self.runner.dispatch(
                            &self.pipes.rmsnorm,
                            &RmsNormPush {
                                x_addr: active_streams + (s * mh4) as u64,
                                w_addr: nw,
                                out_addr: self.x_norm.addr() + (s * mh4) as u64,
                                rows: m as u32,
                                dim: h as u32,
                                eps: self.cfg.rms_norm_eps,
                                _pad: 0,
                            },
                            m as u32,
                            1,
                            1,
                        );
                    }
                    self.runner.barrier();
                    let p0 = self.x_norm.addr();
                    (p0, p0 + mh4 as u64, p0 + (2 * mh4) as u64)
                }
            };

            // 3b. Q / R / Gate / Sink / K / V projections (GPU CoopMat || Dual-AMX when m >= 64!)
            if use_het {
                let q_dim = n_q * head_dim;
                let slot_elems = m * q_dim;
                let slot_bytes = (slot_elems * 4) as u64;
                let items: [(&LamqLinear, u64, u64); 5] = [
                    (&lw.q_proj, x_q, self.q_buf.addr()),
                    (&lw.r_proj, x_q, self.r_buf.addr()),
                    (&lw.gate_proj, x_q, self.gate_buf.addr()),
                    (&lw.k_proj, x_k, self.k_proj_buf.addr()),
                    (&lw.v_proj, x_v, self.v_proj_buf.addr()),
                ];
                for (i, &(lin, x_addr, _)) in items.iter().enumerate() {
                    let r_dst = self.rht_in_buf.addr() + (i as u64) * slot_bytes;
                    self.rec_rht(x_addr, lin.signs_in.addr(), r_dst, m, lin.n, false, 0, 0);
                }
                self.rec_bf16_gemv(x_q, lw.sink_proj.addr(), self.sink_buf.addr(), m, n_q, h);
                self.runner.submit_and_wait()?;

                // Phase 2: GPU runs Q (3072) + R (384) + K (1024) = 52% || Dual-AMX runs Gate (3072) + V (1024) = 48%!
                self.runner.begin()?;
                for &i in &[0usize, 1, 3] {
                    let (lin, _, dst_addr) = items[i];
                    let r_src = self.rht_in_buf.addr() + (i as u64) * slot_bytes;
                    let mat_dst = if lin.out_rot {
                        self.lin_u_buf.addr() + (i as u64) * slot_bytes
                    } else {
                        dst_addr
                    };
                    if let Some(spec) = lin.format.rtr_spec() {
                        self.rec_rtr_dispatch(r_src, lin.codes.addr(), lin.scales.addr(), self.luts_f16[&lin.format].addr(), mat_dst, 0, m, lin.m, lin.n, spec, lin.m);
                    } else if let Some(bits) = lin.format.lm_bits() {
                        let lvl = lin.levels.as_ref().unwrap().addr();
                        self.rec_lm_dispatch(r_src, lin.codes.addr(), lin.scales.addr(), lvl, mat_dst, 0, m, lin.m, lin.n, lin.row_bytes, bits, lin.m);
                    }
                }
                let t_gq = self.runner.submit_async()?;

                let rht_f32: &[f32] = bytemuck::cast_slice(self.rht_in_buf.as_slice());
                let lin_u_ptr = self.lin_u_buf.as_slice().as_ptr() as *mut f32;
                let gate_ptr = self.gate_buf.as_slice().as_ptr() as *mut f32;
                let v_ptr = self.v_proj_buf.as_slice().as_ptr() as *mut f32;
                for (i, lin, raw_dst_ptr) in [(2usize, &lw.gate_proj, gate_ptr), (4usize, &lw.v_proj, v_ptr)] {
                    let x_slice = &rht_f32[i * slot_elems..i * slot_elems + m * lin.n];
                    let out_slice = unsafe {
                        if lin.out_rot {
                            std::slice::from_raw_parts_mut(lin_u_ptr.add(i * slot_elems), m * lin.m)
                        } else {
                            std::slice::from_raw_parts_mut(raw_dst_ptr, m * lin.m)
                        }
                    };
                    amx_run_lamq_linear(&self.amx, &self.luts_f16, lin, x_slice, out_slice, lin.m, m, 0, lin.m);
                }
                self.runner.wait_fence(t_gq)?;

                self.runner.begin()?;
                for (i, &(lin, _, dst_addr)) in items.iter().enumerate() {
                    if lin.out_rot {
                        let u_src = self.lin_u_buf.addr() + (i as u64) * slot_bytes;
                        let s_out = lin.signs_out.as_ref().unwrap().addr();
                        self.rec_rht(u_src, s_out, dst_addr, m, lin.m, true, 0, 0);
                    }
                }
                self.runner.barrier();
            } else {
                self.rec_lamq_attn_qrgkv(lw, x_q, x_k, x_v, m);
            }

            let s_in_base = s_in_root + (visit_idx * visit_state_bytes) as u64;
            let s_out_base = if record_verify_sconv {
                0
            } else {
                s_out_root + (visit_idx * visit_state_bytes) as u64
            };
            let raw_base = if record_verify_sconv {
                self.sconv_raw_verify.addr() + (visit_idx * m * state_stride * 4) as u64
            } else {
                0
            };

            // 3c. K / V ShortConvolution (static for local, dynamic for global)
            match &lw.attn_kind {
                AttnKind::Local { k_sconv_w, v_sconv_w, .. } => {
                    self.runner.dispatch(
                        &self.pipes.sconv,
                        &SconvPush {
                            x_addr: self.k_proj_buf.addr(),
                            state_in_addr: s_in_base,
                            w_addr: k_sconv_w.addr(),
                            dyn_addr: 0,
                            out_addr: self.k_conv_buf.addr(),
                            state_out_addr: s_out_base,
                            raw_out_addr: raw_base,
                            attn_in_addr: 0,
                            partial_in_addr: 0,
                            tokens: m as u32,
                            width: kv_dim as u32,
                            head_dim: head_dim as u32,
                            state_stride: state_stride as u32,
                            is_dynamic: 0,
                            _pad: 0,
                        },
                        kv_dim.div_ceil(256) as u32,
                        m as u32,
                        1,
                    );
                    self.runner.dispatch(
                        &self.pipes.sconv,
                        &SconvPush {
                            x_addr: self.v_proj_buf.addr(),
                            state_in_addr: s_in_base + (kv_dim * 4) as u64,
                            w_addr: v_sconv_w.addr(),
                            dyn_addr: 0,
                            out_addr: self.v_conv_buf.addr(),
                            state_out_addr: if s_out_base != 0 { s_out_base + (kv_dim * 4) as u64 } else { 0 },
                            raw_out_addr: if raw_base != 0 { raw_base + (kv_dim * 4) as u64 } else { 0 },
                            attn_in_addr: 0,
                            partial_in_addr: 0,
                            tokens: m as u32,
                            width: kv_dim as u32,
                            head_dim: head_dim as u32,
                            state_stride: state_stride as u32,
                            is_dynamic: 0,
                            _pad: 0,
                        },
                        kv_dim.div_ceil(256) as u32,
                        m as u32,
                        1,
                    );
                }
                AttnKind::Global {
                    k_sconv_static,
                    v_sconv_static,
                    k_sconv_weight_proj,
                    v_sconv_weight_proj,
                    ..
                } => {
                    self.rec_bf16_gemv(x_k, k_sconv_weight_proj.addr(), self.k_dyn_buf.addr(), m, n_kv * 4, h);
                    self.rec_bf16_gemv(x_v, v_sconv_weight_proj.addr(), self.v_dyn_buf.addr(), m, n_kv * 4, h);
                    self.runner.barrier();
                    self.runner.dispatch(
                        &self.pipes.sconv,
                        &SconvPush {
                            x_addr: self.k_proj_buf.addr(),
                            state_in_addr: s_in_base,
                            w_addr: k_sconv_static.addr(),
                            dyn_addr: self.k_dyn_buf.addr(),
                            out_addr: self.k_conv_buf.addr(),
                            state_out_addr: s_out_base,
                            raw_out_addr: raw_base,
                            attn_in_addr: 0,
                            partial_in_addr: 0,
                            tokens: m as u32,
                            width: kv_dim as u32,
                            head_dim: head_dim as u32,
                            state_stride: state_stride as u32,
                            is_dynamic: 1,
                            _pad: 0,
                        },
                        kv_dim.div_ceil(256) as u32,
                        m as u32,
                        1,
                    );
                    self.runner.dispatch(
                        &self.pipes.sconv,
                        &SconvPush {
                            x_addr: self.v_proj_buf.addr(),
                            state_in_addr: s_in_base + (kv_dim * 4) as u64,
                            w_addr: v_sconv_static.addr(),
                            dyn_addr: self.v_dyn_buf.addr(),
                            out_addr: self.v_conv_buf.addr(),
                            state_out_addr: if s_out_base != 0 { s_out_base + (kv_dim * 4) as u64 } else { 0 },
                            raw_out_addr: if raw_base != 0 { raw_base + (kv_dim * 4) as u64 } else { 0 },
                            attn_in_addr: 0,
                            partial_in_addr: 0,
                            tokens: m as u32,
                            width: kv_dim as u32,
                            head_dim: head_dim as u32,
                            state_stride: state_stride as u32,
                            is_dynamic: 1,
                            _pad: 0,
                        },
                        kv_dim.div_ceil(256) as u32,
                        m as u32,
                        1,
                    );
                }
            }
            self.runner.barrier();

            // 4. Q/K/R L2-clip, V RMSNorm, KV cache store, rel_logits proj
            let (kc_addr, vc_addr, win, rcap) = if v.is_local {
                (
                    self.local_k[v.kv_slot].addr(),
                    self.local_v[v.kv_slot].addr(),
                    self.cfg.sliding_window_size,
                    SWA_RING_CAP,
                )
            } else {
                (self.global_k[v.kv_slot].addr(), self.global_v[v.kv_slot].addr(), 0, 0)
            };

            self.runner.dispatch(
                &self.pipes.attn_prep,
                &AttnPrepPush {
                    q_addr: self.q_buf.addr(),
                    r_addr: self.r_buf.addr(),
                    k_addr: self.k_conv_buf.addr(),
                    v_addr: self.v_conv_buf.addr(),
                    q_scale_addr: lw.q_scale.addr(),
                    rel_scale_addr: lw.rel_scale.addr(),
                    q_out_addr: self.q_prep.addr(),
                    r_out_addr: self.r_prep.addr(),
                    k_cache_addr: kc_addr,
                    v_cache_addr: vc_addr,
                    tokens: m as u32,
                    start_pos: start_pos as u32,
                    n_q: n_q as u32,
                    n_kv: n_kv as u32,
                    qk_clip: self.cfg.qk_l2_clip_threshold,
                    rel_clip: self.cfg.rel_l2_clip_threshold,
                    eps: self.cfg.rms_norm_eps,
                    is_global: u32::from(!v.is_local),
                    log_n_floor: self.cfg.log_scaling_n_floor,
                    log_alpha: self.cfg.log_scaling_alpha,
                    ring_cap: rcap as u32,
                    _pad: 0,
                },
                (2 * n_q + n_kv) as u32,
                m as u32,
                1,
            );
            self.runner.barrier();

            self.runner.dispatch(
                &self.pipes.rel_proj,
                &RelProjPush {
                    r_out_addr: self.r_prep.addr(),
                    rel_proj_addr: lw.rel_proj.addr(),
                    rel_logits_addr: self.rel_logits.addr(),
                    rows: m as u32,
                    n_q: n_q as u32,
                    rel_extent: self.cfg.rel_extent as u32,
                    _pad: 0,
                },
                n_q as u32,
                m as u32,
                1,
            );
            self.runner.barrier();

            // 5. Causal Attention (NoPE + rel_logits + sink + gate, 3 Q-heads/KV-head + T_TILE=4 prefill!)
            let (attn_pipe, attn_gy) = if m >= 16 {
                (&self.pipes.attn_t4, m.div_ceil(4) as u32)
            } else {
                (&self.pipes.attn, m as u32)
            };
            self.runner.dispatch(
                attn_pipe,
                &AttnPush {
                    q_addr: self.q_prep.addr(),
                    k_cache_addr: kc_addr,
                    v_cache_addr: vc_addr,
                    rel_logits_addr: self.rel_logits.addr(),
                    gate_addr: self.gate_buf.addr(),
                    sink_addr: self.sink_buf.addr(),
                    out_addr: self.attn_out.addr(),
                    t: m as u32,
                    start_pos: start_pos as u32,
                    n_q: n_q as u32,
                    n_kv: n_kv as u32,
                    window_size: win as u32,
                    rel_extent: self.cfg.rel_extent as u32,
                    ring_cap: rcap as u32,
                    _pad: 0,
                },
                n_kv as u32,
                attn_gy,
                1,
            );
            self.runner.barrier();

            // 6. o_proj (GPU CoopMat [0..1152] || Dual-AMX [1152..2304] when m >= 64!) + attn_sconv
            if use_het {
                let lin = &lw.o_proj;
                self.rec_rht(self.attn_out.addr(), lin.signs_in.addr(), self.rht_in_buf.addr(), m, lin.n, false, 0, 0);
                self.runner.submit_and_wait()?;

                let m_gpu = (lin.m / 2) & !63; // 1152
                let m_amx = lin.m - m_gpu;     // 1152
                let mat_dst = if lin.out_rot { self.lin_u_buf.addr() } else { self.attn_proj.addr() };

                self.runner.begin()?;
                if let Some(spec) = lin.format.rtr_spec() {
                    self.rec_rtr_dispatch(self.rht_in_buf.addr(), lin.codes.addr(), lin.scales.addr(), self.luts_f16[&lin.format].addr(), mat_dst, 0, m, m_gpu, lin.n, spec, lin.m);
                } else if let Some(bits) = lin.format.lm_bits() {
                    let lvl = lin.levels.as_ref().unwrap().addr();
                    self.rec_lm_dispatch(self.rht_in_buf.addr(), lin.codes.addr(), lin.scales.addr(), lvl, mat_dst, 0, m, m_gpu, lin.n, lin.row_bytes, bits, lin.m);
                }
                let t_go = self.runner.submit_async()?;

                let rht_f32: &[f32] = bytemuck::cast_slice(self.rht_in_buf.as_slice());
                let dst_ptr = if lin.out_rot {
                    self.lin_u_buf.as_slice().as_ptr() as *mut f32
                } else {
                    self.attn_proj.as_slice().as_ptr() as *mut f32
                };
                let out_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(m_gpu), m * lin.m - m_gpu) };
                amx_run_lamq_linear(&self.amx, &self.luts_f16, lin, &rht_f32[..m * lin.n], out_slice, lin.m, m, m_gpu, m_amx);
                self.runner.wait_fence(t_go)?;

                self.runner.begin()?;
                if lin.out_rot {
                    let s_out = lin.signs_out.as_ref().unwrap().addr();
                    self.rec_rht(self.lin_u_buf.addr(), s_out, self.attn_proj.addr(), m, lin.m, true, 0, 0);
                    self.runner.barrier();
                }
            } else {
                self.rec_lamq_linear(&lw.o_proj, self.attn_out.addr(), self.attn_proj.addr(), m);
            }
            let attn_s_off = (2 * kv_dim * 4) as u64;
            self.runner.dispatch(
                &self.pipes.sconv,
                &SconvPush {
                    x_addr: self.attn_proj.addr(),
                    state_in_addr: s_in_base + attn_s_off,
                    w_addr: lw.attn_sconv_w.addr(),
                    dyn_addr: 0,
                    out_addr: self.attn_conv.addr(),
                    state_out_addr: if s_out_base != 0 { s_out_base + attn_s_off } else { 0 },
                    raw_out_addr: if raw_base != 0 { raw_base + attn_s_off } else { 0 },
                    attn_in_addr: 0,
                    partial_in_addr: 0,
                    tokens: m as u32,
                    width: h as u32,
                    head_dim: head_dim as u32,
                    state_stride: state_stride as u32,
                    is_dynamic: 0,
                    _pad: 0,
                },
                h.div_ceil(256) as u32,
                m as u32,
                1,
            );
            self.runner.barrier();

            // 7. MLP Block AttnRes (+ optional MessageController stream 3)
            let mut mlp_srcs = Vec::with_capacity(num_blocks + 2);
            for blk in self.blocks.iter().take(num_blocks) {
                mlp_srcs.push(blk.addr());
            }
            mlp_srcs.push(self.partial.addr());
            let mlp_addend = if v.is_boundary {
                mlp_srcs.push(self.attn_conv.addr());
                0
            } else {
                self.attn_conv.addr()
            };
            self.rec_attn_res(
                &mlp_srcs,
                mlp_addend,
                self.attn_res_mlp_q[l].addr(),
                self.streams_f32.addr(),
                m,
                1,
            );
            self.runner.barrier();

            let mut mlp_stream = self.streams_f32.addr();
            if has_msg {
                let ctrl3 = &lw.controllers.as_ref().unwrap()[3];
                let msg3 = self.messages_f32.addr() + (3 * mh4) as u64;
                self.runner.dispatch(
                    &self.pipes.ctrl_norm,
                    &CtrlNormPush {
                        dest_addr: self.streams_f32.addr(),
                        msg_addr: msg3,
                        out_addr: self.ctrl_norm.addr(),
                        rows: m as u32,
                        dim: h as u32,
                        dest_broadcast: 0,
                        _pad: 0,
                    },
                    m as u32,
                    1,
                    1,
                );
                self.runner.barrier();
                self.rec_bf16_gemv(
                    self.ctrl_norm.addr(),
                    ctrl3.down.addr(),
                    self.ctrl_hidden.addr(),
                    m,
                    self.cfg.gate_rank,
                    2 * h,
                );
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.ctrl_mix,
                    &CtrlMixPush {
                        hidden_addr: self.ctrl_hidden.addr(),
                        gain_w_addr: ctrl3.gain.addr(),
                        forget_w_addr: ctrl3.forget.addr(),
                        dest_addr: self.streams_f32.addr(),
                        msg_addr: msg3,
                        out_addr: self.ctrl_out.addr(),
                        rows: m as u32,
                        dim: h as u32,
                        rank: self.cfg.gate_rank as u32,
                        _pad: 0,
                    },
                    h.div_ceil(256) as u32,
                    m as u32,
                    1,
                );
                self.runner.barrier();
                mlp_stream = self.ctrl_out.addr();
            }

            // 8. mlp_norm + ZERO-SYNC GPU-INDIRECT SPARSE MoE (8/128 experts)!
            self.runner.dispatch(
                &self.pipes.rmsnorm,
                &RmsNormPush {
                    x_addr: mlp_stream,
                    w_addr: lw.mlp_norm.addr(),
                    out_addr: self.x_norm.addr(),
                    rows: m as u32,
                    dim: h as u32,
                    eps: self.cfg.rms_norm_eps,
                    _pad: 0,
                },
                m as u32,
                1,
                1,
            );
            self.runner.barrier();

            // Router logits + top-8 selection + gu input RHT (all in parallel after x_norm!)
            self.rec_bf16_gemv(
                self.x_norm.addr(),
                lw.gate_w.addr(),
                self.router_logits.addr(),
                m,
                self.cfg.num_routed_experts,
                h,
            );
            // Concurrent split-dispatch indirect MoE `gu`:
            // BM=64 CoopMat (2-pass 32x64, <=15.625 KiB = 2 WGs/core!) for T>=256,
            // BM=32 CoopMat for T=64..255, scalar `MoeTile` for T=2..63, direct FP16-hfma for T=1!
            let routes = m * 8;
            let use_moe_cm64 = m >= 512
                && self.pipes.lamq_moe_tiled_cm64.is_some()
                && self.pipes.lamq_moe_nvfp4_tiled_cm64.is_some();
            let use_moe_cm = m >= 64
                && self.pipes.lamq_moe_tiled_cm.is_some()
                && self.pipes.lamq_moe_nvfp4_tiled_cm.is_some();
            let moe_rht_f16 = true;
            self.rec_rht_ex(
                self.x_norm.addr(),
                lw.moe.gu_signs_in.addr(),
                self.rht_in_buf.addr(),
                m,
                h,
                false,
                moe_rht_f16,
                0,
                0,
            );
            self.runner.barrier();

            self.runner.dispatch(
                &self.pipes.moe_route,
                &MoeRoutePush {
                    logits_addr: self.router_logits.addr(),
                    bias_addr: lw.gate_bias.addr(),
                    out_ids_addr: self.expert_ids.addr(),
                    out_weights_addr: self.expert_weights.addr(),
                    rows: m as u32,
                    route_scale: self.cfg.route_scale,
                },
                m as u32,
                1,
                1,
            );
            self.runner.barrier();
            let tile_cap = if use_moe_cm64 { 64usize } else if use_moe_cm { 32usize } else { 8usize };
            let max_tiles = if m >= 2 {
                let mt = (128 + routes / tile_cap).min(routes).min(256);
                self.runner.dispatch(
                    &self.pipes.moe_group,
                    &MoeGroupPush {
                        expert_ids_addr: self.expert_ids.addr(),
                        tiles_addr: self.moe_tiles.addr(),
                        routes: routes as u32,
                        max_tiles: mt as u32,
                        tile_cap: tile_cap as u32,
                        _pad: 0,
                    },
                    1,
                    1,
                    1,
                );
                self.runner.barrier();
                mt
            } else {
                0
            };

            let gu_push = LamqMoePush {
                x_raw_addr: self.x_norm.addr(),
                x_rot_addr: self.rht_in_buf.addr(),
                expert_ids_addr: self.expert_ids.addr(),
                desc_addr: lw.moe.gu_descs.addr(),
                y_rtr_addr: self.moe_u.addr(),
                y_nvfp4_addr: self.w13_out.addr(),
                t: m as u32,
                m: (2 * f) as u32,
                n: h as u32,
                x_is_per_route: 0,
            };
            let cm_pair = if use_moe_cm64 {
                (self.pipes.lamq_moe_tiled_cm64.as_ref(), self.pipes.lamq_moe_nvfp4_tiled_cm64.as_ref())
            } else if use_moe_cm {
                (self.pipes.lamq_moe_tiled_cm.as_ref(), self.pipes.lamq_moe_nvfp4_tiled_cm.as_ref())
            } else {
                (None, None)
            };
            if let (Some(cm_rtr), Some(cm_nv)) = cm_pair {
                // Only offload MoE tiles with high token reuse (m >= 512, ~15% AMX split) — small-cnt tiles are unpack-bound on CPU!
                let use_moe_amx = use_het && m >= 512;
                if use_moe_amx {
                    // Heterogeneous GPU CoopMat || Dual-AMX Batched MoE (15% AMX split on full 32-tok tiles)!
                    self.runner.submit_and_wait()?;
                    let tiles_i32: &[i32] = bytemuck::cast_slice(self.moe_tiles.as_slice());
                    let mut active_slots: Vec<(usize, usize, usize)> = Vec::with_capacity(max_tiles);
                    let mut total_rtr_toks = 0usize;
                    for slot in 0..max_tiles {
                        let base = slot * 68;
                        let eid = tiles_i32[base];
                        let cnt = tiles_i32[base + 1];
                        if eid >= 0 && cnt > 0 {
                            let e = eid as usize;
                            let c = (cnt as usize).min(32);
                            active_slots.push((slot, e, c));
                            if lw.moe.gu_host[e].is_some() {
                                total_rtr_toks += c;
                            }
                        }
                    }
                    let target_gpu_toks = (total_rtr_toks * 82) / 100;
                    let mut acc_toks = 0usize;
                    let mut gpu_tile_end = max_tiles;
                    for &(slot, e, c) in &active_slots {
                        if lw.moe.gu_host[e].is_some() {
                            if acc_toks >= target_gpu_toks {
                                gpu_tile_end = slot;
                                break;
                            }
                            acc_toks += c;
                        }
                    }

                    let mut gu_amx_tiles: Vec<nemochonk_amx_m1::MoeAmxTile> = Vec::new();
                    let mut dn_amx_tiles: Vec<nemochonk_amx_m1::MoeAmxTile> = Vec::new();
                    for &(slot, e, c) in &active_slots {
                        if slot < gpu_tile_end {
                            continue;
                        }
                        let base = slot * 68;
                        let mut r_arr = [0u32; 32];
                        for (j, rslot) in r_arr.iter_mut().enumerate().take(c) {
                            *rslot = tiles_i32[base + 4 + j] as u32;
                        }
                        if let Some(hi) = lw.moe.gu_host[e] {
                            gu_amx_tiles.push(nemochonk_amx_m1::MoeAmxTile {
                                fmt: hi.fmt,
                                codes_ptr: hi.codes_ptr,
                                codes_len: hi.codes_len,
                                scales_ptr: hi.scales_ptr,
                                lut_f16_ptr: hi.lut_f16_ptr,
                                wpr_pad: hi.wpr_pad,
                                cnt: c,
                                routes: r_arr,
                            });
                        }
                        if let Some(hi) = lw.moe.dn_host[e] {
                            dn_amx_tiles.push(nemochonk_amx_m1::MoeAmxTile {
                                fmt: hi.fmt,
                                codes_ptr: hi.codes_ptr,
                                codes_len: hi.codes_len,
                                scales_ptr: hi.scales_ptr,
                                lut_f16_ptr: hi.lut_f16_ptr,
                                wpr_pad: hi.wpr_pad,
                                cnt: c,
                                routes: r_arr,
                            });
                        }
                    }

                    // 1. Concurrent `gu`: GPU RTR [0..gpu_tile_end] + GPU NVFP4 [0..max_tiles] || Dual-AMX RTR [gpu_tile_end..max_tiles]
                    self.runner.begin()?;
                    if gpu_tile_end > 0 {
                        self.runner.dispatch(
                            cm_rtr,
                            &LamqMoeTiledPush {
                                x_rot_addr: self.rht_in_buf.addr(),
                                tiles_addr: self.moe_tiles.addr(),
                                desc_addr: lw.moe.gu_descs.addr(),
                                y_rtr_addr: self.moe_u.addr(),
                                m: (2 * f) as u32,
                                n: h as u32,
                                x_is_per_route: 0,
                                _pad: 0,
                            },
                            (2 * f).div_ceil(64) as u32,
                            gpu_tile_end as u32,
                            1,
                        );
                    }
                    self.runner.dispatch(
                        cm_nv,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.x_norm.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.gu_descs.addr(),
                            y_rtr_addr: self.w13_out.addr(),
                            m: (2 * f) as u32,
                            n: h as u32,
                            x_is_per_route: 0,
                            _pad: 0,
                        },
                        (2 * f).div_ceil(64) as u32,
                        max_tiles as u32,
                        1,
                    );
                    let t_gu = self.runner.submit_async()?;

                    let x_rot_f32: &[f32] = bytemuck::cast_slice(self.rht_in_buf.as_slice());
                    let moe_u_mut: &mut [f32] = unsafe {
                        std::slice::from_raw_parts_mut(self.moe_u.as_slice().as_ptr() as *mut f32, routes * 2 * f)
                    };
                    nemochonk_amx_m1::lamq_rtr_tiled32_moe_batch_f32(
                        &self.amx,
                        &gu_amx_tiles,
                        x_rot_f32,
                        false,
                        moe_u_mut,
                        2 * f,
                        h,
                    );
                    self.runner.wait_fence(t_gu)?;

                    // 2. Fused `gu_out RHT + capped_swiglu + dn_in RHT` on GPU
                    self.runner.begin()?;
                    self.runner.dispatch(
                        &self.pipes.moe_mid_fused,
                        &MoeMidFusedPush {
                            moe_u_addr: self.moe_u.addr(),
                            w13_addr: self.w13_out.addr(),
                            gu_signs_out_addr: lw.moe.gu_signs_out.addr(),
                            dn_signs_in_addr: lw.moe.dn_signs_in.addr(),
                            paley_72_addr: self.paley_72_f16.addr(),
                            paley_72_t_addr: self.paley_72_t_f16.addr(),
                            expert_ids_addr: self.expert_ids.addr(),
                            gu_descs_addr: lw.moe.gu_descs.addr(),
                            dn_descs_addr: lw.moe.dn_descs.addr(),
                            gammas_addr: self.expert_weights.addr(),
                            mid_out_addr: self.mid_buf.addr(),
                            rht_out_addr: self.rht_in_buf.addr(),
                            routes: routes as u32,
                            gate_cap: self.cfg.mlp_gate_softcap,
                            up_cap: self.cfg.mlp_up_softcap,
                            _pad: 0,
                        },
                        routes as u32,
                        1,
                        1,
                    );
                    self.runner.submit_and_wait()?;

                    // 3. Concurrent `dn`: GPU RTR [0..gpu_tile_end] + GPU NVFP4 [0..max_tiles] || Dual-AMX RTR [gpu_tile_end..max_tiles]
                    self.runner.begin()?;
                    if gpu_tile_end > 0 {
                        self.runner.dispatch(
                            cm_rtr,
                            &LamqMoeTiledPush {
                                x_rot_addr: self.rht_in_buf.addr(),
                                tiles_addr: self.moe_tiles.addr(),
                                desc_addr: lw.moe.dn_descs.addr(),
                                y_rtr_addr: self.moe_u.addr(),
                                m: h as u32,
                                n: f as u32,
                                x_is_per_route: 1,
                                _pad: 0,
                            },
                            h.div_ceil(64) as u32,
                            gpu_tile_end as u32,
                            1,
                        );
                    }
                    self.runner.dispatch(
                        cm_nv,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.mid_buf.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.dn_descs.addr(),
                            y_rtr_addr: self.w2_out.addr(),
                            m: h as u32,
                            n: f as u32,
                            x_is_per_route: 1,
                            _pad: 0,
                        },
                        h.div_ceil(64) as u32,
                        max_tiles as u32,
                        1,
                    );
                    let t_dn = self.runner.submit_async()?;

                    let x_dn_f32: &[f32] = bytemuck::cast_slice(self.rht_in_buf.as_slice());
                    let moe_dn_mut: &mut [f32] = unsafe {
                        std::slice::from_raw_parts_mut(self.moe_u.as_slice().as_ptr() as *mut f32, routes * h)
                    };
                    nemochonk_amx_m1::lamq_rtr_tiled32_moe_batch_f32(
                        &self.amx,
                        &dn_amx_tiles,
                        x_dn_f32,
                        true,
                        moe_dn_mut,
                        h,
                        f,
                    );
                    self.runner.wait_fence(t_dn)?;
                    self.runner.begin()?;
                } else {
                    self.runner.dispatch(
                        cm_rtr,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.rht_in_buf.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.gu_descs.addr(),
                            y_rtr_addr: self.moe_u.addr(),
                            m: (2 * f) as u32,
                            n: h as u32,
                            x_is_per_route: 0,
                            _pad: 0,
                        },
                        (2 * f).div_ceil(64) as u32,
                        max_tiles as u32,
                        1,
                    );
                    self.runner.dispatch(
                        cm_nv,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.x_norm.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.gu_descs.addr(),
                            y_rtr_addr: self.w13_out.addr(),
                            m: (2 * f) as u32,
                            n: h as u32,
                            x_is_per_route: 0,
                            _pad: 0,
                        },
                        (2 * f).div_ceil(64) as u32,
                        max_tiles as u32,
                        1,
                    );
                    self.runner.barrier();
                    self.runner.dispatch(
                        &self.pipes.moe_mid_fused_f16,
                        &MoeMidFusedPush {
                            moe_u_addr: self.moe_u.addr(),
                            w13_addr: self.w13_out.addr(),
                            gu_signs_out_addr: lw.moe.gu_signs_out.addr(),
                            dn_signs_in_addr: lw.moe.dn_signs_in.addr(),
                            paley_72_addr: self.paley_72_f16.addr(),
                            paley_72_t_addr: self.paley_72_t_f16.addr(),
                            expert_ids_addr: self.expert_ids.addr(),
                            gu_descs_addr: lw.moe.gu_descs.addr(),
                            dn_descs_addr: lw.moe.dn_descs.addr(),
                            gammas_addr: self.expert_weights.addr(),
                            mid_out_addr: self.mid_buf.addr(),
                            rht_out_addr: self.rht_in_buf.addr(),
                            routes: routes as u32,
                            gate_cap: self.cfg.mlp_gate_softcap,
                            up_cap: self.cfg.mlp_up_softcap,
                            _pad: 0,
                        },
                        routes as u32,
                        1,
                        1,
                    );
                    self.runner.barrier();
                    self.runner.dispatch(
                        cm_rtr,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.rht_in_buf.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.dn_descs.addr(),
                            y_rtr_addr: self.moe_u.addr(),
                            m: h as u32,
                            n: f as u32,
                            x_is_per_route: 1,
                            _pad: 0,
                        },
                        h.div_ceil(64) as u32,
                        max_tiles as u32,
                        1,
                    );
                    self.runner.dispatch(
                        cm_nv,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.mid_buf.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.dn_descs.addr(),
                            y_rtr_addr: self.w2_out.addr(),
                            m: h as u32,
                            n: f as u32,
                            x_is_per_route: 1,
                            _pad: 0,
                        },
                        h.div_ceil(64) as u32,
                        max_tiles as u32,
                        1,
                    );
                    self.runner.barrier();
                }
            } else {
                if m >= 2 {
                    self.runner.dispatch(
                        &self.pipes.lamq_moe_tiled,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.rht_in_buf.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.gu_descs.addr(),
                            y_rtr_addr: self.moe_u.addr(),
                            m: (2 * f) as u32,
                            n: h as u32,
                            x_is_per_route: 0,
                            _pad: 0,
                        },
                        (2 * f).div_ceil(192) as u32,
                        max_tiles as u32,
                        1,
                    );
                } else {
                    self.runner.dispatch(&self.pipes.lamq_moe_rtr, &gu_push, (2 * f).div_ceil(64) as u32, 8, m as u32);
                }
                self.runner.dispatch(&self.pipes.lamq_moe_nvfp4, &gu_push, (2 * f).div_ceil(4) as u32, 8, m as u32);
                self.runner.barrier();

                // Fused `gu_out RHT (2304)` + `capped_swiglu (1152)` + `dn_in RHT (1152)` (1 dispatch, 1 barrier, 0 w13 global traffic!)
                self.runner.dispatch(
                    &self.pipes.moe_mid_fused_f16,
                    &MoeMidFusedPush {
                        moe_u_addr: self.moe_u.addr(),
                        w13_addr: self.w13_out.addr(),
                        gu_signs_out_addr: lw.moe.gu_signs_out.addr(),
                        dn_signs_in_addr: lw.moe.dn_signs_in.addr(),
                        paley_72_addr: self.paley_72_f16.addr(),
                        paley_72_t_addr: self.paley_72_t_f16.addr(),
                        expert_ids_addr: self.expert_ids.addr(),
                        gu_descs_addr: lw.moe.gu_descs.addr(),
                        dn_descs_addr: lw.moe.dn_descs.addr(),
                        gammas_addr: self.expert_weights.addr(),
                        mid_out_addr: self.mid_buf.addr(),
                        rht_out_addr: self.rht_in_buf.addr(),
                        routes: routes as u32,
                        gate_cap: self.cfg.mlp_gate_softcap,
                        up_cap: self.cfg.mlp_up_softcap,
                        _pad: 0,
                    },
                    routes as u32,
                    1,
                    1,
                );
                self.runner.barrier();

                // Concurrent split-dispatch indirect MoE `dn` (reuses `moe_tiles` from `gu`!)
                let dn_push = LamqMoePush {
                    x_raw_addr: self.mid_buf.addr(),
                    x_rot_addr: self.rht_in_buf.addr(),
                    expert_ids_addr: self.expert_ids.addr(),
                    desc_addr: lw.moe.dn_descs.addr(),
                    y_rtr_addr: self.moe_u.addr(),
                    y_nvfp4_addr: self.w2_out.addr(),
                    t: m as u32,
                    m: h as u32,
                    n: f as u32,
                    x_is_per_route: 1,
                };
                if m >= 2 {
                    self.runner.dispatch(
                        &self.pipes.lamq_moe_tiled,
                        &LamqMoeTiledPush {
                            x_rot_addr: self.rht_in_buf.addr(),
                            tiles_addr: self.moe_tiles.addr(),
                            desc_addr: lw.moe.dn_descs.addr(),
                            y_rtr_addr: self.moe_u.addr(),
                            m: h as u32,
                            n: f as u32,
                            x_is_per_route: 1,
                            _pad: 0,
                        },
                        h.div_ceil(192) as u32,
                        max_tiles as u32,
                        1,
                    );
                } else {
                    self.runner.dispatch(&self.pipes.lamq_moe_rtr, &dn_push, h.div_ceil(64) as u32, 8, m as u32);
                }
                self.runner.dispatch(&self.pipes.lamq_moe_nvfp4, &dn_push, h.div_ceil(4) as u32, 8, m as u32);
                self.runner.barrier();
            }

            // RHT-out for RTR `dn` experts (automatically skips NVFP4!)
            self.rec_rht(
                self.moe_u.addr(),
                lw.moe.dn_signs_out.addr(),
                self.w2_out.addr(),
                routes,
                h,
                true,
                self.expert_ids.addr(),
                lw.moe.dn_descs.addr(),
            );
            self.runner.barrier();

            // Sum top-8 routes -> mlp_raw [m, H]
            self.runner.dispatch(
                &self.pipes.moe_combine,
                &MoeCombinePush {
                    route_out_addr: self.w2_out.addr(),
                    out_addr: self.mlp_raw.addr(),
                    tokens: m as u32,
                    dim: h as u32,
                },
                h.div_ceil(256) as u32,
                m as u32,
                1,
            );
            self.runner.barrier();

            // 9. Boundary block push + fused mlp_sconv & residual update
            if v.is_boundary {
                self.rec_copy(self.partial.addr(), self.blocks[num_blocks].addr(), mh4);
                self.runner.barrier();
                num_blocks += 1;
            }
            let mlp_s_off = ((2 * kv_dim + h) * 4) as u64;
            let partial_in = if v.is_boundary { 0 } else { self.partial.addr() };
            self.runner.dispatch(
                &self.pipes.sconv,
                &SconvPush {
                    x_addr: self.mlp_raw.addr(),
                    state_in_addr: s_in_base + mlp_s_off,
                    w_addr: lw.mlp_sconv_w.addr(),
                    dyn_addr: 0,
                    out_addr: self.partial.addr(),
                    state_out_addr: if s_out_base != 0 { s_out_base + mlp_s_off } else { 0 },
                    raw_out_addr: if raw_base != 0 { raw_base + mlp_s_off } else { 0 },
                    attn_in_addr: self.attn_conv.addr(),
                    partial_in_addr: partial_in,
                    tokens: m as u32,
                    width: h as u32,
                    head_dim: head_dim as u32,
                    state_stride: state_stride as u32,
                    is_dynamic: 0,
                    _pad: 0,
                },
                h.div_ceil(256) as u32,
                m as u32,
                1,
            );
            self.runner.barrier();
        }

        // 10. Final Block AttnRes -> Final RMSNorm
        let mut final_srcs = Vec::with_capacity(num_blocks + 1);
        for blk in self.blocks.iter().take(num_blocks) {
            final_srcs.push(blk.addr());
        }
        final_srcs.push(self.partial.addr());
        self.rec_attn_res(&final_srcs, 0, self.attn_res_out_q.addr(), self.streams_f32.addr(), m, 1);
        self.runner.barrier();

        self.runner.dispatch(
            &self.pipes.rmsnorm,
            &RmsNormPush {
                x_addr: self.streams_f32.addr(),
                w_addr: self.final_norm.addr(),
                out_addr: self.x_norm.addr(),
                rows: m as u32,
                dim: h as u32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            },
            m as u32,
            1,
            1,
        );
        self.runner.barrier();

        if capture_taps && tap_ids[3] == self.schedule.len() {
            let dst = self.taps.addr() + (3 * mh4) as u64;
            self.rec_copy(self.x_norm.addr(), dst, mh4);
            self.runner.barrier();
        }

        // 11. Bucketed 200K LAMQ LM Head (all 8 buckets batched in parallel) + Softcap 30.0
        let (logit_rows, hidden_addr) = if capture_all_logits {
            (m, self.x_norm.addr())
        } else {
            (1, self.x_norm.addr() + ((m - 1) * h * 4) as u64)
        };
        let v_unpad = self.cfg.unpadded_vocab_size;
        let v_pad = self.cfg.vocab_size;
        self.rec_head_project(hidden_addr, self.logits_f32.addr(), logit_rows);

        self.runner.dispatch(
            &self.pipes.head_softcap,
            &HeadSoftcapPush {
                logits_addr: self.logits_f32.addr(),
                vocab_size: v_unpad as u32,
                vocab_padded: v_pad as u32,
                t: logit_rows as u32,
                out_mult: 1.0,
                softcap: self.cfg.final_logit_softcapping,
                _pad: 0,
            },
            (logit_rows * v_pad).div_ceil(256) as u32,
            1,
            1,
        );

        let timing = self.runner.submit_and_wait()?;
        if !record_verify_sconv {
            self.sconv_cur ^= 1;
            self.pos += m;
        }
        if use_het {
            Ok((t_total.elapsed().as_secs_f64(), None))
        } else {
            Ok(timing)
        }
    }

    fn commit_sconv(&mut self, verify_tokens: usize, committed: usize) -> Result<(), String> {
        let visits = self.schedule.len();
        let state_stride = self.cfg.sconv_stride();
        let total = visits * 3 * state_stride;
        self.runner.begin()?;
        self.runner.dispatch(
            &self.pipes.sconv_commit,
            &SconvCommitPush {
                initial_state_addr: self.sconv_state[self.sconv_cur].addr(),
                raw_inputs_addr: self.sconv_raw_verify.addr(),
                dst_state_addr: self.sconv_state[1 - self.sconv_cur].addr(),
                visits: visits as u32,
                verify_tokens: verify_tokens as u32,
                state_stride: state_stride as u32,
                committed: committed as u32,
            },
            total.div_ceil(256) as u32,
            1,
            1,
        );
        self.runner.submit_and_wait()?;
        self.sconv_cur ^= 1;
        Ok(())
    }

    fn inject_dspark_taps(&mut self, tap_stride: usize, count: usize, start_pos: usize) -> Result<(), String> {
        let Some(ds) = &self.dspark else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let kv_dim = n_kv * self.cfg.head_dim;

        self.runner.begin()?;
        for l in 0..3 {
            let lw = &ds.layers[l];
            let a = ds.fuse_alpha[l];
            self.runner.dispatch(
                &self.pipes.dspark_mix,
                &DsparkMixPush {
                    taps_addr: self.taps.addr(),
                    weight_addr: lw.dflare_norm.addr(),
                    out_addr: ds.ctx_mixed.addr(),
                    a0: a[0],
                    a1: a[1],
                    a2: a[2],
                    a3: a[3],
                    rows: count as u32,
                    tap_row_stride: tap_stride as u32,
                    dim: h as u32,
                    eps: ds.rms_norm_eps,
                },
                count as u32,
                1,
                1,
            );
            self.runner.barrier();
            self.rec_bf16_gemv(ds.ctx_mixed.addr(), lw.kv_proj_ctx.addr(), ds.ctx_kv.addr(), count, 2 * kv_dim, h);
            self.runner.barrier();
            self.runner.dispatch(
                &self.pipes.dspark_rope_kv,
                &DsparkRopeKvPush {
                    in_addr: ds.ctx_kv.addr(),
                    q_norm_addr: 0,
                    k_norm_addr: lw.k_norm_ctx.addr(),
                    q_out_addr: 0,
                    k_cache_addr: ds.k_cache[l].addr(),
                    v_cache_addr: ds.v_cache[l].addr(),
                    rows: count as u32,
                    start_pos: start_pos as u32,
                    n_q: n_q as u32,
                    n_kv: n_kv as u32,
                    ring_cap: ds.ring_caps[l] as u32,
                    mode: 0,
                    eps: ds.rms_norm_eps,
                    rope_theta: ds.rope_theta,
                },
                n_kv as u32,
                count as u32,
                1,
            );
            self.runner.barrier();
        }

        let a3 = ds.fuse_alpha[3];
        self.runner.dispatch(
            &self.pipes.dspark_mix,
            &DsparkMixPush {
                taps_addr: self.taps.addr(),
                weight_addr: ds.markov_dflare_norm.addr(),
                out_addr: ds.f_rnn_batch.addr(),
                a0: a3[0],
                a1: a3[1],
                a2: a3[2],
                a3: a3[3],
                rows: count as u32,
                tap_row_stride: tap_stride as u32,
                dim: h as u32,
                eps: ds.rms_norm_eps,
            },
            count as u32,
            1,
            1,
        );
        self.runner.barrier();
        self.rec_copy(
            ds.f_rnn_batch.addr() + ((count - 1) * h * 4) as u64,
            ds.last_f_rnn.addr(),
            h * 4,
        );
        self.runner.submit_and_wait()?;
        Ok(())
    }

    fn propose_dspark(&mut self, anchor_id: u32, frontier: usize, k_draft: usize) -> Result<Vec<u32>, String> {
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_dim = n_q * self.cfg.head_dim;
        let kv_dim = n_kv * self.cfg.head_dim;
        let v_unpad = self.cfg.unpadded_vocab_size;
        let v_pad = self.cfg.vocab_size;

        // 1. Anchor embed on CPU -> unified memory
        {
            let row = self.host_embed.decode_row_f32(anchor_id);
            let dst: &mut [f32] = bytemuck::cast_slice_mut(&mut self.embed_in.as_mut_slice()[..h * 4]);
            dst.copy_from_slice(&row);
        }

        let (blk, f, rank, gamma) = {
            let ds = self.dspark.as_ref().ok_or("dspark not loaded")?;
            (ds.block_size, ds.intermediate_size, ds.markov_rank, k_draft.min(ds.block_size - 1))
        };

        // 2. Run ALL 3 BF16 DSpark layers + final norm + LAMQ base unembed in ONE command buffer!
        {
            let ds = self.dspark.as_ref().unwrap();
            self.runner.begin()?;
            self.runner.dispatch(
                &self.pipes.rmsnorm,
                &RmsNormPush {
                    x_addr: self.embed_in.addr(),
                    w_addr: self.embed_norm.addr(),
                    out_addr: ds.blk_x.addr(),
                    rows: 1,
                    dim: h as u32,
                    eps: self.cfg.rms_norm_eps,
                    _pad: 0,
                },
                1,
                1,
                1,
            );
            for col in 1..blk {
                self.rec_copy(ds.mask_embed.addr(), ds.blk_x.addr() + (col * h * 4) as u64, h * 4);
            }
            self.runner.barrier();

            for l in 0..3 {
                let lw = &ds.layers[l];
                let win = if ds.local_layers[l] { ds.sliding_window } else { 0 };
                self.runner.dispatch(
                    &self.pipes.rmsnorm,
                    &RmsNormPush {
                        x_addr: ds.blk_x.addr(),
                        w_addr: lw.input_layernorm.addr(),
                        out_addr: ds.blk_norm.addr(),
                        rows: blk as u32,
                        dim: h as u32,
                        eps: ds.rms_norm_eps,
                        _pad: 0,
                    },
                    blk as u32,
                    1,
                    1,
                );
                self.runner.barrier();
                self.rec_bf16_gemv(ds.blk_norm.addr(), lw.qkv_proj.addr(), ds.blk_qkv.addr(), blk, q_dim + 2 * kv_dim, h);
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.dspark_rope_kv,
                    &DsparkRopeKvPush {
                        in_addr: ds.blk_qkv.addr(),
                        q_norm_addr: lw.q_norm.addr(),
                        k_norm_addr: lw.k_norm.addr(),
                        q_out_addr: ds.blk_q.addr(),
                        k_cache_addr: ds.k_cache[l].addr(),
                        v_cache_addr: ds.v_cache[l].addr(),
                        rows: blk as u32,
                        start_pos: frontier as u32,
                        n_q: n_q as u32,
                        n_kv: n_kv as u32,
                        ring_cap: ds.ring_caps[l] as u32,
                        mode: 1,
                        eps: ds.rms_norm_eps,
                        rope_theta: ds.rope_theta,
                    },
                    (n_q + n_kv) as u32,
                    blk as u32,
                    1,
                );
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.dspark_attn,
                    &DsparkAttnPush {
                        q_addr: ds.blk_q.addr(),
                        k_cache_addr: ds.k_cache[l].addr(),
                        v_cache_addr: ds.v_cache[l].addr(),
                        out_addr: ds.blk_attn.addr(),
                        block_size: blk as u32,
                        frontier: frontier as u32,
                        n_q: n_q as u32,
                        n_kv: n_kv as u32,
                        window_size: win as u32,
                        ring_cap: ds.ring_caps[l] as u32,
                    },
                    n_q as u32,
                    blk as u32,
                    1,
                );
                self.runner.barrier();
                self.rec_bf16_gemv(ds.blk_attn.addr(), lw.o_proj.addr(), ds.blk_sub.addr(), blk, h, q_dim);
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.dspark_ops,
                    &DsparkOpsPush {
                        p0: ds.blk_x.addr(),
                        p1: ds.blk_sub.addr(),
                        p2: 0,
                        p3: 0,
                        p4: 0,
                        mode: 1,
                        n0: (blk * h) as u32,
                        n1: 0,
                        n2: 0,
                        f0: 0.0,
                        _pad: 0,
                    },
                    (blk * h).div_ceil(256) as u32,
                    1,
                    1,
                );
                self.runner.barrier();

                self.runner.dispatch(
                    &self.pipes.rmsnorm,
                    &RmsNormPush {
                        x_addr: ds.blk_x.addr(),
                        w_addr: lw.post_attention_layernorm.addr(),
                        out_addr: ds.blk_norm.addr(),
                        rows: blk as u32,
                        dim: h as u32,
                        eps: ds.rms_norm_eps,
                        _pad: 0,
                    },
                    blk as u32,
                    1,
                    1,
                );
                self.runner.barrier();
                self.rec_bf16_gemv(ds.blk_norm.addr(), lw.gate_up_proj.addr(), ds.blk_gu.addr(), blk, 2 * f, h);
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.dspark_ops,
                    &DsparkOpsPush {
                        p0: ds.blk_gu.addr(),
                        p1: ds.blk_mid.addr(),
                        p2: 0,
                        p3: 0,
                        p4: 0,
                        mode: 0,
                        n0: blk as u32,
                        n1: f as u32,
                        n2: 0,
                        f0: 0.0,
                        _pad: 0,
                    },
                    (blk * f).div_ceil(256) as u32,
                    1,
                    1,
                );
                self.runner.barrier();
                self.rec_bf16_gemv(ds.blk_mid.addr(), lw.down_proj.addr(), ds.blk_sub.addr(), blk, h, f);
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.dspark_ops,
                    &DsparkOpsPush {
                        p0: ds.blk_x.addr(),
                        p1: ds.blk_sub.addr(),
                        p2: 0,
                        p3: 0,
                        p4: 0,
                        mode: 1,
                        n0: (blk * h) as u32,
                        n1: 0,
                        n2: 0,
                        f0: 0.0,
                        _pad: 0,
                    },
                    (blk * h).div_ceil(256) as u32,
                    1,
                    1,
                );
                self.runner.barrier();
            }

            // Final norm on draft rows 1..=gamma + base unembed [gamma, v_pad] FP32
            self.runner.dispatch(
                &self.pipes.rmsnorm,
                &RmsNormPush {
                    x_addr: ds.blk_x.addr() + (h * 4) as u64,
                    w_addr: ds.norm.addr(),
                    out_addr: ds.blk_norm.addr(),
                    rows: gamma as u32,
                    dim: h as u32,
                    eps: ds.rms_norm_eps,
                    _pad: 0,
                },
                gamma as u32,
                1,
                1,
            );
            self.runner.barrier();
            self.rec_head_project(ds.blk_norm.addr(), ds.base_logits.addr(), gamma);
            self.runner.submit_and_wait()?;
        }

        // 3. Rank-256 Markov RNN roll-out for `step in 0..gamma`
        self.dspark.as_mut().unwrap().rnn_state[0].zero();
        let mut prev_tok = anchor_id;
        let mut drafts = Vec::with_capacity(gamma);
        for step in 0..gamma {
            let ds = self.dspark.as_ref().unwrap();
            let (st_in, st_out) = if (step & 1) == 0 {
                (ds.rnn_state[0].addr(), ds.rnn_state[1].addr())
            } else {
                (ds.rnn_state[1].addr(), ds.rnn_state[0].addr())
            };
            let hidden_step = ds.blk_norm.addr() + (step * h * 4) as u64;
            let total_in = 2 * rank + 2 * h;
            self.runner.begin()?;
            self.runner.dispatch(
                &self.pipes.dspark_ops,
                &DsparkOpsPush {
                    p0: st_in,
                    p1: ds.markov_w1.addr(),
                    p2: hidden_step,
                    p3: ds.last_f_rnn.addr(),
                    p4: ds.rnn_in.addr(),
                    mode: 2,
                    n0: prev_tok,
                    n1: rank as u32,
                    n2: h as u32,
                    f0: 0.0,
                    _pad: 0,
                },
                total_in.div_ceil(256) as u32,
                1,
                1,
            );
            self.runner.barrier();
            self.rec_bf16_gemv(ds.rnn_in.addr(), ds.rnn_proj_w.addr(), ds.rnn_proj.addr(), 1, 3 * rank, total_in);
            self.runner.barrier();
            self.runner.dispatch(
                &self.pipes.dspark_ops,
                &DsparkOpsPush {
                    p0: ds.rnn_proj.addr(),
                    p1: ds.rnn_proj_b.addr(),
                    p2: st_in,
                    p3: st_out,
                    p4: ds.rnn_latent.addr(),
                    mode: 3,
                    n0: rank as u32,
                    n1: 0,
                    n2: 0,
                    f0: 0.0,
                    _pad: 0,
                },
                rank.div_ceil(256) as u32,
                1,
                1,
            );
            self.runner.barrier();
            self.rec_bf16_gemv(ds.rnn_latent.addr(), ds.fold_weight.addr(), ds.bias_logits.addr(), 1, v_unpad, rank);
            self.runner.barrier();
            self.runner.dispatch(
                &self.pipes.dspark_ops,
                &DsparkOpsPush {
                    p0: ds.base_logits.addr() + (step * v_pad * 4) as u64,
                    p1: ds.bias_logits.addr(),
                    p2: ds.fold_bias.addr(),
                    p3: ds.step_logits.addr(),
                    p4: 0,
                    mode: 4,
                    n0: v_unpad as u32,
                    n1: 0,
                    n2: 0,
                    f0: self.cfg.final_logit_softcapping,
                    _pad: 0,
                },
                v_unpad.div_ceil(256) as u32,
                1,
                1,
            );
            self.runner.submit_and_wait()?;

            let sl: &[f32] = bytemuck::cast_slice(&self.dspark.as_ref().unwrap().step_logits.as_slice()[..v_unpad * 4]);
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &val) in sl.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_i = i;
                }
            }
            let next_id = best_i as u32;
            drafts.push(next_id);
            prev_tok = next_id;
        }
        Ok(drafts)
    }

    pub fn logits_row(&self, col: usize) -> &[f32] {
        let v_pad = self.cfg.vocab_size;
        let all: &[f32] = bytemuck::cast_slice(self.logits_f32.as_slice());
        &all[col * v_pad..col * v_pad + self.cfg.unpadded_vocab_size]
    }

    pub fn argmax_col(&self, col: usize) -> (u32, f32) {
        let row = self.logits_row(col);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        (best_i as u32, best_v)
    }

    pub fn topk_col(&self, col: usize, k: usize) -> Vec<(u32, f32)> {
        let row = self.logits_row(col);
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for (i, &v) in row.iter().enumerate() {
            if top.len() < k || v > top[top.len() - 1].1 {
                top.push((i as u32, v));
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        top
    }

    pub fn prefill_prompt_ex(&mut self, ids: &[u32], with_dspark: bool) -> Result<(u32, f64), String> {
        self.reset_state();
        let use_ds = with_dspark && self.dspark.is_some();
        let mut total_s = 0.0;
        let mut offset = 0usize;
        while offset < ids.len() {
            let chunk = (ids.len() - offset).min(MAX_BATCH);
            let t0 = Instant::now();
            self.forward_tokens_ex(&ids[offset..offset + chunk], false, use_ds, false)?;
            if use_ds {
                self.inject_dspark_taps(chunk, chunk, offset)?;
            }
            total_s += t0.elapsed().as_secs_f64();
            offset += chunk;
        }
        Ok((self.argmax_col(0).0, total_s))
    }

    pub fn prefill_prompt(&mut self, ids: &[u32]) -> Result<(u32, f64), String> {
        self.prefill_prompt_ex(ids, false)
    }

    pub fn generate_greedy(&mut self, prompt_ids: &[u32], max_new_tokens: usize) -> Result<GenerateStats, String> {
        self.generate_greedy_ex(prompt_ids, max_new_tokens, 0)
    }

    /// Greedy generation with optional 3-layer DSpark speculative decoding (`k_draft = 0` disables DSpark,
    /// `k_draft = 1..=7` drafts `k_draft` tokens and verifies `k_draft + 1` tokens in one target pass!).
    pub fn generate_greedy_ex(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        k_draft: usize,
    ) -> Result<GenerateStats, String> {
        let use_ds = k_draft > 0 && self.dspark.is_some();
        let (first_tok, prefill_secs) = self.prefill_prompt_ex(prompt_ids, use_ds)?;
        let mut tokens = Vec::with_capacity(max_new_tokens);
        tokens.push(first_tok);
        let mut cur = first_tok;

        if !use_ds {
            let mut decode_secs = 0.0;
            while tokens.len() < max_new_tokens && cur != self.cfg.eos_token_id {
                let (w, _) = self.forward_tokens(&[cur], false)?;
                decode_secs += w;
                cur = self.argmax_col(0).0;
                tokens.push(cur);
            }
            return Ok(GenerateStats {
                tokens,
                prefill_secs,
                decode_secs,
                rounds: 0,
                total_drafted: 0,
                total_accepted: 0,
            });
        }

        let mut decode_secs = 0.0;
        let mut rounds = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;

        while tokens.len() < max_new_tokens && cur != self.cfg.eos_token_id {
            let rem = max_new_tokens - tokens.len();
            let k = k_draft.min(7).min(rem.saturating_sub(1));
            if k == 0 {
                let t0 = Instant::now();
                self.forward_tokens(&[cur], false)?;
                decode_secs += t0.elapsed().as_secs_f64();
                cur = self.argmax_col(0).0;
                tokens.push(cur);
                break;
            }

            let t0 = Instant::now();
            let frontier = self.pos;
            let drafts = self.propose_dspark(cur, frontier, k)?;
            let mut verify_seq = Vec::with_capacity(1 + k);
            verify_seq.push(cur);
            verify_seq.extend_from_slice(&drafts);
            let m = verify_seq.len();

            self.forward_tokens_ex(&verify_seq, true, true, true)?;
            let mut matched = 0usize;
            let mut next_tok = self.argmax_col(0).0;
            for (i, &d_tok) in drafts.iter().enumerate() {
                if next_tok == d_tok {
                    matched += 1;
                    tokens.push(d_tok);
                    if d_tok == self.cfg.eos_token_id || tokens.len() >= max_new_tokens {
                        break;
                    }
                    next_tok = self.argmax_col(i + 1).0;
                } else {
                    break;
                }
            }
            let committed = (matched + 1).min(m);
            self.commit_sconv(m, committed)?;
            self.inject_dspark_taps(m, committed, frontier)?;
            self.pos = frontier + committed;
            decode_secs += t0.elapsed().as_secs_f64();

            rounds += 1;
            total_drafted += k;
            total_accepted += matched;

            if tokens.len() < max_new_tokens && *tokens.last().unwrap() != self.cfg.eos_token_id {
                tokens.push(next_tok);
                cur = next_tok;
            } else {
                break;
            }
        }

        Ok(GenerateStats {
            tokens,
            prefill_secs,
            decode_secs,
            rounds,
            total_drafted,
            total_accepted,
        })
    }

    /// Verify exact GPU parity of `lamq_rht`, `lamq_rtr_gemv`, `lamq_lm_gemv`, and `lamq_nvfp4_gemv`
    /// against CPU FP32 reference decoders on real checkpoint weights!
    pub fn verify_kernels_vs_cpu(&mut self) -> Result<(), String> {
        println!("=== Verifying Inkling-2 LAMQ Vulkan Shaders vs CPU FP32 Reference ===");

        // 1. Sylvester ⊗ Paley RHT (2304=32*72, 3072=256*12, 1024=1024*1) — both rht_in & rht_out
        for &dim in &[1024usize, 2304, 3072] {
            let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.0137).sin()).collect();
            let signs: Vec<i8> = (0..dim).map(|i| if (i * 7 + 3) % 3 == 0 { -1 } else { 1 }).collect();
            let x_buf = upload_raw(&self.ctx, bytemuck::cast_slice(&x))?;
            let s_buf = upload_raw(&self.ctx, bytemuck::cast_slice(&signs))?;
            let out_buf = self.ctx.alloc_buffer(dim * 4)?;

            for is_out in [false, true] {
                let cpu = rht_cpu_f32(&x, Some(&signs), is_out)?;
                self.runner.begin()?;
                self.rec_rht(x_buf.addr(), s_buf.addr(), out_buf.addr(), 1, dim, is_out, 0, 0);
                self.runner.submit_and_wait()?;
                let gpu: &[f32] = bytemuck::cast_slice(&out_buf.as_slice()[..dim * 4]);
                let max_err = cpu
                    .iter()
                    .zip(gpu.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("  [parity] lamq_rht (dim={dim}, out={is_out}): max_err={max_err:.2e}");
                if max_err > 1e-4 {
                    return Err(format!("lamq_rht parity failed: dim={dim}, max_err={max_err}"));
                }
            }
        }

        // 2. Real Layer 0 `q_proj` (`rtr*`) GPU vs CPU FP32
        {
            let lin = &self.layers[0].q_proj;
            let spec = lin.format.rtr_spec().ok_or("layer 0 q_proj not rtr")?;
            let x: Vec<f32> = (0..lin.n).map(|i| ((i as f32) * 0.023).cos() * 0.5).collect();
            let x_buf = upload_raw(&self.ctx, bytemuck::cast_slice(&x))?;
            let y_buf = self.ctx.alloc_buffer(lin.m * 4)?;
            self.runner.begin()?;
            self.rec_lamq_linear(lin, x_buf.addr(), y_buf.addr(), 1);
            self.runner.submit_and_wait()?;
            let gpu: &[f32] = bytemuck::cast_slice(&y_buf.as_slice()[..lin.m * 4]);

            // CPU FP32 reference (untile padded Row-Tiled-32 codes `[M/32, wpr+3, 32]`)
            let sin: &[i8] = bytemuck::cast_slice(&lin.signs_in.as_slice()[..lin.n]);
            let x_rot = rht_cpu_f32(&x, Some(sin), false)?;
            let wpr = spec.wpr(lin.n);
            let wpr_pad = wpr + RTR_WPR_PAD;
            let n_tiles = lin.m.div_ceil(32);
            let tiled_u32 = read_u32_vec(&lin.codes.as_slice()[..n_tiles * wpr_pad * 32 * 4]);
            let scales_u16 = read_u16_vec(&lin.scales.as_slice()[..lin.m * 2]);
            let lut = &self.luts_cpu_f32[&lin.format];
            let mut u_cpu = vec![0.0f32; lin.m];
            let mut row_words = vec![0u32; wpr];
            for m in 0..lin.m {
                let tile = m / 32;
                let lane = m % 32;
                for (w, slot) in row_words.iter_mut().enumerate() {
                    *slot = tiled_u32[(tile * wpr_pad + w) * 32 + lane];
                }
                let sc = f16::from_bits(scales_u16[m]).to_f32();
                let wrow = decode_rtr_row_f32(&row_words, sc, lut, spec, lin.n);
                u_cpu[m] = wrow.iter().zip(x_rot.iter()).map(|(a, b)| a * b).sum();
            }
            let y_cpu = if lin.out_rot {
                let sout: &[i8] = bytemuck::cast_slice(&lin.signs_out.as_ref().unwrap().as_slice()[..lin.m]);
                rht_cpu_f32(&u_cpu, Some(sout), true)?
            } else {
                u_cpu
            };
            let max_err = y_cpu.iter().zip(gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  [parity] lamq_rtr_gemv (layer0 q_proj {:?}, {}x{}): max_err={max_err:.2e}", lin.format, lin.m, lin.n);
            if max_err > 1e-3 {
                return Err(format!("lamq_rtr_gemv parity failed: max_err={max_err}"));
            }
        }

        // 3. Real `head_buckets[0]` (`lm8`) GPU vs CPU FP32
        {
            let b = &self.head_buckets[0];
            if let Some(bits) = b.format.lm_bits() {
                let n = self.cfg.hidden_size;
                let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin() * 0.4).collect();
                let x_buf = upload_raw(&self.ctx, bytemuck::cast_slice(&x))?;
                let y_buf = self.ctx.alloc_buffer(b.rows * 4)?;
                self.runner.begin()?;
                self.runner.dispatch(
                    &self.pipes.lamq_lm_gemv,
                    &LamqLmPush {
                        x_addr: x_buf.addr(),
                        codes_addr: b.codes.addr(),
                        scales_addr: b.scales.addr(),
                        levels_addr: b.levels.as_ref().unwrap().addr(),
                        y_addr: y_buf.addr(),
                        order_addr: 0,
                        t: 1,
                        m: b.rows as u32,
                        n: n as u32,
                        row_bytes: b.row_bytes as u32,
                        bits: bits as u32,
                        y_stride: b.rows as u32,
                    },
                    b.rows.div_ceil(8) as u32,
                    1,
                    1,
                );
                self.runner.submit_and_wait()?;
                let gpu: &[f32] = bytemuck::cast_slice(&y_buf.as_slice()[..b.rows * 4]);

                let levels = read_f32_vec(&b.levels.as_ref().unwrap().as_slice()[..(1 << bits) * 4]);
                let scales_u16 = read_u16_vec(&b.scales.as_slice()[..b.rows * 2]);
                let codes = &b.codes.as_slice()[..b.rows * b.row_bytes];
                let mut max_err = 0.0f32;
                for m in 0..b.rows.min(64) {
                    let sc = f16::from_bits(scales_u16[m]).to_f32();
                    let wrow = decode_lm_row_f32(&codes[m * b.row_bytes..(m + 1) * b.row_bytes], sc, &levels, bits, n);
                    let ref_v: f32 = wrow.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((ref_v - gpu[m]).abs());
                }
                println!("  [parity] lamq_lm_gemv (head b0 {:?}, {}x{}): max_err={max_err:.2e}", b.format, b.rows, n);
                if max_err > 1e-3 {
                    return Err(format!("lamq_lm_gemv parity failed: max_err={max_err}"));
                }
            }
        }

        // 3b. Real Layer 6 `k_proj` (`lm5`) & `o_proj` (`lm6`) vectorized GPU vs CPU FP32!
        for (name, lin) in [
            ("layer6 k_proj", &self.layers[6].k_proj),
            ("layer6 o_proj", &self.layers[6].o_proj),
        ] {
            if let Some(bits) = lin.format.lm_bits() {
                let x: Vec<f32> = (0..lin.n).map(|i| ((i as f32) * 0.019).cos() * 0.4).collect();
                let x_buf = upload_raw(&self.ctx, bytemuck::cast_slice(&x))?;
                let y_buf = self.ctx.alloc_buffer(lin.m * 4)?;
                self.runner.begin()?;
                self.rec_lm_dispatch(
                    x_buf.addr(),
                    lin.codes.addr(),
                    lin.scales.addr(),
                    lin.levels.as_ref().unwrap().addr(),
                    y_buf.addr(),
                    0,
                    1,
                    lin.m,
                    lin.n,
                    lin.row_bytes,
                    bits,
                    lin.m,
                );
                self.runner.submit_and_wait()?;
                let gpu: &[f32] = bytemuck::cast_slice(&y_buf.as_slice()[..lin.m * 4]);
                let levels = read_f32_vec(&lin.levels.as_ref().unwrap().as_slice()[..(1 << bits) * 4]);
                let scales_u16 = read_u16_vec(&lin.scales.as_slice()[..lin.m * 2]);
                let codes = &lin.codes.as_slice()[..lin.m * lin.row_bytes];
                let mut max_err = 0.0f32;
                for m in 0..lin.m.min(64) {
                    let sc = f16::from_bits(scales_u16[m]).to_f32();
                    let wrow = decode_lm_row_f32(&codes[m * lin.row_bytes..(m + 1) * lin.row_bytes], sc, &levels, bits, lin.n);
                    let ref_v: f32 = wrow.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((ref_v - gpu[m]).abs());
                }
                println!("  [parity] lamq_lm_gemv ({name} {:?}, {}x{}): max_err={max_err:.2e}", lin.format, lin.m, lin.n);
                if max_err > 1e-3 {
                    return Err(format!("lamq_lm_gemv {name} parity failed: max_err={max_err}"));
                }
            }
        }

        // 4. Real NVFP4 Passthrough Expert GPU vs CPU FP32 (first layer that has NVFP4!)
        if let Some((l_idx, (c_addr, s_addr, outer, m, n))) = self
            .layers
            .iter()
            .enumerate()
            .find_map(|(i, lw)| lw.moe.sample_nvfp4.map(|v| (i, v)))
        {
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
            let x_buf = upload_raw(&self.ctx, bytemuck::cast_slice(&x))?;
            let y_buf = self.ctx.alloc_buffer(m * 4)?;
            self.runner.begin()?;
            self.runner.dispatch(
                &self.pipes.lamq_nvfp4_gemv,
                &LamqNvfp4Push {
                    x_addr: x_buf.addr(),
                    codes_addr: c_addr,
                    scales_addr: s_addr,
                    y_addr: y_buf.addr(),
                    t: 1,
                    m: m as u32,
                    n: n as u32,
                    outer_scale: outer,
                },
                m.div_ceil(4) as u32,
                1,
                1,
            );
            self.runner.submit_and_wait()?;
            let gpu: &[f32] = bytemuck::cast_slice(&y_buf.as_slice()[..m * 4]);

            // Locate matching UnifiedBuffer slice in `_bucket_bufs` for CPU reference
            let lw = &self.layers[l_idx];
            let c_slice = lw.moe._bucket_bufs.iter().find(|b| b.addr() == c_addr).unwrap().as_slice();
            let s_slice = lw.moe._bucket_bufs.iter().find(|b| b.addr() == s_addr).unwrap().as_slice();
            let n_grp = n / 16;
            let mut max_err = 0.0f32;
            for row in 0..m.min(64) {
                let mut acc = 0.0f32;
                for grp in 0..n_grp {
                    let sc = e4m3fn_lamq_to_f32(s_slice[row * n_grp + grp]);
                    let mut sub = 0.0f32;
                    for j in 0..8 {
                        let byte = c_slice[row * (n / 2) + grp * 8 + j];
                        sub += x[grp * 16 + 2 * j] * E2M1_TABLE[(byte & 0xF) as usize];
                        sub += x[grp * 16 + 2 * j + 1] * E2M1_TABLE[(byte >> 4) as usize];
                    }
                    acc += sub * sc;
                }
                let ref_v = acc * outer;
                max_err = max_err.max((ref_v - gpu[row]).abs());
            }
            println!("  [parity] lamq_nvfp4_gemv (layer{l_idx}, {m}x{n}): max_err={max_err:.2e}");
            if max_err > 1e-3 {
                return Err(format!("lamq_nvfp4_gemv parity failed: max_err={max_err}"));
            }
        }

        // 5. Tokenizer sanity: exact oracle token IDs for "What is 17 * 29?"
        let enc = self.tokenizer.encode("What is 17 * 29?");
        let expected = [1775u32, 149884, 220, 68107, 196987, 220, 68237, 30];
        println!("  [parity] tokenizer(\"What is 17 * 29?\") = {enc:?} (ref: {expected:?})");
        if enc != expected {
            return Err(format!("tokenizer mismatch: got {enc:?}, expected {expected:?}"));
        }

        Ok(())
    }

    /// Stage-by-stage GPU timing breakdown for 1 decode token (`T = 1`) on M1 Pro!
    pub fn profile_stages(&mut self) -> Result<(), String> {
        self.reset_state();
        for _ in 0..3 {
            self.forward_tokens(&[1775], false)?;
        }
        let mut wall_sum = 0.0;
        let mut gpu_sum = 0.0;
        let iters = 10usize;
        for _ in 0..iters {
            let (w, g) = self.forward_tokens(&[1775], false)?;
            wall_sum += w;
            gpu_sum += g.unwrap_or(w);
        }
        let full_ms = (gpu_sum / iters as f64) * 1e3;
        println!(
            "=== Inkling-2-Mini-LAMQ Stage Profile (T=1, avg {iters} iters) ===\n  Full 48-visit + 200K head: wall={:.2} ms ({:.2} tok/s), gpu={:.2} ms ({:.2} tok/s)",
            (wall_sum / iters as f64) * 1e3,
            iters as f64 / wall_sum,
            full_ms,
            iters as f64 / gpu_sum
        );

        // Micro-time individual stages across all 48 visits (single-CB isolated dispatches):
        let h = self.cfg.hidden_size;
        let f = self.cfg.intermediate_size;

        // A. 48x Dense LAMQ Attention Linears (batched Q,R,G,K,V + O)
        self.runner.begin()?;
        for visit_idx in 0..self.schedule.len() {
            let lw = &self.layers[self.schedule[visit_idx].physical_layer];
            self.rec_lamq_attn_qrgkv(lw, self.x_norm.addr(), self.x_norm.addr(), self.x_norm.addr(), 1);
            self.rec_lamq_linear(&lw.o_proj, self.attn_out.addr(), self.attn_proj.addr(), 1);
        }
        let (dw, dg) = self.runner.submit_and_wait()?;
        println!("  48x Dense LAMQ Linears (Q,K,V,R,G,O): {:.2} ms", dg.unwrap_or(dw) * 1e3);

        // B. 48x Indirect MoE (8 active experts: gu + mid + dn + RHT) — A/B SG=8/SK=4 vs SG=8/SK=2!
        for (label, pipe, tiles_per_wg) in [
            ("SG8_SK4", &self.pipes.lamq_moe_rtr, 64usize),
            ("SG8_SK2", &self.pipes.lamq_moe_rtr_p1, 128usize),
        ] {
            self.runner.begin()?;
            for visit_idx in 0..self.schedule.len() {
                let lw = &self.layers[self.schedule[visit_idx].physical_layer];
                self.rec_rht_ex(self.x_norm.addr(), lw.moe.gu_signs_in.addr(), self.rht_in_buf.addr(), 1, h, false, true, 0, 0);
                self.runner.barrier();
                let gu_push = LamqMoePush {
                    x_raw_addr: self.x_norm.addr(),
                    x_rot_addr: self.rht_in_buf.addr(),
                    expert_ids_addr: self.expert_ids.addr(),
                    desc_addr: lw.moe.gu_descs.addr(),
                    y_rtr_addr: self.moe_u.addr(),
                    y_nvfp4_addr: self.w13_out.addr(),
                    t: 1,
                    m: (2 * f) as u32,
                    n: h as u32,
                    x_is_per_route: 0,
                };
                self.runner.dispatch(pipe, &gu_push, (2 * f).div_ceil(tiles_per_wg) as u32, 8, 1);
                self.runner.dispatch(&self.pipes.lamq_moe_nvfp4, &gu_push, (2 * f).div_ceil(4) as u32, 8, 1);
                self.runner.barrier();
                self.runner.dispatch(
                    &self.pipes.moe_mid_fused_f16,
                    &MoeMidFusedPush {
                        moe_u_addr: self.moe_u.addr(),
                        w13_addr: self.w13_out.addr(),
                        gu_signs_out_addr: lw.moe.gu_signs_out.addr(),
                        dn_signs_in_addr: lw.moe.dn_signs_in.addr(),
                        paley_72_addr: self.paley_72_f16.addr(),
                        paley_72_t_addr: self.paley_72_t_f16.addr(),
                        expert_ids_addr: self.expert_ids.addr(),
                        gu_descs_addr: lw.moe.gu_descs.addr(),
                        dn_descs_addr: lw.moe.dn_descs.addr(),
                        gammas_addr: self.expert_weights.addr(),
                        mid_out_addr: self.mid_buf.addr(),
                        rht_out_addr: self.rht_in_buf.addr(),
                        routes: 8,
                        gate_cap: self.cfg.mlp_gate_softcap,
                        up_cap: self.cfg.mlp_up_softcap,
                        _pad: 0,
                    },
                    8,
                    1,
                    1,
                );
                self.runner.barrier();
                let dn_push = LamqMoePush {
                    x_raw_addr: self.mid_buf.addr(),
                    x_rot_addr: self.rht_in_buf.addr(),
                    expert_ids_addr: self.expert_ids.addr(),
                    desc_addr: lw.moe.dn_descs.addr(),
                    y_rtr_addr: self.moe_u.addr(),
                    y_nvfp4_addr: self.w2_out.addr(),
                    t: 1,
                    m: h as u32,
                    n: f as u32,
                    x_is_per_route: 1,
                };
                self.runner.dispatch(pipe, &dn_push, h.div_ceil(tiles_per_wg) as u32, 8, 1);
                self.runner.dispatch(&self.pipes.lamq_moe_nvfp4, &dn_push, h.div_ceil(4) as u32, 8, 1);
                self.runner.barrier();
                self.rec_rht(self.moe_u.addr(), lw.moe.dn_signs_out.addr(), self.w2_out.addr(), 8, h, true, self.expert_ids.addr(), lw.moe.dn_descs.addr());
                self.runner.barrier();
            }
            let (mw, mg) = self.runner.submit_and_wait()?;
            println!("  48x Active MoE ({label} gu+mid+dn+RHT): {:.2} ms", mg.unwrap_or(mw) * 1e3);
        }

        // C. 48x RHT-only (to isolate RHT cost vs RTR/MoE GEMV!)
        self.runner.begin()?;
        for visit_idx in 0..self.schedule.len() {
            let lw = &self.layers[self.schedule[visit_idx].physical_layer];
            self.rec_rht(self.x_norm.addr(), lw.moe.gu_signs_in.addr(), self.rht_in_buf.addr(), 1, h, false, 0, 0);
            self.rec_rht(self.moe_u.addr(), lw.moe.gu_signs_out.addr(), self.w13_out.addr(), 8, 2 * f, true, 0, 0);
            self.rec_rht(self.mid_buf.addr(), lw.moe.dn_signs_in.addr(), self.rht_in_buf.addr(), 8, f, false, 0, 0);
            self.rec_rht(self.moe_u.addr(), lw.moe.dn_signs_out.addr(), self.w2_out.addr(), 8, h, true, 0, 0);
            self.runner.barrier();
        }
        let (rw, rg) = self.runner.submit_and_wait()?;
        println!("  48x MoE RHT-only (25 rows/visit):     {:.2} ms", rg.unwrap_or(rw) * 1e3);

        // D. 200K Bucketed LAMQ LM Head (batched 8-bucket parallel!)
        self.runner.begin()?;
        let v_pad = self.cfg.vocab_size;
        let head_slot_bytes = (h * 4) as u64;
        for (bi, b) in self.head_buckets.iter().enumerate() {
            let r_dst = self.rht_in_buf.addr() + (bi as u64) * head_slot_bytes;
            self.rec_rht_ex(self.x_norm.addr(), b.signs_in.addr(), r_dst, 1, h, false, true, 0, 0);
        }
        self.runner.barrier();
        for (bi, b) in self.head_buckets.iter().enumerate() {
            let r_src = self.rht_in_buf.addr() + (bi as u64) * head_slot_bytes;
            if let Some(spec) = b.format.rtr_spec() {
                self.rec_rtr_dispatch(
                    r_src,
                    b.codes.addr(),
                    b.scales.addr(),
                    self.luts_f16[&b.format].addr(),
                    self.logits_f32.addr(),
                    b.order.addr(),
                    1,
                    b.rows,
                    h,
                    spec,
                    v_pad,
                );
            } else if let Some(bits) = b.format.lm_bits() {
                self.rec_lm_dispatch(
                    r_src,
                    b.codes.addr(),
                    b.scales.addr(),
                    b.levels.as_ref().unwrap().addr(),
                    self.logits_f32.addr(),
                    b.order.addr(),
                    1,
                    b.rows,
                    h,
                    b.row_bytes,
                    bits,
                    v_pad,
                );
            }
        }
        self.runner.barrier();
        let (hw, hg) = self.runner.submit_and_wait()?;
        println!("  200K Bucketed LAMQ LM Head (221 MB):  {:.2} ms ({:.1} GB/s)", hg.unwrap_or(hw) * 1e3, 0.221 / hg.unwrap_or(hw));

        // E. Isolate Head Bucket 0 (lm8, 57.6 MB), Bucket 1 (rtr3p5, 25.2 MB), Bucket 5 (rtr2, 14.4 MB)
        for bi in [0usize, 1, 5] {
            let b = &self.head_buckets[bi];
            self.runner.begin()?;
            if let Some(spec) = b.format.rtr_spec() {
                self.rec_rtr_dispatch(self.rht_in_buf.addr(), b.codes.addr(), b.scales.addr(), self.luts_f16[&b.format].addr(), self.logits_f32.addr(), b.order.addr(), 1, b.rows, h, spec, v_pad);
            } else if let Some(bits) = b.format.lm_bits() {
                self.runner.dispatch(
                    &self.pipes.lamq_lm_gemv_f16,
                    &LamqLmPush {
                        x_addr: self.rht_in_buf.addr(),
                        codes_addr: b.codes.addr(),
                        scales_addr: b.scales.addr(),
                        levels_addr: b.levels.as_ref().unwrap().addr(),
                        y_addr: self.logits_f32.addr(),
                        order_addr: b.order.addr(),
                        t: 1,
                        m: b.rows as u32,
                        n: h as u32,
                        row_bytes: b.row_bytes as u32,
                        bits: bits as u32,
                        y_stride: v_pad as u32,
                    },
                    b.rows.div_ceil(8) as u32,
                    1,
                    1,
                );
            }
            let (bw, bg) = self.runner.submit_and_wait()?;
            let dt = bg.unwrap_or(bw);
            println!("  Head bucket[{bi}] ({:?}, {} rows): {:.2} ms", b.format, b.rows, dt * 1e3);
        }

        // F. T=8 verify & T=256 prefill stage breakdown!
        self.reset_state();
        let verify_toks = [1775u32, 149884, 220, 68107, 196987, 220, 68237, 30];
        let (v8w, v8g) = self.forward_tokens(&verify_toks, true)?;
        println!(
            "  T=8 Full Verify Forward Pass:         wall={:.2} ms, gpu={:.2} ms ({:.1} tok/s)",
            v8w * 1e3,
            v8g.unwrap_or(v8w) * 1e3,
            8.0 / v8w
        );

        // G. T=256 Prefill Stage Profile (Dense CoopMat vs MoE RTR CoopMat vs MoE NVFP4 vs RHT)
        self.reset_state();
        let pp256_ids: Vec<u32> = (0..256u32).map(|i| 1000 + (i % 500)).collect();
        let (p256w, p256g) = self.forward_tokens(&pp256_ids, false)?;
        println!(
            "=== Inkling-2-Mini-LAMQ Prefill Profile (T=256) ===\n  Full T=256 Forward Pass:              wall={:.1} ms, gpu={:.1} ms ({:.1} tok/s)",
            p256w * 1e3,
            p256g.unwrap_or(p256w) * 1e3,
            256.0 / p256w
        );
        self.runner.begin()?;
        for visit_idx in 0..self.schedule.len() {
            let lw = &self.layers[self.schedule[visit_idx].physical_layer];
            self.rec_lamq_attn_qrgkv(lw, self.x_norm.addr(), self.x_norm.addr(), self.x_norm.addr(), 256);
            self.rec_lamq_linear(&lw.o_proj, self.attn_out.addr(), self.attn_proj.addr(), 256);
        }
        let (pdw, pdg) = self.runner.submit_and_wait()?;
        println!("  T=256 48x Dense (RHT + CoopMat):      {:.1} ms", pdg.unwrap_or(pdw) * 1e3);

        self.runner.begin()?;
        for visit_idx in 0..self.schedule.len() {
            let lw = &self.layers[self.schedule[visit_idx].physical_layer];
            self.rec_rht(self.x_norm.addr(), lw.moe.gu_signs_in.addr(), self.rht_in_buf.addr(), 256, h, false, 0, 0);
            self.rec_rht(self.moe_u.addr(), lw.moe.gu_signs_out.addr(), self.w13_out.addr(), 2048, 2 * f, true, 0, 0);
            self.rec_rht(self.mid_buf.addr(), lw.moe.dn_signs_in.addr(), self.rht_in_buf.addr(), 2048, f, false, 0, 0);
            self.rec_rht(self.moe_u.addr(), lw.moe.dn_signs_out.addr(), self.w2_out.addr(), 2048, h, true, 0, 0);
            self.runner.barrier();
        }
        let (prw, prg) = self.runner.submit_and_wait()?;
        println!("  T=256 48x MoE RHT-only:               {:.1} ms", prg.unwrap_or(prw) * 1e3);

        if let (Some(cm_rtr), Some(cm_nv)) = (
            &self.pipes.lamq_moe_tiled_cm,
            &self.pipes.lamq_moe_nvfp4_tiled_cm,
        ) {
            self.runner.begin()?;
            for visit_idx in 0..self.schedule.len() {
                let lw = &self.layers[self.schedule[visit_idx].physical_layer];
                self.runner.dispatch(
                    cm_rtr,
                    &LamqMoeTiledPush {
                        x_rot_addr: self.rht_in_buf.addr(),
                        tiles_addr: self.moe_tiles.addr(),
                        desc_addr: lw.moe.gu_descs.addr(),
                        y_rtr_addr: self.moe_u.addr(),
                        m: (2 * f) as u32,
                        n: h as u32,
                        x_is_per_route: 0,
                        _pad: 0,
                    },
                    (2 * f).div_ceil(64) as u32,
                    192,
                    1,
                );
                self.runner.dispatch(
                    cm_rtr,
                    &LamqMoeTiledPush {
                        x_rot_addr: self.rht_in_buf.addr(),
                        tiles_addr: self.moe_tiles.addr(),
                        desc_addr: lw.moe.dn_descs.addr(),
                        y_rtr_addr: self.moe_u.addr(),
                        m: h as u32,
                        n: f as u32,
                        x_is_per_route: 1,
                        _pad: 0,
                    },
                    h.div_ceil(64) as u32,
                    192,
                    1,
                );
                self.runner.barrier();
            }
            let (pmw, pmg) = self.runner.submit_and_wait()?;
            println!("  T=256 48x MoE RTR CoopMat BM=32x64:   {:.1} ms", pmg.unwrap_or(pmw) * 1e3);

            self.runner.begin()?;
            for visit_idx in 0..self.schedule.len() {
                let lw = &self.layers[self.schedule[visit_idx].physical_layer];
                self.runner.dispatch(
                    cm_nv,
                    &LamqMoeTiledPush {
                        x_rot_addr: self.x_norm.addr(),
                        tiles_addr: self.moe_tiles.addr(),
                        desc_addr: lw.moe.gu_descs.addr(),
                        y_rtr_addr: self.w13_out.addr(),
                        m: (2 * f) as u32,
                        n: h as u32,
                        x_is_per_route: 0,
                        _pad: 0,
                    },
                    (2 * f).div_ceil(64) as u32,
                    192,
                    1,
                );
                self.runner.dispatch(
                    cm_nv,
                    &LamqMoeTiledPush {
                        x_rot_addr: self.mid_buf.addr(),
                        tiles_addr: self.moe_tiles.addr(),
                        desc_addr: lw.moe.dn_descs.addr(),
                        y_rtr_addr: self.w2_out.addr(),
                        m: h as u32,
                        n: f as u32,
                        x_is_per_route: 1,
                        _pad: 0,
                    },
                    h.div_ceil(64) as u32,
                    192,
                    1,
                );
                self.runner.barrier();
            }
            let (pnw, png) = self.runner.submit_and_wait()?;
            println!("  T=256 48x MoE NVFP4 CoopMat BM=32x64: {:.1} ms", png.unwrap_or(pnw) * 1e3);
        }

        Ok(())
    }
}
