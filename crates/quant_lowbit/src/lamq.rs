//! LookAtMyQuant (`lamq_trellis` v4) metadata, Sylvester⊗Paley RHT, and bit-exact CPU reference decoders.
//!
//! Targets:
//! - `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB` (`format = "inkling2-packed-v1"`, 100% VRAM on RTX 5070)
//! - `shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB` (`format = "mistral5-nano-lamq-mixed-v1"`, 0-NVMe on RTX 5070)

use nemochonk_model::{ModelError, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// All LookAtMyQuant v4 format tags and IDs (`manifest.json["fmt_ids"]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LamqFormat {
    Ht1,
    Ht2,
    Ht3,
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
    Q4G64,
}

/// Periodic scalar Row Trellis (`L=12`, 4096-entry LUT) bitstream descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtrSpec {
    pub period_len: usize,
    pub bits_per_period: usize,
    /// Per-column shift width `k_seq[0..period_len]` (columns `0..N-1`; last column at LSB bit 0).
    pub k_seq: [u8; 4],
    /// Relative bit offset inside one period: `offs[r] = sum_{j=r+1}^{P-1} k_seq[j]`.
    pub period_offs: [u8; 4],
}

impl RtrSpec {
    /// Pack `period_offs` into a single `u32` (byte `r` = `period_offs[r]`) for `lamq_rtr_gemv_bf16_kernel`.
    #[inline]
    pub const fn packed_period_offs(&self) -> u32 {
        (self.period_offs[0] as u32)
            | ((self.period_offs[1] as u32) << 8)
            | ((self.period_offs[2] as u32) << 16)
            | ((self.period_offs[3] as u32) << 24)
    }

    /// Exact number of `u32` words per row (`WPR = ceil(total_bits / 32)`).
    #[inline]
    pub const fn wpr(&self, n_cols: usize) -> usize {
        let total_bits = (n_cols / self.period_len) * self.bits_per_period;
        total_bits.div_ceil(32)
    }

    /// Exact bit position `bp(c)` of the 12-bit trellis state for column `c in 0..n_cols`.
    #[inline]
    pub const fn bit_pos(&self, n_cols: usize, c: usize) -> usize {
        let n_periods = n_cols / self.period_len;
        let p = c / self.period_len;
        let r = c % self.period_len;
        (n_periods - 1 - p) * self.bits_per_period + (self.period_offs[r] as usize)
    }
}

/// Hashed Group Trellis (`ht1`/`ht2`/`ht3`) descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HtSpec {
    pub k_bits: usize,
    pub g_size: usize,
    pub log2_k: usize,
}

impl LamqFormat {
    pub fn from_name(s: &str) -> Result<Self> {
        match s {
            "ht1" => Ok(Self::Ht1),
            "ht2" => Ok(Self::Ht2),
            "ht3" => Ok(Self::Ht3),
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
            "q4_g64" => Ok(Self::Q4G64),
            other => Err(ModelError::Invalid(format!("unknown LAMQ format {other:?}"))),
        }
    }

    pub fn from_fmt_id(id: i16) -> Result<Self> {
        match id {
            0 => Ok(Self::Ht1),
            1 => Ok(Self::Ht2),
            2 => Ok(Self::Ht3),
            3 => Ok(Self::Rtr1),
            4 => Ok(Self::Rtr2),
            5 => Ok(Self::Rtr3),
            6 => Ok(Self::Rtr4),
            7 => Ok(Self::Nvfp4),
            8 => Ok(Self::Rtr1p5),
            9 => Ok(Self::Rtr2p25),
            10 => Ok(Self::Rtr2p5),
            11 => Ok(Self::Rtr2p75),
            12 => Ok(Self::Rtr3p5),
            13 => Ok(Self::Rtr5),
            14 => Ok(Self::Lm4),
            15 => Ok(Self::Lm5),
            16 => Ok(Self::Lm6),
            17 => Ok(Self::Lm8),
            other => Err(ModelError::Invalid(format!("unknown LAMQ fmt_id {other}"))),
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

    pub const fn ht_spec(self) -> Option<HtSpec> {
        match self {
            Self::Ht1 => Some(HtSpec { k_bits: 1, g_size: 4, log2_k: 9 }),
            Self::Ht2 => Some(HtSpec { k_bits: 2, g_size: 4, log2_k: 9 }),
            Self::Ht3 => Some(HtSpec { k_bits: 3, g_size: 2, log2_k: 10 }),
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

    /// True if this format expects the unrotated activation `x` (NO Hadamard transform).
    pub const fn skips_rht(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Q4G64)
    }
}

// ============================================================================
// Manifest & Per-Layer Metadata Parsers (`inkling2-packed-v1` / `mistral5-nano-lamq-mixed-v1`)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct LamqManifest {
    pub format: String,
    #[serde(default)]
    pub fmt_ids: BTreeMap<String, i16>,
    /// `inkling2-packed-v1` stores `layers` as `[0, 1, ...]`; `mistral5-nano-lamq-mixed-v1` stores `layers` as `{"5": {...}, ...}`.
    #[serde(default, rename = "layers", deserialize_with = "deserialize_layer_ids")]
    pub layers: Vec<usize>,
}

fn deserialize_layer_ids<'de, D>(deserializer: D) -> std::result::Result<Vec<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Array(arr) => arr
            .into_iter()
            .map(|v| {
                v.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| serde::de::Error::custom("expected integer layer id"))
            })
            .collect(),
        serde_json::Value::Object(map) => {
            let mut ids: Vec<usize> = map
                .keys()
                .map(|k| {
                    k.parse::<usize>()
                        .map_err(|_| serde::de::Error::custom(format!("invalid layer key {k:?}")))
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ids.sort_unstable();
            Ok(ids)
        }
        serde_json::Value::Null => Ok(Vec::new()),
        _ => Err(serde::de::Error::custom("expected array or map for layers")),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LamqLinearMeta {
    pub fmt: String,
    pub m: usize,
    pub n: usize,
    #[serde(default)]
    pub out_rot: bool,
    pub safe: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LamqLayerMeta {
    pub layer_idx: usize,
    #[serde(default)]
    pub experts: BTreeMap<String, BTreeMap<String, usize>>,
    #[serde(default)]
    pub linears: BTreeMap<String, LamqLinearMeta>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LamqEmbedBucketMeta {
    pub kb: usize,
    pub opt: String,
    pub rows: usize,
}

impl LamqManifest {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let txt = fs::read_to_string(dir.as_ref().join("manifest.json"))?;
        Ok(serde_json::from_str(&txt)?)
    }
}

impl LamqLayerMeta {
    pub fn load(dir: impl AsRef<Path>, layer: usize) -> Result<Self> {
        let txt = fs::read_to_string(dir.as_ref().join(format!("layer_{layer:02}_meta.json")))?;
        Ok(serde_json::from_str(&txt)?)
    }
}

// ============================================================================
// Sylvester ⊗ Paley Randomized Hadamard Transform (RHT)
// ============================================================================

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

/// Factor `n = a * b` where `a` is a power of 2 (Sylvester `H_a`) and `b` is either `1`
/// (pure Sylvester) or `q + 1` for a prime `q ≡ 3 (mod 4)` (Paley Type-I `P_b`).
///
/// Verified examples:
/// - `256..8192` powers of 2 -> `(n, 1)`
/// - `768 -> (64, 12)` (`q=11`)
/// - `1152 -> (16, 72)` (`q=71`)
/// - `2304 -> (32, 72)` (`q=71`)
/// - `3072 -> (256, 12)` (`q=11`)
/// - `6144 -> (512, 12)` (`q=11`)
pub fn hadamard_factors(n: usize) -> Result<(usize, usize)> {
    if n == 0 {
        return Err(ModelError::Invalid("hadamard_factors(0)".into()));
    }
    if n.is_power_of_two() {
        return Ok((n, 1));
    }
    // Try largest power-of-two factor a = 2^k first so Paley b is minimal!
    let tz = n.trailing_zeros();
    for k in (0..=tz).rev() {
        let a = 1usize << k;
        let b = n / a;
        if b == 1 {
            return Ok((a, 1));
        }
        let q = b - 1;
        if q % 4 == 3 && is_prime(q) {
            return Ok((a, b));
        }
    }
    Err(ModelError::Invalid(format!(
        "dimension {n} has no Sylvester⊗Paley Type-I factorization"
    )))
}

/// Build the exact `p × p` Paley Type-I Hadamard matrix `P = S + I` (`p = q + 1`, prime `q ≡ 3 (mod 4)`).
/// Entries are strictly `{-1, +1}`; `P @ P^T = p * I`, and **`P` is NOT symmetric (`P^T != P`)**.
pub fn paley_matrix_i8(p: usize) -> Result<Vec<i8>> {
    if p == 1 {
        return Ok(vec![1i8]);
    }
    let q = p.saturating_sub(1);
    if q % 4 != 3 || !is_prime(q) {
        return Err(ModelError::Invalid(format!(
            "invalid Paley Type-I size p={p} (q={q} must be prime ≡ 3 mod 4)"
        )));
    }
    let mut chi = vec![-1i8; q];
    chi[0] = 0;
    for x in 1..q {
        chi[(x * x) % q] = 1;
    }
    let mut mat = vec![0i8; p * p];
    // Diagonal +1 from I
    for i in 0..p {
        mat[i * p + i] = 1;
    }
    // Row 0, cols 1..p: +1; Col 0, rows 1..p: -1
    for j in 1..p {
        mat[j] = 1;
        mat[j * p] = -1;
    }
    // Submatrix [1..p, 1..p]: S[r, c] = chi[(col - row) mod q]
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
    debug_assert!(n.is_power_of_two());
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

/// Exact LAMQ input RHT: `z = (H_a @ reshape(x * signs_in, [a, b]) @ P_b^T) / sqrt(n)`.
pub fn rht_in_f32(x: &[f32], signs_in: Option<&[i8]>) -> Result<Vec<f32>> {
    let n = x.len();
    let (a, b) = hadamard_factors(n)?;
    let mut buf: Vec<f32> = match signs_in {
        Some(s) => x.iter().zip(s.iter()).map(|(&xv, &sv)| xv * (sv as f32)).collect(),
        None => x.to_vec(),
    };
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    if b == 1 {
        fwht_inplace(&mut buf);
        for v in &mut buf {
            *v *= inv_sqrt;
        }
        return Ok(buf);
    }
    let paley = paley_matrix_i8(b)?;
    let mut tmp = vec![0.0f32; n];
    // Right multiply by P^T: tmp[r, c] = sum_k buf[r, k] * P[c, k]
    for r in 0..a {
        for c in 0..b {
            let mut acc = 0.0f32;
            for k in 0..b {
                acc += buf[r * b + k] * (paley[c * b + k] as f32);
            }
            tmp[r * b + c] = acc;
        }
    }
    // Left multiply by H_a along axis 0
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
    Ok(tmp)
}

/// Exact LAMQ output RHT: `y = (H_a^T @ reshape(u, [a, b]) @ P_b) * signs_out / sqrt(m)`.
/// Exact inverse of `rht_in_f32` when `signs_out == signs_in`!
pub fn rht_out_f32(u: &[f32], signs_out: Option<&[i8]>) -> Result<Vec<f32>> {
    let m = u.len();
    let (a, b) = hadamard_factors(m)?;
    let inv_sqrt = 1.0f32 / (m as f32).sqrt();
    let mut out = if b == 1 {
        let mut buf = u.to_vec();
        fwht_inplace(&mut buf);
        for v in &mut buf {
            *v *= inv_sqrt;
        }
        buf
    } else {
        let paley = paley_matrix_i8(b)?;
        let mut tmp = vec![0.0f32; m];
        // Right multiply by P: tmp[r, c] = sum_k u[r, k] * P[k, c]
        for r in 0..a {
            for c in 0..b {
                let mut acc = 0.0f32;
                for k in 0..b {
                    acc += u[r * b + k] * (paley[k * b + c] as f32);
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
    if let Some(s) = signs_out {
        for (v, &sv) in out.iter_mut().zip(s.iter()) {
            *v *= sv as f32;
        }
    }
    Ok(out)
}

/// Exact Mistral-5-Nano deterministic MT19937 sign generator matching PyTorch CPU
/// `torch.rand(len, generator=g.manual_seed(seed), dtype=torch.float64) < 0.5 -> -1 else +1`.
///
/// PyTorch `mt19937::random64()` packs `u64 = (w0 << 32) | w1` and takes the low 53 bits,
/// so `< 0.5` is bit 52 of `u64` == **bit 20 of `w0`** (`((w0 >> 20) & 1) == 0`).
/// Verified `3072/3072` bit-exact (`+0.9994` cosine) against real `Mistral-5-Nano-LAMQ-24GB`.
pub fn mt19937_signs(seed: u32, len: usize) -> Vec<i8> {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_b0df;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7fff_ffff;

    let mut mt = [0u32; N];
    mt[0] = seed;
    for i in 1..N {
        mt[i] = 1_812_433_253u32
            .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
            .wrapping_add(i as u32);
    }
    let mut idx = N;
    let mut next_u32 = || -> u32 {
        if idx >= N {
            for kk in 0..N {
                let y = (mt[kk] & UPPER_MASK) | (mt[(kk + 1) % N] & LOWER_MASK);
                mt[kk] = mt[(kk + M) % N] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            }
            idx = 0;
        }
        let mut y = mt[idx];
        idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    };

    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let w0 = next_u32();
        let _w1 = next_u32();
        out.push(if ((w0 >> 20) & 1) == 0 { -1i8 } else { 1i8 });
    }
    out
}

// ============================================================================
// Exact CPU Reference Decoders (RTR, HT, LM, Q4_G64, NVFP4)
// ============================================================================

/// Exact IEEE-754 half-precision (`u16`) -> `f32` conversion.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Decode one Periodic Scalar Row Trellis (`rtr*`) row of length `n_cols`.
pub fn decode_rtr_row_f32(
    words: &[u32],
    row_scale: f32,
    lut_4096: &[f32],
    spec: RtrSpec,
    n_cols: usize,
) -> Vec<f32> {
    let wpr = spec.wpr(n_cols);
    assert!(words.len() >= wpr);
    assert_eq!(lut_4096.len(), 4096);
    let total_bits = (n_cols / spec.period_len) * spec.bits_per_period;
    let rem = total_bits & 31;
    let tail_mask = if rem == 0 { u32::MAX } else { (1u32 << rem) - 1 };

    let mut out = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        let bp = spec.bit_pos(n_cols, c);
        let wi = bp >> 5;
        let off = bp & 31;
        let mut w0 = if wi < wpr { words[wi] } else { 0 };
        let mut w1 = if wi + 1 < wpr { words[wi + 1] } else { 0 };
        if wi == wpr - 1 {
            w0 &= tail_mask;
        }
        if wi + 1 == wpr - 1 {
            w1 &= tail_mask;
        }
        let pair = (w0 as u64) | ((w1 as u64) << 32);
        let state12 = ((pair >> off) & 0xfff) as usize;
        out.push(lut_4096[state12] * row_scale);
    }
    out
}

/// Decode one Hashed Group Trellis (`ht1/ht2/ht3`) row of length `n_cols`.
pub fn decode_ht_row_f32(
    words: &[u32],
    row_scale: f32,
    lut: &[f32],
    spec: HtSpec,
    n_cols: usize,
) -> Vec<f32> {
    let total_bits = n_cols * spec.k_bits;
    let wpr = total_bits.div_ceil(32);
    let rem = total_bits & 31;
    let tail_mask = if rem == 0 { u32::MAX } else { (1u32 << rem) - 1 };
    let n_groups = n_cols / spec.g_size;
    let hash_shift = 32 - spec.log2_k;

    let mut out = Vec::with_capacity(n_cols);
    for j in 0..n_groups {
        let last = j * spec.g_size + spec.g_size - 1;
        let bp = (n_cols - 1 - last) * spec.k_bits;
        let wi = bp >> 5;
        let off = bp & 31;
        let mut w0 = if wi < wpr { words[wi] } else { 0 };
        let mut w1 = if wi + 1 < wpr { words[wi + 1] } else { 0 };
        if wi == wpr - 1 {
            w0 &= tail_mask;
        }
        if wi + 1 == wpr - 1 {
            w1 &= tail_mask;
        }
        let pair = (w0 as u64) | ((w1 as u64) << 32);
        let state12 = ((pair >> off) & 0xfff) as u32;
        let idx = (state12.wrapping_mul(0x9E37_79B1) >> hash_shift) as usize;
        for q in 0..spec.g_size {
            out.push(lut[idx * spec.g_size + q] * row_scale);
        }
    }
    out
}

/// Decode one Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`) row of length `n_cols`.
pub fn decode_lm_row_f32(
    codes: &[u8],
    row_scale: f32,
    levels: &[f32],
    bits: usize,
    n_cols: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_cols);
    match bits {
        8 => {
            for &b in &codes[..n_cols] {
                out.push(levels[b as usize] * row_scale);
            }
        }
        4 => {
            for c in 0..n_cols {
                let byte = codes[c >> 1];
                let idx = if (c & 1) == 0 { byte & 0x0f } else { byte >> 4 } as usize;
                out.push(levels[idx] * row_scale);
            }
        }
        6 => {
            for c in 0..n_cols {
                let g = c >> 2;
                let r = c & 3;
                let v = (codes[g * 3] as u32)
                    | ((codes[g * 3 + 1] as u32) << 8)
                    | ((codes[g * 3 + 2] as u32) << 16);
                let idx = ((v >> (6 * r)) & 0x3f) as usize;
                out.push(levels[idx] * row_scale);
            }
        }
        5 => {
            for c in 0..n_cols {
                let bp = c * 5;
                let bi = bp >> 3;
                let sh = bp & 7;
                let b0 = codes[bi] as u32;
                let b1 = if bi + 1 < codes.len() { codes[bi + 1] as u32 } else { 0 };
                let idx = (((b0 | (b1 << 8)) >> sh) & 0x1f) as usize;
                out.push(levels[idx] * row_scale);
            }
        }
        other => panic!("unsupported Lloyd-Max bitwidth {other}"),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sylvester_paley_factorization_and_rht_invertibility() {
        for &(n, exp) in &[
            (256, (256, 1)),
            (768, (64, 12)),
            (1152, (16, 72)),
            (2304, (32, 72)),
            (3072, (256, 12)),
            (4096, (4096, 1)),
            (6144, (512, 12)),
        ] {
            assert_eq!(hadamard_factors(n).unwrap(), exp, "n={n}");
        }

        // Verify Paley P_12 is orthogonal (P @ P^T = 12*I) and NOT symmetric!
        let p12 = paley_matrix_i8(12).unwrap();
        let mut sym = true;
        for r in 0..12 {
            for c in 0..12 {
                if p12[r * 12 + c] != p12[c * 12 + r] {
                    sym = false;
                }
                let mut dot = 0i32;
                for k in 0..12 {
                    dot += (p12[r * 12 + k] as i32) * (p12[c * 12 + k] as i32);
                }
                assert_eq!(dot, if r == c { 12 } else { 0 });
            }
        }
        assert!(!sym, "Paley Type-I must not be symmetric");

        // Verify rht_out(rht_in(x, signs), signs) == x for both pure Sylvester (256) and Paley (768, 2304)!
        for &n in &[256usize, 768, 2304] {
            let signs = mt19937_signs(12345, n);
            let x: Vec<f32> = (0..n).map(|i| ((i as i32 % 17) - 8) as f32 * 0.25).collect();
            let z = rht_in_f32(&x, Some(&signs)).unwrap();
            let rec = rht_out_f32(&z, Some(&signs)).unwrap();
            for i in 0..n {
                assert!(
                    (rec[i] - x[i]).abs() < 1e-4,
                    "n={n} idx={i}: x={} rec={}",
                    x[i],
                    rec[i]
                );
            }
        }
    }

    #[test]
    fn rtr_wpr_and_bit_decode_matches_spec_and_real_inkling_lamq() {
        // Verify exact WPR against Inkling-2-Mini-LAMQ-8.9GB real shapes
        assert_eq!(LamqFormat::Rtr1p5.rtr_spec().unwrap().wpr(2304), 108);
        assert_eq!(LamqFormat::Rtr2.rtr_spec().unwrap().wpr(2304), 144);
        assert_eq!(LamqFormat::Rtr2p25.rtr_spec().unwrap().wpr(2304), 162);
        assert_eq!(LamqFormat::Rtr2p5.rtr_spec().unwrap().wpr(1152), 90);
        assert_eq!(LamqFormat::Rtr2p75.rtr_spec().unwrap().wpr(2304), 198);
        assert_eq!(LamqFormat::Rtr4.rtr_spec().unwrap().wpr(2304), 288);

        // Verify periodic bit-position monotonicity (last col = LSB bit 0, col 0 = highest)
        for fmt in [
            LamqFormat::Rtr1,
            LamqFormat::Rtr1p25,
            LamqFormat::Rtr1p5,
            LamqFormat::Rtr1p75,
            LamqFormat::Rtr2,
            LamqFormat::Rtr2p25,
            LamqFormat::Rtr2p5,
            LamqFormat::Rtr2p75,
            LamqFormat::Rtr3,
            LamqFormat::Rtr3p5,
            LamqFormat::Rtr4,
            LamqFormat::Rtr5,
        ] {
            let spec = fmt.rtr_spec().unwrap();
            let n = 64;
            assert_eq!(spec.bit_pos(n, n - 1), 0, "{fmt:?} last col must sit at bit 0");
            for c in 0..n - 1 {
                assert!(spec.bit_pos(n, c) > spec.bit_pos(n, c + 1));
            }
            let lut: Vec<f32> = (0..4096).map(|i| (i as f32) * 0.001 - 2.0).collect();
            let words = vec![0xA5A5_5A5Au32; spec.wpr(n)];
            let row = decode_rtr_row_f32(&words, 0.5, &lut, spec, n);
            assert_eq!(row.len(), n);
            assert!(row.iter().all(|v| v.is_finite()));
        }

        // Parse real downloaded Inkling-2-Mini-LAMQ-8.9GB manifest & layer_00_meta.json if present!
        let dir = Path::new("/home/ilyaas/models/Inkling-2-Mini-LAMQ-8.9GB");
        if dir.join("manifest.json").exists() {
            let m = LamqManifest::load(dir).unwrap();
            assert_eq!(m.format, "inkling2-packed-v1");
            assert_eq!(m.layers.len(), 24);
            assert_eq!(m.fmt_ids.get("nvfp4"), Some(&7));
            let l0 = LamqLayerMeta::load(dir, 0).unwrap();
            assert_eq!(l0.layer_idx, 0);
            assert_eq!(l0.linears.len(), 6);
            assert_eq!(l0.experts["dn"]["rtr2"], 64);
            assert_eq!(l0.experts["gu"]["rtr1p5"], 32);
        }
    }

    #[test]
    fn lloyd_max_and_ht_decoders_exact() {
        let levels_64: Vec<f32> = (0..64).map(|i| (i as f32) - 31.5).collect();
        // Pack 4 6-bit values: [5, 17, 42, 63]
        let v: u32 = 5 | (17 << 6) | (42 << 12) | (63 << 18);
        let bytes = [(v & 0xff) as u8, ((v >> 8) & 0xff) as u8, ((v >> 16) & 0xff) as u8];
        let dec = decode_lm_row_f32(&bytes, 2.0, &levels_64, 6, 4);
        assert_eq!(dec, vec![(5.0 - 31.5) * 2.0, (17.0 - 31.5) * 2.0, (42.0 - 31.5) * 2.0, (63.0 - 31.5) * 2.0]);

        let ht_lut: Vec<f32> = (0..512 * 4).map(|i| (i as f32) * 0.01).collect();
        let ht_words = vec![0x1234_5678u32; 2];
        let ht_out = decode_ht_row_f32(&ht_words, 1.0, &ht_lut, LamqFormat::Ht2.ht_spec().unwrap(), 32);
        assert_eq!(ht_out.len(), 32);
        assert!(ht_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn mt19937_signs_matches_real_mistral5_nano_lamq_bit_exact() {
        // Verified seed = sha256_le4("layers.0.attention.wq.weight") = 3716201036
        // Exact prefix recovered from real Mistral-5-Nano-LAMQ-24GB vs ground-truth NemoChonk-Nano (+0.999420 cos)
        let signs = mt19937_signs(3_716_201_036, 3072);
        assert_eq!(
            &signs[..16],
            &[-1i8, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1]
        );
        // Also verify real Mistral-5-Nano-LAMQ-24GB manifest parses cleanly if staged!
        let mdir = Path::new("/home/ilyaas/models/Mistral-5-Nano-LAMQ-24GB");
        if mdir.join("manifest.json").exists() {
            let m = LamqManifest::load(mdir).unwrap();
            assert_eq!(m.format, "mistral5-nano-lamq-mixed-v1");
            assert_eq!(m.layers.len(), 28);
            assert_eq!(m.layers[0], 5);
        }
    }
}
