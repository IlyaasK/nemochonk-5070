//! Parse `params.json` + `siphon_quant.json` and build the exact 40-block table.

use crate::{ModelError, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Params {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub dsa: DsaParams,
    pub moe: MoeParams,
    pub gdp: GdpParams,
    pub mtp: MtpParams,
    pub residual: ResidualParams,
    pub hybrid_layer_pattern: String,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f32,
    pub unemb_logits_in_fp32: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaParams {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub match_nope: bool,
    pub ssmax_scaling: bool,
    pub norm_eps: f32,
    pub sharing: String,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeParams {
    pub expert_parallel: usize,
    pub expert_model_parallel: usize,
    pub route_every_n: usize,
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_expert_groups: usize,
    pub num_expert_groups_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub expert_latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    pub experts_fake_quant: String,
    pub renorm_strategy: String,
    pub use_load_balancing_bias: bool,
    pub router_bias_space: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpParams {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpParams {
    pub n_layers: usize,
    pub depth: usize,
    pub norm_strategy: String,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub dsa: MtpDsaParams,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpDsaParams {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub match_nope: bool,
    pub ssmax_scaling: bool,
    pub norm_eps: f32,
    pub sharing: Option<String>,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualParams {
    pub residual_discount: Option<f32>,
    pub wide_residual: WideResidual,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidual {
    pub num_residuals: usize,
    pub wide_embedding: bool,
    pub write_init_scale: f32,
    pub retention: Retention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Retention {
    pub init: f32,
    pub max_forget: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeQuant {
    pub w1: String,
    pub w2: String,
    pub group_shift: u32,
    pub w1_global_scale: f32,
    pub w2_global_scale: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SiphonQuant {
    pub format: String,
    pub recipe: String,
    pub dense_precision: String,
    pub default_kv_precision: String,
    pub moe_group_shift: u32,
    pub contiguous_moe_slabs: bool,
    pub moe_layers: BTreeMap<u32, MoeQuant>,
    pub mtp_moe: MoeQuant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ExpertFormat {
    AbsVq4d256 = 0,
    Mxfp4 = 1,
    AbsVq8d16 = 2,
    AbsVq8d256 = 3,
    Int8 = 4,
}

impl ExpertFormat {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "absvq4d256" => Ok(ExpertFormat::AbsVq4d256),
            "mxfp4" => Ok(ExpertFormat::Mxfp4),
            "absvq8d16" => Ok(ExpertFormat::AbsVq8d16),
            "absvq8d256" => Ok(ExpertFormat::AbsVq8d256),
            "int8" => Ok(ExpertFormat::Int8),
            other => Err(ModelError::Invalid(format!(
                "unknown expert format {other:?}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ExpertFormat::AbsVq4d256 => "absvq4d256",
            ExpertFormat::Mxfp4 => "mxfp4",
            ExpertFormat::AbsVq8d16 => "absvq8d16",
            ExpertFormat::AbsVq8d256 => "absvq8d256",
            ExpertFormat::Int8 => "int8",
        }
    }

    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(ExpertFormat::AbsVq4d256),
            1 => Ok(ExpertFormat::Mxfp4),
            2 => Ok(ExpertFormat::AbsVq8d16),
            3 => Ok(ExpertFormat::AbsVq8d256),
            4 => Ok(ExpertFormat::Int8),
            other => Err(ModelError::Invalid(format!(
                "unknown expert format id {other}"
            ))),
        }
    }

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    /// Main-store W1 is `[4096 rows, 768 in]`. Returns `(weight_bytes, scale_bytes)` per expert.
    pub fn main_w1_layout(self) -> Result<(usize, usize)> {
        const ROWS: usize = 4096;
        const K: usize = 768;
        match self {
            ExpertFormat::AbsVq4d256 => Ok((ROWS * K / 256 * 96, ROWS * K / 256 * 2)),
            ExpertFormat::Mxfp4 => Ok((ROWS * K / 2, ROWS * K / 32)),
            ExpertFormat::AbsVq8d256 => Ok((ROWS * K / 256 * 64, ROWS * K / 256 * 2)),
            other => Err(ModelError::Invalid(format!(
                "format {} is not valid for main W1 (K=768, N=4096)",
                other.as_str()
            ))),
        }
    }

    /// Main-store W2 is `[768 rows, 4096 in]`. Returns `(weight_bytes, scale_bytes)` per expert.
    pub fn main_w2_layout(self) -> Result<(usize, usize)> {
        const ROWS: usize = 768;
        const K: usize = 4096;
        match self {
            ExpertFormat::AbsVq8d16 => Ok((ROWS * K / 256 * 48, ROWS * K / 256 * 2)),
            other => Err(ModelError::Invalid(format!(
                "format {} is not valid for main W2 (K=4096, N=768)",
                other.as_str()
            ))),
        }
    }

    pub fn w1_scale_is_f16(self) -> Result<bool> {
        match self {
            ExpertFormat::AbsVq4d256 | ExpertFormat::AbsVq8d256 => Ok(true),
            ExpertFormat::Mxfp4 => Ok(false),
            other => Err(ModelError::Invalid(format!(
                "format {} unsupported for main W1",
                other.as_str()
            ))),
        }
    }

    pub fn main_record_size(self, w2: ExpertFormat) -> Result<usize> {
        let (w1w, w1s) = self.main_w1_layout()?;
        let (w2w, w2s) = w2.main_w2_layout()?;
        Ok(w1w + w1s + w2w + w2s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsaSharing {
    Off,
    Full,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub index: u32,
    pub pattern: String,
    pub raw_attn: u32,
    pub raw_ffn: Option<u32>,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub dsa_sharing: DsaSharing,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoEBlock {
    pub block_index: u32,
    pub raw_layer: u32,
    pub w1: ExpertFormat,
    pub w2: ExpertFormat,
    pub group_shift: u32,
    pub w1_global_scale: f32,
    pub w2_global_scale: f32,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub params: Params,
    pub quant: SiphonQuant,
    pub blocks: Vec<Block>,
    pub moe_blocks: Vec<MoEBlock>,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Config> {
        let params_text = std::fs::read_to_string(dir.join("params.json"))?;
        let quant_text = std::fs::read_to_string(dir.join("siphon_quant.json"))?;
        Config::parse(&params_text, &quant_text)
    }

    pub fn parse(params_json: &str, quant_json: &str) -> Result<Config> {
        let params: Params = serde_json::from_str(params_json)?;
        let quant: SiphonQuant = serde_json::from_str(quant_json)?;
        let blocks = build_blocks(&params)?;

        // Validate counts derived from the 72-char sublayer pattern.
        let gdp = blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count();
        let dsa = blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .count();
        let moe_count = blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count();
        let dense_count = blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count();
        let none_count = blocks.iter().filter(|b| b.ffn == FfnKind::None).count();
        if !(blocks.len() == 40
            && gdp == 32
            && dsa == 8
            && moe_count == 28
            && dense_count == 4
            && none_count == 8)
        {
            return Err(ModelError::Invalid(format!(
                "unexpected block decomposition: total={} gdp={gdp} dsa={dsa} moe={moe_count} dense={dense_count} none={none_count}",
                blocks.len()
            )));
        }

        let dsa_raws: Vec<u32> = blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .map(|b| b.raw_attn)
            .collect();
        let expected_dsa_raws = [5u32, 12, 21, 30, 39, 48, 57, 64];
        if dsa_raws != expected_dsa_raws {
            return Err(ModelError::Invalid(format!(
                "DSA raw layers {dsa_raws:?} != {expected_dsa_raws:?}"
            )));
        }

        if quant.format != "siphon-mistral5-v1" {
            return Err(ModelError::Invalid(format!(
                "unexpected siphon_quant format {:?}",
                quant.format
            )));
        }
        if !quant.contiguous_moe_slabs {
            return Err(ModelError::Invalid(
                "expected contiguous_moe_slabs=true".into(),
            ));
        }
        if quant.moe_group_shift != 8 {
            return Err(ModelError::Invalid(format!(
                "unexpected moe_group_shift {}",
                quant.moe_group_shift
            )));
        }

        let moe_blocks_expected: Vec<u32> = blocks
            .iter()
            .filter(|b| b.ffn == FfnKind::Moe)
            .map(|b| b.index)
            .collect();
        let quant_keys: BTreeSet<u32> = quant.moe_layers.keys().copied().collect();
        let expected_keys: BTreeSet<u32> = moe_blocks_expected.iter().copied().collect();
        if quant_keys != expected_keys {
            return Err(ModelError::Invalid(format!(
                "siphon_quant moe_layers keys {:?} != MoE block indices {:?}",
                quant_keys, expected_keys
            )));
        }

        let mut moe_blocks = Vec::with_capacity(28);
        for block in blocks.iter().filter(|b| b.ffn == FfnKind::Moe) {
            let raw_layer = block.raw_ffn.ok_or_else(|| {
                ModelError::Invalid(format!("MoE block {} has no raw FFN key", block.index))
            })?;
            if raw_layer != block.raw_attn {
                return Err(ModelError::Invalid(format!(
                    "MoE block {} raw_ffn {} != raw_attn {}",
                    block.index, raw_layer, block.raw_attn
                )));
            }
            let q = quant.moe_layers.get(&block.index).ok_or_else(|| {
                ModelError::Invalid(format!("missing quant entry for block {}", block.index))
            })?;
            let w1 = ExpertFormat::from_name(&q.w1)?;
            let w2 = ExpertFormat::from_name(&q.w2)?;
            if q.group_shift != 8 {
                return Err(ModelError::Invalid(format!(
                    "block {} group_shift {} != 8",
                    block.index, q.group_shift
                )));
            }
            if w2 != ExpertFormat::AbsVq8d16 {
                return Err(ModelError::Invalid(format!(
                    "block {} W2 format {} != absvq8d16",
                    block.index,
                    w2.as_str()
                )));
            }
            // Verify the exact Siphon-5090 MXFP4 exception: blocks 13 & 14 are the only
            // MXFP4 W1 layers and map to raw keys layers.23 and layers.25.
            let expect_mxfp4 = block.index == 13 || block.index == 14;
            if expect_mxfp4 {
                if !(block.index == 13 && raw_layer == 23)
                    && !(block.index == 14 && raw_layer == 25)
                {
                    return Err(ModelError::Invalid(format!(
                        "MXFP4 block {} has unexpected raw layer {raw_layer}",
                        block.index
                    )));
                }
                if w1 != ExpertFormat::Mxfp4 {
                    return Err(ModelError::Invalid(format!(
                        "block {} (raw layers.{}) must be MXFP4 W1, got {}",
                        block.index,
                        raw_layer,
                        w1.as_str()
                    )));
                }
            } else if w1 != ExpertFormat::AbsVq4d256 {
                return Err(ModelError::Invalid(format!(
                    "block {} (raw layers.{}) must be absvq4d256 W1, got {}",
                    block.index,
                    raw_layer,
                    w1.as_str()
                )));
            }
            moe_blocks.push(MoEBlock {
                block_index: block.index,
                raw_layer,
                w1,
                w2,
                group_shift: q.group_shift,
                w1_global_scale: q.w1_global_scale,
                w2_global_scale: q.w2_global_scale,
            });
        }

        let mxfp4_count = moe_blocks
            .iter()
            .filter(|m| m.w1 == ExpertFormat::Mxfp4)
            .count();
        if mxfp4_count != 2 {
            return Err(ModelError::Invalid(format!(
                "expected exactly 2 MXFP4 W1 blocks, got {mxfp4_count}"
            )));
        }

        let mtp_w1 = ExpertFormat::from_name(&quant.mtp_moe.w1)?;
        let mtp_w2 = ExpertFormat::from_name(&quant.mtp_moe.w2)?;
        if mtp_w1 != ExpertFormat::AbsVq8d256
            || mtp_w2 != ExpertFormat::AbsVq8d16
            || quant.mtp_moe.group_shift != 8
        {
            return Err(ModelError::Invalid(format!(
                "unexpected mtp_moe formats w1={} w2={} group_shift={}",
                mtp_w1.as_str(),
                mtp_w2.as_str(),
                quant.mtp_moe.group_shift
            )));
        }

        Ok(Config {
            params,
            quant,
            blocks,
            moe_blocks,
        })
    }

    pub fn moe_block_for_raw(&self, raw_layer: u32) -> Option<&MoEBlock> {
        self.moe_blocks.iter().find(|m| m.raw_layer == raw_layer)
    }
}

pub fn build_blocks(params: &Params) -> Result<Vec<Block>> {
    let pat: Vec<char> = params.hybrid_layer_pattern.chars().collect();
    if pat.len() != params.n_layers {
        return Err(ModelError::Invalid(format!(
            "hybrid_layer_pattern length {} != n_layers {}",
            pat.len(),
            params.n_layers
        )));
    }
    let sharing: Vec<&str> = params.dsa.sharing.split(',').map(str::trim).collect();
    if sharing.len() != pat.len() {
        return Err(ModelError::Invalid(format!(
            "dsa.sharing length {} != pattern length {}",
            sharing.len(),
            pat.len()
        )));
    }

    let mut blocks = Vec::with_capacity(40);
    let mut i = 0usize;
    while i < pat.len() {
        let c = pat[i];
        let mixer = match c {
            'M' => MixerKind::Gdp,
            '*' => MixerKind::Dsa,
            other => {
                return Err(ModelError::Invalid(format!(
                    "unexpected pattern char {other:?} at {i} (expected mixer M or *)"
                )))
            }
        };
        let raw_attn = i as u32;
        let (ffn, raw_ffn, pattern_str, consumed) = match pat.get(i + 1).copied() {
            Some('-') => (
                FfnKind::Dense,
                Some((i + 1) as u32),
                format!("{c}-"),
                2,
            ),
            Some('E') => (FfnKind::Moe, Some(raw_attn), format!("{c}E"), 2),
            _ => (FfnKind::None, None, c.to_string(), 1),
        };
        let dsa_sharing = match mixer {
            MixerKind::Gdp => DsaSharing::Off,
            MixerKind::Dsa => {
                let s = sharing[i];
                match s {
                    "full" => DsaSharing::Full,
                    "off" => DsaSharing::Off,
                    "shared" => {
                        return Err(ModelError::Invalid(format!(
                            "DSA raw layer {raw_attn} uses sharing=shared, but checkpoint specifies full"
                        )))
                    }
                    other => {
                        return Err(ModelError::Invalid(format!(
                            "unknown DSA sharing {other:?} at raw layer {raw_attn}"
                        )))
                    }
                }
            }
        };
        if mixer == MixerKind::Dsa && dsa_sharing != DsaSharing::Full {
            return Err(ModelError::Invalid(format!(
                "DSA raw layer {raw_attn} must have sharing=full, got {:?}",
                dsa_sharing
            )));
        }
        blocks.push(Block {
            index: blocks.len() as u32,
            pattern: pattern_str,
            raw_attn,
            raw_ffn,
            mixer,
            ffn,
            dsa_sharing,
        });
        i += consumed;
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_dir() -> std::path::PathBuf {
        std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| crate::DEFAULT_CHECKPOINT_DIR.to_string())
            .into()
    }

    #[test]
    fn exact_40_block_table_and_mxfp4_blocks() {
        let dir = checkpoint_dir();
        if !dir.join("params.json").exists() {
            eprintln!("skipping (checkpoint not at {})", dir.display());
            return;
        }
        let cfg = Config::load(&dir).expect("load config");
        assert_eq!(cfg.blocks.len(), 40);

        let expected: [(u32, &str, u32, Option<u32>, MixerKind, FfnKind); 40] = [
            (0, "M-", 0, Some(1), MixerKind::Gdp, FfnKind::Dense),
            (1, "M-", 2, Some(3), MixerKind::Gdp, FfnKind::Dense),
            (2, "M", 4, None, MixerKind::Gdp, FfnKind::None),
            (3, "*E", 5, Some(5), MixerKind::Dsa, FfnKind::Moe),
            (4, "ME", 7, Some(7), MixerKind::Gdp, FfnKind::Moe),
            (5, "ME", 9, Some(9), MixerKind::Gdp, FfnKind::Moe),
            (6, "M", 11, None, MixerKind::Gdp, FfnKind::None),
            (7, "*E", 12, Some(12), MixerKind::Dsa, FfnKind::Moe),
            (8, "ME", 14, Some(14), MixerKind::Gdp, FfnKind::Moe),
            (9, "ME", 16, Some(16), MixerKind::Gdp, FfnKind::Moe),
            (10, "ME", 18, Some(18), MixerKind::Gdp, FfnKind::Moe),
            (11, "M", 20, None, MixerKind::Gdp, FfnKind::None),
            (12, "*E", 21, Some(21), MixerKind::Dsa, FfnKind::Moe),
            (13, "ME", 23, Some(23), MixerKind::Gdp, FfnKind::Moe),
            (14, "ME", 25, Some(25), MixerKind::Gdp, FfnKind::Moe),
            (15, "ME", 27, Some(27), MixerKind::Gdp, FfnKind::Moe),
            (16, "M", 29, None, MixerKind::Gdp, FfnKind::None),
            (17, "*E", 30, Some(30), MixerKind::Dsa, FfnKind::Moe),
            (18, "ME", 32, Some(32), MixerKind::Gdp, FfnKind::Moe),
            (19, "ME", 34, Some(34), MixerKind::Gdp, FfnKind::Moe),
            (20, "ME", 36, Some(36), MixerKind::Gdp, FfnKind::Moe),
            (21, "M", 38, None, MixerKind::Gdp, FfnKind::None),
            (22, "*E", 39, Some(39), MixerKind::Dsa, FfnKind::Moe),
            (23, "ME", 41, Some(41), MixerKind::Gdp, FfnKind::Moe),
            (24, "ME", 43, Some(43), MixerKind::Gdp, FfnKind::Moe),
            (25, "ME", 45, Some(45), MixerKind::Gdp, FfnKind::Moe),
            (26, "M", 47, None, MixerKind::Gdp, FfnKind::None),
            (27, "*E", 48, Some(48), MixerKind::Dsa, FfnKind::Moe),
            (28, "ME", 50, Some(50), MixerKind::Gdp, FfnKind::Moe),
            (29, "ME", 52, Some(52), MixerKind::Gdp, FfnKind::Moe),
            (30, "ME", 54, Some(54), MixerKind::Gdp, FfnKind::Moe),
            (31, "M", 56, None, MixerKind::Gdp, FfnKind::None),
            (32, "*E", 57, Some(57), MixerKind::Dsa, FfnKind::Moe),
            (33, "ME", 59, Some(59), MixerKind::Gdp, FfnKind::Moe),
            (34, "ME", 61, Some(61), MixerKind::Gdp, FfnKind::Moe),
            (35, "M", 63, None, MixerKind::Gdp, FfnKind::None),
            (36, "*E", 64, Some(64), MixerKind::Dsa, FfnKind::Moe),
            (37, "ME", 66, Some(66), MixerKind::Gdp, FfnKind::Moe),
            (38, "M-", 68, Some(69), MixerKind::Gdp, FfnKind::Dense),
            (39, "M-", 70, Some(71), MixerKind::Gdp, FfnKind::Dense),
        ];
        for (idx, exp) in expected.iter().enumerate() {
            let b = &cfg.blocks[idx];
            assert_eq!(
                (
                    b.index,
                    b.pattern.as_str(),
                    b.raw_attn,
                    b.raw_ffn,
                    b.mixer,
                    b.ffn
                ),
                *exp,
                "block {idx}"
            );
        }
        assert_eq!(cfg.blocks[13].dsa_sharing, DsaSharing::Off);
        assert_eq!(cfg.blocks[3].dsa_sharing, DsaSharing::Full);

        assert_eq!(cfg.moe_blocks.len(), 28);
        let b13 = cfg
            .moe_blocks
            .iter()
            .find(|m| m.block_index == 13)
            .unwrap();
        let b14 = cfg
            .moe_blocks
            .iter()
            .find(|m| m.block_index == 14)
            .unwrap();
        assert_eq!(b13.raw_layer, 23);
        assert_eq!(b14.raw_layer, 25);
        assert_eq!(b13.w1, ExpertFormat::Mxfp4);
        assert_eq!(b14.w1, ExpertFormat::Mxfp4);
        assert_eq!(b13.w2, ExpertFormat::AbsVq8d16);
        assert_eq!(b14.w2, ExpertFormat::AbsVq8d16);
        for m in &cfg.moe_blocks {
            if m.block_index == 13 || m.block_index == 14 {
                continue;
            }
            assert_eq!(m.w1, ExpertFormat::AbsVq4d256, "block {}", m.block_index);
        }

        // Exact record sizes: 444 pages AbsVQ, 558 pages MXFP4, zero padding.
        assert_eq!(
            ExpertFormat::AbsVq4d256
                .main_record_size(ExpertFormat::AbsVq8d16)
                .unwrap(),
            1_818_624
        );
        assert_eq!(
            ExpertFormat::Mxfp4
                .main_record_size(ExpertFormat::AbsVq8d16)
                .unwrap(),
            2_285_568
        );
        assert_eq!(1_818_624 % 4096, 0);
        assert_eq!(2_285_568 % 4096, 0);
        assert_eq!(1_818_624 / 4096, 444);
        assert_eq!(2_285_568 / 4096, 558);
    }
}
