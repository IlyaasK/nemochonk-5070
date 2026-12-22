//! Configuration parsers for `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`
//! and `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr` DFlash.

use nemochonk_model::{ModelError, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

/// Verified 88-layer pattern (`M` = Mamba-2, `E` = LatentMoE, `*` = NoPE GQA Attention).
pub const NEMOTRON35_EXPECTED_PATTERN: &str =
    "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME";

/// Verified 8 NoPE GQA attention layer indices.
pub const NEMOTRON35_EXPECTED_ATTN_LAYERS: [usize; 8] = [7, 16, 25, 36, 47, 58, 69, 78];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Mamba,
    Moe,
    Attention,
}

impl LayerKind {
    pub fn from_block_type(s: &str) -> Result<Self> {
        match s {
            "mamba" => Ok(Self::Mamba),
            "moe" => Ok(Self::Moe),
            "attention" => Ok(Self::Attention),
            other => Err(ModelError::Invalid(format!(
                "unknown Nemotron-3.5 layer block type {other:?}"
            ))),
        }
    }

    pub fn symbol(self) -> char {
        match self {
            Self::Mamba => 'M',
            Self::Moe => 'E',
            Self::Attention => '*',
        }
    }
}

/// Optional `--dynamic-topk` routing configuration for LatentMoE.
///
/// When disabled (default), selects exact top-22 experts.
/// When enabled, keeps at least `min_k` experts (up to `top_k = 22`) until cumulative
/// unbiased sigmoid probability mass reaches `mass_threshold` of the top-22 sum,
/// then renormalizes the kept experts to `routed_scaling_factor = 5.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicTopKConfig {
    pub enabled: bool,
    pub min_k: usize,
    pub mass_threshold: f32,
}

impl Default for DynamicTopKConfig {
    fn default() -> Self {
        DynamicTopKConfig {
            enabled: false,
            min_k: 22,
            mass_threshold: 1.0,
        }
    }
}

impl DynamicTopKConfig {
    pub fn enabled(min_k: usize, mass_threshold: f32) -> Self {
        DynamicTopKConfig {
            enabled: true,
            min_k: min_k.clamp(1, 22),
            mass_threshold: mass_threshold.clamp(0.1, 1.0),
        }
    }

    pub fn effective_min_k(&self, top_k: usize) -> usize {
        if self.enabled {
            self.min_k.clamp(1, top_k)
        } else {
            top_k
        }
    }

    pub fn effective_threshold(&self) -> f32 {
        if self.enabled {
            self.mass_threshold.clamp(0.1, 1.0)
        } else {
            1.0
        }
    }
}

#[derive(Debug, Clone)]
pub struct Nemotron35Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_epsilon: f32,
    pub layers: Vec<LayerKind>,
    // Attention (NoPE GQA)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    // Mamba-2
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub n_groups: usize,
    pub conv_kernel: usize,
    pub chunk_size: usize,
    // LatentMoE
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub mlp_hidden_act: String,
    // Built-in 2-layer recursive MTP
    pub num_nextn_predict_layers: usize,
    pub mtp_layers: Vec<LayerKind>,
    // Special tokens
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct LlmConfigJson {
    hidden_size: usize,
    vocab_size: usize,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    layer_norm_epsilon: f32,
    layers_block_type: Vec<String>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    mamba_num_heads: usize,
    mamba_head_dim: usize,
    ssm_state_size: usize,
    n_groups: usize,
    conv_kernel: usize,
    #[serde(default = "default_chunk_size")]
    chunk_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    moe_latent_size: usize,
    moe_shared_expert_intermediate_size: usize,
    #[serde(default = "default_routed_scale")]
    routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    #[serde(default = "default_relu2")]
    mlp_hidden_act: String,
    #[serde(default)]
    num_nextn_predict_layers: usize,
    #[serde(default)]
    mtp_layers_block_type: Vec<String>,
    #[serde(default = "default_bos")]
    bos_token_id: u32,
    #[serde(default = "default_eos")]
    eos_token_id: u32,
    #[serde(default)]
    pad_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct RootConfigJson {
    llm_config: Option<LlmConfigJson>,
    #[serde(flatten)]
    flat: Option<LlmConfigJson>,
}

fn default_max_pos() -> usize {
    1_048_576
}
fn default_eps() -> f32 {
    1e-5
}
fn default_chunk_size() -> usize {
    128
}
fn default_routed_scale() -> f32 {
    5.0
}
fn default_true() -> bool {
    true
}
fn default_relu2() -> String {
    "relu2".to_string()
}
fn default_bos() -> u32 {
    1
}
fn default_eos() -> u32 {
    11
}

impl Nemotron35Config {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_file(dir.as_ref().join("config.json"))
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let root: RootConfigJson = serde_json::from_str(text)?;
        let c = root.llm_config.or(root.flat).ok_or_else(|| {
            ModelError::Invalid("missing llm_config in Nemotron-3.5 config.json".into())
        })?;
        let layers: Result<Vec<LayerKind>> = c
            .layers_block_type
            .iter()
            .map(|s| LayerKind::from_block_type(s))
            .collect();
        let layers = layers?;
        let mtp_layers: Result<Vec<LayerKind>> = c
            .mtp_layers_block_type
            .iter()
            .map(|s| LayerKind::from_block_type(s))
            .collect();
        let mtp_layers = mtp_layers?;

        let mut eos_token_ids = vec![2u32];
        if !eos_token_ids.contains(&c.eos_token_id) {
            eos_token_ids.push(c.eos_token_id);
        }

        Ok(Nemotron35Config {
            hidden_size: c.hidden_size,
            vocab_size: c.vocab_size,
            max_position_embeddings: c.max_position_embeddings,
            layer_norm_epsilon: c.layer_norm_epsilon,
            layers,
            num_attention_heads: c.num_attention_heads,
            num_key_value_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            mamba_num_heads: c.mamba_num_heads,
            mamba_head_dim: c.mamba_head_dim,
            ssm_state_size: c.ssm_state_size,
            n_groups: c.n_groups,
            conv_kernel: c.conv_kernel,
            chunk_size: c.chunk_size,
            n_routed_experts: c.n_routed_experts,
            num_experts_per_tok: c.num_experts_per_tok,
            moe_intermediate_size: c.moe_intermediate_size,
            moe_latent_size: c.moe_latent_size,
            moe_shared_expert_intermediate_size: c.moe_shared_expert_intermediate_size,
            routed_scaling_factor: c.routed_scaling_factor,
            norm_topk_prob: c.norm_topk_prob,
            mlp_hidden_act: c.mlp_hidden_act,
            num_nextn_predict_layers: c.num_nextn_predict_layers,
            mtp_layers,
            bos_token_id: c.bos_token_id,
            eos_token_ids,
            pad_token_id: c.pad_token_id,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layer_pattern_string(&self) -> String {
        self.layers.iter().map(|k| k.symbol()).collect()
    }

    pub fn mamba_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == LayerKind::Mamba).then_some(i))
            .collect()
    }

    pub fn moe_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == LayerKind::Moe).then_some(i))
            .collect()
    }

    pub fn attention_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == LayerKind::Attention).then_some(i))
            .collect()
    }

    /// Mamba-2 inner dimension `H_m * P = 128 * 64 = 8192`.
    pub fn mamba_d_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    /// Mamba-2 conv1d channel width `d_inner + 2 * n_groups * ssm_state_size = 10240`.
    pub fn mamba_conv_dim(&self) -> usize {
        self.mamba_d_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    /// Mamba-2 `in_proj` output width `z(8192) + xBC(10240) + dt(128) = 18560`.
    pub fn mamba_in_proj_dim(&self) -> usize {
        self.mamba_d_inner() + self.mamba_conv_dim() + self.mamba_num_heads
    }

    /// Fused `qkv_proj` output width `32*128 + 2*2*128 = 4608`.
    pub fn qkv_proj_dim(&self) -> usize {
        (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim
    }

    /// Backbone FP8 KV cache bytes per token across all 8 attention layers (`4096 B/tok`).
    pub fn fp8_kv_bytes_per_token(&self) -> usize {
        let n_attn = self.attention_layer_indices().len();
        n_attn * 2 * self.num_key_value_heads * self.head_dim
    }
}

/// Configuration for `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr` DFlash drafter.
#[derive(Debug, Clone)]
pub struct LiLiCorrConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub lilicorr_hidden_size: usize,
    pub lilicorr_topk: usize,
    pub lilicorr_num_layers: usize,
    pub lilicorr_num_heads: usize,
    pub lilicorr_logit_scale: f32,
}

impl Default for LiLiCorrConfig {
    fn default() -> Self {
        LiLiCorrConfig {
            num_layers: 5,
            hidden_size: 4096,
            intermediate_size: 12288,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            vocab_size: 131_072,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            sliding_window: 8192,
            block_size: 8,
            mask_token_id: 990,
            target_layer_ids: vec![1, 22, 43, 64, 85],
            conv_kernel_size: 2,
            conv_group_size: 16,
            lilicorr_hidden_size: 1024,
            lilicorr_topk: 8,
            lilicorr_num_layers: 2,
            lilicorr_num_heads: 8,
            lilicorr_logit_scale: 8.0,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RopeParamsJson {
    #[serde(default)]
    rope_theta: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct DFlashInnerJson {
    #[serde(default)]
    block_size: Option<usize>,
    #[serde(default = "default_lc_mask")]
    mask_token_id: u32,
    #[serde(default = "default_lc_taps")]
    target_layer_ids: Vec<usize>,
    #[serde(default = "default_lc_conv_k")]
    conv_kernel_size: usize,
    #[serde(default = "default_lc_conv_g")]
    conv_group_size: usize,
    #[serde(default)]
    lilicorr_hidden_size: Option<usize>,
    #[serde(default)]
    topk: Option<usize>,
    #[serde(default, alias = "lilicorr_candidate_topk")]
    lilicorr_topk: Option<usize>,
    #[serde(default)]
    lilicorr_num_layers: Option<usize>,
    #[serde(default)]
    lilicorr_num_heads: Option<usize>,
    #[serde(default)]
    logit_scale: Option<f32>,
    #[serde(default)]
    lilicorr_logit_scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct LiLiCorrSubJson {
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    lilicorr_hidden_size: Option<usize>,
    #[serde(default)]
    topk: Option<usize>,
    #[serde(default)]
    num_layers: Option<usize>,
    #[serde(default)]
    num_heads: Option<usize>,
    #[serde(default)]
    logit_scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct LiLiCorrRootJson {
    #[serde(default = "default_lc_layers")]
    num_hidden_layers: usize,
    #[serde(default = "default_lc_hidden")]
    hidden_size: usize,
    #[serde(default = "default_lc_inter")]
    intermediate_size: usize,
    #[serde(default = "default_lc_nq")]
    num_attention_heads: usize,
    #[serde(default = "default_lc_nkv")]
    num_key_value_heads: usize,
    #[serde(default = "default_lc_hd")]
    head_dim: usize,
    #[serde(default = "default_lc_vocab")]
    vocab_size: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RopeParamsJson>,
    #[serde(default = "default_lc_swa")]
    sliding_window: usize,
    #[serde(default)]
    block_size: Option<usize>,
    #[serde(default)]
    mask_token_id: Option<u32>,
    #[serde(default)]
    target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    dflash_config: Option<DFlashInnerJson>,
    #[serde(default)]
    lilicorr_config: Option<LiLiCorrSubJson>,
    #[serde(default)]
    lilicorr_hidden_size: Option<usize>,
    #[serde(default)]
    lilicorr_topk: Option<usize>,
    #[serde(default)]
    lilicorr_num_layers: Option<usize>,
    #[serde(default)]
    lilicorr_num_heads: Option<usize>,
    #[serde(default)]
    lilicorr_logit_scale: Option<f32>,
}

fn default_lc_layers() -> usize {
    5
}
fn default_lc_hidden() -> usize {
    4096
}
fn default_lc_inter() -> usize {
    12288
}
fn default_lc_nq() -> usize {
    32
}
fn default_lc_nkv() -> usize {
    8
}
fn default_lc_hd() -> usize {
    128
}
fn default_lc_vocab() -> usize {
    131_072
}
fn default_lc_swa() -> usize {
    8192
}
fn default_lc_mask() -> u32 {
    990
}
fn default_lc_taps() -> Vec<usize> {
    vec![1, 22, 43, 64, 85]
}
fn default_lc_conv_k() -> usize {
    2
}
fn default_lc_conv_g() -> usize {
    16
}

impl LiLiCorrConfig {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_file(dir.as_ref().join("config.json"))
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let r: LiLiCorrRootJson = serde_json::from_str(text)?;
        let def = Self::default();
        let df = r.dflash_config.as_ref();
        let lc = r.lilicorr_config.as_ref();
        Ok(LiLiCorrConfig {
            num_layers: r.num_hidden_layers,
            hidden_size: r.hidden_size,
            intermediate_size: r.intermediate_size,
            num_q_heads: r.num_attention_heads,
            num_kv_heads: r.num_key_value_heads,
            head_dim: r.head_dim,
            vocab_size: r.vocab_size,
            rms_norm_eps: r.rms_norm_eps,
            rope_theta: r
                .rope_parameters
                .and_then(|x| x.rope_theta)
                .or(r.rope_theta)
                .unwrap_or(def.rope_theta),
            sliding_window: r.sliding_window,
            block_size: df
                .and_then(|x| x.block_size)
                .or(r.block_size)
                .unwrap_or(def.block_size),
            mask_token_id: df
                .map(|x| x.mask_token_id)
                .or(r.mask_token_id)
                .unwrap_or(def.mask_token_id),
            target_layer_ids: df
                .map(|x| x.target_layer_ids.clone())
                .or(r.target_layer_ids)
                .unwrap_or(def.target_layer_ids),
            conv_kernel_size: df
                .map(|x| x.conv_kernel_size)
                .or(r.conv_kernel_size)
                .unwrap_or(def.conv_kernel_size),
            conv_group_size: df
                .map(|x| x.conv_group_size)
                .or(r.conv_group_size)
                .unwrap_or(def.conv_group_size),
            lilicorr_hidden_size: lc
                .and_then(|x| x.hidden_size.or(x.lilicorr_hidden_size))
                .or_else(|| df.and_then(|x| x.lilicorr_hidden_size))
                .or(r.lilicorr_hidden_size)
                .unwrap_or(def.lilicorr_hidden_size),
            lilicorr_topk: lc
                .and_then(|x| x.topk)
                .or_else(|| df.and_then(|x| x.lilicorr_topk.or(x.topk)))
                .or(r.lilicorr_topk)
                .unwrap_or(def.lilicorr_topk),
            lilicorr_num_layers: lc
                .and_then(|x| x.num_layers)
                .or_else(|| df.and_then(|x| x.lilicorr_num_layers))
                .or(r.lilicorr_num_layers)
                .unwrap_or(def.lilicorr_num_layers),
            lilicorr_num_heads: lc
                .and_then(|x| x.num_heads)
                .or_else(|| df.and_then(|x| x.lilicorr_num_heads))
                .or(r.lilicorr_num_heads)
                .unwrap_or(def.lilicorr_num_heads),
            lilicorr_logit_scale: lc
                .and_then(|x| x.logit_scale)
                .or_else(|| df.and_then(|x| x.lilicorr_logit_scale.or(x.logit_scale)))
                .or(r.lilicorr_logit_scale)
                .unwrap_or(def.lilicorr_logit_scale),
        })
    }

    pub fn draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_hf_specs_nemotron35_config() {
        let p = Path::new(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/hf_specs/nvidia__NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4__config.json",
        );
        if !p.exists() {
            return;
        }
        let cfg = Nemotron35Config::load_file(p).unwrap();
        assert_eq!(cfg.num_layers(), 88);
        assert_eq!(cfg.hidden_size, 4096);
        assert_eq!(cfg.vocab_size, 131_072);
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        assert!((cfg.layer_norm_epsilon - 1e-5).abs() < 1e-10);
        assert_eq!(cfg.layer_pattern_string(), NEMOTRON35_EXPECTED_PATTERN);
        assert_eq!(cfg.attention_layer_indices(), NEMOTRON35_EXPECTED_ATTN_LAYERS);
        assert_eq!(cfg.mamba_layer_indices().len(), 40);
        assert_eq!(cfg.moe_layer_indices().len(), 40);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.qkv_proj_dim(), 4608);
        assert_eq!(cfg.mamba_d_inner(), 8192);
        assert_eq!(cfg.mamba_conv_dim(), 10_240);
        assert_eq!(cfg.mamba_in_proj_dim(), 18_560);
        assert_eq!(cfg.n_routed_experts, 512);
        assert_eq!(cfg.num_experts_per_tok, 22);
        assert_eq!(cfg.moe_intermediate_size, 2688);
        assert_eq!(cfg.moe_latent_size, 1024);
        assert_eq!(cfg.moe_shared_expert_intermediate_size, 5376);
        assert!((cfg.routed_scaling_factor - 5.0).abs() < 1e-6);
        assert!(cfg.norm_topk_prob);
        assert_eq!(cfg.mlp_hidden_act, "relu2");
        assert_eq!(cfg.fp8_kv_bytes_per_token(), 4096);
        assert_eq!(cfg.mtp_layers, vec![LayerKind::Attention, LayerKind::Moe]);
        assert_eq!(cfg.eos_token_ids, vec![2, 11]);
    }

    #[test]
    fn parses_lilicorr_dflash_config_json() {
        let json = r#"{
            "num_hidden_layers": 5,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0,
            "sliding_window": 8192,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 990,
                "target_layer_ids": [1, 22, 43, 64, 85],
                "conv_kernel_size": 2,
                "conv_group_size": 16
            },
            "lilicorr_config": {
                "hidden_size": 1024,
                "topk": 8,
                "num_layers": 2,
                "num_heads": 8,
                "logit_scale": 8.0
            }
        }"#;
        let lc = LiLiCorrConfig::from_json_str(json).unwrap();
        assert_eq!(lc.num_layers, 5);
        assert_eq!(lc.hidden_size, 4096);
        assert_eq!(lc.intermediate_size, 12288);
        assert_eq!(lc.num_q_heads, 32);
        assert_eq!(lc.num_kv_heads, 8);
        assert_eq!(lc.block_size, 8);
        assert_eq!(lc.draft_tokens(), 7);
        assert_eq!(lc.mask_token_id, 990);
        assert_eq!(lc.target_layer_ids, vec![1, 22, 43, 64, 85]);
        assert_eq!(lc.lilicorr_hidden_size, 1024);
        assert_eq!(lc.lilicorr_topk, 8);
        assert_eq!(lc.lilicorr_num_layers, 2);
        assert_eq!(lc.lilicorr_num_heads, 8);
        assert!((lc.lilicorr_logit_scale - 8.0).abs() < 1e-6);
    }

    #[test]
    fn parses_real_staged_nemotron35_and_lilicorr_dirs() {
        let model_dir = Path::new("/home/ilyaas/models/Nemotron-3.5-Super-VL-120B-A12B-NVFP4");
        if model_dir.join("config.json").exists() {
            let cfg = Nemotron35Config::load(model_dir).unwrap();
            assert_eq!(cfg.num_layers(), 88);
            assert_eq!(cfg.layer_pattern_string(), NEMOTRON35_EXPECTED_PATTERN);
            assert_eq!(cfg.attention_layer_indices(), NEMOTRON35_EXPECTED_ATTN_LAYERS);
            assert!(model_dir.join("tokenizer.json").exists());
        }
        let lc_dir = Path::new("/home/ilyaas/models/Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr");
        if lc_dir.join("config.json").exists() {
            let lc = LiLiCorrConfig::load(lc_dir).unwrap();
            assert_eq!(lc.num_layers, 5);
            assert_eq!(lc.block_size, 8);
            assert_eq!(lc.draft_tokens(), 7);
            assert_eq!(lc.mask_token_id, 990);
            assert_eq!(lc.target_layer_ids, vec![1, 22, 43, 64, 85]);
            assert_eq!(lc.lilicorr_topk, 8);
            assert_eq!(lc.lilicorr_hidden_size, 1024);
            assert_eq!(lc.lilicorr_num_layers, 2);
            assert_eq!(lc.lilicorr_num_heads, 8);
            assert!((lc.lilicorr_logit_scale - 8.0).abs() < 1e-6);
            assert!(lc_dir.join("model.safetensors").exists());
        }
    }
}
