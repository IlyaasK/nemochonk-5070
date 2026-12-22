//! Qwen4-35B-A3B-NVFP4 (`nvidia/Qwen4-35B-A3B-NVFP4`) configuration parser.

use nemochonk_model::{ModelError, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

/// Qwen4 special token IDs (`vocab_size = 248_320`).
pub mod qwen4_token_ids {
    pub const ENDOFTEXT: u32 = 248_044;
    pub const IM_START: u32 = 248_045;
    pub const IM_END: u32 = 248_046;
    pub const TOOL_CALL: u32 = 248_058;
    pub const THINK: u32 = 248_068;
    pub const END_THINK: u32 = 248_069;
}

/// Exact verified Layer-1 PLE n-gram polynomial multipliers (`ple_layer_ids = [2]`, 0-indexed layer 1).
pub const DEFAULT_PLE_MULTIPLIERS: [i64; 3] = [
    23_703_573_157_769,
    20_109_073_645_365,
    8_052_911_324_071,
];

/// Exact 16 prime head vocab sizes for the 16 PLE n-gram heads (8 bigram + 8 trigram).
pub const DEFAULT_PLE_HEAD_VOCAB_SIZES: [i64; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121,
    10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253,
    10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

/// Exact verified FP8 weight scale for the 128 PLE shards (`21 / 4096 = 0.005126953125`).
pub const DEFAULT_PLE_WEIGHT_SCALE: f32 = 21.0 / 4096.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Gated DeltaNet linear attention (`(l + 1) % 4 != 0`, 30 layers).
    Gdn,
    /// Qwen Sparse Attention with native FP4-E4M3-blk16 KV + 4:1 Indexer (`(l + 1) % 4 == 0`, 10 layers).
    Qsa,
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub eos_token_id: u32,
    pub layer_kinds: Vec<Qwen4LayerKind>,
    // GDN
    pub gdn_num_k_heads: usize,
    pub gdn_num_v_heads: usize,
    pub gdn_k_head_dim: usize,
    pub gdn_v_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub gdn_sigmoid_gate: bool,
    // QSA
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    // PLE
    pub ple_layer_ids_1based: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
    // MTP
    pub mtp_num_hidden_layers: usize,
}

#[derive(Debug, Deserialize)]
struct RopeParamsJson {
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct TextConfigJson {
    num_hidden_layers: usize,
    hidden_size: usize,
    #[serde(default = "default_hc_count")]
    hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    hc_lowrank: usize,
    vocab_size: usize,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_eos")]
    eos_token_id: u32,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default = "default_full_attn_interval")]
    full_attention_interval: usize,
    // GDN
    #[serde(default = "default_gdn_k_heads")]
    linear_num_key_heads: usize,
    #[serde(default = "default_gdn_v_heads")]
    linear_num_value_heads: usize,
    #[serde(default = "default_gdn_dim")]
    linear_key_head_dim: usize,
    #[serde(default = "default_gdn_dim")]
    linear_value_head_dim: usize,
    #[serde(default = "default_conv_k")]
    linear_conv_kernel_dim: usize,
    #[serde(default = "default_gate_type")]
    output_gate_type: String,
    // QSA
    #[serde(default = "default_q_heads")]
    num_attention_heads: usize,
    #[serde(default = "default_kv_heads")]
    num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    head_dim: usize,
    #[serde(default = "default_partial_rot")]
    partial_rotary_factor: f32,
    #[serde(default)]
    rope_parameters: Option<RopeParamsJson>,
    #[serde(default = "default_idx_heads")]
    indexer_n_heads: usize,
    #[serde(default = "default_idx_kv")]
    indexer_kv_heads: usize,
    #[serde(default = "default_idx_dim")]
    indexer_head_dim: usize,
    #[serde(default = "default_idx_ratio")]
    indexer_compress_ratio: usize,
    #[serde(default = "default_idx_budget")]
    indexer_budget: usize,
    // MoE
    #[serde(default = "default_num_experts")]
    num_experts: usize,
    #[serde(default = "default_topk")]
    num_experts_per_tok: usize,
    #[serde(default = "default_moe_inter")]
    moe_intermediate_size: usize,
    #[serde(default = "default_moe_inter")]
    shared_expert_intermediate_size: usize,
    // PLE
    #[serde(default = "default_ple_ids")]
    ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ple_dim")]
    ple_embed_dim: usize,
    #[serde(default = "default_conv_k")]
    ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default = "default_split_parts")]
    split_ngram_parts: usize,
    // MTP
    #[serde(default = "default_mtp_layers")]
    mtp_num_hidden_layers: usize,
}

fn default_hc_count() -> usize { 4 }
fn default_hc_lowrank() -> usize { 256 }
fn default_max_pos() -> usize { 1_048_576 }
fn default_eps() -> f32 { 1e-6 }
fn default_eos() -> u32 { qwen4_token_ids::ENDOFTEXT }
fn default_full_attn_interval() -> usize { 4 }
fn default_gdn_k_heads() -> usize { 16 }
fn default_gdn_v_heads() -> usize { 32 }
fn default_gdn_dim() -> usize { 128 }
fn default_conv_k() -> usize { 4 }
fn default_gate_type() -> String { "sigmoid".to_string() }
fn default_q_heads() -> usize { 16 }
fn default_kv_heads() -> usize { 2 }
fn default_head_dim() -> usize { 256 }
fn default_partial_rot() -> f32 { 0.25 }
fn default_idx_heads() -> usize { 4 }
fn default_idx_kv() -> usize { 1 }
fn default_idx_dim() -> usize { 128 }
fn default_idx_ratio() -> usize { 4 }
fn default_idx_budget() -> usize { 2048 }
fn default_num_experts() -> usize { 256 }
fn default_topk() -> usize { 8 }
fn default_moe_inter() -> usize { 512 }
fn default_ple_ids() -> Vec<usize> { vec![2] }
fn default_ple_dim() -> usize { 2048 }
fn default_ngram_size() -> usize { 3 }
fn default_heads_per_ngram() -> usize { 8 }
fn default_split_parts() -> usize { 128 }
fn default_mtp_layers() -> usize { 1 }

#[derive(Debug, Deserialize)]
struct RootConfigJson {
    text_config: Option<TextConfigJson>,
    #[serde(flatten)]
    flat: Option<TextConfigJson>,
}

impl Qwen4Config {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(dir.as_ref().join("config.json"))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let root: RootConfigJson = serde_json::from_str(text)?;
        let tc = root
            .text_config
            .or(root.flat)
            .ok_or_else(|| ModelError::Invalid("missing text_config in Qwen4 config.json".into()))?;
        let rope_theta = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(10_000_000.0);
        let partial_rotary_factor = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .unwrap_or(tc.partial_rotary_factor);
        let interval = tc.full_attention_interval.max(1);
        let mut layer_kinds = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let kind = match tc.layer_types.get(l).map(|s| s.as_str()) {
                Some("full_attention") => Qwen4LayerKind::Qsa,
                Some("linear_attention") => Qwen4LayerKind::Gdn,
                _ => {
                    if (l + 1).is_multiple_of(interval) {
                        Qwen4LayerKind::Qsa
                    } else {
                        Qwen4LayerKind::Gdn
                    }
                }
            };
            layer_kinds.push(kind);
        }
        Ok(Qwen4Config {
            num_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            hc_count: tc.hc_count,
            hc_lowrank: tc.hc_lowrank,
            vocab_size: tc.vocab_size,
            max_position_embeddings: tc.max_position_embeddings,
            rms_norm_eps: tc.rms_norm_eps,
            eos_token_id: tc.eos_token_id,
            layer_kinds,
            gdn_num_k_heads: tc.linear_num_key_heads,
            gdn_num_v_heads: tc.linear_num_value_heads,
            gdn_k_head_dim: tc.linear_key_head_dim,
            gdn_v_head_dim: tc.linear_value_head_dim,
            gdn_conv_kernel: tc.linear_conv_kernel_dim,
            gdn_sigmoid_gate: tc.output_gate_type == "sigmoid",
            num_q_heads: tc.num_attention_heads,
            num_kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            partial_rotary_factor,
            rope_theta,
            indexer_n_heads: tc.indexer_n_heads,
            indexer_kv_heads: tc.indexer_kv_heads,
            indexer_head_dim: tc.indexer_head_dim,
            indexer_compress_ratio: tc.indexer_compress_ratio,
            indexer_budget: tc.indexer_budget,
            num_experts: tc.num_experts,
            num_experts_per_tok: tc.num_experts_per_tok,
            moe_intermediate_size: tc.moe_intermediate_size,
            shared_expert_intermediate_size: tc.shared_expert_intermediate_size,
            ple_layer_ids_1based: tc.ple_layer_ids,
            ple_embed_dim: tc.ple_embed_dim,
            ple_conv_kernel: tc.ple_conv_kernel_size,
            ngram_size: tc.ngram_size,
            heads_per_ngram: tc.heads_per_ngram,
            split_ngram_parts: tc.split_ngram_parts,
            mtp_num_hidden_layers: tc.mtp_num_hidden_layers,
        })
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == Qwen4LayerKind::Gdn)
            .count()
    }

    pub fn num_qsa_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == Qwen4LayerKind::Qsa)
            .count()
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// 0-indexed layer ID that owns the PLE module (`ple_layer_ids = [2]` -> layer 1).
    pub fn ple_layer_idx(&self) -> Option<usize> {
        self.ple_layer_ids_1based
            .first()
            .and_then(|&id| id.checked_sub(1))
    }

    pub fn rope_dims(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor).round() as usize
    }

    /// Total FP4-E4M3-blk16 KV cache bytes per token across all QSA layers (`5,760 B/tok` for 10 layers).
    pub fn fp4_kv_bytes_per_token(&self) -> usize {
        let kv_elems = self.num_kv_heads * self.head_dim; // 512
        let per_vec = kv_elems / 2 + kv_elems / 16; // 256 + 32 = 288 B
        let per_layer = 2 * per_vec; // K + V = 576 B
        per_layer * self.num_qsa_layers()
    }

    /// Exact byte size of one NVFP4 routed expert record (`1,769,472 B = 1.6875 MiB`).
    pub fn routed_expert_record_bytes(&self) -> usize {
        let h = self.hidden_size;
        let i = self.moe_intermediate_size;
        let gate_or_up = i * (h / 2) + i * (h / 16);
        let down = h * (i / 2) + h * (i / 16);
        2 * gate_or_up + down
    }

    /// Number of compressed 4:1 top blocks selected by the QSA indexer (`2048 / 4 = 512`).
    pub fn indexer_top_blocks(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio.max(1)
    }

    /// Total PLE heads (`(ngram_size - 1) * heads_per_ngram = 16`).
    pub fn ple_num_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_verified_qwen4_spec_config() {
        let spec_path = Path::new(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/hf_specs/nvidia__Qwen4-35B-A3B-NVFP4__config.json",
        );
        if !spec_path.exists() {
            return;
        }
        let text = fs::read_to_string(spec_path).unwrap();
        let cfg = Qwen4Config::from_json_str(&text).unwrap();
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.num_gdn_layers(), 30);
        assert_eq!(cfg.num_qsa_layers(), 10);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_dim(), 8192);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.vocab_size, 248_320);
        assert!(cfg.gdn_sigmoid_gate);
        assert_eq!(cfg.num_q_heads, 16);
        assert_eq!(cfg.num_kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rope_dims(), 64);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.indexer_top_blocks(), 512);
        assert_eq!(cfg.ple_layer_idx(), Some(1));
        assert_eq!(cfg.ple_num_heads(), 16);
        assert_eq!(cfg.fp4_kv_bytes_per_token(), 5760);
        assert_eq!(cfg.routed_expert_record_bytes(), 1_769_472);
        // 128K FP4 KV = 131072 * 5760 = 754,974,720 B = 0.703125 GiB
        assert_eq!(131_072usize * cfg.fp4_kv_bytes_per_token(), 754_974_720);
    }
}
