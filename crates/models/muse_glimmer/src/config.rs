//! Muse-Glimmer-1.5-30B-NVFP4 & DFlash2 assistant configuration parser.

use nemochonk_model::{ModelError, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub vocab_padded: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub is_sliding: Vec<bool>,
    pub rope_theta: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

#[derive(Debug, Deserialize)]
struct RopeParamsJson {
    #[serde(default)]
    rope_theta: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct TextConfigJson {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default = "default_swa")]
    sliding_window: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_post_eps")]
    post_norm_eps: f32,
    #[serde(default = "default_qk_scale")]
    qk_scale_factor: f32,
    #[serde(default = "default_out_mult")]
    output_multiplier: f32,
    #[serde(default = "default_softcap")]
    final_logit_softcapping: f32,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    rope_parameters: Option<RopeParamsJson>,
}

fn default_max_pos() -> usize { 1_048_576 }
fn default_swa() -> usize { 2048 }
fn default_eps() -> f32 { 1e-5 }
fn default_post_eps() -> f32 { 1e-8 }
fn default_qk_scale() -> f32 { 3.87 }
fn default_out_mult() -> f32 { 0.196_116_14 }
fn default_softcap() -> f32 { 20.0 }

#[derive(Debug, Deserialize)]
struct RootConfigJson {
    text_config: Option<TextConfigJson>,
    #[serde(flatten)]
    flat: Option<TextConfigJson>,
}

impl MuseConfig {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(dir.as_ref().join("config.json"))?;
        let root: RootConfigJson = serde_json::from_str(&text)?;
        let tc = root
            .text_config
            .or(root.flat)
            .ok_or_else(|| ModelError::Invalid("missing text_config in Muse-Glimmer config.json".into()))?;
        let base_theta = tc
            .rope_parameters
            .and_then(|r| r.rope_theta)
            .unwrap_or(500_000.0);
        let mut is_sliding = Vec::with_capacity(tc.num_hidden_layers);
        let mut rope_theta = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let sliding = tc
                .layer_types
                .get(l)
                .map(|s| s == "sliding_attention")
                .unwrap_or(l % 4 != 3);
            is_sliding.push(sliding);
            rope_theta.push(if sliding { base_theta } else { 0.0 });
        }
        let vocab_padded = tc.vocab_size.next_multiple_of(128);
        Ok(MuseConfig {
            num_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            intermediate_size: tc.intermediate_size,
            num_q_heads: tc.num_attention_heads,
            num_kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            vocab_size: tc.vocab_size,
            vocab_padded,
            max_position_embeddings: tc.max_position_embeddings,
            sliding_window: tc.sliding_window,
            rms_norm_eps: tc.rms_norm_eps,
            post_norm_eps: tc.post_norm_eps,
            qk_scale_factor: tc.qk_scale_factor,
            output_multiplier: tc.output_multiplier,
            final_logit_softcapping: tc.final_logit_softcapping,
            is_sliding,
            rope_theta,
        })
    }

    pub fn num_sliding_layers(&self) -> usize {
        self.is_sliding.iter().filter(|&&s| s).count()
    }

    pub fn num_full_layers(&self) -> usize {
        self.is_sliding.iter().filter(|&&s| !s).count()
    }
}

#[derive(Debug, Deserialize)]
struct DFlashInnerJson {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
}

#[derive(Debug, Deserialize)]
struct DFlashRootJson {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    sliding_window: usize,
    rope_parameters: Option<RopeParamsJson>,
    dflash_config: DFlashInnerJson,
}

impl DFlash2Config {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(dir.as_ref().join("config.json"))?;
        let r: DFlashRootJson = serde_json::from_str(&text)?;
        Ok(DFlash2Config {
            num_layers: r.num_hidden_layers,
            hidden_size: r.hidden_size,
            intermediate_size: r.intermediate_size,
            num_q_heads: r.num_attention_heads,
            num_kv_heads: r.num_key_value_heads,
            head_dim: r.head_dim,
            rms_norm_eps: r.rms_norm_eps,
            rope_theta: r.rope_parameters.and_then(|x| x.rope_theta).unwrap_or(500_000.0),
            sliding_window: r.sliding_window,
            block_size: r.dflash_config.block_size,
            mask_token_id: r.dflash_config.mask_token_id,
            target_layer_ids: r.dflash_config.target_layer_ids,
            conv_kernel_size: r.dflash_config.conv_kernel_size,
            conv_group_size: r.dflash_config.conv_group_size,
            selector_rank: r.dflash_config.selector_rank,
            selector_top_k: r.dflash_config.selector_top_k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::LayerSlabLayout;

    #[test]
    fn parses_real_muse_and_dflash2_configs_if_present() {
        let mdir = Path::new("/home/ilyaas/models/Muse-Glimmer-1.5-30B-NVFP4");
        if mdir.join("config.json").exists() {
            let cfg = MuseConfig::load(mdir).unwrap();
            assert_eq!(cfg.num_layers, 52);
            assert_eq!(cfg.hidden_size, 6656);
            assert_eq!(cfg.intermediate_size, 19968);
            assert_eq!(cfg.num_q_heads, 32);
            assert_eq!(cfg.num_kv_heads, 2);
            assert_eq!(cfg.num_sliding_layers(), 39);
            assert_eq!(cfg.num_full_layers(), 13);
            assert_eq!(cfg.vocab_size, 202_048);
            assert_eq!(cfg.vocab_padded, 202_112);
            let layout = LayerSlabLayout::for_config(&cfg);
            assert!(layout.total_bytes > 270_000_000 && layout.total_bytes < 275_000_000);
        }
        let ddir = Path::new("/home/ilyaas/models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
        if ddir.join("config.json").exists() {
            let dcfg = DFlash2Config::load(ddir).unwrap();
            assert_eq!(dcfg.num_layers, 5);
            assert_eq!(dcfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
            assert_eq!(dcfg.block_size, 16);
            assert_eq!(dcfg.mask_token_id, 201_818);
            assert_eq!(dcfg.selector_rank, 256);
        }
    }
}

