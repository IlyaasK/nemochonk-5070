//! Configuration, exact Looped-48 virtual visit schedule, and safetensors manifest
//! validation for `thinkingmachines/Inkling-2-Mini` (+ bundled 3-layer DSpark).

use nemochonk_model::{ModelError, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertPrecision {
    Nvfp4,
    Mxfp8,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
}

/// One step in the virtual execution schedule (`0..48` for Inkling-2-Mini).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualVisit {
    /// Virtual execution index (`0..48`).
    pub visit: usize,
    /// Physical checkpoint layer index (`0..24`).
    pub physical_layer: usize,
    /// Core pass index (`0` for prelude/epilogue or first core pass; `1..num_passes` for repeated core passes).
    pub core_pass: usize,
    /// True if `physical_layer` is in the looped core (`6..18`).
    pub is_core: bool,
    /// True if cross-pass `MessageController` modulation is active (`core_pass >= 1`, visits `18..42`).
    pub has_cross_pass_messages: bool,
    /// True if local sliding-window attention (`visit % 6 != 5`), false if global (`visit % 6 == 5`).
    pub is_local: bool,
    /// Cache slot within the local (`0..40`) or global (`0..8`) KV group.
    pub kv_cache_slot: usize,
    /// True when `physical_layer % n_layers_per_attn_res_block == 0` (closes residual block).
    pub is_attn_res_boundary: bool,
}

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub intermediate_size: usize,
    pub num_routed_experts: usize,
    pub experts_per_token: usize,
    pub route_scale: f32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub final_logit_softcapping: f32,
    pub eos_token_id: u32,
    pub loop_cfg: Option<Inkling2LoopConfig>,
    pub expert_precisions: Vec<ExpertPrecision>,
    pub dspark: Option<DSparkConfig>,
}

#[derive(Debug, Clone)]
pub struct DSparkConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub local_layer_ids: Vec<usize>,
    pub target_layer_ids: Vec<usize>,
}

impl DSparkConfig {
    pub fn gamma(&self) -> usize {
        self.block_size - 1
    }

    pub fn is_local(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }
}

#[derive(Debug, Deserialize)]
struct LoopJson {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    #[serde(default)]
    is_varloop: bool,
}

#[derive(Debug, Deserialize)]
struct TextConfigJson {
    vocab_size: usize,
    unpadded_vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    local_layer_ids: Vec<usize>,
    sliding_window_size: usize,
    sconv_kernel_size: usize,
    n_layers_per_attn_res_block: usize,
    attn_res_normalize_values: bool,
    intermediate_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    route_scale: f32,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    rms_norm_eps: f32,
    model_max_length: usize,
    log_scaling_n_floor: usize,
    log_scaling_alpha: f32,
    final_logit_softcapping: f32,
    #[serde(default)]
    loop_config: Option<LoopJson>,
}

#[derive(Debug, Deserialize)]
struct MtpConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    local_layer_ids: Vec<usize>,
    sliding_window_size: usize,
    block_size: usize,
    markov_rank: usize,
    target_layer_ids: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct RootConfigJson {
    model_type: String,
    eos_token_id: u32,
    text_config: TextConfigJson,
    #[serde(default)]
    mtp_config: Option<MtpConfigJson>,
}

#[derive(Debug, Deserialize)]
struct QuantGroupJson {
    compute_dtype: String,
    #[serde(default)]
    required_activation_quantization: Option<serde_json::Value>,
    tensors: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct QuantModelJson {
    parameter_groups: Vec<QuantGroupJson>,
}

#[derive(Debug, Deserialize)]
struct HfQuantConfigJson {
    model: QuantModelJson,
}

impl Inkling2Config {
    /// Load `config.json` and optional `hf_quant_config.json` from a checkpoint directory.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg_text = fs::read_to_string(dir.join("config.json"))?;
        let quant_path = dir.join("hf_quant_config.json");
        let quant_text = if quant_path.exists() {
            Some(fs::read_to_string(quant_path)?)
        } else {
            None
        };
        Self::from_json_strs(&cfg_text, quant_text.as_deref())
    }

    pub fn from_json_strs(cfg_json: &str, quant_json: Option<&str>) -> Result<Self> {
        let root: RootConfigJson = serde_json::from_str(cfg_json)?;
        if root.model_type != "inkling2_loop" && root.model_type != "inkling2" {
            return Err(ModelError::Invalid(format!(
                "unexpected Inkling-2 model_type {:?}",
                root.model_type
            )));
        }
        let tc = root.text_config;
        let loop_cfg = match tc.loop_config {
            Some(lc) => {
                if lc.is_varloop {
                    return Err(ModelError::Invalid("Inkling-2 supports fixed loops only".into()));
                }
                if !(0 < lc.core_start
                    && lc.core_start < lc.core_end
                    && lc.core_end < tc.num_hidden_layers
                    && lc.num_passes >= 2
                    && lc.gate_rank > 0)
                {
                    return Err(ModelError::Invalid("invalid Inkling-2 loop_config".into()));
                }
                Some(Inkling2LoopConfig {
                    core_start: lc.core_start,
                    core_end: lc.core_end,
                    num_passes: lc.num_passes,
                    gate_rank: lc.gate_rank,
                })
            }
            None => None,
        };

        let mut expert_precisions = vec![ExpertPrecision::Nvfp4; tc.num_hidden_layers];
        if let Some(qstr) = quant_json {
            expert_precisions = parse_expert_precisions(qstr, tc.num_hidden_layers)?;
        } else if tc.num_hidden_layers == 24 {
            // Standard Inkling-2-Mini precision map: layers 0..20 NVFP4, 20..24 MXFP8.
            for slot in expert_precisions.iter_mut().skip(20) {
                *slot = ExpertPrecision::Mxfp8;
            }
        }

        let dspark = root.mtp_config.map(|mc| DSparkConfig {
            vocab_size: tc.vocab_size,
            hidden_size: mc.hidden_size,
            intermediate_size: mc.intermediate_size,
            num_hidden_layers: mc.num_hidden_layers,
            num_attention_heads: mc.num_attention_heads,
            num_key_value_heads: mc.num_key_value_heads,
            head_dim: mc.head_dim,
            rms_norm_eps: mc.rms_norm_eps,
            max_position_embeddings: mc.max_position_embeddings,
            rope_theta: mc.rope_theta,
            sliding_window_size: mc.sliding_window_size,
            block_size: mc.block_size,
            markov_rank: mc.markov_rank,
            local_layer_ids: mc.local_layer_ids,
            target_layer_ids: mc.target_layer_ids,
        });

        let cfg = Inkling2Config {
            vocab_size: tc.vocab_size,
            unpadded_vocab_size: tc.unpadded_vocab_size,
            hidden_size: tc.hidden_size,
            num_hidden_layers: tc.num_hidden_layers,
            num_attention_heads: tc.num_attention_heads,
            num_key_value_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            d_rel: tc.d_rel,
            rel_extent: tc.rel_extent,
            local_layer_ids: tc.local_layer_ids,
            sliding_window_size: tc.sliding_window_size,
            sconv_kernel_size: tc.sconv_kernel_size,
            n_layers_per_attn_res_block: tc.n_layers_per_attn_res_block,
            attn_res_normalize_values: tc.attn_res_normalize_values,
            intermediate_size: tc.intermediate_size,
            num_routed_experts: tc.n_routed_experts,
            experts_per_token: tc.num_experts_per_tok,
            route_scale: tc.route_scale,
            mlp_gate_softcap: tc.mlp_gate_softcap,
            mlp_up_softcap: tc.mlp_up_softcap,
            qk_l2_clip_threshold: tc.qk_l2_clip_threshold,
            rel_l2_clip_threshold: tc.rel_l2_clip_threshold,
            rms_norm_eps: tc.rms_norm_eps,
            max_position_embeddings: tc.model_max_length,
            log_scaling_n_floor: tc.log_scaling_n_floor,
            log_scaling_alpha: tc.log_scaling_alpha,
            final_logit_softcapping: tc.final_logit_softcapping,
            eos_token_id: root.eos_token_id,
            loop_cfg,
            expert_precisions,
            dspark,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.sconv_kernel_size != 4 {
            return Err(ModelError::Invalid("Inkling-2 requires sconv_kernel_size == 4".into()));
        }
        if self.unpadded_vocab_size > self.vocab_size {
            return Err(ModelError::Invalid("unpadded_vocab_size exceeds vocab_size".into()));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return Err(ModelError::Invalid("num_attention_heads must be divisible by num_key_value_heads".into()));
        }
        if self.head_dim != 128 || self.d_rel != 16 {
            return Err(ModelError::Invalid(format!(
                "Inkling-2 kernels expect head_dim=128, d_rel=16 (got {}, {})",
                self.head_dim, self.d_rel
            )));
        }
        if let Some(lc) = self.loop_cfg {
            if lc.core_start % self.n_layers_per_attn_res_block != 0
                || lc.core_end % self.n_layers_per_attn_res_block != 0
            {
                return Err(ModelError::Invalid(
                    "loop core boundaries must align to n_layers_per_attn_res_block".into(),
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn is_local_layer(&self, physical_layer: usize) -> bool {
        self.local_layer_ids.contains(&physical_layer)
    }

    #[inline]
    pub fn is_core_layer(&self, physical_layer: usize) -> bool {
        self.loop_cfg
            .is_some_and(|lc| physical_layer >= lc.core_start && physical_layer < lc.core_end)
    }

    /// Exact sconv channel width per visit: `2 * kv_dim + 2 * hidden_size` (`6656` for Mini).
    #[inline]
    pub fn sconv_state_width(&self) -> usize {
        2 * self.num_key_value_heads * self.head_dim + 2 * self.hidden_size
    }

    /// Build the exact virtual visit schedule (`48` visits for Inkling-2-Mini:
    /// prelude `0..6` 1x, core `6..18` 3x, tail `18..24` 1x).
    pub fn virtual_schedule(&self) -> Vec<VirtualVisit> {
        let mut raw: Vec<(usize, usize)> = Vec::new(); // (physical_layer, core_pass)
        match self.loop_cfg {
            None => {
                for l in 0..self.num_hidden_layers {
                    raw.push((l, 0));
                }
            }
            Some(lc) => {
                for l in 0..lc.core_start {
                    raw.push((l, 0));
                }
                for pass in 0..lc.num_passes {
                    for l in lc.core_start..lc.core_end {
                        raw.push((l, pass));
                    }
                }
                for l in lc.core_end..self.num_hidden_layers {
                    raw.push((l, 0));
                }
            }
        }

        let mut local_slot = 0usize;
        let mut global_slot = 0usize;
        raw.into_iter()
            .enumerate()
            .map(|(visit, (physical_layer, core_pass))| {
                let is_local = self.is_local_layer(physical_layer);
                let kv_cache_slot = if is_local {
                    let s = local_slot;
                    local_slot += 1;
                    s
                } else {
                    let s = global_slot;
                    global_slot += 1;
                    s
                };
                let is_core = self.is_core_layer(physical_layer);
                VirtualVisit {
                    visit,
                    physical_layer,
                    core_pass,
                    is_core,
                    has_cross_pass_messages: is_core && core_pass > 0,
                    is_local,
                    kv_cache_slot,
                    is_attn_res_boundary: physical_layer % self.n_layers_per_attn_res_block == 0,
                }
            })
            .collect()
    }

    pub fn execution_layer_count(&self) -> usize {
        match self.loop_cfg {
            None => self.num_hidden_layers,
            Some(lc) => {
                let core = lc.core_end - lc.core_start;
                self.num_hidden_layers - core + core * lc.num_passes
            }
        }
    }

    pub fn execution_local_count(&self) -> usize {
        self.virtual_schedule().iter().filter(|v| v.is_local).count()
    }

    pub fn execution_global_count(&self) -> usize {
        self.virtual_schedule().iter().filter(|v| !v.is_local).count()
    }

    /// Generate the exact set of expected `model.llm.*` safetensors names for this config.
    pub fn expected_llm_tensor_names(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for name in [
            "model.llm.embed.weight",
            "model.llm.embed_norm.weight",
            "model.llm.norm.weight",
            "model.llm.unembed.weight",
            "model.llm.attn_res.output_query",
        ] {
            out.insert(name.to_string());
        }
        for i in 0..self.num_hidden_layers.saturating_sub(1) {
            out.insert(format!("model.llm.attn_res.attn_queries.{i}"));
        }
        for i in 0..self.num_hidden_layers {
            out.insert(format!("model.llm.attn_res.mlp_queries.{i}"));
        }
        if self.loop_cfg.is_some() {
            out.insert("model.llm.middle_cycle_cross_pass_queries".to_string());
            out.insert("model.llm.middle_cycle_cross_pass_kv_queries".to_string());
        }
        for l in 0..self.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let local = self.is_local_layer(l);
            if local {
                out.insert(format!("{p}.attn_norm.weight"));
                out.insert(format!("{p}.attn.k_sconv.weight"));
                out.insert(format!("{p}.attn.v_sconv.weight"));
            } else {
                out.insert(format!("{p}.q_input_norm.weight"));
                out.insert(format!("{p}.k_input_norm.weight"));
                out.insert(format!("{p}.v_input_norm.weight"));
                out.insert(format!("{p}.attn.k_sconv.static_w"));
                out.insert(format!("{p}.attn.k_sconv.weight_proj"));
                out.insert(format!("{p}.attn.v_sconv.static_w"));
                out.insert(format!("{p}.attn.v_sconv.weight_proj"));
            }
            for suffix in [
                "mlp_norm.weight",
                "attn_sconv.weight",
                "mlp_sconv.weight",
                "attn.wq_du.weight",
                "attn.wk_dv.weight",
                "attn.wv_dv.weight",
                "attn.wr_du.weight",
                "attn.gate_attn.weight",
                "attn.attn_sink_proj.weight",
                "attn.wo_ud.weight",
                "attn.q_l2_clip.scale",
                "attn.rel_l2_clip.scale",
                "attn.rel_logits_proj.proj",
                "mlp.gate.weight",
                "mlp.gate.bias",
            ] {
                out.insert(format!("{p}.{suffix}"));
            }
            if self.is_core_layer(l) {
                for cname in ["attn", "k", "v", "mlp"] {
                    for wname in ["down_weight", "gain_weight", "forget_weight"] {
                        out.insert(format!("{p}.controllers.{cname}.{wname}"));
                    }
                }
            }
            let prec = self.expert_precisions[l];
            for mat in ["w13", "w2"] {
                out.insert(format!("{p}.mlp.experts.{mat}_weight"));
                if prec != ExpertPrecision::Bf16 {
                    out.insert(format!("{p}.mlp.experts.{mat}_weight_scale"));
                }
                if prec == ExpertPrecision::Nvfp4 {
                    out.insert(format!("{p}.mlp.experts.{mat}_weight_amax"));
                    out.insert(format!("{p}.mlp.experts.{mat}_weight_outer_scale_denominator"));
                }
            }
        }
        out
    }

    /// Generate the exact set of expected `mtp.safetensors` tensor names for DSpark.
    pub fn expected_dspark_tensor_names(&self) -> Option<BTreeSet<String>> {
        let ds = self.dspark.as_ref()?;
        let mut out = BTreeSet::new();
        for name in [
            "norm.weight",
            "fuse_weight",
            "mask_embed",
            "markov_head.markov_w1.weight",
            "markov_head.rnn_proj.weight",
            "markov_head.rnn_proj.bias",
            "markov_head.hidden_out.weight",
            "markov_head.hidden_out.bias",
            "markov_head.dflare_norm.weight",
        ] {
            out.insert(name.to_string());
        }
        for l in 0..ds.num_hidden_layers {
            let p = format!("layers.{l}");
            for suffix in [
                "dflare_norm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.k_norm_ctx.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.k_proj_ctx.weight",
                "self_attn.v_proj_ctx.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                out.insert(format!("{p}.{suffix}"));
            }
        }
        Some(out)
    }

    /// Validate a safetensors `weight_map` (`model.safetensors.index.json`) against
    /// `expected_llm_tensor_names()` (ignoring `model.visual.*` vision tensors).
    pub fn validate_llm_manifest(&self, weight_map: &BTreeMap<String, String>) -> Result<()> {
        let expected = self.expected_llm_tensor_names();
        let present: BTreeSet<String> = weight_map
            .keys()
            .filter(|k| k.starts_with("model.llm."))
            .cloned()
            .collect();
        let missing: Vec<_> = expected.difference(&present).take(5).cloned().collect();
        if !missing.is_empty() {
            return Err(ModelError::Invalid(format!(
                "Inkling-2 manifest missing {} LLM tensors (e.g. {:?})",
                expected.difference(&present).count(),
                missing
            )));
        }
        let extra: Vec<_> = present.difference(&expected).take(5).cloned().collect();
        if !extra.is_empty() {
            return Err(ModelError::Invalid(format!(
                "Inkling-2 manifest has {} unexpected LLM tensors (e.g. {:?})",
                present.difference(&expected).count(),
                extra
            )));
        }
        Ok(())
    }
}

fn parse_expert_precisions(quant_json: &str, num_layers: usize) -> Result<Vec<ExpertPrecision>> {
    let q: HfQuantConfigJson = serde_json::from_str(quant_json)?;
    let mut per_layer: Vec<Option<ExpertPrecision>> = vec![None; num_layers];

    for group in &q.model.parameter_groups {
        let prec = match group.compute_dtype.as_str() {
            "nvfp4" => {
                // Validate fouroversix_mae NVFP4 activation contract.
                if let Some(req) = &group.required_activation_quantization {
                    if req.get("scale_selection_rule").and_then(|v| v.as_str())
                        != Some("fouroversix_mae")
                        || req.get("block_size").and_then(|v| v.as_u64()) != Some(16)
                    {
                        return Err(ModelError::Invalid(
                            "unsupported Inkling-2 NVFP4 activation quantization".into(),
                        ));
                    }
                }
                Some(ExpertPrecision::Nvfp4)
            }
            "mxfp8" => {
                if let Some(req) = &group.required_activation_quantization {
                    if req.get("format").and_then(|v| v.as_str()) != Some("mxfp8_e4m3")
                        || req.get("scale_dtype").and_then(|v| v.as_str()) != Some("ue8m0")
                        || req.get("block_size").and_then(|v| v.as_u64()) != Some(32)
                    {
                        return Err(ModelError::Invalid(
                            "unsupported Inkling-2 MXFP8 activation quantization".into(),
                        ));
                    }
                }
                Some(ExpertPrecision::Mxfp8)
            }
            "bfloat16" => Some(ExpertPrecision::Bf16),
            _ => None,
        };
        let Some(prec) = prec else {
            continue;
        };
        for tname in &group.tensors {
            if let Some(rest) = tname.strip_prefix("model.llm.layers.") {
                if rest.contains(".mlp.experts.") && rest.ends_with("_weight") {
                    if let Some((idx_str, _)) = rest.split_once('.') {
                        let layer: usize = idx_str.parse().map_err(|_| {
                            ModelError::Invalid(format!("bad layer index in {tname}"))
                        })?;
                        if layer >= num_layers {
                            return Err(ModelError::Invalid(format!(
                                "layer {layer} out of range for {num_layers}"
                            )));
                        }
                        if let Some(prev) = per_layer[layer] {
                            if prev != prec {
                                return Err(ModelError::Invalid(format!(
                                    "mismatched w13/w2 expert precision in layer {layer}"
                                )));
                            }
                        } else {
                            per_layer[layer] = Some(prec);
                        }
                    }
                }
            }
        }
    }

    per_layer
        .into_iter()
        .enumerate()
        .map(|(l, p)| {
            p.ok_or_else(|| ModelError::Invalid(format!("missing expert precision for layer {l}")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const INKLING2_MINI_CONFIG: &str = r#"{
      "dtype": "bfloat16",
      "architectures": ["Inkling2LoopForConditionalGeneration"],
      "model_type": "inkling2_loop",
      "eos_token_id": 200006,
      "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "q_bias": false,
        "o_bias": false,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "use_value_norm_no_gamma": true,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": 200058,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": 128,
        "swa_num_attention_heads": 24,
        "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": true,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": true,
        "loop_config": {
          "core_start": 6,
          "core_end": 18,
          "num_passes": 3,
          "gate_rank": 64,
          "is_varloop": false
        }
      },
      "mtp_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "torch_dtype": "bfloat16",
        "q_bias": false,
        "o_bias": false,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48]
      }
    }"#;

    #[test]
    fn validates_exact_looped_48_virtual_schedule() {
        let cfg = Inkling2Config::from_json_strs(INKLING2_MINI_CONFIG, None).unwrap();
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.execution_layer_count(), 48);
        assert_eq!(cfg.execution_local_count(), 40);
        assert_eq!(cfg.execution_global_count(), 8);
        assert_eq!(cfg.sconv_state_width(), 6656);

        let sched = cfg.virtual_schedule();
        assert_eq!(sched.len(), 48);

        // Prelude 0..6 -> physical 0..6
        for (v, item) in sched.iter().enumerate().take(6) {
            assert_eq!(item.physical_layer, v);
            assert!(!item.is_core);
            assert!(!item.has_cross_pass_messages);
        }
        // Core pass 0: visits 6..18 -> physical 6..18, NO cross-pass messages
        for (v, item) in sched.iter().enumerate().take(18).skip(6) {
            assert_eq!(item.physical_layer, v);
            assert!(item.is_core);
            assert_eq!(item.core_pass, 0);
            assert!(!item.has_cross_pass_messages);
        }
        // Core pass 1: visits 18..30 -> physical 6..18, WITH cross-pass messages
        for (v, item) in sched.iter().enumerate().take(30).skip(18) {
            assert_eq!(item.physical_layer, v - 12);
            assert!(item.is_core);
            assert_eq!(item.core_pass, 1);
            assert!(item.has_cross_pass_messages);
        }
        // Core pass 2: visits 30..42 -> physical 6..18, WITH cross-pass messages
        for (v, item) in sched.iter().enumerate().take(42).skip(30) {
            assert_eq!(item.physical_layer, v - 24);
            assert!(item.is_core);
            assert_eq!(item.core_pass, 2);
            assert!(item.has_cross_pass_messages);
        }
        // Epilogue: visits 42..48 -> physical 18..24
        for (v, item) in sched.iter().enumerate().take(48).skip(42) {
            assert_eq!(item.physical_layer, v - 24);
            assert!(!item.is_core);
            assert!(!item.has_cross_pass_messages);
        }

        // Exact global visits: {5, 11, 17, 23, 29, 35, 41, 47}
        let globals: Vec<usize> = sched
            .iter()
            .filter(|v| !v.is_local)
            .map(|v| v.visit)
            .collect();
        assert_eq!(globals, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        for (slot, &gv) in globals.iter().enumerate() {
            assert_eq!(sched[gv].kv_cache_slot, slot);
        }

        // Core visits represent exactly 36/48 = 75% of all visits!
        let core_visits = sched.iter().filter(|v| v.is_core).count();
        assert_eq!(core_visits, 36);

        // Expert precision split: 0..20 NVFP4, 20..24 MXFP8
        for l in 0..20 {
            assert_eq!(cfg.expert_precisions[l], ExpertPrecision::Nvfp4);
        }
        for l in 20..24 {
            assert_eq!(cfg.expert_precisions[l], ExpertPrecision::Mxfp8);
        }

        // Expected LLM tensor count = 822 (exact match to HF model.safetensors.index.json!)
        let expected_llm = cfg.expected_llm_tensor_names();
        assert_eq!(expected_llm.len(), 822);

        // Expected DSpark tensor count = 9 + 3 * 15 = 54
        let expected_ds = cfg.expected_dspark_tensor_names().unwrap();
        assert_eq!(expected_ds.len(), 54);
    }

    #[test]
    fn validates_against_hf_spec_files_if_present() {
        let base = Path::new(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/hf_specs",
        );
        let cfg_p = base.join("thinkingmachines__Inkling-2-Mini__config.json");
        let q_p = base.join("thinkingmachines__Inkling-2-Mini__hf_quant_config.json");
        let idx_p = base.join("thinkingmachines__Inkling-2-Mini__index.json");
        if cfg_p.exists() && q_p.exists() && idx_p.exists() {
            let cfg_s = fs::read_to_string(cfg_p).unwrap();
            let q_s = fs::read_to_string(q_p).unwrap();
            let cfg = Inkling2Config::from_json_strs(&cfg_s, Some(&q_s)).unwrap();
            assert_eq!(cfg.execution_layer_count(), 48);

            #[derive(Deserialize)]
            struct Idx {
                weight_map: BTreeMap<String, String>,
            }
            let idx: Idx = serde_json::from_str(&fs::read_to_string(idx_p).unwrap()).unwrap();
            cfg.validate_llm_manifest(&idx.weight_map).unwrap();
        }
    }

    #[test]
    fn validates_real_downloaded_checkpoint_headers_if_present() {
        let dir = Path::new("/home/ilyaas/models/Inkling-2-Mini");
        if !dir.join("model.safetensors.index.json").exists() {
            return;
        }
        let cfg = Inkling2Config::load(dir).unwrap();
        assert_eq!(cfg.execution_layer_count(), 48);
        assert_eq!(cfg.execution_local_count(), 40);
        assert_eq!(cfg.execution_global_count(), 8);

        let ckpt = nemochonk_model::safetensors::Checkpoint::open_filtered(dir, |n| {
            n.starts_with("model.llm.")
        })
        .unwrap();
        assert_eq!(ckpt.metadata_total_size, 19_525_870_752);
        let expected_llm = cfg.expected_llm_tensor_names();
        assert_eq!(ckpt.tensor_count(), expected_llm.len());
        for name in &expected_llm {
            assert!(ckpt.has_tensor(name), "missing main tensor {name}");
        }

        let mtp_path = dir.join("mtp.safetensors");
        if mtp_path.exists() {
            let mtp = nemochonk_model::safetensors::Checkpoint::open_file(&mtp_path).unwrap();
            let expected_ds = cfg.expected_dspark_tensor_names().unwrap();
            assert_eq!(mtp.tensor_count(), expected_ds.len());
            for name in &expected_ds {
                assert!(mtp.has_tensor(name), "missing mtp tensor {name}");
            }
        }
    }
}
