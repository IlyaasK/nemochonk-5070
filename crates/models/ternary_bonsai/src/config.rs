//! Ternary-Bonsai-2.5-27B (`qwen35` + `prism.hadamard` v1 + MTP) configuration parser.

use crate::gguf::GgufFile;
use nemochonk_model::{ModelError, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Parsed `prism.hadamard` rotated-basis metadata from the GGUF header.
#[derive(Debug, Clone)]
pub struct HadamardSpec {
    pub version: u32,
    pub block_size: usize,
    pub gdn_v_grouped: bool,
    /// Explicit sign vectors (`{-1, +1}` stored as `i8`) keyed by input width `K`.
    pub signs_by_width: HashMap<usize, Vec<i8>>,
    /// Forward-rotated weight tensor names (`y = W_f @ H(D * x)`).
    pub forward_weights: HashSet<String>,
    /// Inverse-rotated weight tensor names (`h = D * H(z)`, e.g. `token_embd.weight`).
    pub inverse_weights: HashSet<String>,
}

impl HadamardSpec {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let version = gguf.meta_u32("prism.hadamard.version").ok_or_else(|| {
            ModelError::Invalid("GGUF missing prism.hadamard.version".into())
        })?;
        if version != 1 {
            return Err(ModelError::Invalid(format!(
                "unsupported prism.hadamard.version {version} (expected 1)"
            )));
        }
        let block_size = gguf.meta_usize("prism.hadamard.block_size").ok_or_else(|| {
            ModelError::Invalid("GGUF missing prism.hadamard.block_size".into())
        })?;
        if block_size != 1024 {
            return Err(ModelError::Invalid(format!(
                "unsupported prism.hadamard.block_size {block_size} (expected 1024)"
            )));
        }
        let gdn_v_grouped = gguf
            .meta_bool("prism.hadamard.gdn_v_grouped")
            .unwrap_or(false);

        let sign_widths = gguf
            .meta_i32_array("prism.hadamard.sign_widths")
            .ok_or_else(|| ModelError::Invalid("GGUF missing prism.hadamard.sign_widths".into()))?;
        let sign_values = gguf
            .meta_i32_array("prism.hadamard.sign_values")
            .ok_or_else(|| ModelError::Invalid("GGUF missing prism.hadamard.sign_values".into()))?;

        let mut signs_by_width = HashMap::with_capacity(sign_widths.len());
        let mut off = 0usize;
        for w in sign_widths {
            if w <= 0 {
                return Err(ModelError::Invalid(format!(
                    "invalid prism.hadamard.sign_widths entry {w}"
                )));
            }
            let width = w as usize;
            let end = off + width;
            if end > sign_values.len() {
                return Err(ModelError::Invalid(format!(
                    "prism.hadamard.sign_values too short: need {end}, got {}",
                    sign_values.len()
                )));
            }
            let mut vec = Vec::with_capacity(width);
            for &v in &sign_values[off..end] {
                if v != -1 && v != 1 {
                    return Err(ModelError::Invalid(format!(
                        "prism.hadamard.sign_values entry {v} not in {{-1, +1}}"
                    )));
                }
                vec.push(v as i8);
            }
            signs_by_width.insert(width, vec);
            off = end;
        }
        if off != sign_values.len() {
            return Err(ModelError::Invalid(format!(
                "prism.hadamard.sign_values length {} != sum(sign_widths) {off}",
                sign_values.len()
            )));
        }

        let forward_weights: HashSet<String> = gguf
            .meta_str_array("prism.hadamard.weight_names")
            .unwrap_or_default()
            .into_iter()
            .map(str::to_string)
            .collect();
        let inverse_weights: HashSet<String> = gguf
            .meta_str_array("prism.hadamard.inverse_weight_names")
            .unwrap_or_default()
            .into_iter()
            .map(str::to_string)
            .collect();

        Ok(HadamardSpec {
            version,
            block_size,
            gdn_v_grouped,
            signs_by_width,
            forward_weights,
            inverse_weights,
        })
    }

    pub fn signs(&self, width: usize) -> Result<&[i8]> {
        self.signs_by_width
            .get(&width)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                ModelError::Invalid(format!(
                    "missing prism.hadamard sign vector for width {width}"
                ))
            })
    }
}

/// Complete hyperparameters for Ternary-Bonsai-2.5-27B (`qwen35`).
#[derive(Debug, Clone)]
pub struct BonsaiConfig {
    pub architecture: String,
    pub model_name: String,
    /// Total blocks in GGUF (`65` = `64` trunk + `1` MTP).
    pub block_count: usize,
    /// Number of trunk transformer layers (`64`).
    pub num_trunk_layers: usize,
    /// Number of MTP draft layers (`1` -> stored at `blk.64.*`).
    pub num_mtp_layers: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub full_attention_interval: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_head_dim: usize,
    pub ssm_num_k_heads: usize,
    pub ssm_num_v_heads: usize,
    pub ssm_inner_size: usize,
    pub ssm_conv_dim: usize,
    pub hadamard: HadamardSpec,
}

impl BonsaiConfig {
    /// Resolve either a `.gguf` file directly or the preferred `PTQ1_0-mtp.gguf` inside a directory.
    pub fn resolve_gguf_path(path: impl AsRef<Path>) -> Result<PathBuf> {
        let p = path.as_ref();
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        if !p.is_dir() {
            return Err(ModelError::NotFound(format!(
                "GGUF path does not exist: {}",
                p.display()
            )));
        }
        for preferred in [
            "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        ] {
            let cand = p.join(preferred);
            if cand.is_file() {
                return Ok(cand);
            }
        }
        let mut ggufs: Vec<PathBuf> = std::fs::read_dir(p)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|x| {
                x.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        ggufs.sort();
        ggufs.into_iter().next().ok_or_else(|| {
            ModelError::NotFound(format!("no .gguf file found in {}", p.display()))
        })
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::Invalid("GGUF missing general.architecture".into()))?
            .to_string();
        if arch != "qwen35" {
            return Err(ModelError::Invalid(format!(
                "expected general.architecture=\"qwen35\", got {arch:?}"
            )));
        }
        let model_name = gguf
            .meta_str("general.name")
            .unwrap_or("Ternary-Bonsai-2.5-27B")
            .to_string();

        let req_usize = |k: &str| -> Result<usize> {
            gguf.meta_usize(k)
                .ok_or_else(|| ModelError::Invalid(format!("GGUF missing {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32> {
            gguf.meta_f32(k)
                .ok_or_else(|| ModelError::Invalid(format!("GGUF missing {k}")))
        };

        let block_count = req_usize("qwen35.block_count")?;
        let num_mtp_layers = gguf
            .meta_usize("qwen35.nextn_predict_layers")
            .unwrap_or(0);
        if num_mtp_layers > block_count {
            return Err(ModelError::Invalid(format!(
                "nextn_predict_layers ({num_mtp_layers}) > block_count ({block_count})"
            )));
        }
        let num_trunk_layers = block_count - num_mtp_layers;
        let context_length = req_usize("qwen35.context_length")?;
        let hidden_size = req_usize("qwen35.embedding_length")?;
        let intermediate_size = req_usize("qwen35.feed_forward_length")?;
        let full_attention_interval = gguf
            .meta_usize("qwen35.full_attention_interval")
            .unwrap_or(4);
        let num_q_heads = req_usize("qwen35.attention.head_count")?;
        let num_kv_heads = req_usize("qwen35.attention.head_count_kv")?;
        let head_dim = req_usize("qwen35.attention.key_length")?;
        let value_length = req_usize("qwen35.attention.value_length")?;
        if value_length != head_dim {
            return Err(ModelError::Invalid(format!(
                "key_length ({head_dim}) != value_length ({value_length})"
            )));
        }
        let rms_norm_eps = req_f32("qwen35.attention.layer_norm_rms_epsilon")?;
        let rope_dim = req_usize("qwen35.rope.dimension_count")?;
        let rope_freq_base = req_f32("qwen35.rope.freq_base")?;
        let ssm_conv_kernel = req_usize("qwen35.ssm.conv_kernel")?;
        let ssm_head_dim = req_usize("qwen35.ssm.state_size")?;
        let ssm_num_k_heads = req_usize("qwen35.ssm.group_count")?;
        let ssm_num_v_heads = req_usize("qwen35.ssm.time_step_rank")?;
        let ssm_inner_size = req_usize("qwen35.ssm.inner_size")?;
        let ssm_conv_dim = 2 * ssm_num_k_heads * ssm_head_dim + ssm_inner_size;

        let tok_info = gguf.tensor_info("token_embd.weight")?;
        let vocab_size = tok_info.ne1();

        let hadamard = HadamardSpec::from_gguf(gguf)?;

        Ok(BonsaiConfig {
            architecture: arch,
            model_name,
            block_count,
            num_trunk_layers,
            num_mtp_layers,
            context_length,
            hidden_size,
            intermediate_size,
            vocab_size,
            full_attention_interval,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_dim,
            rope_freq_base,
            ssm_conv_kernel,
            ssm_head_dim,
            ssm_num_k_heads,
            ssm_num_v_heads,
            ssm_inner_size,
            ssm_conv_dim,
            hadamard,
        })
    }

    /// Returns `true` if trunk layer `il` (`0..num_trunk_layers`) is Full Attention
    /// (`(il + 1) % full_attention_interval == 0`), `false` if GDN linear attention.
    #[inline]
    pub fn is_full_attention_layer(&self, il: usize) -> bool {
        (il + 1).is_multiple_of(self.full_attention_interval)
    }

    pub fn num_full_attn_trunk_layers(&self) -> usize {
        (0..self.num_trunk_layers)
            .filter(|&il| self.is_full_attention_layer(il))
            .count()
    }

    pub fn num_gdn_trunk_layers(&self) -> usize {
        self.num_trunk_layers - self.num_full_attn_trunk_layers()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;

    #[test]
    fn parses_real_ternary_bonsai_gguf_header_if_present() {
        let dir = Path::new("/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF");
        let Ok(path) = BonsaiConfig::resolve_gguf_path(dir) else {
            return;
        };
        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.tensors.len(), 866);
        assert_eq!(gguf.file_len(), 6_232_818_944);

        let cfg = BonsaiConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.block_count, 65);
        assert_eq!(cfg.num_trunk_layers, 64);
        assert_eq!(cfg.num_mtp_layers, 1);
        assert_eq!(cfg.num_full_attn_trunk_layers(), 16);
        assert_eq!(cfg.num_gdn_trunk_layers(), 48);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.intermediate_size, 17408);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.num_q_heads, 24);
        assert_eq!(cfg.num_kv_heads, 4);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.ssm_head_dim, 128);
        assert_eq!(cfg.ssm_num_k_heads, 16);
        assert_eq!(cfg.ssm_num_v_heads, 48);
        assert_eq!(cfg.ssm_inner_size, 6144);
        assert_eq!(cfg.ssm_conv_dim, 10240);
        assert_eq!(cfg.hadamard.block_size, 1024);
        assert!(cfg.hadamard.gdn_v_grouped);
        assert_eq!(cfg.hadamard.signs(5120).unwrap().len(), 5120);
        assert_eq!(cfg.hadamard.signs(6144).unwrap().len(), 6144);
        assert_eq!(cfg.hadamard.signs(17408).unwrap().len(), 17408);
        assert_eq!(cfg.hadamard.forward_weights.len(), 401);
        assert!(cfg.hadamard.inverse_weights.contains("token_embd.weight"));

        // Verify exact GGML types and sizes on key tensors.
        let emb = gguf.tensor_info("token_embd.weight").unwrap();
        assert_eq!(emb.ggml_type, GgmlType::PTQ1_0);
        assert_eq!(emb.n_bytes, 278_118_400);
        let mtp_eh = gguf.tensor_info("blk.64.nextn.eh_proj.weight").unwrap();
        assert_eq!(mtp_eh.ggml_type, GgmlType::Q4_0);
        assert_eq!(mtp_eh.n_bytes, 29_491_200);
    }
}
