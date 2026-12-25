//! Configuration and vocabulary loader for Underdog-Bark-3.0-Pro and Plus (`ParakeetForTDT`).

use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarkFormat {
    /// `Underdog-Bark-3.0-Pro`: stock BF16 `model.safetensors` (`ParakeetForTDT`).
    SafetensorsPro,
    /// `Underdog-Bark-3.0-Plus`: `model.bark` (`bark-levels-v2` / `bark-levels-v3`).
    BarkLevelsPlus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarkPrecision {
    /// Lossless BF16 `HMMA` (`m16n8k16`) for Pro, or lossless 4-bit-code+BF16-LUT `HMMA` for Plus.
    Native,
    /// Dynamic MXFP8 (`E4M3` + `UE8M0` block-32) double-rate `QMMA.SF` (`m16n8k32`) encoder linears.
    Mxfp8,
    /// Opt-in 2-level NVFP4 (`E2M1` + `UE4M3` block-16 + per-row `f32` scale) `OMMA.SF` (`m16n8k64`, `557.0 TF` peak).
    Nvfp4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarkNvfp4Mode {
    /// All 24-layer encoder linears (FF1/FF2 + QKV/O/RelK + Conv PW1/PW2) use NVFP4 `OMMA.SF`.
    Full,
    /// Hybrid: FF1/FF2 use NVFP4 `OMMA.SF`; Attn/Conv stay on MXFP8 `QMMA.SF`.
    FfnOnly,
    /// Selective mixed precision controlled by `BARK_NVFP4_SKIP_LAYERS` & `BARK_NVFP4_MXFP8_PROJS`.
    Smart,
}

impl BarkNvfp4Mode {
    pub fn from_env() -> Self {
        match std::env::var("BARK_NVFP4_MODE").as_deref() {
            Ok("ffn_only") | Ok("hybrid") => Self::FfnOnly,
            Ok("smart") | Ok("exact") => Self::Smart,
            _ => Self::Full,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::FfnOnly => "ffn_only",
            Self::Smart => "smart",
        }
    }
}

impl BarkPrecision {
    pub fn nvfp4_ff_dx() -> f32 {
        std::env::var("BARK_NVFP4_FF_DX")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(4.0)
    }

    pub fn nvfp4_conv_dx() -> f32 {
        std::env::var("BARK_NVFP4_CONV_DX")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(4.0)
    }

    pub fn nvfp4_o_dx() -> f32 {
        std::env::var("BARK_NVFP4_O_DX")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    }

    pub fn nvfp4_o_direct() -> bool {
        std::env::var("BARK_NVFP4_O_DIRECT").as_deref() != Ok("0")
    }

    pub fn nvfp4_rht16() -> bool {
        std::env::var("BARK_NVFP4_RHT16").as_deref() == Ok("1")
    }

    pub fn nvfp4_h64() -> bool {
        !Self::nvfp4_rht16() && std::env::var("BARK_NVFP4_H64").as_deref() == Ok("1")
    }

    pub fn nvfp4_mse_opt() -> bool {
        std::env::var("BARK_NVFP4_MSE").as_deref() != Ok("0")
    }

    pub fn nvfp4_skip_ends() -> usize {
        std::env::var("BARK_NVFP4_SKIP_ENDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
    }

    pub fn nvfp4_skip_layers() -> HashSet<usize> {
        let mut set = HashSet::new();
        if let Ok(s) = std::env::var("BARK_NVFP4_SKIP_LAYERS") {
            for tok in s.split(',') {
                if let Ok(idx) = tok.trim().parse::<usize>() {
                    set.insert(idx);
                }
            }
        }
        set
    }

    pub fn nvfp4_mxfp8_projs() -> HashSet<String> {
        let mut set = HashSet::new();
        if let Ok(s) = std::env::var("BARK_NVFP4_MXFP8_PROJS") {
            for tok in s.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    set.insert(t);
                }
            }
        }
        set
    }

    pub fn nvfp4_sub_enabled() -> bool {
        std::env::var("BARK_SUB_NVFP4").as_deref() == Ok("1")
    }

    pub fn nvfp4_resid_n64() -> bool {
        std::env::var("BARK_NVFP4_RESID_N64").as_deref() == Ok("1")
    }

    pub fn peak_tflops(self) -> f64 {
        match self {
            Self::Native => 144.0,
            Self::Mxfp8 => 281.2,
            Self::Nvfp4 => 557.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BarkEncoderConfig {
    pub num_mel_bins: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub conv_kernel_size: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub subsampling_factor: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub scale_input: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub convolution_bias: bool,
}

fn default_max_pos() -> usize {
    5000
}

#[derive(Debug, Clone, Deserialize)]
pub struct BarkAsrConfig {
    pub vocab_size: usize,
    pub blank_token_id: usize,
    pub decoder_hidden_size: usize,
    pub num_decoder_layers: usize,
    #[serde(default = "default_durations")]
    pub durations: Vec<u32>,
    #[serde(default = "default_max_symbols")]
    pub max_symbols_per_step: usize,
    pub encoder_config: BarkEncoderConfig,
    #[serde(default = "default_pad_id")]
    pub pad_token_id: usize,
}

fn default_durations() -> Vec<u32> {
    vec![0, 1, 2, 3, 4]
}

fn default_max_symbols() -> usize {
    10
}

fn default_pad_id() -> usize {
    2
}

impl BarkAsrConfig {
    pub fn head_dim(&self) -> usize {
        self.encoder_config.hidden_size / self.encoder_config.num_attention_heads
    }

    pub fn num_subsampling_stages(&self) -> usize {
        self.encoder_config.subsampling_factor.trailing_zeros() as usize
    }

    pub fn joint_out_dim(&self) -> usize {
        self.vocab_size + self.durations.len()
    }

    /// Output sequence length of the 3-stage `dw_striding` subsampling frontend.
    pub fn encoder_len(&self, valid_mel_frames: usize) -> usize {
        let mut n = valid_mel_frames;
        let k = self.encoder_config.subsampling_conv_kernel_size;
        let s = self.encoder_config.subsampling_conv_stride;
        let p = (k - 1) / 2;
        for _ in 0..self.num_subsampling_stages() {
            if n == 0 {
                return 0;
            }
            n = (n + 2 * p - k) / s + 1;
        }
        n
    }

    pub fn detect_format(model_dir: &Path) -> Result<BarkFormat, String> {
        if model_dir.join("model.safetensors").exists() && model_dir.join("config.json").exists() {
            Ok(BarkFormat::SafetensorsPro)
        } else if model_dir.join("model.bark").exists() {
            Ok(BarkFormat::BarkLevelsPlus)
        } else {
            Err(format!(
                "no Bark-3.0 checkpoint found in {} (expected model.safetensors+config.json or model.bark)",
                model_dir.display()
            ))
        }
    }

    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let cfg: BarkAsrConfig =
            serde_json::from_str(s).map_err(|e| format!("parse BarkAsrConfig: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_model_dir(model_dir: &Path) -> Result<(BarkFormat, Self), String> {
        let fmt = Self::detect_format(model_dir)?;
        match fmt {
            BarkFormat::SafetensorsPro => {
                let text = fs::read_to_string(model_dir.join("config.json"))
                    .map_err(|e| format!("read config.json: {e}"))?;
                Ok((fmt, Self::from_json_str(&text)?))
            }
            BarkFormat::BarkLevelsPlus => {
                let hdr = crate::bark_format::BarkArchive::read_header_only(
                    &model_dir.join("model.bark"),
                )?;
                Ok((fmt, Self::from_json_str(&hdr.config)?))
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let e = &self.encoder_config;
        if e.hidden_size == 0 || !e.hidden_size.is_multiple_of(e.num_attention_heads) {
            return Err(format!(
                "invalid hidden_size={} / num_attention_heads={}",
                e.hidden_size, e.num_attention_heads
            ));
        }
        if e.num_key_value_heads != e.num_attention_heads {
            return Err(format!(
                "expected MHA (num_kv_heads={} == num_heads={})",
                e.num_key_value_heads, e.num_attention_heads
            ));
        }
        if e.subsampling_conv_kernel_size != 3 || e.subsampling_conv_stride != 2 {
            return Err(format!(
                "unsupported subsampling kernel={} stride={}",
                e.subsampling_conv_kernel_size, e.subsampling_conv_stride
            ));
        }
        if self.num_decoder_layers != 2 {
            return Err(format!(
                "expected 2-layer LSTM decoder, got {}",
                self.num_decoder_layers
            ));
        }
        if self.durations.is_empty() || self.durations.len() > 8 {
            return Err(format!("unsupported durations {:?}", self.durations));
        }
        if e.conv_kernel_size % 2 != 1 {
            return Err(format!("conv_kernel_size {} must be odd", e.conv_kernel_size));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct BarkVocab {
    pub pieces: Vec<String>,
    pub special_ids: HashSet<usize>,
    pub blank_id: usize,
}

#[derive(Deserialize)]
struct CoreMlVocabFile {
    pieces: Vec<String>,
    #[serde(default)]
    special_ids: Vec<usize>,
    blank_id: usize,
}

#[derive(Deserialize)]
struct MlxConfigVocab {
    labels: Vec<String>,
}

#[derive(Deserialize)]
struct HfTokenizerModel {
    vocab: std::collections::HashMap<String, usize>,
}

#[derive(Deserialize)]
struct HfTokenizerFile {
    model: HfTokenizerModel,
}

impl BarkVocab {
    pub fn from_model_dir(model_dir: &Path, cfg: &BarkAsrConfig) -> Result<Self, String> {
        let coreml_vocab = model_dir.join("coreml/ane/vocab.json");
        if coreml_vocab.exists() {
            let text = fs::read_to_string(&coreml_vocab)
                .map_err(|e| format!("read {}: {e}", coreml_vocab.display()))?;
            let vf: CoreMlVocabFile =
                serde_json::from_str(&text).map_err(|e| format!("parse vocab.json: {e}"))?;
            let mut special_ids: HashSet<usize> = vf.special_ids.into_iter().collect();
            special_ids.insert(vf.blank_id);
            return Ok(Self {
                pieces: vf.pieces,
                special_ids,
                blank_id: vf.blank_id,
            });
        }
        let hf_tok = model_dir.join("tokenizer.json");
        if hf_tok.exists() {
            let text = fs::read_to_string(&hf_tok)
                .map_err(|e| format!("read {}: {e}", hf_tok.display()))?;
            let tf: HfTokenizerFile =
                serde_json::from_str(&text).map_err(|e| format!("parse tokenizer.json: {e}"))?;
            let n = tf.model.vocab.values().copied().max().map_or(0, |m| m + 1);
            let mut pieces = vec![String::new(); n];
            for (tok, id) in tf.model.vocab {
                if id < n {
                    pieces[id] = tok;
                }
            }
            let mut special_ids = HashSet::new();
            special_ids.insert(0);
            special_ids.insert(cfg.pad_token_id);
            special_ids.insert(cfg.blank_token_id);
            return Ok(Self {
                pieces,
                special_ids,
                blank_id: cfg.blank_token_id,
            });
        }
        let mlx_cfg = model_dir.join("mlx/config.json");
        if mlx_cfg.exists() {
            let text = fs::read_to_string(&mlx_cfg)
                .map_err(|e| format!("read {}: {e}", mlx_cfg.display()))?;
            let mc: MlxConfigVocab =
                serde_json::from_str(&text).map_err(|e| format!("parse mlx/config.json: {e}"))?;
            let mut special_ids = HashSet::new();
            special_ids.insert(0);
            special_ids.insert(cfg.pad_token_id);
            special_ids.insert(cfg.blank_token_id);
            return Ok(Self {
                pieces: mc.labels,
                special_ids,
                blank_id: cfg.blank_token_id,
            });
        }
        Err(format!(
            "no vocab found in {} (checked coreml/ane/vocab.json, tokenizer.json, mlx/config.json)",
            model_dir.display()
        ))
    }

    pub fn decode_ids(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            let idx = id as usize;
            if self.special_ids.contains(&idx) || idx >= self.pieces.len() {
                continue;
            }
            s.push_str(&self.pieces[idx]);
        }
        s.replace('\u{2581}', " ").trim().to_string()
    }
}
