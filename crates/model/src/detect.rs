//! Automatic model-family detection from a checkpoint directory.

use crate::{ModelError, Result};
use std::fmt;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    NemoChonkNano,
    MuseGlimmer,
    TernaryBonsai,
    Inkling2Mini,
    Qwen4Moe,
    Nemotron35Super,
}

impl fmt::Display for ModelFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelFamily::NemoChonkNano => write!(f, "nemochonk-nano"),
            ModelFamily::MuseGlimmer => write!(f, "muse-glimmer-1.5"),
            ModelFamily::TernaryBonsai => write!(f, "ternary-bonsai-2.5-27b"),
            ModelFamily::Inkling2Mini => write!(f, "inkling-2-mini"),
            ModelFamily::Qwen4Moe => write!(f, "qwen4-moe"),
            ModelFamily::Nemotron35Super => write!(f, "nemotron-3.5-super"),
        }
    }
}

/// Detect the model family stored in `dir` by inspecting `params.json`/`siphon_quant.json`,
/// `.gguf` files (Ternary-Bonsai), or HuggingFace `config.json`.
pub fn detect_model_family(dir: impl AsRef<Path>) -> Result<ModelFamily> {
    let dir = dir.as_ref();
    if dir.is_file()
        && dir
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Ok(ModelFamily::TernaryBonsai);
    }
    if dir.join("params.json").exists() && dir.join("siphon_quant.json").exists() {
        return Ok(ModelFamily::NemoChonkNano);
    }
    if dir.is_dir() {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                {
                    return Ok(ModelFamily::TernaryBonsai);
                }
            }
        }
    }
    let cfg_path = dir.join("config.json");
    if !cfg_path.exists() {
        return Err(ModelError::NotFound(format!(
            "neither params.json+siphon_quant.json nor config.json found in {}",
            dir.display()
        )));
    }
    let text = std::fs::read_to_string(&cfg_path)?;
    let val: serde_json::Value = serde_json::from_str(&text)?;
    let model_type = val
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let text_type = val
        .get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let llm_type = val
        .get("llm_config")
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    match (model_type, text_type, llm_type) {
        ("muse_glimmer", _, _) | (_, "muse_glimmer_text", _) | ("muse_glimmer_text", _, _) => {
            Ok(ModelFamily::MuseGlimmer)
        }
        ("inkling2_loop", _, _) | (_, "inkling2_loop_text", _) | ("inkling2_loop_text", _, _) => {
            Ok(ModelFamily::Inkling2Mini)
        }
        ("qwen4_moe", _, _) | (_, "qwen4_moe_text", _) | ("qwen4_moe_text", _, _) => {
            Ok(ModelFamily::Qwen4Moe)
        }
        ("nemotron_h_omni", _, _) | ("nemotron_h", _, _) | (_, _, "nemotron_h") => {
            Ok(ModelFamily::Nemotron35Super)
        }
        _ => Err(ModelError::Invalid(format!(
            "unrecognized model_type={model_type:?} text_type={text_type:?} llm_type={llm_type:?} in {}",
            cfg_path.display()
        ))),
    }
}
