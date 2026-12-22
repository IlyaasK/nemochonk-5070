//! NemoChonk-Nano model metadata, codebooks, CPU references, safetensors and `.nchk` packing.

mod codebooks_b64;
pub mod codebooks;
pub mod config;
pub mod detect;
pub mod pack;
pub mod pack_v2;
pub mod safetensors;
pub mod sha256;

use std::fmt;

#[derive(Debug)]
pub enum ModelError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Invalid(String),
    NotFound(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "I/O error: {e}"),
            ModelError::Json(e) => write!(f, "JSON error: {e}"),
            ModelError::Invalid(m) => write!(f, "invalid model data: {m}"),
            ModelError::NotFound(m) => write!(f, "not found: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<std::io::Error> for ModelError {
    fn from(e: std::io::Error) -> Self {
        ModelError::Io(e)
    }
}

impl From<serde_json::Error> for ModelError {
    fn from(e: serde_json::Error) -> Self {
        ModelError::Json(e)
    }
}

pub type Result<T, E = ModelError> = std::result::Result<T, E>;

/// Checkpoint revision of hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090.
pub const CHECKPOINT_REVISION: &str = "8d90b7b0b6c396599487fa00c046d01451cd57bf";

/// Default checkpoint directory when `--model-dir` / `NEMOCHONK_MODEL_DIR` is omitted.
pub const DEFAULT_CHECKPOINT_DIR: &str = ".";

/// Resolve the default checkpoint directory (`NEMOCHONK_MODEL_DIR`, else `"."`).
pub fn default_checkpoint_dir() -> std::path::PathBuf {
    std::env::var("NEMOCHONK_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(DEFAULT_CHECKPOINT_DIR))
}

/// Resolve a local checkpoint directory for tests: `NEMOCHONK_MODEL_DIR`, else
/// `$HOME/models/nemochonk-nano-siphon-5090-8d90b7b0` if present, else `"."`.
pub fn test_checkpoint_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("NEMOCHONK_MODEL_DIR") {
        return std::path::PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME") {
        let local = std::path::PathBuf::from(home)
            .join("models")
            .join("nemochonk-nano-siphon-5090-8d90b7b0");
        if local.exists() {
            return local;
        }
    }
    std::path::PathBuf::from(DEFAULT_CHECKPOINT_DIR)
}
