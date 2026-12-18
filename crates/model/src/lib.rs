//! NemoChonk-Nano model metadata, codebooks, CPU references, safetensors and `.nchk` packing.

mod codebooks_b64;
pub mod codebooks;
pub mod config;
pub mod pack;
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

/// Default local checkpoint directory used by CLI/tests.
pub const DEFAULT_CHECKPOINT_DIR: &str =
    "/home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0";
