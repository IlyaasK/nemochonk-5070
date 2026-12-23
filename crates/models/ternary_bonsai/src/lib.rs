//! Ternary-Bonsai-2.5-27B-GGUF (`PTQ1_0` + `prism.hadamard` v1 + `Q4_0` MTP)
//! RTX 5070 (`sm_120a`) inference crate.

pub mod config;
pub mod gguf;
pub mod kernels;
pub mod runner;
pub mod tokenizer;
pub mod weights;

pub use config::{BonsaiConfig, HadamardSpec};
pub use gguf::{GgmlType, GgufFile, GgufTensorInfo, GgufValue};
pub use kernels::TernarySm120Kernels;
pub use runner::{
    BonsaiR2Flags, BonsaiRunnerConfig, TernaryBonsaiRunner, BONSAI_GDN_PIN_SAVED_BYTES,
    BONSAI_M1_EXACT_DRAM_BYTES, BONSAI_PEAK_DRAM_GBS, BONSAI_PEAK_HMMA_TF, BONSAI_PEAK_OMMA_TF,
    BONSAI_PEAK_QMMA_TF,
};
pub use tokenizer::BonsaiTokenizer;
pub use weights::{
    BonsaiWeights, FullAttnLayerWeights, GdnLayerWeights, MtpLayerWeights, TrunkLayerWeights,
};
