//! NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 + Built-in Recursive MTP + LiLiCorr DFlash
//! inference crate for RTX 5070 (`sm_120a`).

pub mod config;
pub mod expert_store;
pub mod kernels;
pub mod runner;
pub mod weights;

pub use config::{
    DynamicTopKConfig, LayerKind, LiLiCorrConfig, Nemotron35Config,
    NEMOTRON35_EXPECTED_ATTN_LAYERS, NEMOTRON35_EXPECTED_PATTERN,
};
pub use expert_store::{
    execute_latent_expert_cpu_f32, pack_nemotron35_rpk2, route_latent_moe_cpu, ExpertLoc,
    ExpertScalars, LatentMoeStore, LatentMoeStoreConfig, DOWN_CODES_BYTES, DOWN_CODES_OFFSET,
    DOWN_SCALES_BYTES, DOWN_SCALES_OFFSET, EXPERT_RECORD_BYTES, EXPERT_RECORD_PAGES,
    MTP_MOE_RAW_LAYER_IDX, NEMOTRON35_RPK2_FAMILY, UP_CODES_BYTES, UP_CODES_OFFSET,
    UP_SCALES_BYTES, UP_SCALES_OFFSET,
};
pub use kernels::Nemotron35Kernels;
pub use runner::{Nemotron35Runner, Nemotron35RunnerConfig, SpecMode};
pub use weights::{
    AttnLayerWeights, LatentMoEDenseWeights, LiLiCorrHeadWeights, LiLiCorrLayerWeights,
    LiLiCorrWeights, Mamba2LayerWeights, MtpWeights, Nemotron35DenseWeights,
};
