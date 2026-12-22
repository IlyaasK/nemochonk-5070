//! `thinkingmachines/Inkling-2-Mini` (`26.4B` Looped-48 MoE + 3-layer DSpark)
//! Blackwell `sm_120a` RTX 5070 12 GB inference crate.
//!
//! Supports BOTH:
//! - Native `NVFP4/MXFP8` checkpoints (pinned 12 looped core layers in VRAM + 2-slot DDR5 staging)
//! - `LookAtMyQuant` (`lamq_trellis` v4, `inkling2-packed-v1`, 100% VRAM-resident with `0` PCIe!)

pub mod config;
pub mod kernels;
pub mod lamq_weights;
pub mod runner;
pub mod weights;

pub use config::{
    DSparkConfig, ExpertPrecision, Inkling2Config, Inkling2LoopConfig, VirtualVisit,
};
pub use kernels::{Inkling2Kernels, MoeTile, SrcPtrPack6};
pub use lamq_weights::{
    Inkling2WeightsFormat, LamqHostEmbed, LamqInkling2Weights, LamqVramBudget,
};
pub use runner::{Inkling2Runner, Inkling2RunnerConfig};
pub use weights::{
    DSparkWeights, Inkling2Weights, LayerMoEStorage, StageLayout, VramBudgetEstimate,
};
