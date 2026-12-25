//! Qwen4-35B-A3B-NVFP4 (`nvidia/Qwen4-35B-A3B-NVFP4`) RTX 5070 (`sm_120a`) inference crate.
//!
//! Architecture highlights:
//! - 30 Gated DeltaNet (GDN) layers with **sigmoid** output gate (reusing `crates/kernels/src/recurrent.rs`)
//! - 10 Qwen Sparse Attention (QSA) layers with native **FP4-E4M3-blk16 KV cache** (`5,760 B/tok` = `0.703 GiB` @ 128K)
//!   and 4:1 compressed ReLU indexer (top-512 blocks = 2048 + tail tokens)
//! - 4-stream Hyper-Connections (HC) (`hc_count=4, hc_lowrank=256`, grouped `1+w` RMSNorm)
//! - Layer-1 async `O_DIRECT`/`pread` NVMe PLE (`2 KiB/tok` hidden behind Layer 0)
//! - 256E NVFP4 MoE top-8 with 2-tier VRAM hot + pinned DDR5 cold placement (`0` NVMe misses)
//!   + optional 24-core VEX-AVX2 CPU F-split (`nemochonk_store::nvfp4_cpu`)
//! - 1-layer BF16 MTP (`IndexShare`) speculative decoding with Shared-Gumbel coupling

pub mod config;
pub mod exl3_weights;
pub mod kernels;
pub mod ple;
pub mod pups_cpu;
pub mod pups_weights;
pub mod runner;
pub mod weights;

pub use config::{qwen4_token_ids, Qwen4Config, Qwen4LayerKind};
pub use exl3_weights::{Qwen4Exl3ExpertLayout, Qwen4Exl3Weights, Qwen4WeightsFormat};
pub use kernels::{Qwen4PupsMoeTile, Qwen4Sm120Kernels};
pub use ple::{AsyncPleReader, PleHashParams, PleNgramState, PlePrefetchHandle, PleShardLayout};
pub use pups_weights::{PupsPackMeta, PupsQ8Linear, Qwen4PupsExpertLayout, Qwen4PupsWeights};
pub use runner::{Qwen4Runner, Qwen4RunnerConfig};
pub use weights::{ExpertLoc, ExpertScales, Qwen4ExpertLayout, Qwen4Weights};
