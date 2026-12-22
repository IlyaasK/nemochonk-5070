//! Resin-inspired model-agnostic inference substrate.
//!
//! Shares all pure infrastructure across every model family without imposing
//! generic layer/attention/MoE inheritance towers:
//! - [`runner`]: coarse-grained [`ModelRunner`] trait (zero hot-path virtual dispatch)
//! - [`cache_pool`]: `#![forbid(unsafe_code)]` unified fungible byte-slab allocator
//! - [`gumbel`]: deterministic Shared-Gumbel coupling sampler for lossless speculation
//! - [`graphs`]: bounded CUDA DecodeGraphs cache
//! - [`affinity`]: Arrow Lake P-core pinning guard
//! - [`pld`]: zero-GPU CPU suffix / prompt-lookup drafter
//! - [`profiler`]: CUDA-event GPU/CPU phase profiler

pub mod affinity;
pub mod cache_pool;
pub mod graphs;
pub mod gumbel;
pub mod pld;
pub mod profiler;
pub mod runner;

pub use affinity::InferenceAffinity;
pub use cache_pool::{
    CachePool, CachePoolError, GroupId, KvGroupFamily, KvGroupLayout, KvRetention, PageHandle,
    SlabId,
};
pub use graphs::{DecodeGraphs, DECODE_GRAPH_CAP};
pub use gumbel::{gumbel_noise, sample_shared_gumbel, SampleConfig};
pub use pld::{Drafts, SuffixDrafter, MAX_PROPOSE, MEMORY_BYTES as PLD_MEMORY_BYTES};
pub use profiler::{GpuTimers, Phase, Profiler, Stage, NUM_PHASES};
pub use runner::{GenFinish, GenOptions, GeneratedToken, GenerationSummary, ModelRunner};

pub type EResult<T> = Result<T, Box<dyn std::error::Error>>;
