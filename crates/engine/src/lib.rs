//! NemoChonk-Nano-95B-A7B-Siphon-5090 inference engine.

pub mod cache;
pub mod forward;
mod graphs;
pub mod hot_profile;
pub mod ops;
pub mod pld;
mod prefix_cache;
pub use prefix_cache::PrefixTier;
pub mod profiler;
pub mod scratch;
pub mod staging;
pub mod state;
pub mod weights;

use crate::cache::{CacheStats, HotCache, RamPins};
use crate::forward::{ForwardCtx, GroupChunkSpec, LogitsMode, PrefillMath, TreeSpec};
use crate::graphs::EngineGraphs;
use crate::hot_profile::{HotProfile, PROFILE_BYTES};
use crate::ops::{EResult, Gpu};
use crate::pld::SuffixDrafter;
use crate::profiler::{GpuTimers, Phase, Profiler, Stage};
use crate::scratch::{Scratch, DIM, LOGIT_ROWS, TOPK, VOCAB};
use crate::staging::{HostGroup, PrefillStaging};
use crate::state::StateManager;
use crate::weights::{ModelWeights, MTP_RECORD_SIZE};
use nemochonk_cuda as cuda;
use nemochonk_cuda::{Event, PinnedBuf};
use nemochonk_model::config::Config;
use nemochonk_model::pack::{mask_contains, subset_mask_to_u32, FLAG_REAP_SUBSET, FULL_MASK};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_store::{ExpertState, ExpertStore, StoreConfig};
use nemochonk_tokenizer::{ChatMessage, ReasoningEffort, RenderRequest, Tekken};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

pub use nemochonk_tokenizer as tokenizer;
pub use nemochonk_tokenizer::{
    ChatMessage as TokenizerChatMessage, ReasoningEffort as TokenizerReasoningEffort,
};

// Affinity is per calling thread. Restore the caller's mask after inference
// (in particular, do not constrain threads subsequently spawned by a server).
struct InferenceAffinity(libc::cpu_set_t);

impl InferenceAffinity {
    fn enter() -> Option<Self> {
        static FAST: std::sync::LazyLock<Vec<usize>> = std::sync::LazyLock::new(|| {
            let mut freqs = Vec::new();
            if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let Some(id) = name.to_str().and_then(|s| s.strip_prefix("cpu"))
                        .and_then(|s| s.parse::<usize>().ok()) else { continue };
                    let path = entry.path().join("cpufreq/cpuinfo_max_freq");
                    if let Some(khz) = std::fs::read_to_string(path).ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        freqs.push((id, khz));
                    }
                }
            }
            let peak = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
            freqs.into_iter().filter(|&(_, f)| f * 100 >= peak * 95)
                .map(|(id, _)| id).collect()
        });
        if FAST.is_empty() { return None; }
        unsafe {
            let mut old: libc::cpu_set_t = std::mem::zeroed();
            let mut mask: libc::cpu_set_t = std::mem::zeroed();
            let size = std::mem::size_of_val(&old);
            if libc::sched_getaffinity(0, size, &mut old) != 0 { return None; }
            for &id in FAST.iter() {
                if id < libc::CPU_SETSIZE as usize && libc::CPU_ISSET(id, &old) {
                    libc::CPU_SET(id, &mut mask);
                }
            }
            if libc::CPU_COUNT(&mask) == 0 || libc::sched_setaffinity(0, size, &mask) != 0 {
                return None;
            }
            Some(Self(old))
        }
    }
}

impl Drop for InferenceAffinity {
    fn drop(&mut self) {
        unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&self.0), &self.0); }
    }
}

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
// Independent RNG key tag for stochastic MTP draft sampling (seed ^ DRAFT_TAG);
// accept/residual/bonus streams use disjoint tags inside gpu_spec_verify_kernel.
const DRAFT_TAG: u64 = 0x4452414654303031;

pub type EngineResult<T> = EResult<T>;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub nchk_path: Option<PathBuf>,
    pub ram_gb: f64,
    pub ctx: usize,
    /// Keep the NVFP4 payload in mapped host memory and the indexer on device.
    pub kv_ram_active: bool,
    pub mtp: bool,
    pub prefetch_ahead: bool,
    pub profile: bool,
    pub chunk_size: usize,
    pub cpu_lane: bool,
    pub prefetch_depth: usize,
    pub prefetch_cap: usize,
    pub ram_gb_auto: bool,
    pub cuda_graphs: bool,
    /// Opt in to reduced-precision prefill (INT8 dense/expert activations
    /// and FP8 indexer queries). Never changes the decode sampling rule.
    pub imma_prefill: bool,
    pub ram_only: bool,
    /// Opt-in cache-aware / dynamic Top-K routing during decode: prunes
    /// low-weight NVMe-miss tail experts and renormalizes kept weights.
    /// Default false keeps routing 100% bit-exact.
    pub dynamic_topk: bool,
    /// Normalized router weight share below which an NVMe-miss tail expert
    /// may be pruned when `dynamic_topk` is enabled (calibrated default 0.25;
    /// rank-0 is always protected).
    pub nvme_tail_threshold: f32,
    pub profile_path: Option<PathBuf>,
    pub prefill_group_chunks: usize,
    pub pld: bool,
    /// Disable all prefix reuse, including GPU-resident continuations.
    pub no_prefix_cache: bool,
    /// Pageable history budget. Zero keeps live checkpoints only.
    pub prefix_cache_mib: usize,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_cache_disk_gb: f64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            model_dir: PathBuf::from(
                "/home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0",
            ),
            nchk_path: None,
            ram_gb: 10.0,
            ctx: 32768,
            kv_ram_active: false,
            mtp: false,
            prefetch_ahead: false,
            profile: false,
            chunk_size: 512,
            cpu_lane: false,
            prefetch_depth: 1,
            prefetch_cap: 3,
            ram_gb_auto: false,
            cuda_graphs: false,
            imma_prefill: false,
            ram_only: false,
            dynamic_topk: false,
            nvme_tail_threshold: 0.25,
            profile_path: None,
            prefill_group_chunks: scratch::PREFILL_GROUP_MAX,
            pld: true,
            no_prefix_cache: false,
            prefix_cache_mib: 1024,
            prefix_cache_dir: None,
            prefix_cache_disk_gb: 16.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenFinish {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct GenOptions {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub use_mtp: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Token offsets immediately following reusable chat-template sections.
    pub prefix_breakpoints: Vec<usize>,
}

impl Default for GenOptions {
    fn default() -> Self {
        GenOptions {
            max_tokens: 128,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: None,
            reasoning_effort: Some(ReasoningEffort::High),
            prefix_breakpoints: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedToken {
    pub id: u32,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct EngineStats {
    pub model_id: String,
    pub revision: String,
    pub dense_arena_bytes: usize,
    pub kv_bytes: usize,
    pub kv_host_bytes: usize,
    pub state_bytes: usize,
    pub snapshot_bytes: usize,
    pub scratch_bytes: usize,
    pub mtp_experts_bytes: usize,
    pub hot_vram_bytes: usize,
    pub hot_slots: usize,
    pub hot_slots_absvq: usize,
    pub hot_slots_mxfp4: usize,
    pub hot_budget_bytes: usize,
    pub ram_budget_bytes: u64,
    pub profile_path: String,
    pub profile_nonzero: usize,
    pub cpu_lane: bool,
    pub prefetch_depth: usize,
    pub ram_slots_absvq: usize,
    pub ram_slots_mxfp4: usize,
    pub prewarm_ram_experts: usize,
    pub prewarm_hot_experts: usize,
    pub effective_chunk_size: usize,
    pub ram_only: bool,
    pub cache: CacheStats,
    pub profiler: Profiler,
    pub vram_free_min: usize,
    pub ram_avail_min: u64,
    pub cuda_graphs: bool,
    pub graph_count: usize,
    pub prefetch_cap: usize,
    pub ram_gb_auto: bool,
    pub prefill_group_chunks: usize,
    pub pld_proposed: u64,
    pub pld_accepted: u64,
    pub pld_steps: u64,
}

#[derive(Debug, Clone)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub cache_tier: Option<PrefixTier>,
    pub decode_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub used_mtp: bool,
    pub finish: GenFinish,
    pub stats: EngineStats,
}

impl Generation {
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            (self.prompt_tokens - self.cached_tokens) as f64 / self.prefill_secs
        } else {
            0.0
        }
    }
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_secs > 0.0 {
            self.decode_tokens as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

struct TextStream {
    pending: Vec<u8>,
    text: String,
}

impl TextStream {
    fn new() -> Self {
        TextStream {
            pending: Vec::new(),
            text: String::new(),
        }
    }
    fn flush_lossy(&mut self) -> String {
        let mut out = append_utf8(&mut self.pending);
        if !self.pending.is_empty() {
            out.push('\u{FFFD}');
            self.pending.clear();
        }
        out
    }
    fn push(&mut self, tok: &Tekken, id: u32, skip_control: bool) -> String {
        if let Some(sp) = tok.special_token(id) {
            if sp.is_control && skip_control {
                return String::new();
            }
            let mut out = self.flush_lossy();
            out.push_str(&sp.text);
            return out;
        }
        match tok.token_bytes(id) {
            Ok(bytes) => self.pending.extend_from_slice(bytes),
            Err(_) => {}
        }
        append_utf8(&mut self.pending)
    }
    fn finish(&mut self) -> String {
        self.flush_lossy()
    }
}

fn append_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        if pending.is_empty() {
            break;
        }
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(unsafe {
                        std::str::from_utf8_unchecked(&pending[..valid])
                    });
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        pending.drain(..valid + bad);
                    }
                    None => {
                        pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
    out
}

struct DraftShortlist {
    ids: Vec<u32>,
    reverse: Vec<i32>,
    device_ids: cuda::DeviceBuf,
    device_reverse: cuda::DeviceBuf,
}

impl DraftShortlist {
    fn new(tokenizer: &Tekken, cap: usize) -> EResult<Self> {
        let mut ids = Vec::with_capacity(cap / 2);
        let mut reverse = vec![-1; VOCAB];
        for (id, col) in reverse.iter_mut().take(cap).enumerate() {
            if id < tokenizer.num_special_tokens() || tokenizer.token_bytes(id as u32)?.is_ascii() {
                *col = ids.len() as i32;
                ids.push(id as u32);
            }
        }
        let device_ids = cuda::DeviceBuf::alloc(ids.len() * 4)?;
        let device_reverse = cuda::DeviceBuf::alloc(reverse.len() * 4)?;
        // Both maps consist of initialized, padding-free 32-bit integers.
        unsafe {
            device_ids.copy_from_host(std::slice::from_raw_parts(ids.as_ptr().cast(), ids.len() * 4))?;
            device_reverse.copy_from_host(std::slice::from_raw_parts(reverse.as_ptr().cast(), reverse.len() * 4))?;
        }
        Ok(Self { ids, reverse, device_ids, device_reverse })
    }
}

pub struct Engine {
    pub config: EngineConfig,
    pub tokenizer: Arc<Tekken>,
    pub weights: ModelWeights,
    pub states: StateManager,
    pub scratch: Scratch,
    pub hot: HotCache,
    pub store: ExpertStore,
    pub expert_masks_dev: cuda::DeviceBuf,
    pub pins: RamPins,
    pub timers: GpuTimers,
    pub router_event: Event,
    pub lookahead_event: Event,
    pub down_event: Event,
    pub stage_dma_done: [Event; 2],
    pub stage_compute_done: [Event; 2],
    pub wave_pins: [RamPins; 2],
    pub staging: PrefillStaging,
    pub router_host_ids: PinnedBuf,
    pub router_host_weights: PinnedBuf,
    pub group_router_host_ids: PinnedBuf,
    pub group_router_host_weights: PinnedBuf,
    pub look_host_ids: [PinnedBuf; 2],
    pub look_host_weights: [PinnedBuf; 2],
    pub hot_profile: HotProfile,
    profile_saved: bool,
    pub prof: Profiler,
    pub cache_stats: CacheStats,
    pub main_pos: usize,
    pub mtp_pos: usize,
    pub chunk_size: usize,
    pub model_id: String,
    pub revision: String,
    pub ram_budget_bytes: u64,
    pub hot_budget_bytes: usize,
    pub prewarm_ram: usize,
    pub prewarm_hot: usize,
    rng_counter: u64,
    draft_rng_counter: u64,
    draft_vocab: usize,
    shortlist: Option<DraftShortlist>,
    decode_step_counter: u64,
    graphs: EngineGraphs,
    mtp_argmax_done: bool,
    pld_drafter: SuffixDrafter,
    pld_proposed: u64,
    pld_accepted: u64,
    pld_steps: u64,
    pld_streak: usize,
    capture_prefill_logits: bool,
    last_prefill_logits: Vec<f32>,
    prefix: prefix_cache::PrefixCache,
    // Must be dropped last (context owns module/stream lifetimes).
    pub gpu: Gpu,
}

// The engine is moved into a Mutex in the HTTP wrapper; CUDA context binding is
// restored on every API entry via Gpu::make_current().
unsafe impl Send for Engine {}

/// Kept experts per slab class from the `.nchk` header (REAP subset aware).
fn kept_class_counts(store: &ExpertStore) -> [usize; 2] {
    let layers = store.header().layers.len().min(28);
    let mut kept = [0usize; 2];
    for l in 0..layers {
        let class = store.ledger().class_of_layer(l);
        let meta = &store.header().layers[l];
        kept[class] += meta.kept_experts().min(meta.num_experts as usize);
    }
    kept
}

/// Fetch a bounded batch of experts into RAM slots (batch must fit the class
/// free slots; caller releases/reuses slots between batches). Reads are sorted
/// per layer so O_DIRECT walks each packed slab ascending.
fn fetch_experts_to_ram(store: &mut ExpertStore, batch: &[(usize, usize)]) -> EResult<()> {
    const LAYERS: usize = 28;
    let mut by_layer: Vec<Vec<u32>> = vec![Vec::new(); LAYERS];
    for &(layer, expert) in batch {
        if layer >= LAYERS || expert >= 512 {
            return Err(format!("prewarm bad expert ({layer}, {expert})").into());
        }
        by_layer[layer].push(expert as u32);
    }
    for (layer, exps) in by_layer.iter_mut().enumerate() {
        if exps.is_empty() {
            continue;
        }
        exps.sort_unstable();
        exps.dedup();
        let mut guard = 0usize;
        loop {
            let mut not_ram = Vec::new();
            for &e in exps.iter() {
                if !matches!(store.state(layer, e as usize), ExpertState::Ram(_)) {
                    not_ram.push(e);
                }
            }
            if not_ram.is_empty() {
                break;
            }
            guard += 1;
            if guard > 1_000_000 {
                return Err("prewarm stalled".into());
            }
            if store.pending_nvme() == 0 {
                let rep = store.submit_prefetch(layer, &not_ram)?;
                if store.pending_nvme() == 0
                    && rep.nvme_deferred == 0
                    && rep.nvme_submitted == 0
                {
                    if rep.skipped_missing > 0 {
                        return Err(format!(
                            "prewarm selected a pruned/missing expert in layer {layer}"
                        )
                        .into());
                    }
                    for _ in 0..32 {
                        std::hint::spin_loop();
                    }
                    let _ = store.poll_completions()?;
                    std::thread::sleep(std::time::Duration::from_micros(8));
                    continue;
                }
                if store.pending_nvme() > 0 {
                    let _ = store.drain(100_000)?;
                }
            } else {
                let _ = store.wait_completions()?;
            }
        }
    }
    Ok(())
}

/// Distinct records take priority over mirrors. In streaming mode the FIFO
/// still needs two DMA banks, the current wave and two lookahead waves.
fn prewarm_capacity(
    kept: usize,
    hot: usize,
    ram_slots: usize,
    ram_only: bool,
    max_routed_rows: usize,
) -> (usize, usize) {
    let rest = kept - hot;
    // No scan FIFO is necessary when all records fit across the two
    // tiers and even the largest simultaneous decode batch can be staged.
    let covered = ram_slots >= rest + hot.min(max_routed_rows * TOPK);
    let reserve = if !ram_only && !covered {
        (scratch::PREFILL_FIFO_WAVES * scratch::PREFILL_WAVE_SLOTS).max(max_routed_rows * TOPK)
    } else {
        0
    };
    let usable = ram_slots.saturating_sub(reserve);
    (rest.min(usable), usable.saturating_sub(rest).min(hot))
}

fn prewarm_class(
    gpu: &Gpu,
    store: &mut ExpertStore,
    hot: &mut HotCache,
    profile: Option<&HotProfile>,
    ranked: &[(usize, usize)],
    ram_only: bool,
    max_routed_rows: usize,
) -> EResult<(usize, usize)> {
    let Some(&(layer, _)) = ranked.first() else { return Ok((0, 0)) };
    let class = store.ledger().class_of_layer(layer);
    let ram_slots = store.ledger().ram_slots(class);
    let hot_slots = hot.slots_class(class);
    // RAM-only needs one replaceable staging slot unless everything is hot.
    let hot_count = if ram_only && ranked.len() > hot_slots {
        hot_slots.saturating_sub(1)
    } else {
        hot_slots.min(ranked.len())
    };
    let (ram_count, mirrors) =
        prewarm_capacity(ranked.len(), hot_count, ram_slots, ram_only, max_routed_rows);
    let (hot_set, rest) = ranked.split_at(hot_count);
    if ram_only && ram_count != rest.len() {
        return Err(format!(
            "--ram-only prewarm: class {class} needs {} RAM experts but only {ram_slots} RAM slots",
            rest.len()
        ).into());
    }

    // Keep the least popular (first to be evicted) hot records. Once the
    // suffix starts, all remaining hot records together fit in RAM, including
    // when it straddles a batch boundary. No re-read or VRAM->RAM copy.
    let release_count = hot_count - mirrors;
    let streaming = ram_count < rest.len();
    let rec_len = HotCache::record_size_for_class(class);
    for (i, batch) in hot_set.chunks(ram_slots).enumerate() {
        fetch_experts_to_ram(store, batch)?;
        let release = release_count.saturating_sub(i * ram_slots);
        for (j, &(layer, expert)) in batch.iter().enumerate() {
            let ExpertState::Ram(s) = store.state(layer, expert) else {
                return Err(format!("prewarm hot expert {layer}:{expert} is not resident").into());
            };
            let src = store.ram_slot_addr(class, s)? as *const u8;
            let slot = hot.reserve(layer, expert)?;
            if let Some(profile) = profile {
                if streaming {
                    // Evicting the last copy costs an NVMe read.
                    hot.seed_lfu_profile(layer, expert, profile.score(layer, expert));
                } else {
                    // Mirrors cost only a RAM hit. Count preloading as one
                    // observation; normal 3x LFU admission still applies.
                    hot.seed_lfu(layer, expert, 1);
                }
            }
            gpu.h2d(hot.slot_ptr(layer, slot), unsafe {
                std::slice::from_raw_parts(src, rec_len)
            }, &gpu.dma)?;
            if !streaming && j < release && !hot.protect(layer, expert) {
                return Err("failed to protect VRAM-only prewarm record".into());
            }
        }
        gpu.dma.synchronize()?;
        for &(layer, expert) in batch.iter().take(release) {
            if !store.release_ram_expert(layer, expert) {
                return Err(format!("failed to release prewarmed hot expert {layer}:{expert}").into());
            }
        }
    }
    if ram_count != 0 {
        fetch_experts_to_ram(store, &rest[..ram_count])?;
    }
    if streaming {
        store.reserve_streaming(class, &rest[..ram_count]);
    } else {
        // A VRAM-only record must not be a future admission victim.
        for &(layer, expert) in ranked {
            if !matches!(store.state(layer, expert), ExpertState::Ram(_))
                && !hot.is_protected(layer, expert)
            {
                return Err(format!(
                    "prewarm lost coverage for layer {layer} expert {expert}"
                ).into());
            }
        }
    }
    Ok((ram_count + mirrors, hot_count))
}

fn prewarm_store(
    gpu: &Gpu,
    store: &mut ExpertStore,
    hot: &mut HotCache,
    profile: &HotProfile,
    ram_only: bool,
    max_routed_rows: usize,
) -> EResult<(usize, usize)> {
    let cold = !ram_only && profile.nonzero_count() == 0;
    if cold {
        hot.begin_cold_prefill();
    }
    let mut total_ram = 0;
    let mut total_hot = 0;
    for class in 0..2 {
        let layers: Vec<_> = (0..28)
            .filter(|&l| store.ledger().class_of_layer(l) == class)
            .collect();
        let mut ranked = profile.rank_for_layers(&layers);
        if store.header().flags & FLAG_REAP_SUBSET != 0 {
            ranked.retain(|&(l, e)| mask_contains(&store.header().layers[l].subset_mask, e as u32));
        }
        let (ram_count, hot_count) = prewarm_class(
            gpu, store, hot, (!cold).then_some(profile), &ranked, ram_only, max_routed_rows,
        )?;
        total_ram += ram_count;
        total_hot += hot_count;
    }
    if store.pending_nvme() != 0 {
        return Err(format!(
            "prewarm left {} pending NVMe reads",
            store.pending_nvme()
        )
        .into());
    }
    gpu.dma.synchronize()?;
    Ok((total_ram, total_hot))
}

fn dist_slots(total: usize, n: usize) -> Vec<usize> {
    let mut v = vec![0usize; n];
    if n == 0 {
        return v;
    }
    for i in 0..total {
        v[i % n] += 1;
    }
    v
}

/// Decide from q alone. Conditioning inclusion on the sampled token would
/// change the proposal law while the verifier still divides by q.
fn stochastic_draft_gate(peak: f32, ram_bytes: u64) -> (bool, bool) {
    let (keep, continue_at) = if ram_bytes <= 8 * GIB {
        (0.75, 0.95)
    } else {
        (0.55, 0.85)
    };
    (peak >= keep, peak >= continue_at)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreeMode {
    Off,
    Linear,
    PldTree,
    Full,
}

fn tree_mode() -> TreeMode {
    static MODE: std::sync::LazyLock<TreeMode> = std::sync::LazyLock::new(|| {
        match std::env::var("NEMOCHONK_TREE_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("off" | "0" | "false") => TreeMode::Off,
            Some("linear") => TreeMode::Linear,
            Some("pld" | "pld_only") => TreeMode::PldTree,
            _ => TreeMode::Full,
        }
    });
    *MODE
}

fn tree_extend_margin(ram_bytes: u64) -> f32 {
    static OVERRIDE: std::sync::LazyLock<Option<f32>> = std::sync::LazyLock::new(|| {
        std::env::var("NEMOCHONK_EXTEND_MARGIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
    });
    if let Some(v) = *OVERRIDE {
        return v;
    }
    if ram_bytes > 10 * GIB {
        3.5
    } else if ram_bytes > 8 * GIB {
        4.5
    } else {
        6.5
    }
}

fn tree_branch_margin(ram_bytes: u64) -> f32 {
    static OVERRIDE: std::sync::LazyLock<Option<f32>> = std::sync::LazyLock::new(|| {
        std::env::var("NEMOCHONK_BRANCH_MARGIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
    });
    if let Some(v) = *OVERRIDE {
        return v;
    }
    if ram_bytes > 10 * GIB {
        1.6
    } else {
        0.0
    }
}

/// Lossless M <= 8 speculative verification tree rooted at `last_tok` (node 0).
/// Nodes are stored in strict topological order (`parent[i] < i` for `i > 0`).
#[derive(Debug, Clone)]
struct SpecTree {
    tokens: [u32; LOGIT_ROWS],
    parent: [i8; LOGIT_ROWS],
    len: usize,
}

impl SpecTree {
    fn new(root_tok: u32) -> Self {
        let mut tokens = [0u32; LOGIT_ROWS];
        let mut parent = [-1i8; LOGIT_ROWS];
        tokens[0] = root_tok;
        parent[0] = -1;
        Self {
            tokens,
            parent,
            len: 1,
        }
    }

    fn push(&mut self, parent: usize, tok: u32) -> usize {
        assert!(self.len < LOGIT_ROWS && parent < self.len);
        let id = self.len;
        self.tokens[id] = tok;
        self.parent[id] = parent as i8;
        self.len += 1;
        id
    }

    fn is_linear(&self) -> bool {
        (1..self.len).all(|i| self.parent[i] as usize == i - 1)
    }

    fn to_tree_spec(&self) -> Option<TreeSpec> {
        if self.is_linear() {
            return None;
        }
        let mut parent_packed = 0xFu32;
        for i in 1..self.len {
            parent_packed |= ((self.parent[i] as u32) & 0xF) << (4 * i);
        }
        let mut mask_packed = 0u64;
        for i in 0..self.len {
            let mut m = 0u8;
            let mut cur = i as i8;
            while cur >= 0 {
                m |= 1u8 << (cur as u32);
                cur = self.parent[cur as usize];
            }
            mask_packed |= (m as u64) << (8 * i);
        }
        Some(TreeSpec {
            parent_packed,
            mask_packed,
        })
    }

    /// Walk exact greedy target predictions from root 0. Returns
    /// `(winning_node_path, accepted_draft_tokens, correction_or_bonus_token)`.
    fn walk_greedy(
        &self,
        preds: &[u32],
    ) -> (smallvec::SmallVec<[usize; LOGIT_ROWS]>, pld::Drafts, u32) {
        let mut path = smallvec::SmallVec::<[usize; LOGIT_ROWS]>::new();
        let mut accepted = pld::Drafts::new();
        let mut cur = 0usize;
        path.push(0);
        loop {
            let pred = preds[cur];
            let next_node = ((cur + 1)..self.len)
                .find(|&c| self.parent[c] as usize == cur && self.tokens[c] == pred);
            match next_node {
                Some(c) => {
                    path.push(c);
                    accepted.push(pred);
                    cur = c;
                }
                None => return (path, accepted, pred),
            }
        }
    }

    fn is_contiguous(path: &[usize]) -> bool {
        path.iter().enumerate().all(|(s, &node)| node == s)
    }

    fn nodes_packed(path: &[usize]) -> u32 {
        let mut packed = 0u32;
        for (s, &node) in path.iter().enumerate() {
            packed |= ((node as u32) & 0xF) << (4 * s);
        }
        packed
    }
}

/// Rollback/catch-up bookkeeping for speculative MTP: after accepting `r`
/// drafts, the main state resumes at `base_pos + r + 1` and the MTP stream
/// catches up over the accepted drafts followed by the correction/bonus token.
fn spec_rollback_plan(
    base_pos: usize,
    r: usize,
    drafts: &[u32],
    next_tok: u32,
) -> (usize, Vec<u32>) {
    let mut catch_toks = Vec::with_capacity(r + 1);
    catch_toks.extend_from_slice(&drafts[..r]);
    catch_toks.push(next_tok);
    (base_pos + r + 1, catch_toks)
}

impl Engine {
    pub fn new(mut config: EngineConfig) -> EResult<Engine> {
        if !(2048..=state::MAX_CONTEXT).contains(&config.ctx) {
            return Err("context size must be between 2048 and 1048576".into());
        }
        if config.chunk_size == 0 {
            config.chunk_size = 256;
        }
        if config.chunk_size > 512 {
            config.chunk_size = 512;
        }
        if config.prefill_group_chunks == 0 {
            config.prefill_group_chunks = 1;
        }
        if config.prefill_group_chunks > crate::scratch::PREFILL_GROUP_MAX {
            config.prefill_group_chunks = crate::scratch::PREFILL_GROUP_MAX;
        }
        if config.prefetch_depth > 1 {
            config.prefetch_depth = 1;
        }
        if config.ram_only {
            // Zero-NVMe mode: no prefetch/lookahead reads are ever issued.
            config.prefetch_ahead = false;
            config.prefetch_depth = 0;
            config.prefetch_cap = 0;
        }
        let model_dir = config.model_dir.clone();
        let cfg = Config::load(&model_dir)?;
        let tekken = Arc::new(Tekken::from_file(model_dir.join("tekken.json"))?);
        let gpu = Gpu::new()?;

        // Allocate before sizing the hot slabs so the maps count against VRAM.
        let cap = std::env::var("NEMOCHONK_DRAFT_CAP").ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= tekken.num_special_tokens() && n <= VOCAB)
            .unwrap_or(98_304);
        let shortlist = (config.mtp && cap < VOCAB)
            .then(|| DraftShortlist::new(&tekken, cap)).transpose()?;
        let ckpt = Checkpoint::open(&model_dir)?;
        let m_cap = config.chunk_size.max(8);
        let host_group_chunks = if config.cpu_lane || config.prefill_group_chunks <= 1 {
            1
        } else {
            config.prefill_group_chunks
        };
        let mut weights = ModelWeights::load_dense(&gpu, &cfg, &ckpt, m_cap)?;

        let scratch_b = scratch::scratch_bytes(m_cap, config.ctx, host_group_chunks);
        let kv = state::KvPlan::new(config.ctx, config.mtp, config.kv_ram_active);
        let state_b = state::state_bytes();
        let snap_b = if config.mtp && !scratch::fits_snapshots(m_cap, host_group_chunks) {
            state::snapshot_bytes()
        } else {
            0
        };
        let mtp_b = if config.mtp { 512 * MTP_RECORD_SIZE } else { 0 };
        let fixed_total = scratch_b + kv.device + state_b + snap_b + mtp_b;
        // Graph instantiation happens after hot-slab sizing.
        let graph_margin = if config.cuda_graphs { 48 * MIB } else { 0 };
        // Budget for transient display allocations as well as the device
        // buffers created after the hot slabs. Neither is free headroom.
        let reserve = (1.45 * GIB as f64) as usize + (96 * MIB + graph_margin) as usize;
        let (free_now, _total) = cuda::mem_get_info()?;
        if free_now < fixed_total + reserve + (64 * MIB) as usize {
            return Err(format!(
                "insufficient free VRAM: free={free_now} fixed={fixed_total} reserve={reserve}"
            )
            .into());
        }
        if config.mtp {
            weights.load_mtp_experts(&gpu, &ckpt)?;
        }
        drop(ckpt);

        let scratch = Scratch::alloc(m_cap, config.ctx, host_group_chunks)?;
        let ram_floor = 4608 * MIB;
        let requested_ram = if config.ram_gb_auto {
            24 * GIB
        } else {
            (config.ram_gb.max(0.0) * (GIB as f64)) as u64
        };
        // Reserve the full payload before pinning either pool. A second
        // sample after cuMemHostAlloc also catches concurrent desktop use.
        let mut room = u64::MAX;
        if config.kv_ram_active {
            let avail = cuda::mem_available_bytes()?;
            room = avail.saturating_sub(ram_floor + kv.host as u64);
            if room < 2 * 2_285_568 || (!config.ram_gb_auto && requested_ram > room) {
                return Err(format!(
                    "--kv-ram-active --ctx {} needs {} B pinned KV, leaving {} MiB for experts (MemAvailable {} MiB, reserve 4608 MiB). Reduce --ctx or --ram-gb, or use --ram-gb auto",
                    config.ctx, kv.host, room / MIB, avail / MIB,
                ).into());
            }
        }
        let states = StateManager::allocate(&gpu, config.ctx, config.mtp, config.kv_ram_active, Some(&scratch))?;
        {
            gpu.zero_f32(scratch.counters(), 28 * 512)?;
            gpu.zero_f32(scratch.reap_saliency(), 28 * 512)?;
            if scratch.layout.group_tokens > 0 {
                // Chunk-major routing overwrites pf_slot_ids. The union pass
                // always addresses compact slots 0..n and never rewrites this table.
                let mut ids = PinnedBuf::alloc(m_cap * TOPK * 4)?;
                for (i, word) in ids.as_mut_slice().chunks_exact_mut(4).enumerate() {
                    word.copy_from_slice(&(i as i32).to_ne_bytes());
                }
                gpu.h2d(scratch.p(scratch.layout.group_slot_ids), ids.as_slice(), &gpu.compute)?;
                gpu.compute.synchronize()?;
            }
        }

        // Pinned RAM budget: min(cli_ram_gb, MemAvailable - 4.5 GiB), or
        // --ram-gb auto = min(24 GiB, MemAvailable - 4.5 GiB).
        let avail = cuda::mem_available_bytes()?;
        let ram_room = room.min(avail.saturating_sub(ram_floor));
        if config.kv_ram_active && !config.ram_gb_auto && requested_ram > ram_room {
            return Err(format!("MemAvailable changed after pinning KV. Reduce --ram-gb to fit {} MiB of expert RAM", ram_room / MIB).into());
        }
        let ram_budget = requested_ram.min(ram_room);
        if ram_budget < 2 * 2_285_568 {
            return Err(format!(
                "pinned RAM budget too small: {ram_budget} B (avail={avail})"
            )
            .into());
        }
        let nchk_path = config
            .nchk_path
            .clone()
            .unwrap_or_else(|| model_dir.join("experts.nchk"));
        let store_cfg = StoreConfig::new(&nchk_path).with_budgets(ram_budget, 0);
        // Size RAM before pinning. The final hot allocation below still uses
        // a fresh free-memory sample, and prewarm checks actual slot counts.
        let mut store = if config.ram_gb_auto && !config.cpu_lane && !config.ram_only {
            let (free, _) = cuda::mem_get_info()?;
            let hot = HotCache::capacity(free.saturating_sub(reserve), config.chunk_size, config.mtp)?;
            ExpertStore::open_with_hot_coverage(store_cfg, hot.map(|n| n.saturating_sub(8 * TOPK)))?
        } else {
            ExpertStore::open(store_cfg)?
        };
        let avail_after = cuda::mem_available_bytes()?;
        if avail_after < 4 * GIB {
            return Err(format!(
                "pinned RAM safety floor violated: MemAvailable={avail_after}"
            )
            .into());
        }

        // Two-class exact-slab VRAM hot pool (store layer classes).
        let mut layer_classes = [0u8; 28];
        for l in 0..28 {
            layer_classes[l] = store.ledger().class_of_layer(l) as u8;
        }
        let (free_now, _total) = cuda::mem_get_info()?;
        if free_now < reserve {
            return Err(format!(
                "VRAM safety floor reserves {reserve} B but only {free_now} B remains"
            )
            .into());
        }
        let hot_budget = free_now - reserve;
        let mut hot = HotCache::new(
            &gpu,
            hot_budget,
            &layer_classes,
            config.chunk_size,
            config.mtp,
        )?;
        let min_per_class = if config.mtp { 40usize } else { 10usize };
        if hot.slots_class(0) < min_per_class || hot.slots_class(1) < min_per_class {
            return Err(format!(
                "VRAM hot-expert slabs too small: class0={} class1={}",
                hot.slots_class(0),
                hot.slots_class(1)
            )
            .into());
        }

        // GPU router masks: 28 × 16 u32 (1,792 B) uploaded once. Unpruned
        // headers upload all-ones; REAP subset files carry per-layer masks.
        let mut mask_bytes = Vec::with_capacity(28 * 16 * 4);
        let unpruned = store.header().flags & FLAG_REAP_SUBSET == 0;
        // Wide S8 groups amortize staging and stream the subset once.
        // Preserve the smaller inline plan for reference and narrow scans.
        if !unpruned && (!config.imma_prefill || m_cap < 256) {
            config.prefill_group_chunks = config.prefill_group_chunks.min(scratch::INLINE_CHUNKS);
        }
        for l in 0..28 {
            let mask = if unpruned {
                FULL_MASK
            } else {
                store.header().layers[l].subset_mask
            };
            for word in subset_mask_to_u32(&mask) {
                mask_bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        let expert_masks_dev = cuda::DeviceBuf::alloc(mask_bytes.len())?;
        expert_masks_dev.copy_from_host(&mask_bytes)?;

        if config.ram_only {
            let kept_class = kept_class_counts(&store);
            let mut issues: Vec<String> = Vec::new();
            for class in 0..2 {
                let kept = kept_class[class];
                let have_hot = hot.slots_class(class);
                let have_ram = store.ledger().ram_slots(class);
                let have = have_hot + have_ram;
                // Require one working slot beyond the kept set so runtime
                // RAM->VRAM staging can always evict a duplicated RAM-backed
                // hot expert without losing a RAM-released hot expert.
                if have < kept + 1 {
                    let rec = store.ledger().record_size(class) as u64;
                    let need_gib = (kept as u64 * rec) as f64 / GIB as f64;
                    let have_gib = (have as u64 * rec) as f64 / GIB as f64;
                    let short_gib = (kept.saturating_sub(have) as u64 * rec) as f64 / GIB as f64;
                    let need_ram = kept.saturating_sub(have_hot);
                    let need_ram_gib = (need_ram as u64 * rec) as f64 / GIB as f64;
                    let have_ram_gib = (have_ram as u64 * rec) as f64 / GIB as f64;
                    issues.push(format!(
                        "class {class}: kept {kept} experts = {need_gib:.3} GiB needed but hot({have_hot})+RAM({have_ram})={have} slots = {have_gib:.3} GiB available ({short_gib:.3} GiB short; RAM needs {need_ram} slots = {need_ram_gib:.3} GiB, have {have_ram_gib:.3} GiB)"
                    ));
                }
            }
            if !issues.is_empty() {
                return Err(format!(
                    "--ram-only capacity insufficient: {} [host MemAvailable before pinning {:.3} GiB; the desktop safety floor caps pinned RAM at {:.3} GiB, current pinned RAM budget {:.3} GiB; use a smaller REAP keep set or raise --ram-gb within the floor]",
                    issues.join("; "),
                    avail as f64 / GIB as f64,
                    ram_room as f64 / GIB as f64,
                    ram_budget as f64 / GIB as f64,
                )
                .into());
            }
        }
        let ram_slots0 = store.ledger().ram_slots(0);
        let ram_slots1 = store.ledger().ram_slots(1);
        // GPU prefill now uses wave-streamed grouped MoE staging, so the prompt
        // chunk is decoupled from resident hot/RAM slot counts. The CPU hybrid
        // lane still uses the old per-token staging path and keeps its cap.
        let legacy_chunk = config
            .chunk_size
            .min(hot.slots_class(0) / TOPK)
            .min(hot.slots_class(1) / TOPK)
            .min(ram_slots0 / TOPK)
            .min(ram_slots1 / TOPK);
        if legacy_chunk == 0 {
            return Err("no co-resident hot/RAM slots for MoE staging".into());
        }
        let effective_chunk = if config.cpu_lane {
            legacy_chunk
        } else {
            config.chunk_size
        };

        let profile_path = config
            .profile_path
            .clone()
            .unwrap_or_else(|| HotProfile::default_path(&model_dir));
        let hot_profile = HotProfile::load(&profile_path);
        let (prewarm_ram, prewarm_hot) = {
            let _affinity = InferenceAffinity::enter();
            prewarm_store(
                &gpu, &mut store, &mut hot, &hot_profile, config.ram_only,
                if config.cpu_lane { effective_chunk } else { 8 },
            )?
        };
        let avail_after_prewarm = cuda::mem_available_bytes()?;
        if avail_after_prewarm < 4 * GIB {
            return Err(format!(
                "MemAvailable below 4 GiB after prewarm: {avail_after_prewarm}"
            )
            .into());
        }
        let pins = RamPins::new()?;
        // Up to two intervals per cold wave across all 28 MoE layers.
        // The old 1024-pair cap silently dropped late-layer timings.
        let timers = GpuTimers::new(if config.profile && host_group_chunks > 1 { 4096 } else { 1024 })?;
        let router_event = Event::new_sync()?;
        let lookahead_event = Event::new_sync()?;
        let down_event = Event::new_sync()?;
        let stage_dma_done = [Event::new_sync()?, Event::new_sync()?];
        let stage_compute_done = [Event::new_sync()?, Event::new_sync()?];
        for i in 0..2 {
            stage_dma_done[i].record(&gpu.dma)?;
            stage_compute_done[i].record(&gpu.compute)?;
        }
        let wave_pins = [RamPins::new()?, RamPins::new()?];
        let staging = PrefillStaging::new(scratch.base(), &scratch.layout, m_cap * TOPK)?;
        let rb = m_cap * TOPK * 4;
        let router_host_ids = PinnedBuf::alloc(rb)?;
        let router_host_weights = PinnedBuf::alloc(rb)?;
        // Group-sized router host buffers for G-way layer-major prefill: each
        // chunk writes its own slice so all chunks can run back-to-back with
        // ONE router_event synchronize per MoE block.
        let group_rb = host_group_chunks.min(config.prefill_group_chunks) * m_cap * TOPK * 4;
        let group_router_host_ids = PinnedBuf::alloc(group_rb)?;
        let group_router_host_weights = PinnedBuf::alloc(group_rb)?;
        let look_host_ids = [PinnedBuf::alloc(rb)?, PinnedBuf::alloc(rb)?];
        let look_host_weights = [PinnedBuf::alloc(rb)?, PinnedBuf::alloc(rb)?];
        let mut prof = Profiler::new(config.profile);
        prof.sample_headroom();
        let revision = store.header().revision_str();
        let model_id = "nemochonk-nano-95b-a7b-siphon-5090".to_string();
        let _ = dist_slots;
        let prefix = prefix_cache::PrefixCache::new(&config, &store.header().encode())?;
        let mut engine = Engine {
            config,
            tokenizer: tekken,
            weights,
            states,
            scratch,
            hot,
            store,
            expert_masks_dev,
            pins,
            timers,
            router_event,
            lookahead_event,
            down_event,
            stage_dma_done,
            stage_compute_done,
            wave_pins,
            staging,
            router_host_ids,
            router_host_weights,
            group_router_host_ids,
            group_router_host_weights,
            look_host_ids,
            look_host_weights,
            hot_profile,
            profile_saved: false,
            prof,
            cache_stats: CacheStats::default(),
            main_pos: 0,
            mtp_pos: 0,
            chunk_size: effective_chunk,
            model_id,
            revision,
            ram_budget_bytes: ram_budget,
            hot_budget_bytes: hot_budget,
            prewarm_ram,
            prewarm_hot,
            rng_counter: 0,
            draft_rng_counter: 0,
            draft_vocab: VOCAB,
            shortlist,
            decode_step_counter: 0,
            gpu,
            graphs: EngineGraphs::disabled(),
            mtp_argmax_done: false,
            pld_drafter: SuffixDrafter::new(),
            pld_proposed: 0,
            pld_accepted: 0,
            pld_steps: 0,
            pld_streak: 0,
            capture_prefill_logits: false,
            last_prefill_logits: Vec::new(),
            prefix,
        };
        if engine.config.cuda_graphs && !engine.config.cpu_lane {
            engine.init_graphs()?;
        }
        if engine.config.cpu_lane {
            // Initialize the global worker pool before narrowing this thread.
            rayon::current_num_threads();
        }
        let kept_total: usize = kept_class_counts(&engine.store).iter().sum();
        let resident_total = engine.hot.slots_total()
            + engine.store.ledger().ram_slots(0)
            + engine.store.ledger().ram_slots(1);
        if engine.config.cpu_lane
            || engine.config.ram_only
            || engine.config.dynamic_topk
            || resident_total * 100 >= kept_total * 62
        {
            nemochonk_store::warm_cpu_pool();
        }
        Ok(engine)
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }
    pub fn max_context(&self) -> usize {
        self.config.ctx
    }
    pub fn tokenizer(&self) -> &Tekken {
        self.tokenizer.as_ref()
    }
    pub fn make_current(&self) -> EResult<()> {
        self.gpu.make_current()
    }
    pub fn stats(&self) -> EngineStats {
        let _ = self.gpu.make_current();
        let (vram_free_min, ram_avail_min) = {
            let mut p = self.prof.clone();
            p.sample_headroom();
            (p.vram_free_min, p.ram_avail_min)
        };
        EngineStats {
            model_id: self.model_id.clone(),
            revision: self.revision.clone(),
            dense_arena_bytes: self.weights.arena.len(),
            kv_bytes: self.states.kv_len_bytes(),
            kv_host_bytes: self.states.kv_host_bytes(),
            state_bytes: self.states.state_len_bytes(),
            snapshot_bytes: self.states.snap_len_bytes(),
            scratch_bytes: self.scratch.layout.total,
            mtp_experts_bytes: self
                .weights
                .mtp_experts
                .as_ref()
                .map_or(0, |b| b.len()),
            hot_vram_bytes: self.hot.bytes(),
            hot_slots: self.hot.slots_total(),
            hot_slots_absvq: self.hot.slots_class(0),
            hot_slots_mxfp4: self.hot.slots_class(1),
            hot_budget_bytes: self.hot_budget_bytes,
            ram_budget_bytes: self.ram_budget_bytes,
            profile_path: self.hot_profile.path.display().to_string(),
            profile_nonzero: self.hot_profile.nonzero_count(),
            cpu_lane: self.config.cpu_lane,
            prefetch_depth: if self.config.prefetch_ahead { self.config.prefetch_depth } else { 0 },
            ram_slots_absvq: self.store.ledger().ram_slots(0),
            ram_slots_mxfp4: self.store.ledger().ram_slots(1),
            prewarm_ram_experts: self.prewarm_ram,
            prewarm_hot_experts: self.prewarm_hot,
            effective_chunk_size: self.chunk_size,
            ram_only: self.config.ram_only,
            cache: self.cache_stats.clone(),
            profiler: self.prof.clone(),
            vram_free_min,
            ram_avail_min,
            cuda_graphs: self.graphs.enabled,
            graph_count: self.graphs.count(),
            prefetch_cap: self.config.prefetch_cap,
            ram_gb_auto: self.config.ram_gb_auto,
            prefill_group_chunks: self.config.prefill_group_chunks,
            pld_proposed: self.pld_proposed,
            pld_accepted: self.pld_accepted,
            pld_steps: self.pld_steps,
        }
    }

    /// Advance runtime decode maintenance counters: ExpertLedger EMA decay +
    /// store maintenance every 64 decoded tokens, and LFU halving every 512.
    fn decode_runtime_step(&mut self, tokens_advanced: usize) -> EResult<()> {
        let prev = self.decode_step_counter;
        self.decode_step_counter = prev.saturating_add(tokens_advanced as u64);
        if prev / 64 != self.decode_step_counter / 64 {
            let _ = self.store.maintenance_tick()?;
        }
        let halve_period = crate::cache::LFU_HALVE_PERIOD;
        if prev / halve_period != self.decode_step_counter / halve_period {
            self.hot.halve_lfu();
        }
        Ok(())
    }

    pub fn save_profile(&mut self) -> EResult<()> {
        if self.profile_saved {
            return Ok(());
        }
        self.gpu.make_current()?;
        let mut counters = vec![0u8; PROFILE_BYTES];
        self.gpu.d2h(&mut counters, self.scratch.counters(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        self.hot_profile.fold_counters(&counters);
        self.hot_profile.save()?;
        self.profile_saved = true;
        Ok(())
    }

    /// Prevent `Drop` from folding/saving route counters (used by calibration
    /// commands that enable profiling for saliency without touching hot_profile).
    pub fn suppress_profile_save(&mut self) {
        self.profile_saved = true;
    }

    /// Read the `28 * 512` f32 REAP saliency accumulator from device.
    pub fn read_reap_saliency(&mut self) -> EResult<Vec<f32>> {
        self.gpu.make_current()?;
        let n = 28 * 512;
        let mut bytes = vec![0u8; n * 4];
        self.gpu.d2h(
            &mut bytes,
            self.scratch.reap_saliency(),
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    /// Prefill a token sequence without sampling or decoding. Used by
    /// `reap-profile` to accumulate expert saliency over calibration text.
    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize> {
        self.prefix.invalidate();
        if prompt_ids.is_empty() {
            return Err("prefill prompt is empty".into());
        }
        if prompt_ids.len() > self.config.ctx {
            return Err("prefill prompt exceeds context capacity".into());
        }
        let _affinity = InferenceAffinity::enter();
        self.reset_sequence(true)?;
        if !self.prof.enabled {
            self.prof.sample_headroom();
        }
        self.prof.set_stage(Stage::Prefill);
        let lay = self.scratch.layout;
        let chunk = self.chunk_size.max(1);
        let n = prompt_ids.len();
        let (group_cap, mut host) = self.prefill_plan(n)?;
        let use_group = group_cap > 1 && n > chunk;
        let mut start = 0usize;
        while start < n {
            if use_group {
                let rem_chunks = (n - start + chunk - 1) / chunk;
                let g_max = group_cap.min(rem_chunks);
                let mut specs = Vec::with_capacity(g_max);
                let mut p = start;
                for _ in 0..g_max {
                    let m = chunk.min(n - p);
                    // Match chunk-major's legacy path for <=8-row tail chunks:
                    // leave them to the unsplit chunk-major loop below.
                    if m <= 8 {
                        break;
                    }
                    specs.push(GroupChunkSpec {
                        start: p,
                        rows: m,
                        is_last_prompt: p + m == n,
                    });
                    p += m;
                }
                if specs.len() >= 2 {
                    self.run_main_forward_group(&specs, prompt_ids, host.as_mut())?;
                    self.main_pos = p;
                    start = p;
                    continue;
                }
            }
            let m = chunk.min(n - start);
            self.gather_embed(&prompt_ids[start..start + m], self.scratch.p(lay.embed))?;
            self.run_main_forward(m, start, false, LogitsMode::None, n > chunk, None)?;
            self.main_pos = start + m;
            start += m;
        }
        self.gpu.compute.synchronize()?;
        self.hot.finish_prefill(n);
        Ok(n)
    }

    fn reset_sequence(&mut self, calibration: bool) -> EResult<()> {
        self.prefix.invalidate();
        self.prepare_sequence(calibration)?;
        self.clear_recurrent()
    }

    fn clear_recurrent(&self) -> EResult<()> {
        if let Some(stage) = &self.states.stage {
            stage.invalidate(&self.gpu)?;
        }
        self.gpu.zero_f32(self.states.raw_state().ptr(), self.states.state_len_bytes() / 4)
    }

    fn prepare_sequence(&mut self, calibration: bool) -> EResult<()> {
        // Discard any single-prompt plan left by an interrupted prefill.
        self.hot.finish_prefill(0);
        self.prof.collect_saliency = calibration && self.prof.enabled;
        self.gpu.make_current()?;
        self.pins.release(&mut self.store, true)?;
        self.store.set_decoding(false);

        self.main_pos = 0;
        self.mtp_pos = 0;
        self.rng_counter = 0;
        self.draft_rng_counter = 0;
        Ok(())
    }

    fn gather_embed(&self, tokens: &[u32], dst: u64) -> EResult<()> {
        self.weights
            .gather_embed(&self.gpu, tokens, dst, &self.gpu.compute)
    }

    fn run_main_forward(
        &mut self,
        rows: usize,
        pos0: usize,
        save_snapshots: bool,
        logits_mode: LogitsMode,
        prefill_q39_combine: bool,
        tree: Option<TreeSpec>,
    ) -> EResult<()> {
        let stable = self.prefix.stable_math;
        let short_verify = !stable
            && tree.is_none()
            && matches!(logits_mode, LogitsMode::AllRows { greedy: true })
            && rows < 4;
        if !stable && self.prefix.capture().is_none() && tree.is_none() && rows <= 4 {
            self.ensure_block_graphs(rows, save_snapshots, short_verify)?;
        }
        {
            let mut ctx = ForwardCtx {
                gpu: &self.gpu,
                weights: &self.weights,
                scratch: &self.scratch,
                states: &self.states,
                store: &mut self.store,
                hot: &mut self.hot,
                pins: &mut self.pins,
                router_event: &self.router_event,
                lookahead_event: &self.lookahead_event,
                down_event: &self.down_event,
                stage_dma_done: &self.stage_dma_done,
                stage_compute_done: &self.stage_compute_done,
                staging: &mut self.staging,
                wave_pins: &mut self.wave_pins,
                timers: &mut self.timers,
                prof: &mut self.prof,
                stats: &mut self.cache_stats,
                prefetch_ahead: self.config.prefetch_ahead,
                prefetch_depth: self.config.prefetch_depth,
                prefetch_cap: self.config.prefetch_cap,
                cpu_lane: self.config.cpu_lane,
                ram_only: self.config.ram_only,
                dynamic_topk: self.config.dynamic_topk,
                nvme_tail_threshold: self.config.nvme_tail_threshold,
                expert_masks: self.expert_masks_dev.ptr() as u64,
                router_host_ids: &self.router_host_ids,
                router_host_weights: &self.router_host_weights,
                group_router_host_ids: &self.group_router_host_ids,
                group_router_host_weights: &self.group_router_host_weights,
                look_host_ids: &self.look_host_ids,
                look_host_weights: &self.look_host_weights,
                graphs: &self.graphs,
                mtp_argmax_done: &mut self.mtp_argmax_done,
                math: if self.prefix.stable_math { PrefillMath::Stable }
                      else { PrefillMath::main(self.config.imma_prefill) },
                capture: self.prefix.capture(),
                prefill_q39_combine: stable || prefill_q39_combine,
                short_verify,
                tree,
                imma_cache: std::cell::Cell::new(None),
            };
            ctx.forward_main(rows, pos0, save_snapshots, logits_mode)?;
        }
        if self.prof.enabled {
            self.timers.flush(&self.gpu.compute, &mut self.prof)?;
        }
        Ok(())
    }

    fn prefill_plan(&self, n: usize) -> EResult<(usize, Option<HostGroup>)> {
        let router_cap = self.group_router_host_ids.len() / (self.scratch.m_cap * TOPK * 4);
        let requested = self.config.prefill_group_chunks.clamp(1, router_cap);
        HostGroup::plan(&self.scratch, requested, n, self.config.imma_prefill && !self.prefix.stable_math)
    }

    fn run_main_forward_group(
        &mut self,
        specs: &[GroupChunkSpec],
        prompt_ids: &[u32],
        host: Option<&mut HostGroup>,
    ) -> EResult<()> {
        {
            let mut ctx = ForwardCtx {
                gpu: &self.gpu,
                weights: &self.weights,
                scratch: &self.scratch,
                states: &self.states,
                store: &mut self.store,
                hot: &mut self.hot,
                pins: &mut self.pins,
                router_event: &self.router_event,
                lookahead_event: &self.lookahead_event,
                down_event: &self.down_event,
                stage_dma_done: &self.stage_dma_done,
                stage_compute_done: &self.stage_compute_done,
                staging: &mut self.staging,
                wave_pins: &mut self.wave_pins,
                timers: &mut self.timers,
                prof: &mut self.prof,
                stats: &mut self.cache_stats,
                prefetch_ahead: self.config.prefetch_ahead,
                prefetch_depth: self.config.prefetch_depth,
                prefetch_cap: self.config.prefetch_cap,
                cpu_lane: self.config.cpu_lane,
                ram_only: self.config.ram_only,
                dynamic_topk: self.config.dynamic_topk,
                nvme_tail_threshold: self.config.nvme_tail_threshold,
                expert_masks: self.expert_masks_dev.ptr() as u64,
                router_host_ids: &self.router_host_ids,
                router_host_weights: &self.router_host_weights,
                group_router_host_ids: &self.group_router_host_ids,
                group_router_host_weights: &self.group_router_host_weights,
                look_host_ids: &self.look_host_ids,
                look_host_weights: &self.look_host_weights,
                graphs: &self.graphs,
                mtp_argmax_done: &mut self.mtp_argmax_done,
                math: if self.prefix.stable_math { PrefillMath::Stable }
                      else { PrefillMath::main(self.config.imma_prefill) },
                capture: self.prefix.capture(),
                prefill_q39_combine: true,
                short_verify: false,
                tree: None,
                imma_cache: std::cell::Cell::new(None),
            };
            if specs.len() > ctx.scratch.group_cap_chunks {
                ctx.forward_streamed_group(specs, prompt_ids, host.ok_or("missing host group")?)?;
            } else {
                ctx.forward_main_group(specs, prompt_ids)?;
            }
        }
        if self.prof.enabled {
            self.timers.flush(&self.gpu.compute, &mut self.prof)?;
        }
        // Once per prefill group: age ExpertLedger EMA and keep maintenance live.
        let _ = self.store.maintenance_tick()?;
        Ok(())
    }

    fn run_group_chunk_readout(
        &mut self,
        tok_off: usize,
        rows: usize,
        logits_mode: LogitsMode,
        streamed: bool,
    ) -> EResult<()> {
        let t = if self.prof.enabled {
            Some(Instant::now())
        } else {
            None
        };
        {
            let mut ctx = ForwardCtx {
                gpu: &self.gpu,
                weights: &self.weights,
                scratch: &self.scratch,
                states: &self.states,
                store: &mut self.store,
                hot: &mut self.hot,
                pins: &mut self.pins,
                router_event: &self.router_event,
                lookahead_event: &self.lookahead_event,
                down_event: &self.down_event,
                stage_dma_done: &self.stage_dma_done,
                stage_compute_done: &self.stage_compute_done,
                staging: &mut self.staging,
                wave_pins: &mut self.wave_pins,
                timers: &mut self.timers,
                prof: &mut self.prof,
                stats: &mut self.cache_stats,
                prefetch_ahead: self.config.prefetch_ahead,
                prefetch_depth: self.config.prefetch_depth,
                prefetch_cap: self.config.prefetch_cap,
                cpu_lane: self.config.cpu_lane,
                ram_only: self.config.ram_only,
                dynamic_topk: self.config.dynamic_topk,
                nvme_tail_threshold: self.config.nvme_tail_threshold,
                expert_masks: self.expert_masks_dev.ptr() as u64,
                router_host_ids: &self.router_host_ids,
                router_host_weights: &self.router_host_weights,
                group_router_host_ids: &self.group_router_host_ids,
                group_router_host_weights: &self.group_router_host_weights,
                look_host_ids: &self.look_host_ids,
                look_host_weights: &self.look_host_weights,
                graphs: &self.graphs,
                mtp_argmax_done: &mut self.mtp_argmax_done,
                math: if self.prefix.stable_math { PrefillMath::Stable }
                      else { PrefillMath::main(self.config.imma_prefill) },
                capture: self.prefix.capture(),
                prefill_q39_combine: false,
                short_verify: false,
                tree: None,
                imma_cache: std::cell::Cell::new(None),
            };
            ctx.finalize_group_chunk(tok_off, rows, logits_mode, streamed)?;
        }
        if let Some(t) = t {
            self.prof.add(Phase::DenseTrunk, t.elapsed());
        }
        Ok(())
    }

    fn finalize_group_prefill(
        &mut self,
        specs: &[GroupChunkSpec],
        prompt_ids: &[u32],
        use_mtp: bool,
        greedy: bool,
    ) -> EResult<()> {
        let mut tok_off = 0usize;
        for spec in specs.iter() {
            let is_last = spec.is_last_prompt;
            if !use_mtp && !is_last {
                tok_off += spec.rows;
                continue;
            }
            let mode = if is_last {
                LogitsMode::LastRow
            } else {
                LogitsMode::None
            };
            self.run_group_chunk_readout(
                tok_off, spec.rows, mode, specs.len() > self.scratch.group_cap_chunks,
            )?;
            tok_off += spec.rows;
            if use_mtp && !is_last {
                let toks = &prompt_ids[spec.start + 1..=spec.start + spec.rows];
                let h_in = self.scratch.p(self.scratch.layout.h_final);
                self.run_mtp_forward(spec.rows, spec.start, toks, h_in, false, !greedy)?;
                self.mtp_pos = spec.start + spec.rows;
            }
        }
        Ok(())
    }

    fn read_logits_row0(&mut self) -> EResult<Vec<f32>> {
        let lay = self.scratch.layout;
        let mut bytes = vec![0u8; VOCAB * 4];
        self.gpu
            .d2h(&mut bytes, self.scratch.p(lay.logits), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let mut out = Vec::with_capacity(VOCAB);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    /// Run one fresh sequence and capture its last prompt row before sampling
    /// or MTP can reuse the logits buffer. Only verification pays for readback.
    pub fn prefill_logits(&mut self, ids: &[u32]) -> EResult<Vec<f32>> {
        let opts = GenOptions { max_tokens: 1, temperature: 0.0, ..GenOptions::default() };
        let previous = std::mem::replace(&mut self.capture_prefill_logits, true);
        self.prefix.invalidate();
        let result = self.generate_stream_inner(ids, &opts, &mut |_| true, false);
        self.capture_prefill_logits = previous;
        result?;
        Ok(std::mem::take(&mut self.last_prefill_logits))
    }

    fn run_mtp_forward(
        &mut self,
        rows: usize,
        mtp_pos0: usize,
        tokens: &[u32],
        h_in: u64,
        compute_logits: bool,
        logits_only: bool,
    ) -> EResult<()> {
        self.run_mtp_suffix(rows, mtp_pos0, tokens, h_in, usize::from(compute_logits), logits_only)
    }

    fn run_mtp_suffix(
        &mut self, rows: usize, mtp_pos0: usize, tokens: &[u32], h_in: u64,
        query_rows: usize, logits_only: bool,
    ) -> EResult<()> {
        self.mtp_argmax_done = false;
        let mut ctx = ForwardCtx {
            gpu: &self.gpu,
            weights: &self.weights,
            scratch: &self.scratch,
            states: &self.states,
            store: &mut self.store,
            hot: &mut self.hot,
            pins: &mut self.pins,
            router_event: &self.router_event,
            lookahead_event: &self.lookahead_event,
            down_event: &self.down_event,
            stage_dma_done: &self.stage_dma_done,
            stage_compute_done: &self.stage_compute_done,
            staging: &mut self.staging,
            wave_pins: &mut self.wave_pins,
            timers: &mut self.timers,
            prof: &mut self.prof,
            stats: &mut self.cache_stats,
            prefetch_ahead: self.config.prefetch_ahead,
            prefetch_depth: self.config.prefetch_depth,
            prefetch_cap: self.config.prefetch_cap,
            cpu_lane: self.config.cpu_lane,
            ram_only: self.config.ram_only,
            dynamic_topk: self.config.dynamic_topk,
            nvme_tail_threshold: self.config.nvme_tail_threshold,
            expert_masks: self.expert_masks_dev.ptr() as u64,
            router_host_ids: &self.router_host_ids,
            router_host_weights: &self.router_host_weights,
            group_router_host_ids: &self.group_router_host_ids,
            group_router_host_weights: &self.group_router_host_weights,
            look_host_ids: &self.look_host_ids,
            look_host_weights: &self.look_host_weights,
            graphs: &self.graphs,
            mtp_argmax_done: &mut self.mtp_argmax_done,
            math: if self.prefix.stable_math { PrefillMath::Stable }
                  else { PrefillMath::mtp(self.config.imma_prefill) },
            capture: None,
            prefill_q39_combine: false,
            short_verify: false,
            tree: None,
            imma_cache: std::cell::Cell::new(None),
        };
        let short = self.shortlist.as_ref().filter(|_| self.draft_vocab < VOCAB);
        ctx.forward_mtp(rows, mtp_pos0, tokens, h_in, query_rows, logits_only, short)
    }

    fn read_u32_device(&self, ptr: u64) -> EResult<u32> {
        let mut v = [0u8; 4];
        self.gpu.d2h(&mut v, ptr, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        Ok(u32::from_le_bytes(v))
    }

    fn read_spec_result(&self) -> EResult<(u32, u32)> {
        let mut v = [0u8; 8];
        self.gpu.d2h(
            &mut v,
            self.scratch.p(self.scratch.layout.spec_result),
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let accepted = i32::from_le_bytes(v[0..4].try_into().unwrap());
        let next_tok = u32::from_le_bytes(v[4..8].try_into().unwrap());
        if accepted < 0 {
            return Err("gpu_spec_verify returned negative accepted count".into());
        }
        Ok((accepted as u32, next_tok))
    }

    fn argmax_logits_row(&mut self, row: usize) -> EResult<u32> {
        let lay = self.scratch.layout;
        let ptr =
            self.scratch.p(lay.logits) + (row * VOCAB * 4) as u64;
        self.gpu.argmax_f32(
            ptr,
            VOCAB,
            self.scratch.p(lay.sample_id),
            self.scratch.p(lay.sample_max),
        )?;
        self.read_u32_device(self.scratch.p(lay.sample_id))
    }

    fn sample_logits_row(&mut self, row: usize, opts: &GenOptions) -> EResult<u32> {
        if opts.temperature <= 0.0 || opts.top_p <= 0.0 {
            return self.argmax_logits_row(row);
        }
        let lay = self.scratch.layout;
        let ptr =
            self.scratch.p(lay.logits) + (row * VOCAB * 4) as u64;
        self.rng_counter = self.rng_counter.wrapping_add(1);
        self.gpu.sample_top_p(
            ptr,
            self.scratch.p(lay.probs),
            VOCAB,
            opts.temperature,
            opts.top_p,
            opts.seed,
            self.rng_counter,
            self.scratch.p(lay.sample_id),
        )?;
        self.read_u32_device(self.scratch.p(lay.sample_id))
    }

    fn emit_token(
        tokenizer: &Tekken,
        id: u32,
        emitted: &mut Vec<u32>,
        text_state: &mut TextStream,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
        cancelled: &mut bool,
    ) {
        let delta = text_state.push(tokenizer, id, true);
        text_state.text.push_str(&delta);
        emitted.push(id);
        let ev = GeneratedToken {
            id,
            text: delta,
        };
        if !on_token(&ev) {
            *cancelled = true;
        }
    }

    /// Both draft samplers pack the token and confidence into one transfer.
    fn read_draft(&self) -> EResult<(u32, f32)> {
        let mut bytes = [0; 8];
        let result = self.scratch.p(self.scratch.layout.sample_id);
        self.gpu.d2h(&mut bytes, result, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let col = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let token = self.shortlist.as_ref().filter(|_| self.draft_vocab < VOCAB)
            .map_or(col, |s| s.ids[col as usize]);
        Ok((token, f32::from_le_bytes(bytes[4..].try_into().unwrap())))
    }

    /// Read `{ id, margin, second_id }` (12 bytes) written by `argmax_top2`.
    fn read_draft_top2(&self) -> EResult<(u32, f32, u32)> {
        let mut bytes = [0u8; 12];
        let result = self.scratch.p(self.scratch.layout.sample_id);
        self.gpu.d2h(&mut bytes, result, &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let map_col = |col: u32| -> u32 {
            self.shortlist
                .as_ref()
                .filter(|_| self.draft_vocab < VOCAB)
                .map_or(col, |s| s.ids.get(col as usize).copied().unwrap_or(VOCAB as u32))
        };
        let col1 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let margin = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let col2 = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        Ok((map_col(col1), margin, map_col(col2)))
    }

    fn read_argmax_rows(&self, rows: usize) -> EResult<[u32; LOGIT_ROWS]> {
        let mut bytes = [0u8; LOGIT_ROWS * 4];
        self.gpu.d2h(
            &mut bytes[..rows * 4],
            self.scratch.p(self.scratch.layout.sample_id),
            &self.gpu.compute,
        )?;
        self.gpu.compute.synchronize()?;
        let mut out = [0u32; LOGIT_ROWS];
        for i in 0..rows {
            out[i] = u32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        Ok(out)
    }

    /// Compact non-contiguous winning tree path rows into contiguous KV and
    /// `h_final` slots `[base_pos .. base_pos + path.len()]`.
    fn compact_winning_path(&mut self, base_pos: usize, path: &[usize]) -> EResult<()> {
        if SpecTree::is_contiguous(path) {
            return Ok(());
        }
        let nodes_packed = SpecTree::nodes_packed(path);
        for layer in 0..state::DSA_MAIN_LAYERS {
            self.gpu.dsa_kv_compact_tree(
                self.states.kv_ptr(layer),
                base_pos,
                path.len(),
                nodes_packed,
            )?;
        }
        if let Some(stage) = &self.states.stage {
            stage.invalidate(&self.gpu)?;
        }
        let h_final = self.scratch.p(self.scratch.layout.h_final);
        for (s, &node) in path.iter().enumerate() {
            if node != s {
                self.gpu.d2d(
                    h_final + (s * DIM * 2) as u64,
                    h_final + (node * DIM * 2) as u64,
                    DIM * 2,
                    &self.gpu.compute,
                )?;
            }
        }
        Ok(())
    }

    /// Unified lossless greedy drafter supporting linear depth-7 chains and
    /// 2-branch trees (`PLD + MTP` and uncertain-root `MTP top-2`), M <= 8.
    fn draft_spec_tree(
        &mut self,
        last_tok: u32,
        max_drafts: usize,
        pld_active: bool,
        can_branch: bool,
    ) -> EResult<(SpecTree, bool)> {
        let mut tree = SpecTree::new(last_tok);
        if max_drafts == 0 {
            return Ok((tree, false));
        }
        let mode = tree_mode();
        let cap_drafts = if mode == TreeMode::Off {
            max_drafts.min(3)
        } else {
            max_drafts.min(LOGIT_ROWS - 1)
        };
        let (pld_props, pld_gram) = if pld_active {
            self.pld_drafter.propose_with_gram(cap_drafts)
        } else {
            (pld::Drafts::new(), 0)
        };
        if !pld_props.is_empty() && mode == TreeMode::Off {
            self.pld_steps += 1;
            let mut cur = 0usize;
            for &tok in pld_props.iter().take(cap_drafts) {
                cur = tree.push(cur, tok);
            }
            self.pld_proposed += (tree.len - 1) as u64;
            return Ok((tree, true));
        }
        let t_draft = Instant::now();
        let lay = self.scratch.layout;
        let result = self.scratch.p(lay.sample_id);
        let (keep_margin, continue_margin) = if self.ram_budget_bytes <= 10 * GIB {
            (1.5, 4.0)
        } else {
            (0.5, 2.0)
        };
        if !self.mtp_argmax_done {
            self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
        }
        let (m1, margin1, a1) = self.read_draft_top2()?;

        if !pld_props.is_empty() {
            self.pld_steps += 1;
            let low_ram = self.ram_budget_bytes <= 8 * GIB;
            if pld_props[0] == m1 {
                // Both suffix match and MTP agree on token 1: high confidence!
                // Gate depth-7 horizon on 4-gram match (or sustained streak) so
                // noisy 3-gram prose matches never waste NVMe reads.
                let pld_cap = if pld_gram >= 4 {
                    if self.pld_streak >= 1 || !low_ram {
                        cap_drafts
                    } else {
                        5.min(cap_drafts)
                    }
                } else if !low_ram && self.pld_streak >= 1 {
                    5.min(cap_drafts)
                } else if self.pld_streak >= 2 {
                    5.min(cap_drafts)
                } else {
                    3.min(cap_drafts)
                };
                let mut cur = 0usize;
                for &tok in pld_props.iter().take(pld_cap) {
                    cur = tree.push(cur, tok);
                }
                self.pld_proposed += (tree.len - 1) as u64;
                self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                return Ok((tree, true));
            }
            if !can_branch || mode == TreeMode::Linear || margin1 < keep_margin || cap_drafts < 2 {
                // Disagreement without branching: stay conservative (<=3 unless sustained 4-gram streak).
                let pld_cap = if pld_gram >= 4 && self.pld_streak >= 2 {
                    cap_drafts
                } else {
                    3.min(cap_drafts)
                };
                let mut cur = 0usize;
                for &tok in pld_props.iter().take(pld_cap) {
                    cur = tree.push(cur, tok);
                }
                self.pld_proposed += (tree.len - 1) as u64;
                self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                return Ok((tree, true));
            }
            // Disagreement between suffix match and MTP!
            // On NVMe-bound configs (<=8 GiB) with no streak and a weak 3-gram,
            // don't inflate batch size past 4: stay linear <=3 on whichever is stronger.
            if low_ram && pld_gram < 4 && self.pld_streak == 0 {
                let mut cur = 0usize;
                for &tok in pld_props.iter().take(3.min(cap_drafts)) {
                    cur = tree.push(cur, tok);
                }
                self.pld_proposed += (tree.len - 1) as u64;
                self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                return Ok((tree, true));
            }
            // Unified 2-branch PLD + MTP tree: Branch A = PLD, Branch B = MTP.
            let mtp_cap = if low_ram {
                2
            } else if pld_gram >= 4 && self.pld_streak >= 1 && pld_props.len() >= 5 {
                2
            } else {
                3
            }
            .min(cap_drafts - 1);
            let mut mtp_branch = smallvec::SmallVec::<[u32; 3]>::new();
            mtp_branch.push(m1);
            let mut cur_tok = m1;
            let mut cur_margin = margin1;
            while mtp_branch.len() < mtp_cap && cur_margin >= continue_margin {
                let pos = self.mtp_pos;
                self.run_mtp_forward(1, pos, &[cur_tok], self.scratch.p(lay.mtp_h_in), true, false)?;
                self.gpu.d2d(
                    self.scratch.p(lay.mtp_h_in),
                    self.scratch.p(lay.mtp_h_out),
                    DIM * 2,
                    &self.gpu.compute,
                )?;
                self.mtp_pos += 1;
                if !self.mtp_argmax_done {
                    self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
                }
                let (tok, margin, _) = self.read_draft_top2()?;
                if margin < keep_margin {
                    break;
                }
                mtp_branch.push(tok);
                cur_tok = tok;
                cur_margin = margin;
            }
            let a_max = if low_ram {
                if pld_gram >= 4 && self.pld_streak >= 1 { 4 } else { 2 }
            } else if pld_gram >= 4 {
                if self.pld_streak >= 1 { 5 } else { 4 }
            } else {
                3
            };
            let a_len = pld_props
                .len()
                .min(a_max)
                .min(cap_drafts - mtp_branch.len());
            let mut cur = 0usize;
            for &tok in &pld_props[..a_len] {
                cur = tree.push(cur, tok);
            }
            let mut b_cur = 0usize;
            for &tok in &mtp_branch {
                b_cur = tree.push(b_cur, tok);
            }
            self.pld_proposed += a_len as u64;
            self.prof.add(Phase::MtpDraft, t_draft.elapsed());
            return Ok((tree, true));
        }

        // Pure MTP linear depth 1..=7 or Top-2 uncertain-root tree (M <= 8).
        if margin1 < keep_margin {
            self.prof.add(Phase::MtpDraft, t_draft.elapsed());
            return Ok((tree, false));
        }
        let ext_margin = tree_extend_margin(self.ram_budget_bytes);
        let b_margin = tree_branch_margin(self.ram_budget_bytes);
        let want_top2 = mode == TreeMode::Full
            && can_branch
            && cap_drafts >= 3
            && b_margin > 0.0
            && margin1 < b_margin
            && a1 != m1
            && (a1 as usize) < VOCAB;
        let root_mtp_pos = self.mtp_pos;
        if want_top2 {
            // lay.streams[0..DIM*2] is dead before run_main_forward and untouched by forward_mtp.
            self.gpu.d2d(
                self.scratch.p(lay.streams),
                self.scratch.p(lay.mtp_h_in),
                DIM * 2,
                &self.gpu.compute,
            )?;
        }
        let a_cap = if want_top2 {
            cap_drafts.min(4)
        } else {
            cap_drafts
        };
        let mut cur = tree.push(0, m1);
        let mut cur_tok = m1;
        let mut cur_margin = margin1;
        let mut depth = 1usize;
        while depth < a_cap {
            let req = if depth < 3 { continue_margin } else { ext_margin };
            if cur_margin < req {
                break;
            }
            let pos = self.mtp_pos;
            self.run_mtp_forward(1, pos, &[cur_tok], self.scratch.p(lay.mtp_h_in), true, false)?;
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                self.scratch.p(lay.mtp_h_out),
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.mtp_pos += 1;
            if !self.mtp_argmax_done {
                self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
            }
            let (tok, margin, _) = self.read_draft_top2()?;
            let keep_req = if depth < 3 { keep_margin } else { ext_margin };
            if margin < keep_req {
                break;
            }
            cur = tree.push(cur, tok);
            cur_tok = tok;
            cur_margin = margin;
            depth += 1;
        }
        if want_top2 && tree.len < 1 + cap_drafts {
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                self.scratch.p(lay.streams),
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.mtp_pos = root_mtp_pos;
            let mut b_cur = tree.push(0, a1);
            let mut b_tok = a1;
            let b_ext = (1 + cap_drafts - tree.len).min(2);
            for _ in 0..b_ext {
                let pos = self.mtp_pos;
                self.run_mtp_forward(1, pos, &[b_tok], self.scratch.p(lay.mtp_h_in), true, false)?;
                self.gpu.d2d(
                    self.scratch.p(lay.mtp_h_in),
                    self.scratch.p(lay.mtp_h_out),
                    DIM * 2,
                    &self.gpu.compute,
                )?;
                self.mtp_pos += 1;
                if !self.mtp_argmax_done {
                    self.gpu.argmax_top2(self.scratch.p(lay.logits), self.draft_vocab, result)?;
                }
                let (tok, margin, _) = self.read_draft_top2()?;
                if margin < continue_margin {
                    break;
                }
                b_cur = tree.push(b_cur, tok);
                b_tok = tok;
                if margin < ext_margin {
                    break;
                }
            }
        }
        self.prof.add(Phase::MtpDraft, t_draft.elapsed());
        Ok((tree, false))
    }

    /// Normalize MTP logits into `mtp_draft_probs[slot]` and sample one draft
    /// token with the independent draft RNG stream (seed ^ DRAFT_TAG).
    /// Return the token and the peak probability of the whole proposal.
    fn sample_draft_from_logits(&mut self, slot: usize, opts: &GenOptions) -> EResult<(u32, f32)> {
        let lay = self.scratch.layout;
        let probs = self.scratch.p(lay.mtp_draft_probs) + (slot * self.draft_vocab * 4) as u64;
        self.draft_rng_counter = self.draft_rng_counter.wrapping_add(1);
        self.gpu.sample_draft_with_peak(
            self.scratch.p(lay.logits),
            probs,
            self.draft_vocab,
            opts.temperature,
            opts.top_p,
            opts.seed ^ DRAFT_TAG,
            self.draft_rng_counter,
            self.scratch.p(lay.sample_id),
        )?;
        self.read_draft()
    }

    fn draft_chain_stochastic(
        &mut self,
        opts: &GenOptions,
        max_drafts: usize,
    ) -> EResult<pld::Drafts> {
        let lay = self.scratch.layout;
        let depth = if tree_mode() == TreeMode::Off {
            max_drafts.min(3)
        } else {
            max_drafts.min(LOGIT_ROWS - 1)
        };
        let ext_peak = if self.ram_budget_bytes <= 8 * GIB { 0.995 } else { 0.92 };
        let mut drafts = pld::Drafts::new();
        for slot in 0..depth {
            let (tok, peak) = self.sample_draft_from_logits(slot, opts)?;
            let (keep, more) = if slot < 3 {
                let (k, m) = stochastic_draft_gate(peak, self.ram_budget_bytes);
                let m = if slot == 2 { m && peak >= ext_peak } else { m };
                (k, m)
            } else {
                (peak >= ext_peak, peak >= ext_peak)
            };
            if !keep {
                break;
            }
            drafts.push(tok);
            if !more || drafts.len() == depth {
                break;
            }
            let pos = self.mtp_pos;
            let h_in = self.scratch.p(lay.mtp_h_in);
            self.run_mtp_forward(1, pos, &[tok], h_in, true, true)?;
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                self.scratch.p(lay.mtp_h_out),
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.mtp_pos += 1;
        }
        Ok(drafts)
    }

    pub fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<Generation> {
        let result = self.generate_stream_inner(prompt_ids, opts, on_token, true);
        if result.as_ref().map_or(true, |g| g.finish == GenFinish::Cancelled) {
            self.prefix.invalidate();
        }
        result
    }

    fn generate_stream_inner(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
        generation: bool,
    ) -> EResult<Generation> {
        if prompt_ids.is_empty() {
            return Err("prompt is empty".into());
        }
        if prompt_ids.len() > self.config.ctx {
            return Err("prompt exceeds context capacity".into());
        }
        let _affinity = InferenceAffinity::enter();
        let t_all = Instant::now();
        if opts.max_tokens == 0 {

            return Ok(Generation {
                tokens: Vec::new(),
                text: String::new(),
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                cache_tier: None,
                decode_tokens: 0,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                used_mtp: false,
                finish: GenFinish::Length,
                stats: self.stats(),
            });
        }
        let n = prompt_ids.len();
        let use_mtp = self.config.mtp && self.states.has_mtp && opts.use_mtp.unwrap_or(true);
        let greedy = opts.temperature <= 0.0 || opts.top_p <= 0.0;
        self.prof.set_stage(Stage::Prefill);
        let t_prefill = Instant::now();
        let cache_tier = self.start_prompt(prompt_ids, use_mtp, greedy, generation)?;
        let cached_tokens = self.main_pos;
        let suffix_len = n - cached_tokens;
        if !self.config.ram_only && !self.config.cpu_lane {
            self.hot.begin_prompt(suffix_len, self.chunk_size);
        }
        let lay = self.scratch.layout;
        self.pld_drafter.seed(prompt_ids);
        self.pld_streak = 0;
        self.last_prefill_logits.clear();

        let mut emitted: Vec<u32> = Vec::with_capacity(opts.max_tokens);
        let mut text_state = TextStream::new();
        let mut cancelled = false;
        let mut stop = false;

        // ---------------- Prefill ----------------
        let last = self.prefill_suffix(prompt_ids, &opts.prefix_breakpoints, use_mtp, greedy)?;
        let last_chunk_start = last.start;
        let last_chunk_m = last.rows;
        if self.capture_prefill_logits {
            self.last_prefill_logits = self.read_logits_row0()?;
        }
        let t0 = self.sample_logits_row(0, opts)?;
        self.draft_vocab = VOCAB;
        let mut recent_oov = 0u32;
        if let Some(short) = self.shortlist.as_ref().filter(|_| use_mtp) {
            let non_ascii = prompt_ids
                .iter()
                .filter(|&&id| {
                    self.tokenizer.special_token(id).is_none()
                        && !self.tokenizer.token_bytes(id).is_ok_and(<[u8]>::is_ascii)
                })
                .count();
            if non_ascii * 8 <= prompt_ids.len() {
                self.draft_vocab = short.ids.len();
                recent_oov = u32::from(short.reverse[t0 as usize] < 0);
            }
        }
        self.pld_drafter.push(t0);
        Self::emit_token(
            self.tokenizer.as_ref(),
            t0,
            &mut emitted,
            &mut text_state,
            on_token,
            &mut cancelled,
        );
        let mut last_emitted = Some(t0);
        if cancelled || t0 == nemochonk_tokenizer::token_ids::EOS || emitted.len() >= opts.max_tokens {
            stop = true;
        }
        if self.prefix.active && !cancelled {
            self.save_prompt(prompt_ids, last_chunk_m)?;
            // Even a one-token response must leave all shifted KV through
            // n-2 ready. It has no draft query to evaluate.
            if use_mtp && stop && last_chunk_m > 1 {
                self.run_mtp_forward(last_chunk_m - 1, last_chunk_start,
                    &prompt_ids[last_chunk_start + 1..], self.scratch.p(lay.h_final), false, !greedy)?;
                self.mtp_pos = n - 1;
            }
        }
        if use_mtp && !stop {
            let t_prime = Instant::now();
            let m = last_chunk_m;
            let mut toks = Vec::with_capacity(m);
            toks.extend_from_slice(&prompt_ids[last_chunk_start + 1..]);
            toks.push(t0);
            let h_in = self.scratch.p(lay.h_final);
            self.run_mtp_forward(m, last_chunk_start, &toks, h_in, true, !greedy)?;
            self.mtp_pos = last_chunk_start + m;
            let src = self.scratch.p(lay.mtp_h_out)
                + ((m - 1) * DIM * 2) as u64;
            self.gpu.d2d(
                self.scratch.p(lay.mtp_h_in),
                src,
                DIM * 2,
                &self.gpu.compute,
            )?;
            self.prof.add(Phase::MtpDraft, t_prime.elapsed());
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        // ---------------- Decode ----------------
        self.prof.set_stage(Stage::Decode);
        self.hot.finish_prefill(suffix_len);
        let mut last_row = 0;
        self.store.set_decoding(true);
        let t_decode = Instant::now();
        if !stop {
            if use_mtp {
                let mut last_tok = t0;
                while emitted.len() < opts.max_tokens {
                    let base_pos = self.main_pos;
                    let max_drafts = self
                        .config
                        .ctx
                        .saturating_sub(base_pos + 1)
                        .min(LOGIT_ROWS - 1);
                    if max_drafts == 0 {
                        break;
                    }
                    let pld_active = self.config.pld && greedy;
                    // Never straddle the 2048 dense->sparse DSA threshold with a branch.
                    let can_branch = base_pos >= 2048 || base_pos + LOGIT_ROWS <= 2048;
                    let (tree, used_pld) = if greedy {
                        self.draft_spec_tree(last_tok, max_drafts, pld_active, can_branch)?
                    } else {
                        let t_draft = Instant::now();
                        let drafts = self.draft_chain_stochastic(opts, max_drafts)?;
                        self.prof.add(Phase::MtpDraft, t_draft.elapsed());
                        let mut tr = SpecTree::new(last_tok);
                        let mut cur = 0usize;
                        for &tok in &drafts {
                            cur = tr.push(cur, tok);
                        }
                        (tr, false)
                    };
                    let mv = tree.len;
                    let k = mv - 1;
                    let tree_spec = tree.to_tree_spec();
                    self.gather_embed(&tree.tokens[..mv], self.scratch.p(lay.embed))?;
                    self.run_main_forward(
                        mv,
                        base_pos,
                        k != 0,
                        LogitsMode::AllRows { greedy },
                        false,
                        tree_spec,
                    )?;
                    let t_verify = Instant::now();
                    let (path, accepted_drafts, next_tok) = if greedy {
                        if tree.is_linear() && k <= 3 {
                            self.gpu.greedy_verify(
                                self.scratch.p(lay.logits),
                                VOCAB,
                                &tree.tokens[1..mv],
                                self.scratch.p(lay.spec_result),
                            )?;
                            let (accepted, next) = self.read_spec_result()?;
                            let r = accepted as usize;
                            let mut path = smallvec::SmallVec::<[usize; LOGIT_ROWS]>::new();
                            for s in 0..=r {
                                path.push(s);
                            }
                            let mut acc = pld::Drafts::new();
                            acc.extend_from_slice(&tree.tokens[1..=r]);
                            (path, acc, next)
                        } else {
                            self.gpu.argmax_rows(
                                self.scratch.p(lay.logits),
                                VOCAB,
                                mv,
                                self.scratch.p(lay.sample_id),
                            )?;
                            let preds = self.read_argmax_rows(mv)?;
                            tree.walk_greedy(&preds[..mv])
                        }
                    } else if k == 0 {
                        let next = self.sample_logits_row(0, opts)?;
                        let mut path = smallvec::SmallVec::<[usize; LOGIT_ROWS]>::new();
                        path.push(0);
                        (path, pld::Drafts::new(), next)
                    } else {
                        self.rng_counter = self.rng_counter.wrapping_add(1);
                        let round_counter = self.rng_counter;
                        let rev = self
                            .shortlist
                            .as_ref()
                            .filter(|_| self.draft_vocab < VOCAB)
                            .map_or(0, |s| s.device_reverse.ptr());
                        if k <= 3 {
                            let mut dargs = [0u32; 3];
                            dargs[..k].copy_from_slice(&tree.tokens[1..mv]);
                            self.gpu.spec_verify(
                                self.scratch.p(lay.logits),
                                self.scratch.p(lay.mtp_draft_probs),
                                dargs[0],
                                dargs[1],
                                dargs[2],
                                k,
                                VOCAB,
                                self.draft_vocab,
                                rev,
                                opts.temperature,
                                opts.top_p,
                                opts.seed,
                                round_counter,
                                self.scratch.p(lay.spec_probs),
                                self.scratch.p(lay.spec_result),
                            )?;
                        } else {
                            self.gpu.spec_verify_multi(
                                self.scratch.p(lay.logits),
                                self.scratch.p(lay.mtp_draft_probs),
                                &tree.tokens[1..mv],
                                VOCAB,
                                self.draft_vocab,
                                rev,
                                opts.temperature,
                                opts.top_p,
                                opts.seed,
                                round_counter,
                                self.scratch.p(lay.spec_probs),
                                self.scratch.p(lay.spec_result),
                            )?;
                        }
                        let (accepted, next) = self.read_spec_result()?;
                        let r = accepted as usize;
                        if r > k {
                            return Err("spec verify accepted count exceeds k".into());
                        }
                        let mut path = smallvec::SmallVec::<[usize; LOGIT_ROWS]>::new();
                        for s in 0..=r {
                            path.push(s);
                        }
                        let mut acc = pld::Drafts::new();
                        acc.extend_from_slice(&tree.tokens[1..=r]);
                        (path, acc, next)
                    };
                    let r = accepted_drafts.len();
                    self.prof.add(Phase::MtpVerify, t_verify.elapsed());
                    self.decode_runtime_step(r + 1)?;
                    self.prof.mtp_drafts += k as u64;
                    self.prof.mtp_accepted += r as u64;
                    self.prof.mtp_rounds += 1;
                    if used_pld {
                        if SpecTree::is_contiguous(&path) {
                            self.pld_accepted += r as u64;
                            if r >= 3 {
                                self.pld_streak = self.pld_streak.saturating_add(1);
                            } else if r < 2 {
                                self.pld_streak = 0;
                            }
                        } else {
                            self.pld_streak = 0;
                        }
                    }

                    // Emit accepted drafts then correction/bonus token.
                    for &tok in &accepted_drafts {
                        if emitted.len() >= opts.max_tokens {
                            break;
                        }
                        Self::emit_token(
                            self.tokenizer.as_ref(),
                            tok,
                            &mut emitted,
                            &mut text_state,
                            on_token,
                            &mut cancelled,
                        );
                        self.pld_drafter.push(tok);
                        last_emitted = Some(tok);
                        if cancelled
                            || tok == nemochonk_tokenizer::token_ids::EOS
                            || emitted.len() >= opts.max_tokens
                        {
                            stop = true;
                            break;
                        }
                    }
                    if !stop && emitted.len() < opts.max_tokens {
                        Self::emit_token(
                            self.tokenizer.as_ref(),
                            next_tok,
                            &mut emitted,
                            &mut text_state,
                            on_token,
                            &mut cancelled,
                        );
                        self.pld_drafter.push(next_tok);
                        last_emitted = Some(next_tok);
                        if cancelled
                            || next_tok == nemochonk_tokenizer::token_ids::EOS
                            || emitted.len() >= opts.max_tokens
                        {
                            stop = true;
                        }
                    }
                    if stop {
                        if !cancelled && self.prefix.active {
                            let committed = n + emitted.len() - 1;
                            let row = committed - base_pos - 1;
                            self.compact_winning_path(base_pos, &path[..=row])?;
                            last_row = self.close_verify(
                                base_pos,
                                committed,
                                &accepted_drafts,
                                path[row],
                                mv,
                                greedy,
                            )?;
                        }
                        break;
                    }

                    // Widen only between rounds. The verifier must use the same
                    // support as the proposal that produced every row.
                    if let Some(short) = self.shortlist.as_ref().filter(|_| self.draft_vocab < VOCAB) {
                        for &token in &emitted[emitted.len() - r - 1..] {
                            recent_oov = (recent_oov << 1) | u32::from(short.reverse[token as usize] < 0);
                            if recent_oov.count_ones() >= 8 {
                                self.draft_vocab = VOCAB;
                                break;
                            }
                        }
                    }
                    // Compact winning tree path, roll back main GDP state to
                    // win_node (skipping restore when win_node == mv - 1), and
                    // catch up MTP cache from base_pos.
                    let t_catch = Instant::now();
                    let win_node = path[r];
                    self.compact_winning_path(base_pos, &path)?;
                    let (new_pos, catch_toks) =
                        spec_rollback_plan(base_pos, r, &accepted_drafts, next_tok);
                    if k != 0 && win_node < mv - 1 {
                        self.states.restore_gdp_snapshot(&self.gpu, win_node)?;
                    }
                    self.main_pos = new_pos;
                    last_row = r;
                    let h_in = self.scratch.p(lay.h_final);
                    self.run_mtp_forward(
                        r + 1,
                        base_pos,
                        &catch_toks,
                        h_in,
                        true,
                        !greedy,
                    )?;
                    self.mtp_pos = new_pos;
                    let src = self.scratch.p(lay.mtp_h_out)
                        + (r * DIM * 2) as u64;
                    self.gpu.d2d(
                        self.scratch.p(lay.mtp_h_in),
                        src,
                        DIM * 2,
                        &self.gpu.compute,
                    )?;
                    self.prof.add(Phase::MtpDraft, t_catch.elapsed());
                    last_tok = next_tok;
                    if self.prof.enabled {
                        self.prof.sample_headroom();
                    }
                }
            } else {
                let mut pending = t0;
                while emitted.len() < opts.max_tokens {
                    if self.main_pos >= self.config.ctx {
                        break;
                    }
                    self.gather_embed(
                        &[pending],
                        self.scratch.p(lay.embed),
                    )?;
                    self.run_main_forward(
                        1,
                        self.main_pos,
                        false,
                        LogitsMode::LastRow,
                        false,
                        None,
                    )?;
                    self.main_pos += 1;
                    let next = self.sample_logits_row(0, opts)?;
                    Self::emit_token(
                        self.tokenizer.as_ref(),
                        next,
                        &mut emitted,
                        &mut text_state,
                        on_token,
                        &mut cancelled,
                    );
                    self.pld_drafter.push(next);
                    last_emitted = Some(next);
                    if cancelled
                        || next == nemochonk_tokenizer::token_ids::EOS
                        || emitted.len() >= opts.max_tokens
                    {
                        break;
                    }
                    pending = next;
                    self.decode_runtime_step(1)?;
                    if self.prof.enabled {
                        self.prof.sample_headroom();
                    }
                }
            }
        }
        self.pins.release(&mut self.store, true)?;
        if !cancelled {
            self.save_turn(prompt_ids, &emitted, last_row)?;
        }
        let decode_secs = t_decode.elapsed().as_secs_f64();
        let tail = text_state.finish();
        if !tail.is_empty() {
            text_state.text.push_str(&tail);
        }
        let decode_tokens = emitted.len().saturating_sub(1);
        let finish = if cancelled {
            GenFinish::Cancelled
        } else if last_emitted == Some(nemochonk_tokenizer::token_ids::EOS) {
            GenFinish::Stop
        } else {
            GenFinish::Length
        };
        let total_secs = t_all.elapsed().as_secs_f64();
        self.prof.prefill_tokens += suffix_len as u64;
        self.prof.decode_tokens += decode_tokens as u64;
        self.prof.prefill_secs += prefill_secs;
        self.prof.decode_secs += decode_secs;
        self.prof.total_secs += total_secs;
        self.prof.sample_headroom();
        let stats = self.stats();
        Ok(Generation {
            tokens: emitted,
            text: text_state.text,
            prompt_tokens: n,
            cached_tokens,
            cache_tier,
            decode_tokens,
            prefill_secs,
            decode_secs,
            used_mtp: use_mtp,
            finish,
            stats,
        })
    }

    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        effort: Option<ReasoningEffort>,
    ) -> EResult<nemochonk_tokenizer::ChatRender> {
        let req = RenderRequest::new(messages.to_vec()).with_reasoning_effort(effort);
        let r = self.tokenizer.render_mistral5(&req)?;
        Ok(r)
    }

    pub fn chat_stream(
        &mut self,
        messages: &[ChatMessage],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<Generation> {
        let render = self.render_chat(messages, opts.reasoning_effort)?;
        let mut options = opts.clone();
        options.prefix_breakpoints.extend(render.prefix_breakpoints);
        self.generate_stream(&render.token_ids, &options, on_token)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.save_profile();
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;

    pub(crate) static ENGINE_TEST_LOCK: Mutex<()> = Mutex::new(());

    mod prefill;

    #[test]
    fn prewarm_preserves_streaming_reserve_before_mirroring() {
        assert_eq!(prewarm_capacity(9984, 1329, 9984, false, 8), (8655, 1329));
        assert_eq!(prewarm_capacity(9984, 1329, 9778, false, 8), (8655, 1123));
        assert_eq!(prewarm_capacity(768, 384, 753, false, 8), (384, 369));
        assert_eq!(prewarm_capacity(768, 384, 463, false, 8), (383, 0));
        assert_eq!(prewarm_capacity(1024, 384, 312, false, 8), (232, 0));
        assert_eq!(prewarm_capacity(1024, 384, 312, false, 16), (152, 0));
        assert_eq!(prewarm_capacity(768, 383, 385, true, 8), (385, 0));
    }

    #[test]
    fn mirrored_hot_eviction_requires_no_nvme_read() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let path = PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR).join("experts.nchk");
        let mut store = ExpertStore::open(
            StoreConfig::new(path).with_slots([12, 1], [0, 0]).with_budgets(32 * MIB, 0),
        )?;
        let classes = std::array::from_fn(|l| store.ledger().class_of_layer(l) as u8);
        let layer = classes.iter().position(|&c| c == 0).unwrap();
        let mut hot = HotCache::new(&gpu, 10 * cache::RECORD_SIZES.iter().sum::<usize>(), &classes, 1, false)?;
        let ranked: Vec<_> = (0..12).map(|e| (layer, e)).collect();
        assert_eq!(prewarm_class(&gpu, &mut store, &mut hot, None, &ranked, false, 8)?, (12, 10));
        hot.begin_decode_block();
        hot.seed_lfu(layer, 10, 12);
        let slot = hot.try_admit(layer, 10, true).expect("must replace a hot expert");
        assert_eq!(hot.get(layer, 10), Some(slot));
        let victim = (0..10).find(|&e| hot.get(layer, e).is_none()).unwrap();
        assert!(matches!(store.state(layer, victim), ExpertState::Ram(_)));
        let rep = store.submit_prefetch(layer, &[victim as u32])?;
        assert_eq!((rep.skipped_resident, rep.nvme_submitted, store.pending_nvme()), (1, 0, 0));
        Ok(())
    }

    #[test]
    fn partial_mirrors_protect_only_the_sole_copies() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let path = PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR).join("experts.nchk");
        let mut store = ExpertStore::open(
            StoreConfig::new(path).with_slots([12, 1], [0, 0]).with_budgets(32 * MIB, 0),
        )?;
        let classes = std::array::from_fn(|l| store.ledger().class_of_layer(l) as u8);
        let layer = classes.iter().position(|&c| c == 0).unwrap();
        let budget = 14 * cache::RECORD_SIZE_ABSVQ + 10 * cache::RECORD_SIZE_MXFP4;
        let mut hot = HotCache::new(&gpu, budget, &classes, 1, false)?;
        // Two prewarm batches, two non-hot records and ten mirrored records.
        let ranked: Vec<_> = (0..16).map(|e| (layer, e)).collect();
        let profile = HotProfile {
            scores: vec![100.0; hot_profile::PROFILE_N],
            path: PathBuf::new(),
        };
        let counts = prewarm_class(&gpu, &mut store, &mut hot, Some(&profile), &ranked, false, 1)?;
        assert_eq!(counts, (12, 14));
        for e in 0..16 {
            assert_eq!(hot.is_protected(layer, e), e < 4);
            assert_eq!(matches!(store.state(layer, e), ExpertState::Ram(_)), e >= 4);
        }
        hot.begin_decode_block();
        for _ in 0..2 {
            hot.bump_lfu(layer, 14);
            assert!(hot.try_admit(layer, 14, true).is_none());
            hot.begin_decode_block();
        }
        hot.bump_lfu(layer, 14);
        assert!(hot.try_admit(layer, 14, true).is_some());
        for e in 0..16 {
            assert!(hot.get(layer, e).is_some() || matches!(store.state(layer, e), ExpertState::Ram(_)));
        }
        Ok(())
    }

    #[test]
    fn greedy_verify_matches_sequential_argmax() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let n = 32768;
        let mut host = vec![0u8; 4 * n * 4];
        let logits = cuda::DeviceBuf::alloc(host.len())?;
        let out = cuda::DeviceBuf::alloc(8)?;
        for (row, id) in [10, 45, 222, 1025].into_iter().enumerate() {
            for col in [id, n - 1] {
                let i = 4 * (row * n + col);
                host[i..i+4].copy_from_slice(&3.0f32.to_ne_bytes());
            }
        }
        logits.copy_from_host(&host)?;
        let mut best = [0; 4];
        let mut result = [0; 8];
        for (row, token) in best.iter_mut().enumerate() {
            gpu.argmax_f32(logits.ptr() + (row * n * 4) as u64, n, out.ptr(), 0)?;
            gpu.compute.synchronize()?;
            out.copy_to_host(&mut result)?;
            *token = u32::from_ne_bytes(result[..4].try_into()?);
        }
        assert_eq!(best, [10, 45, 222, 1025]);
        for k in 0..=3 {
            for accepted in 0..=k {
                let mut drafts = best;
                drafts[accepted] += 1;
                gpu.greedy_verify(logits.ptr(), n, &drafts[..k], out.ptr())?;
                gpu.compute.synchronize()?;
                out.copy_to_host(&mut result)?;
                assert_eq!(&result[..4], &(accepted as i32).to_ne_bytes());
                assert_eq!(&result[4..], &best[accepted].to_ne_bytes());
            }
        }
        Ok(())
    }

    #[test]
    fn large_indexer_tiles_select_each_causal_self_and_bound_mqa_scratch() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new().unwrap();
        let scratch = Scratch::alloc(512, 87244, 1).unwrap();
        let lay = scratch.layout;
        let cache = cuda::DeviceBuf::alloc(87244 * 132).unwrap();
        gpu.zero_f32(cache.ptr(), cache.len() / 4).unwrap();
        for (off, width) in [(lay.dsa_qidx, 512), (lay.dsa_idx_wp, 4), (lay.dsa_q, 4096)] {
            gpu.zero_f32(scratch.p(off), 512 * width / 2).unwrap();
        }
        assert_eq!(scratch.indexer_batch(16, 32768), 16);
        assert_eq!(scratch.indexer_batch(512, 600_000), 16);
        for (keys, expected) in [(32768, 512), (87244, 208)] {
            let n = scratch.indexer_batch(512, keys);
            assert_eq!(n, expected);
            let base = keys - n;
            let scores = scratch.p(lay.pf_stage);
            let topk = scratch.p(lay.moe_h_rot);
            gpu.dsa_indexer_scores_batched(
                scratch.p(lay.dsa_qidx), scratch.p(lay.dsa_idx_wp), cache.ptr(),
                keys, base, n, keys, scores,
            ).unwrap();
            gpu.dsa_indexer_topk2048_batched(scores, keys, base, n, 2048, topk).unwrap();
            let mut indices = vec![0u8; n * 2048 * 4];
            gpu.d2h(&mut indices, topk, &gpu.compute).unwrap();
            // All cache bytes are zero. Reuse the same backing for K, V and
            // scales, and check the last wave against a poisoned output.
            let q = scratch.p(lay.dsa_q);
            let out = scratch.p(lay.dsa_attn);
            let mut result = vec![0xff; 16 * 4096 * 2];
            gpu.h2d(out, &result, &gpu.compute).unwrap();
            let p = cache.ptr();
            gpu.dsa_mqa_attn_nvfp4_batched(
                q, p, p, p, p, topk + ((n - 16) * 2048 * 4) as u64, keys - 16,
                16, 12, out, scratch.p(lay.dsa_partials_b),
            ).unwrap();
            gpu.d2h(&mut result, out, &gpu.compute).unwrap();
            gpu.compute.synchronize().unwrap();
            assert!(result.iter().all(|&b| b == 0));
            for (i, row) in indices.chunks_exact(2048 * 4).enumerate() {
                let max = row.chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).max();
                assert_eq!(max, Some(base + i));
            }
        }
    }

    #[test]
    fn router_select_from_logits_matches_rank_order_and_weights() {
        let gpu = Gpu::new().unwrap();
        let upload = |v: &[f32]| {
            let d = cuda::DeviceBuf::alloc(v.len() * 4).unwrap();
            d.copy_from_host(unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
            }).unwrap();
            d
        };
        let read = |d: &cuda::DeviceBuf| {
            let mut data = vec![0; d.len()];
            d.copy_to_host(&mut data).unwrap();
            data.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()
        };
        let bias: Vec<_> = (0..512).map(|i| (i % 11) as f32 * 0.125 - 1.0).collect();
        let bd = upload(&bias);
        let full_mask_bytes = vec![0xffu8; 28 * 16 * 4];
        let masks_d = cuda::DeviceBuf::alloc(full_mask_bytes.len()).unwrap();
        masks_d.copy_from_host(&full_mask_bytes).unwrap();
        for m in [1, 4, 256, 512] {
            let logits: Vec<_> = (0..m * 512).map(|i| match i / 512 {
                0 => 0.0,
                1 => -1000.0,
                2 => if i % 32 == 27 { 8.0 } else { -8.0 },
                _ => ((i * 37 + i / 512) % 53) as f32 * 0.25 - 6.5,
            }).collect();
            let ld = upload(&logits);
            let ids = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
            let weights = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
            for biased in [false, true] {
                let counts = upload(&[0.0; 1024]);
                gpu.router_select_from_logits(
                    ld.ptr(), if biased { bd.ptr() } else { 0 }, masks_d.ptr(),
                    ids.ptr(), weights.ptr(), counts.ptr(), m, 1, 3.16,
                ).unwrap();
                gpu.compute.synchronize().unwrap();
                let (ids, weights) = (read(&ids), read(&weights));
                let mut expected_counts = vec![0; 1024];
                for (r, row) in logits.chunks_exact(512).enumerate() {
                    let sig: Vec<_> = row.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
                    let key = |i: usize| sig[i] + if biased { bias[i] } else { 0.0 };
                    let mut order: Vec<usize> = (0..512).collect();
                    order.sort_by(|&i, &j| key(j).total_cmp(&key(i)).then(i.cmp(&j)));
                    let sum: f32 = order[..10].iter().map(|&i| sig[i]).sum();
                    for (rank, &i) in order[..10].iter().enumerate() {
                        let j = r * 10 + rank;
                        assert_eq!(ids[j], i as u32, "row={r} rank={rank} biased={biased}");
                        let w = if sum == 0.0 { 0.0 } else { 3.16 * sig[i] / sum };
                        assert!((f32::from_bits(weights[j]) - w).abs() < 1e-6);
                        expected_counts[512 + i] += 1;
                    }
                }
                assert_eq!(read(&counts), expected_counts);
            }
        }
    }

    #[test]
    fn router_select_mask_pruned_experts_and_renormalizes_weights() {
        let gpu = Gpu::new().unwrap();
        let upload = |v: &[f32]| {
            let d = cuda::DeviceBuf::alloc(v.len() * 4).unwrap();
            d.copy_from_host(unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
            }).unwrap();
            d
        };
        let read = |d: &cuda::DeviceBuf| {
            let mut data = vec![0; d.len()];
            d.copy_to_host(&mut data).unwrap();
            data.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()
        };
        let read_f32 = |d: &cuda::DeviceBuf| {
            let mut data = vec![0; d.len()];
            d.copy_to_host(&mut data).unwrap();
            data.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>()
        };
        let kept = [0usize, 5, 51, 63, 64, 100, 200, 255, 300, 400, 500, 511];
        let layer = 3usize;
        let mut words = vec![0xffff_ffffu32; 28 * 16];
        for j in 0..16 {
            words[layer * 16 + j] = 0;
        }
        for &e in &kept {
            words[layer * 16 + (e >> 5)] |= 1u32 << (e & 31);
        }
        let mut mask_bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            mask_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let masks = cuda::DeviceBuf::alloc(mask_bytes.len()).unwrap();
        masks.copy_from_host(&mask_bytes).unwrap();

        let bias: Vec<f32> = (0..512).map(|i| (i % 9) as f32 * 0.1 - 0.4).collect();
        let bd = upload(&bias);
        let m = 2usize;
        // Pruned experts get huge logits; they must never be selected.
        let logits: Vec<f32> = (0..m * 512)
            .map(|i| {
                let e = i % 512;
                let r = i / 512;
                if kept.contains(&e) {
                    ((e * 7 + r * 13) % 17) as f32 * 0.5 - 4.0
                } else {
                    20.0 + e as f32 * 0.001
                }
            })
            .collect();
        let ld = upload(&logits);
        let ids = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
        let weights = cuda::DeviceBuf::alloc(m * 10 * 4).unwrap();
        gpu.router_select_from_logits(
            ld.ptr(),
            bd.ptr(),
            masks.ptr(),
            ids.ptr(),
            weights.ptr(),
            0,
            m,
            layer as i32,
            3.16,
        )
        .unwrap();
        gpu.compute.synchronize().unwrap();
        let (got_ids, got_w) = (read(&ids), read_f32(&weights));
        for r in 0..m {
            let sig: Vec<f32> = logits[r * 512..(r + 1) * 512]
                .iter()
                .map(|&x| 1.0 / (1.0 + (-x).exp()))
                .collect();
            let key = |i: usize| sig[i] + bias[i];
            let mut order: Vec<usize> = kept.to_vec();
            order.sort_by(|&i, &j| key(j).total_cmp(&key(i)).then(i.cmp(&j)));
            let sum: f32 = order[..10].iter().map(|&i| sig[i]).sum();
            let mut wsum = 0f32;
            for (rank, &i) in order[..10].iter().enumerate() {
                let j = r * 10 + rank;
                assert_eq!(got_ids[j], i as u32, "row={r} rank={rank}");
                assert!(kept.contains(&(got_ids[j] as usize)), "pruned expert selected");
                let w = 3.16 * sig[i] / sum;
                assert!((got_w[j] - w).abs() < 1e-6);
                wsum += got_w[j];
            }
            assert!((wsum - 3.16).abs() < 1e-4, "weights must renormalize to 3.16, got {wsum}");
        }
        // MTP (layer < 0) ignores the mask: pruned huge-logit experts are selectable.
        gpu.router_select_from_logits(
            ld.ptr(), bd.ptr(), masks.ptr(), ids.ptr(), weights.ptr(), 0, m, -1, 3.16,
        )
        .unwrap();
        gpu.compute.synchronize().unwrap();
        let mtp_ids = read(&ids);
        for r in 0..m {
            let sig: Vec<f32> = logits[r * 512..(r + 1) * 512]
                .iter()
                .map(|&x| 1.0 / (1.0 + (-x).exp()))
                .collect();
            let key = |i: usize| sig[i] + bias[i];
            let mut order: Vec<usize> = (0..512).collect();
            order.sort_by(|&i, &j| key(j).total_cmp(&key(i)).then(i.cmp(&j)));
            for rank in 0..10 {
                assert_eq!(mtp_ids[r * 10 + rank], order[rank] as u32, "MTP row={r} rank={rank}");
            }
            assert!(order[..10].iter().any(|e| !kept.contains(e)));
        }
    }

    #[test]
    fn reap_saliency_accum_matches_cpu_l2_sum() {
        let gpu = Gpu::new().unwrap();
        let num_slots = 24usize;
        let dim = 64usize;
        let layer = 5usize;
        let z: Vec<f32> = (0..num_slots * dim)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
            .collect();
        let ids: Vec<i32> = (0..num_slots)
            .map(|s| [7i32, 7, 13, 511, 0, 100, 7, 255][s % 8])
            .collect();
        let zd = cuda::DeviceBuf::alloc(z.len() * 4).unwrap();
        zd.copy_from_host(unsafe {
            std::slice::from_raw_parts(z.as_ptr().cast::<u8>(), z.len() * 4)
        })
        .unwrap();
        let idd = cuda::DeviceBuf::alloc(ids.len() * 4).unwrap();
        idd.copy_from_host(unsafe {
            std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4)
        })
        .unwrap();
        let zero = vec![0u8; 28 * 512 * 4];
        let sal = cuda::DeviceBuf::alloc(zero.len()).unwrap();
        sal.copy_from_host(&zero).unwrap();
        gpu.reap_saliency_accum(
            zd.ptr(),
            idd.ptr(),
            num_slots,
            layer as i32,
            sal.ptr(),
            dim,
        )
        .unwrap();
        gpu.compute.synchronize().unwrap();
        let mut got_bytes = vec![0u8; 28 * 512 * 4];
        sal.copy_to_host(&mut got_bytes).unwrap();
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut expected = vec![0f32; 28 * 512];
        for s in 0..num_slots {
            let norm = z[s * dim..(s + 1) * dim]
                .iter()
                .map(|&v| v * v)
                .sum::<f32>()
                .sqrt();
            expected[layer * 512 + ids[s] as usize] += norm;
        }
        for i in 0..28 * 512 {
            let tol = 1e-4 * (1.0 + expected[i].abs());
            assert!(
                (got[i] - expected[i]).abs() <= tol,
                "saliency[{i}] got {} expected {}",
                got[i],
                expected[i]
            );
        }
    }

    #[test]
    fn combine_slots_kernel_matches_fixed_rank_cpu() {
        let gpu = Gpu::new().expect("gpu");
        let rows = 3usize;
        let dim = 64usize;
        let topk = TOPK;
        let mut slots = vec![0f32; rows * topk * dim];
        for r in 0..rows {
            for k in 0..topk {
                for d in 0..dim {
                    slots[(r * topk + k) * dim + d] =
                        (r as f32 + 1.0) * (k as f32 + 0.5) - (d as f32) * 0.01;
                }
            }
        }
        let slots_dev = cuda::DeviceBuf::alloc(slots.len() * 4).unwrap();
        slots_dev.copy_from_host(unsafe {
            std::slice::from_raw_parts(slots.as_ptr() as *const u8, slots.len() * 4)
        }).unwrap();
        let out_dev = cuda::DeviceBuf::alloc(rows * dim * 4).unwrap();
        gpu.combine_slots(
            slots_dev.ptr() as u64,
            out_dev.ptr() as u64,
            rows,
            dim,
            topk,
        )
        .unwrap();
        gpu.compute.synchronize().unwrap();
        let mut out_bytes = vec![0u8; rows * dim * 4];
        out_dev.copy_to_host(&mut out_bytes).unwrap();
        let got: Vec<f32> = out_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for r in 0..rows {
            for d in 0..dim {
                let mut acc = 0f32;
                for rank in 0..topk {
                    acc += slots[(r * topk + rank) * dim + d];
                }
                assert!((got[r * dim + d] - acc).abs() < 1e-6);
            }
        }
        // Multi-chunk prefill Q39.24 combine must match the exact int64 sum.
        let q39_dev = cuda::DeviceBuf::alloc(rows * dim * 4).unwrap();
        gpu.combine_slots_q39(
            slots_dev.ptr() as u64,
            q39_dev.ptr() as u64,
            rows,
            dim,
            topk,
        )
        .unwrap();
        gpu.compute.synchronize().unwrap();
        let mut q39_bytes = vec![0u8; rows * dim * 4];
        q39_dev.copy_to_host(&mut q39_bytes).unwrap();
        let q39: Vec<f32> = q39_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for r in 0..rows {
            for d in 0..dim {
                let mut acc = 0i64;
                for rank in 0..topk {
                    let v = slots[(r * topk + rank) * dim + d];
                    acc += (v * 16777216.0f32).round() as i64;
                }
                let expect = (acc as f32) * (1.0f32 / 16777216.0f32);
                assert_eq!(
                    q39[r * dim + d].to_bits(),
                    expect.to_bits(),
                    "combine_slots_q39 mismatch r={r} d={d}"
                );
            }
        }
    }

    #[test]
    fn stochastic_adaptive_mtp_preserves_binary_target() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new().unwrap();
        let alloc = |bytes| cuda::DeviceBuf::alloc(bytes).unwrap();
        let logits = alloc(8);
        let target = alloc(16);
        target.copy_from_host(&[0; 16]).unwrap();
        let probs = alloc(8);
        let workspace = alloc(8);
        let result = alloc(8);
        let read = || {
            gpu.compute.synchronize().unwrap();
            let mut bytes = [0; 8];
            result.copy_to_host(&mut bytes).unwrap();
            (u32::from_le_bytes(bytes[..4].try_into().unwrap()),
             u32::from_le_bytes(bytes[4..].try_into().unwrap()))
        };

        // q=(0.8, 0.2), p=(0.5, 0.5). Dropping only the less likely
        // draw and switching to p would make token zero occur 60% of the time.
        let run = |counter| {
            gpu.sample_draft_with_peak(
                logits.ptr(), probs.ptr(), 2, 1.0, 0.95, 42 ^ DRAFT_TAG, counter, result.ptr(),
            ).unwrap();
            let (draft, bits) = read();
            let peak = f32::from_bits(bits);
            assert!((peak - 0.8).abs() < 1e-5);
            assert_eq!(stochastic_draft_gate(peak, 8 * GIB), (true, false));
            gpu.spec_verify(target.ptr(), probs.ptr(), draft, 0, 0, 1, 2, 2, 0, 1.0, 0.95,
                            42, counter, workspace.ptr(), result.ptr()).unwrap();
            let (accepted, correction) = read();
            (draft, if accepted == 1 { draft } else { correction })
        };
        assert_eq!(stochastic_draft_gate(0.5, 8 * GIB), (false, false));
        assert_eq!(stochastic_draft_gate(1.0, 8 * GIB), (true, true));
        let mut weights = [0; 8];
        weights[..4].copy_from_slice(&4.0f32.ln().to_le_bytes());
        logits.copy_from_host(&weights).unwrap();
        let draws: Vec<_> = (1..=2048).map(run).collect();
        assert!(draws.iter().take(16).copied().eq((1..=16).map(run)));
        let draft_zeros = draws.iter().filter(|d| d.0 == 0).count();
        let output_zeros = draws.iter().filter(|d| d.1 == 0).count();
        assert!((1540..1740).contains(&draft_zeros), "{draft_zeros}");
        assert!((924..1124).contains(&output_zeros), "{output_zeros}");
    }

    #[test]
    fn indexed_head_matches_noncontiguous_full_rows() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new().unwrap();
        let upload = |data: &[u8]| {
            let buf = cuda::DeviceBuf::alloc(data.len()).unwrap();
            buf.copy_from_host(data).unwrap();
            buf
        };
        let w = upload(&(0..17 * DIM).map(|i| ((i * 13) % 251) as u8).collect::<Vec<_>>());
        let scales = upload(&(1..=17).flat_map(|i| (i as f32).to_le_bytes()).collect::<Vec<_>>());
        let x = upload(&[0u8, 0x3f].repeat(DIM));
        let ids = [0u32, 3, 4, 6, 9, 10, 12, 13, 16];
        let map = upload(&ids.map(u32::to_le_bytes).concat());
        let full = cuda::DeviceBuf::alloc(17 * 4).unwrap();
        let short = cuda::DeviceBuf::alloc(ids.len() * 4).unwrap();
        gpu.int8_linear(w.ptr(), scales.ptr(), x.ptr(), full.ptr(), 1, 17, DIM, true).unwrap();
        gpu.indexed_head(w.ptr(), scales.ptr(), x.ptr(), short.ptr(), ids.len(), map.ptr()).unwrap();
        gpu.compute.synchronize().unwrap();
        let mut expected = [0; 17 * 4];
        let mut actual = [0; 9 * 4];
        full.copy_to_host(&mut expected).unwrap();
        short.copy_to_host(&mut actual).unwrap();
        for (value, id) in actual.chunks_exact(4).zip(ids) {
            let offset = id as usize * 4;
            assert_eq!(value, &expected[offset..offset + 4]);
        }
    }

    #[test]
    fn shortlisted_mtp_preserves_target_inside_and_outside_support() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new().unwrap();
        let alloc = |bytes| cuda::DeviceBuf::alloc(bytes).unwrap();
        // The first proposal is certain. The second uses compact row one,
        // q=(0, .8, 0, .2), against a uniform four-token target.
        let target = alloc(48);
        let mut rows = [0u8; 48];
        rows[4..8].copy_from_slice(&100f32.to_le_bytes());
        target.copy_from_host(&rows).unwrap();
        let reverse = alloc(16);
        reverse.copy_from_host(&[-1i32, 0, -1, 1].map(i32::to_le_bytes).concat()).unwrap();
        let logits = alloc(8);
        logits.copy_from_host(&[4f32.ln(), 0.].map(f32::to_le_bytes).concat()).unwrap();
        let probs = alloc(16);
        probs.copy_from_host(&[1f32, 0., 0., 0.].map(f32::to_le_bytes).concat()).unwrap();
        let workspace = alloc(16);
        let result = alloc(8);
        let read = || {
            gpu.compute.synchronize().unwrap();
            let mut bytes = [0; 8];
            result.copy_to_host(&mut bytes).unwrap();
            (u32::from_le_bytes(bytes[..4].try_into().unwrap()),
             u32::from_le_bytes(bytes[4..].try_into().unwrap()))
        };
        let mut counts = [0; 4];
        for counter in 1..=2048 {
            gpu.sample_draft_with_peak(logits.ptr(), probs.ptr() + 8, 2, 1., 1.,
                42 ^ DRAFT_TAG, counter, result.ptr()).unwrap();
            let draft = [1, 3][read().0 as usize];
            gpu.spec_verify(target.ptr(), probs.ptr(), 1, draft, 0, 2, 4, 2, reverse.ptr(),
                1., 1., 42, counter, workspace.ptr(), result.ptr()).unwrap();
            let (accepted, correction) = read();
            assert!(accepted == 1 || accepted == 2);
            let token = if accepted == 2 { draft } else { correction };
            counts[token as usize] += 1;
        }
        for count in counts {
            assert!((425..600).contains(&count), "{counts:?}");
        }
    }

    #[test]
    fn stochastic_mtp_rollback_plan_r0_to_r3() {
        let drafts = [101u32, 202, 303];
        for r in 0..=3usize {
            let (next_pos, catch) = spec_rollback_plan(500, r, &drafts, 999);
            assert_eq!(next_pos, 500 + r + 1);
            assert_eq!(catch.len(), r + 1);
            assert_eq!(&catch[..r], &drafts[..r]);
            assert_eq!(*catch.last().unwrap(), 999);
        }
    }

    #[test]
    fn moe_scatter_add_slots_kernel_matches_cpu() {
        let gpu = Gpu::new().expect("gpu");
        let num_slots = 37usize;
        let tokens = 5usize;
        let dim = 768usize;
        let z: Vec<f32> = (0..num_slots * dim)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let tok_ids: Vec<i32> = (0..num_slots)
            .map(|s| ((s * 7 + s / 3) % tokens) as i32)
            .collect();
        let init: Vec<f32> = (0..tokens * dim)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01)
            .collect();
        let zd = cuda::DeviceBuf::alloc(z.len() * 4).unwrap();
        zd.copy_from_host(unsafe {
            std::slice::from_raw_parts(z.as_ptr().cast::<u8>(), z.len() * 4)
        })
        .unwrap();
        let td = cuda::DeviceBuf::alloc(tok_ids.len() * 4).unwrap();
        td.copy_from_host(unsafe {
            std::slice::from_raw_parts(tok_ids.as_ptr().cast::<u8>(), tok_ids.len() * 4)
        })
        .unwrap();
        let acc = cuda::DeviceBuf::alloc(init.len() * 4).unwrap();
        acc.copy_from_host(unsafe {
            std::slice::from_raw_parts(init.as_ptr().cast::<u8>(), init.len() * 4)
        })
        .unwrap();
        gpu.scatter_add_slots(zd.ptr() as u64, td.ptr() as u64, num_slots, acc.ptr() as u64, dim)
            .unwrap();
        gpu.compute.synchronize().unwrap();
        let mut got_bytes = vec![0u8; init.len() * 4];
        acc.copy_to_host(&mut got_bytes).unwrap();
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut expected = init.clone();
        for s in 0..num_slots {
            let t = tok_ids[s] as usize;
            for j in 0..dim {
                expected[t * dim + j] += z[s * dim + j];
            }
        }
        let mut max_err = 0f32;
        for i in 0..expected.len() {
            max_err = max_err.max((got[i] - expected[i]).abs());
        }
        assert!(max_err < 2e-5, "scatter-add max abs error {max_err}");
    }

    #[test]
    fn l2_discard_preserves_partial_lines_and_allows_reuse() {
        let gpu = Gpu::new().unwrap();
        let module = cuda::Module::load_data(include_bytes!(concat!(env!("OUT_DIR"), "/engine_ops.cubin"))).unwrap();
        let discard = module.function("l2_discard_kernel").unwrap();
        let mut data = vec![0x5au8; 131 * 128];
        let buf = cuda::DeviceBuf::alloc(data.len()).unwrap();
        buf.copy_from_host(&data).unwrap();

        // The last launch spans more full lines than threads, with a partial
        // line at either end. Do not read any discarded bytes before reuse.
        for (offset, bytes) in [(0, 0), (0, 127), (1, 127), (128, 128), (1, data.len() - 2)] {
            let mut args = [buf.ptr() + offset, bytes as u64];
            let mut params = args.each_mut().map(|x| std::ptr::from_mut(x).cast());
            discard.launch((2, 1, 1), (32, 1, 1), 0, Some(&gpu.compute), &mut params).unwrap();
        }
        gpu.zero_f32(buf.ptr() + 128, (data.len() - 256) / 4).unwrap();
        gpu.compute.synchronize().unwrap();
        let mut got = vec![0; data.len()];
        buf.copy_to_host(&mut got).unwrap();
        data[128..130 * 128].fill(0);
        assert_eq!(got, data);
    }

    fn upload<T: Copy>(data: &[T]) -> EResult<cuda::DeviceBuf> {
        let bytes = std::mem::size_of_val(data);
        let d = cuda::DeviceBuf::alloc(bytes)?;
        d.copy_from_host(unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), bytes) })?;
        Ok(d)
    }

    #[test]
    fn bulk_router_matches_single_warps_in_mapped_memory() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let m = 79;
        let logits = upload(&(0..m * 512).map(|i| {
            if i / 512 == 0 { -1000. } else { (i % 37) as f32 * 0.25 - 6.5 }
        }).collect::<Vec<_>>())?;
        let bias = upload(&(0..512).map(|i| -((i % 7) as f32) / 8.).collect::<Vec<_>>())?;
        let masks = upload(&[0x3faaa555u32; 16])?;
        let run = |bulk: bool| -> EResult<(Vec<u8>, Vec<u8>)> {
            let out = cuda::PinnedBuf::alloc(m * 80)?;
            let ptr = out.device_mapped_ptr().unwrap().ptr;
            let counts = upload(&[0u32; 512])?;
            let batch = if bulk { m } else { 1 };
            for row in (0..m).step_by(batch) {
                let ids = ptr + (row * 40) as u64;
                gpu.router_select_from_logits(
                    logits.ptr() + (row * 512 * 4) as u64, bias.ptr(), masks.ptr(),
                    ids, ids + (m * 40) as u64, counts.ptr(), batch, 0, 3.16,
                )?;
            }
            gpu.compute.synchronize()?;
            let mut hits = vec![0; counts.len()];
            counts.copy_to_host(&mut hits)?;
            Ok((out.as_slice().to_vec(), hits))
        };
        assert!(run(true)? == run(false)?);
        Ok(())
    }

    #[test]
    fn bulk_mqa_matches_causal_waves_bitwise() -> EResult<()> {
        use nemochonk_model::codebooks::{f32_to_bf16_bits, f32_to_f16_bits};
        use crate::scratch::{DSA_BATCH, MQA_BATCH};
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let m = MQA_BATCH;
        let scratch = Scratch::alloc(512, 4096, 1)?;
        let lay = scratch.layout;
        assert_eq!(scratch.mqa_batch(), m);
        assert!(m * 16 * 12 * 260 * 4 <= lay.indexer_bytes);
        let q = upload(&(0..m * 4096).map(|j| {
            f32_to_bf16_bits(((j * 811 % 997) as f32 - 498.) / 450.)
        }).collect::<Vec<_>>())?;
        let kv = upload(&(0..4096 * 128 * 2).map(|j| ((j * 31 + j / 7) % 256) as u8).collect::<Vec<_>>())?;
        let scales = upload(&(0..4096 * 16 * 2).map(|j| {
            f32_to_f16_bits(0.1 + (j % 19) as f32 * 0.01)
        }).collect::<Vec<_>>())?;
        let (kq, vq) = (kv.ptr(), kv.ptr() + 4096 * 128);
        let (ks, vs) = (scales.ptr(), scales.ptr() + 4096 * 16 * 2);
        let partials = scratch.p(lay.dense_h);
        let out = scratch.p(lay.dsa_attn);
        for pos in [0, 2019, 2048, 4000] {
            let ids = upload(&(0..m * 2048).map(|i| {
                let t = pos + i / 2048;
                if t < 2048 { -1 } else { (t - i % 2048 * t / 2048) as i32 }
            }).collect::<Vec<_>>())?;
            let run = |bulk: bool| -> EResult<Vec<u8>> {
                if bulk && pos >= 2048 {
                    gpu.dsa_mqa_top2048(q.ptr(), kq, ks, vq, vs, ids.ptr(), m, out, partials, false)?;
                } else {
                    let n = if bulk { m } else { DSA_BATCH };
                    for i in (0..m).step_by(n) {
                        let off = (i * 4096 * 2) as u64;
                        gpu.dsa_mqa_attn_nvfp4_batched(
                            q.ptr() + off, kq, ks, vq, vs, ids.ptr() + off,
                            pos + i, n, 12, out + off, partials,
                        )?;
                    }
                }
                let mut bytes = vec![0; m * 4096 * 2];
                gpu.d2h(&mut bytes, out, &gpu.compute)?;
                gpu.compute.synchronize()?;
                Ok(bytes)
            };
            let reference = run(false)?;
            assert!(reference.iter().any(|&v| v != 0));
            gpu.zero_f32(out, reference.len() / 4)?;
            assert!(run(true)? == reference, "position={pos}");
        }
        Ok(())
    }

    #[test]
    fn rotate_pack_w1_matches_fp32_rotation_and_quantization() -> EResult<()> {
        use nemochonk_model::codebooks::f32_to_bf16_bits;
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let rows = 131;
        let x = upload(&(0..rows * 768).map(|i| {
            if i < 256 { 0 } else { f32_to_bf16_bits(((i * 371 % 503) as f32 - 251.) / 256.) }
        }).collect::<Vec<_>>())?;
        let rot = cuda::DeviceBuf::alloc(rows * 768 * 4)?;
        // Initialize the 8 padding bytes at the end of each PackedW1.
        let a = upload(&vec![0u8; rows * 1568])?;
        let b = upload(&vec![0u8; rows * 1568])?;
        gpu.fwht_256_vec(x.ptr(), rot.ptr(), rows, 768)?;
        gpu.pack_w1(rot.ptr(), a.ptr(), rows)?;
        gpu.rotate_pack_w1(x.ptr(), b.ptr(), rows)?;
        gpu.compute.synchronize()?;
        let mut reference = vec![0; a.len()];
        let mut got = vec![0; b.len()];
        a.copy_to_host(&mut reference)?;
        b.copy_to_host(&mut got)?;
        assert!(reference.iter().any(|&v| v != 0));
        assert!(got == reference);
        Ok(())
    }

    #[test]
    fn ffn_relu2_matches_separate_bf16_rounding() -> EResult<()> {
        use crate::weights::Int8Linear;
        use nemochonk_model::codebooks::f32_to_bf16_bits;

        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let x = upload(&(0..128 * DIM).map(|i| {
            f32_to_bf16_bits(((i * 1337 + i / 37) % 509) as f32 / 119. - 2.)
        }).collect::<Vec<_>>())?;
        let q = cuda::DeviceBuf::alloc(128 * DIM)?;
        let scale = cuda::DeviceBuf::alloc(DIM * 4)?;
        gpu.quantize_bf16_to_int8_g128(x.ptr(), q.ptr(), scale.ptr(), 128, DIM)?;
        for n in [4096, 12288] {
            let weights = upload(&(0..n * DIM).map(|i| ((i * 101 ^ (i >> 9)) >> 3) as i8).collect::<Vec<_>>())?;
            let sw = upload(&(0..n).map(|i| match i % 11 {
                0 => 0., 1 => 0.5, 2 => 1e-8,
                _ => (i % 239 + 1) as f32 / 65536.,
            }).collect::<Vec<_>>())?;
            let w = Int8Linear { w: weights.ptr(), scale: sw.ptr(), n, k: DIM };
            for (m, verify) in [(1, false), (2, false), (3, false),
                                (1, true), (2, true), (3, true), (4, true), (128, false)] {
                let expected = cuda::DeviceBuf::alloc(m * n * 2)?;
                let actual = cuda::DeviceBuf::alloc(expected.len())?;
                if m > 4 {
                    gpu.int8_gemm_imma_g128(w.w, w.scale, q.ptr(), scale.ptr(), expected.ptr(), m, n, DIM, false)?;
                    gpu.ffn_imma(w, q.ptr(), scale.ptr(), actual.ptr(), m)?;
                } else {
                    if verify {
                        gpu.verify_linear(w.w, w.scale, x.ptr(), expected.ptr(), m, n)?;
                    } else {
                        gpu.int8_linear(w.w, w.scale, x.ptr(), expected.ptr(), m, n, DIM, false)?;
                    }
                    gpu.ffn_decode(w, x.ptr(), actual.ptr(), m, verify)?;
                }
                gpu.clamped_relu2_inplace(expected.ptr(), m * n)?;
                gpu.compute.synchronize()?;
                let mut a = vec![0; expected.len()];
                let mut b = vec![0; actual.len()];
                expected.copy_to_host(&mut a)?;
                actual.copy_to_host(&mut b)?;
                assert!(a.iter().any(|&v| v != 0));
                let first = a.iter().zip(&b).position(|(a, b)| a != b);
                assert_eq!(first, None, "first differing byte: M={m}, N={n}, split_k={verify}");
            }
        }
        Ok(())
    }

    #[test]
    fn moe_routed_and_mtp_match_ranked_multi_bits() -> EResult<()> {
        use crate::ops::{DecodeRoutes, DECODE_ROWS};
        use crate::scratch::{HIDDEN, LATENT, TOPK};
        use nemochonk_model::codebooks::{f32_to_bf16_bits, f32_to_f16_bits};
        use nemochonk_model::safetensors::Checkpoint;

        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let ckpt = Checkpoint::open(nemochonk_model::DEFAULT_CHECKPOINT_DIR)?;
        let inputs: Vec<_> = (0..DECODE_ROWS * LATENT)
            .map(|i| f32_to_bf16_bits(((31 * i % 151) as f32 - 75.) / 128.))
            .collect();
        let z = upload(&inputs)?;
        let rotated = cuda::DeviceBuf::alloc(inputs.len() * 4)?;
        gpu.fwht_256_vec(z.ptr(), rotated.ptr(), DECODE_ROWS, LATENT)?;

        for (prefix, mx, mtp) in [
            ("layers.5.experts", false, false),
            ("layers.23.experts", true, false),
            ("mtp_layers.0.experts", false, true),
        ] {
            // Repack 11 real experts in one contiguous table. Each token
            // selects ten different records, with repeats across tokens.
            let parts = ["w1.weight", "w1.scale", "w2.weight", "w2.scale"]
                .map(|name| ckpt.tensor(&format!("{prefix}.{name}")).unwrap().data);
            let sizes = parts.map(|p| p.len() / 512);
            let wo = sizes[0] + sizes[1];
            let so = wo + sizes[2];
            let stride = so + sizes[3];
            if mtp {
                assert_eq!(stride, MTP_RECORD_SIZE);
            }
            let mut records = Vec::with_capacity(stride * 11);
            for expert in 0..11 {
                for (part, len) in parts.iter().zip(sizes) {
                    records.extend_from_slice(&part[expert * len..(expert + 1) * len]);
                }
            }
            let base = upload(&records)?;
            for rows in [1, 4, DECODE_ROWS] {
                let n = rows * TOPK;
                let ids: Vec<_> = (0..n).map(|i| ((i * 3 + i / TOPK * 2) % 11) as i32).collect();
                let weights: Vec<_> = (0..n).map(|i| (1 + (7 * i) % 19) as f32 / 64.).collect();
                let mut routes = DecodeRoutes::new(&weights);
                let h = cuda::DeviceBuf::alloc(n * HIDDEN * 4)?;
                let mut h_ptrs = Vec::with_capacity(n);
                for (i, &id) in ids.iter().enumerate() {
                    routes.records[i] = base.ptr() + (id as usize * stride) as u64;
                    routes.order[i] = ((i * 3 + 1) % n) as u8;
                    h_ptrs.push(h.ptr() + (i * HIDDEN * 4) as u64);
                }
                let rec = upload(&routes.records[..n])?;
                let hp = upload(&h_ptrs)?;
                let w = upload(&weights)?;
                let reference = cuda::DeviceBuf::alloc(rows * LATENT * 4)?;
                let actual = cuda::DeviceBuf::alloc(reference.len())?;
                let packed = cuda::DeviceBuf::alloc(n * HIDDEN * 2)?;
                let x = if mx { z.ptr() } else { rotated.ptr() };
                if mtp {
                    gpu.w1_absvq8d256_multi(x, rec.ptr(), h.ptr(), rows, TOPK)?;
                } else if mx {
                    gpu.w1_mxfp4_multi(x, rec.ptr(), h.ptr(), rows, TOPK)?;
                } else {
                    gpu.w1_absvq4d_multi(x, rec.ptr(), h.ptr(), rows, TOPK)?;
                }
                for t in 0..rows {
                    let off = (t * TOPK) as u64;
                    gpu.w2_absvq8d16_multi(
                        hp.ptr() + off * 8, rec.ptr() + off * 8, w.ptr() + off * 4,
                        TOPK, wo, so, reference.ptr() + (t * LATENT * 4) as u64, false,
                    )?;
                }
                if mtp {
                    let ids = upload(&ids)?;
                    let addrs = cuda::DeviceBuf::alloc(n * 8)?;
                    gpu.mtp_experts(
                        x, ids.ptr(), w.ptr(), base.ptr(), addrs.ptr(), packed.ptr(), actual.ptr(), rows,
                    )?;
                    gpu.compute.synchronize()?;
                } else {
                    // Ragged hot, RAM and NVMe splits cross token boundaries.
                    for range in [0..3, 3..n - 2, n - 2..n] {
                        gpu.routed_w1(&routes, mx, x, packed.ptr(), range)?;
                    }
                    gpu.routed_w2(&routes, packed.ptr(), wo, so, actual.ptr(), rows)?;
                    gpu.compute.synchronize()?;
                }
                let mut full = vec![0; h.len()];
                let mut half = vec![0; packed.len()];
                h.copy_to_host(&mut full)?;
                packed.copy_to_host(&mut half)?;
                for (a, b) in full.chunks_exact(4).zip(half.chunks_exact(2)) {
                    let expected = f32_to_f16_bits(f32::from_le_bytes(a.try_into()?));
                    assert_eq!(b, expected.to_le_bytes(), "{prefix} M={rows} W1");
                }
                let mut before = vec![0; reference.len()];
                let mut after = vec![0; actual.len()];
                reference.copy_to_host(&mut before)?;
                actual.copy_to_host(&mut after)?;
                assert!(before.iter().any(|&v| v != 0));
                assert!(before == after, "{prefix} M={rows} W2 rank order");
            }
        }
        Ok(())
    }

    #[test]
    fn packed_w1_matches_inline_quantization_bitwise() -> EResult<()> {
        use crate::scratch::{HIDDEN, LATENT};
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let lengths = [1i32, 8, 9, 16, 17, 32, 65, 256];
        let mut n = 0;
        let offsets = lengths.map(|len| { let off = n; n += len; off });
        let slots = upload(&(0..n).rev().collect::<Vec<_>>())?;
        let rows = 67;
        let ids = upload(&(0..n).map(|i| (i * 17) % rows).collect::<Vec<_>>())?;
        let x: Vec<f32> = (0..rows as usize * LATENT).map(|i| {
            if i < 256 { 0.0 } else { (i.wrapping_mul(371) % 503) as f32 / 256.0 - 1.0 }
        }).collect();
        let x = upload(&x)?;
        let scale_off = HIDDEN * 3 * 96;
        let mut record = vec![0u8; scale_off + HIDDEN * 3 * 2];
        for (i, b) in record[..scale_off].iter_mut().enumerate() {
            *b = (i * 67 + i / 13) as u8;
        }
        for scale in record[scale_off..].chunks_exact_mut(2) {
            scale.copy_from_slice(&0x2400u16.to_le_bytes());
        }
        let rec = upload(&record)?;
        let records = upload(&lengths.map(|_| rec.ptr()))?;
        let offsets = upload(&offsets)?;
        let lens = upload(&lengths)?;
        let batch = ops::MoeBatch {
            rec_ptrs: records.ptr(), group_offs: offsets.ptr(), group_lens: lens.ptr(),
            slot_ids: slots.ptr(), num_groups: lengths.len(),
        };
        let packed = cuda::DeviceBuf::alloc(x.len())?;
        let reference = cuda::DeviceBuf::alloc(n as usize * HIDDEN * 2)?;
        let actual = cuda::DeviceBuf::alloc(reference.len())?;
        gpu.w1_batched_absvq4d_bf16(x.ptr(), ids.ptr(), &batch, scale_off as u64, reference.ptr())?;
        gpu.pack_w1(x.ptr(), packed.ptr(), rows as usize)?;
        gpu.w1_packed(packed.ptr(), ids.ptr(), &batch, scale_off as u64, actual.ptr())?;
        gpu.compute.synchronize()?;
        let mut a = vec![0; reference.len()];
        let mut b = vec![0; actual.len()];
        reference.copy_to_host(&mut a)?;
        actual.copy_to_host(&mut b)?;
        assert!(a.iter().any(|&v| v != 0));
        assert!(a == b, "packed W1 changed BF16 results");
        Ok(())
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut aa, mut ab, mut bb) = (0., 0., 0.);
        for (&a, &b) in a.iter().zip(b) {
            assert!(a.is_finite() && b.is_finite());
            let (x, y) = (a as f64, b as f64);
            aa += x * x;
            ab += x * y;
            bb += y * y;
        }
        ab / (aa * bb).sqrt()
    }

    fn download(gpu: &Gpu, buf: &cuda::DeviceBuf) -> EResult<Vec<u8>> {
        gpu.compute.synchronize()?;
        let mut bytes = vec![0; buf.len()];
        buf.copy_to_host(&mut bytes)?;
        Ok(bytes)
    }

    fn fixture_bf16(n: usize) -> EResult<cuda::DeviceBuf> {
        use nemochonk_model::codebooks::f32_to_bf16_bits;
        upload(
            &(0..n)
                .map(|i| {
                    let x = ((i * 811 ^ i / 3) % 997) as f32 / 512. - 0.9;
                    f32_to_bf16_bits(x)
                })
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn prefill_s8_moe_matches_bf16_and_is_order_independent() -> EResult<()> {
        use crate::scratch::{HIDDEN, LATENT};
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let alloc = cuda::DeviceBuf::alloc;
        let lengths = [0i32, 1, 9, 17, 33, 129];
        let mut n = 0;
        let offsets = lengths.map(|len| {
            let off = n;
            n += len;
            off
        });
        let offsets = upload(&offsets)?;
        let lens = upload(&lengths)?;
        let slots = upload(&(0..n).rev().collect::<Vec<_>>())?;
        let n = n as usize;
        let ids = upload(&(0..n).map(|i| (i * 7 % 23) as i32).collect::<Vec<_>>())?;
        let weights = upload(&(0..n).map(|i| 0.3 + (i % 9) as f32 * 0.025).collect::<Vec<_>>())?;
        let x = fixture_bf16(23 * LATENT)?;
        let packed = alloc(23 * 1568)?;
        let a8 = alloc(23 * 780)?;
        gpu.rotate_pack_w1(x.ptr(), packed.ptr(), 23)?;
        gpu.rotate_pack_w1_a8(x.ptr(), a8.ptr(), 23)?;
        let reference = alloc(n * HIDDEN * 2)?;
        let h8 = alloc(n * 4160)?;
        let count = 23 * LATENT;
        let z = alloc(count * 8)?;
        let read = || -> EResult<Vec<f32>> {
            Ok(download(&gpu, &z)?
                .chunks_exact(8)
                .map(|v| i64::from_le_bytes(v.try_into().unwrap()) as f32 / 16777216.)
                .collect())
        };
        for mx in [false, true] {
            let so = HIDDEN * if mx { 384 } else { 288 };
            let wo = so + HIDDEN * if mx { 24 } else { 6 };
            let ws = wo + LATENT * 16 * 48;
            let mut seed = 117u32;
            let mut data = (0..ws + LATENT * 16 * 2)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect::<Vec<_>>();
            if mx {
                data[so..wo].fill(120); // E8M0, 2^-7
            } else {
                for s in data[so..wo].chunks_exact_mut(2) {
                    s.copy_from_slice(&0x2000u16.to_le_bytes());
                }
            }
            for s in data[ws..].chunks_exact_mut(2) {
                s.copy_from_slice(&0x2000u16.to_le_bytes());
            }
            let record = upload(&data)?;
            let ptrs = upload(&lengths.map(|_| record.ptr()))?;
            let batch = ops::MoeBatch {
                rec_ptrs: ptrs.ptr(),
                group_offs: offsets.ptr(),
                group_lens: lens.ptr(),
                slot_ids: slots.ptr(),
                num_groups: lengths.len(),
            };
            let (so, wo, ws) = (so as u64, wo as u64, ws as u64);
            if mx {
                gpu.w1_batched_mxfp4_bf16(x.ptr(), ids.ptr(), &batch, so, reference.ptr())?;
            } else {
                gpu.w1_packed(packed.ptr(), ids.ptr(), &batch, so, reference.ptr())?;
            }
            gpu.zero_i64(z.ptr(), count)?;
            gpu.w2_batched_absvq8d16_q39_bf16(
                reference.ptr(),
                weights.ptr(),
                &batch,
                wo,
                ws,
                ids.ptr(),
                z.ptr(),
            )?;
            let expected = read()?;
            let input = if mx { x.ptr() } else { a8.ptr() };
            gpu.w1_s8(mx, input, ids.ptr(), &batch, so, h8.ptr())?;
            gpu.zero_i64(z.ptr(), count)?;
            gpu.w2_s8(h8.ptr(), weights.ptr(), &batch, wo, ws, ids.ptr(), z.ptr())?;
            let actual = download(&gpu, &z)?;
            let cos = cosine(&expected, &read()?);
            assert!(cos > 0.998, "S8 mx={mx} cosine={cos}");
            // Reorder groups without changing the slot or token mapping.
            let mut lens_rev = lengths;
            lens_rev.reverse();
            let mut start = n as i32;
            let reverse = upload(&lens_rev.map(|len| {
                start -= len;
                start
            }))?;
            let lens_rev = upload(&lens_rev)?;
            let batch = ops::MoeBatch { group_offs: reverse.ptr(), group_lens: lens_rev.ptr(), ..batch };
            gpu.zero_i64(z.ptr(), count)?;
            gpu.w2_s8(h8.ptr(), weights.ptr(), &batch, wo, ws, ids.ptr(), z.ptr())?;
            assert!(actual == download(&gpu, &z)?, "order-dependent Q39.24 result");
        }
        Ok(())
    }

    #[test]
    fn prefill_imma_row_qkv_matches_separate_projections() -> EResult<()> {
        use nemochonk_model::codebooks::bf16_to_f32;
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let alloc = cuda::DeviceBuf::alloc;
        let m = 128;
        let widths = [256, 128, 128];
        let n = widths.iter().sum::<usize>();
        let x = fixture_bf16(m * DIM)?;
        let w = upload(&(0..n * DIM).map(|i| (i ^ i / 7 ^ i / 127) as i8).collect::<Vec<_>>())?;
        let sw = upload(&(0..n).map(|i| 0.0001f32 * (i % 7 + 1) as f32).collect::<Vec<_>>())?;
        let q = alloc(m * DIM)?;
        let s = alloc(m * (DIM / 128) * 4)?;
        let a = alloc(m * n * 2)?;
        let b = alloc(m * n * 2)?;
        let mat = weights::Int8Linear { w: w.ptr(), scale: sw.ptr(), n, k: DIM };
        let read = |buf| -> EResult<Vec<_>> {
            Ok(download(&gpu, buf)?
                .chunks_exact(2)
                .map(|v| bf16_to_f32(u16::from_le_bytes(v.try_into().unwrap())))
                .collect())
        };
        gpu.quantize_row(x.ptr(), q.ptr(), s.ptr(), m, DIM)?;
        gpu.int8_linear(mat.w, mat.scale, x.ptr(), a.ptr(), m, n, DIM, false)?;
        for relu in [false, true] {
            if relu {
                gpu.clamped_relu2_inplace(a.ptr(), m * n)?;
            }
            gpu.row_gemm(mat, q.ptr(), s.ptr(), b.ptr(), m, relu)?;
            let c = cosine(&read(&a)?, &read(&b)?);
            assert!(c > 0.999, "row relu={relu} cosine={c}");
        }
        for row in [true, false] {
            if !row {
                gpu.quantize_bf16_to_int8_g128(x.ptr(), q.ptr(), s.ptr(), m, DIM)?;
            }
            let mut first = 0usize;
            let p = widths.map(|n| {
                let w = weights::Int8Linear {
                    w: mat.w + (first * DIM) as u64,
                    scale: mat.scale + (first * 4) as u64,
                    n,
                    k: DIM,
                };
                let dst = b.ptr() + (first * m * 2) as u64;
                first += n;
                (w, dst)
            });
            for &(w, dst) in &p {
                let out = a.ptr() + (dst - b.ptr());
                if row {
                    gpu.row_gemm(w, q.ptr(), s.ptr(), out, m, false)?;
                } else {
                    gpu.int8_gemm_imma_g128(w.w, w.scale, q.ptr(), s.ptr(), out, m, w.n, DIM, false)?;
                }
            }
            gpu.qkv_imma(&p, q.ptr(), s.ptr(), m, row)?;
            assert!(download(&gpu, &a)? == download(&gpu, &b)?, "Q/K/V subviews row={row}");
        }
        Ok(())
    }

    #[test]
    fn prefill_qmma_scores_preserve_causal_mask() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let rows = 33;
        let query = fixture_bf16(rows * 512)?;
        let w = fixture_bf16(rows * 4)?;
        let tmp = cuda::DeviceBuf::alloc(rows * 528)?;
        for keys in [128, 133] {
            let mut bytes = vec![0u8; keys * 132];
            for (i, row) in bytes.chunks_exact_mut(132).enumerate() {
                for (j, x) in row[..128].iter_mut().enumerate() {
                    *x = ((i * 37 + j * 23) % 96) as u8;
                }
                row[128..].copy_from_slice(&0.5f32.to_le_bytes());
            }
            let cache = upload(&bytes)?;
            let a = cuda::DeviceBuf::alloc(keys * rows * 4)?;
            let b = cuda::DeviceBuf::alloc(a.len())?;
            let base = keys - rows;
            gpu.dsa_indexer_scores_batched(
                query.ptr(),
                w.ptr(),
                cache.ptr(),
                keys,
                base,
                rows,
                keys,
                a.ptr(),
            )?;
            gpu.indexer_qmma(
                query.ptr(),
                w.ptr(),
                cache.ptr(),
                keys,
                base,
                rows,
                keys,
                b.ptr(),
                tmp.ptr(),
            )?;
            let valid = |buf| -> EResult<Vec<f32>> {
                let mut dots = Vec::new();
                for (i, row) in download(&gpu, buf)?.chunks_exact(keys * 4).enumerate() {
                    for (j, b) in row.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes(b.try_into().unwrap());
                        if j < base + i {
                            dots.push(v);
                        } else {
                            assert_eq!(v, if j == base + i { f32::MAX } else { -f32::MAX });
                        }
                    }
                }
                Ok(dots)
            };
            let c = cosine(&valid(&a)?, &valid(&b)?);
            assert!(c > 0.99, "indexer cosine={c}");
        }
        Ok(())
    }

    #[test]
    fn prefill_wy_pair_matches_separate_tiles() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let m = 49;
        let q = fixture_bf16(m * 3072)?;
        let k = fixture_bf16(m * 9216)?;
        let v = fixture_bf16(m * 4608)?;
        let gate = fixture_bf16(m * 1536)?;
        let gains =
            upload(&(0..m * 72).map(|i| ((i * 137) % 101) as f32 * 0.01 - 0.7).collect::<Vec<_>>())?;
        let params = fixture_bf16(1536)?;
        let run = |parts: &[usize]| -> EResult<_> {
            let state = upload(&vec![0.125f32; state::S_ELEMS])?;
            let out = cuda::DeviceBuf::alloc(m * 1536 * 2)?;
            let mut first = 0u64;
            for &rows in parts {
                gpu.gdp_delta_h3_gate_norm(
                    q.ptr() + first * 6144,
                    k.ptr() + first * 18432,
                    v.ptr() + first * 9216,
                    gate.ptr() + first * 3072,
                    gains.ptr() + first * 96,
                    gains.ptr() + first * 288,
                    params.ptr(),
                    params.ptr(),
                    params.ptr(),
                    state.ptr(),
                    0,
                    out.ptr() + first * 3072,
                    rows,
                )?;
                first += rows as u64;
            }
            Ok((download(&gpu, &out)?, download(&gpu, &state)?))
        };
        assert!(run(&[m])? == run(&[16, 16, 17])?, "changed WY outputs or recurrent state");
        Ok(())
    }

    #[test]
    fn fused_q39_w2_matches_slots_scatter() -> EResult<()> {
        use crate::scratch::{HIDDEN, LATENT};
        use nemochonk_model::codebooks::f32_to_bf16_bits;
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;

        // All three panel widths, tails, a second grid-stride iteration,
        // repeated tokens across CTAs/groups and two independent reductions.
        let lengths = [0i32, 1, 1, 8, 9, 16, 17, 31, 32, 33, 130];
        let mut n = 0;
        let offsets = lengths.map(|len| { let off = n; n += len; off });
        let n = n as usize;
        let wo = 256;
        let so = wo + LATENT * 16 * 48;
        let mut record = vec![0u8; so + LATENT * 16 * 2];
        for (i, b) in record[wo..so].iter_mut().enumerate() {
            *b = (i * 37 + i / 31) as u8;
        }
        record[wo..wo + 48].fill(0);
        for scale in record[so..].chunks_exact_mut(2) {
            scale.copy_from_slice(&0x2000u16.to_le_bytes()); // 2^-7
        }
        let rec = upload(&record)?;
        let records = upload(&lengths.map(|_| rec.ptr()))?;
        let offsets = upload(&offsets)?;
        let lens = upload(&lengths)?;
        let slots = upload(&(0..n as i32).rev().collect::<Vec<_>>())?;
        let batch = ops::MoeBatch {
            rec_ptrs: records.ptr(), group_offs: offsets.ptr(), group_lens: lens.ptr(),
            slot_ids: slots.ptr(), num_groups: lengths.len(),
        };
        let mut h: Vec<_> = (0..n * HIDDEN)
            .map(|i| f32_to_bf16_bits(((i * 43 % 131) as f32 - 65.0) / 256.0))
            .collect();
        let mut weights: Vec<_> = (0..n).map(|i| (i % 13) as f32 * 0.037 - 0.21).collect();
        let mut tokens: Vec<i32> = (0..n).map(|i| {
            if i % 17 == 0 { -1 } else { 2 + (i % 23) as i32 }
        }).collect();
        // The first two reversed slots isolate +/-13.5 Q units:
        // codebook[0] = 108/64, scale = 2^-7 and input = 2^-14.
        for i in 0..2 {
            let slot = n - 1 - i;
            h[slot * HIDDEN..(slot + 1) * HIDDEN].fill(0);
            h[slot * HIDDEN] = f32_to_bf16_bits(1.0 / 16384.0);
            weights[i] = if i == 0 { 1.0 } else { -1.0 };
            tokens[slot] = i as i32;
        }
        let h = upload(&h)?;
        let w = upload(&weights)?;
        let tok = upload(&tokens)?;
        let z = cuda::DeviceBuf::alloc(n * LATENT * 4)?;
        let count = 25 * LATENT;
        let expected = cuda::DeviceBuf::alloc(count * 8)?;
        let got = cuda::DeviceBuf::alloc(count * 8)?;
        gpu.zero_i64(expected.ptr(), count)?;
        gpu.zero_i64(got.ptr(), count)?;
        gpu.w2_batched_absvq8d16_slots_bf16(
            h.ptr(), w.ptr(), &batch, wo as u64, so as u64, z.ptr(),
        )?;
        for _ in 0..2 {
            gpu.scatter_add_slots_i64(z.ptr(), tok.ptr(), n, expected.ptr(), LATENT)?;
            gpu.w2_batched_absvq8d16_q39_bf16(
                h.ptr(), w.ptr(), &batch, wo as u64, so as u64, tok.ptr(), got.ptr(),
            )?;
        }
        gpu.compute.synchronize()?;
        let mut a = vec![0; count * 8];
        let mut b = vec![0; count * 8];
        expected.copy_to_host(&mut a)?;
        got.copy_to_host(&mut b)?;
        for (i, (x, y)) in a.chunks_exact(8).zip(b.chunks_exact(8)).enumerate() {
            assert_eq!(x, y, "Q39.24 mismatch at token {} col {}", i / LATENT, i % LATENT);
        }
        assert_eq!(&b[..8], &28i64.to_le_bytes());
        assert_eq!(&b[LATENT * 8..][..8], &(-28i64).to_le_bytes());
        Ok(())
    }

    #[test]
    fn moe_scatter_add_slots_i64_kernel_matches_cpu_and_order_invariant() {
        let gpu = Gpu::new().expect("gpu");
        let num_slots = 101usize;
        let tokens = 7usize;
        let dim = 768usize;
        let z: Vec<f32> = (0..num_slots * dim)
            .map(|i| {
                let a = ((i * 37 + 11) % 211) as f32 - 105.0;
                let b = ((i / 17) % 13) as f32 * 0.03125;
                a * 0.0113 + b
            })
            .collect();
        let tok_ids: Vec<i32> = (0..num_slots)
            .map(|s| {
                if s % 23 == 21 {
                    -1
                } else {
                    ((s * 7 + s / 3) % tokens) as i32
                }
            })
            .collect();
        let z_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(z.as_ptr().cast::<u8>(), z.len() * 4)
        };
        let t_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(tok_ids.as_ptr().cast::<u8>(), tok_ids.len() * 4)
        };
        let zd = cuda::DeviceBuf::alloc(z.len() * 4).unwrap();
        zd.copy_from_host(z_bytes).unwrap();
        let td = cuda::DeviceBuf::alloc(tok_ids.len() * 4).unwrap();
        td.copy_from_host(t_bytes).unwrap();
        // CPU reference: exact Q39.24 signed integer sum + scale for F32 view.
        let q: Vec<i64> = z
            .iter()
            .map(|&v| (v * 16777216.0f32).round() as i64)
            .collect();
        let mut expect_i64 = vec![0i64; tokens * dim];
        for s in 0..num_slots {
            let t = tok_ids[s];
            if t < 0 {
                continue;
            }
            let t = t as usize;
            for j in 0..dim {
                expect_i64[t * dim + j] += q[s * dim + j];
            }
        }
        let expect_f32: Vec<f32> = expect_i64
            .iter()
            .map(|&v| (v as f32) * (1.0f32 / 16777216.0f32))
            .collect();

        let run = |order: &[usize]| -> (Vec<u8>, Vec<u8>) {
            let zord: Vec<f32> = order
                .iter()
                .flat_map(|&s| z[s * dim..(s + 1) * dim].iter().copied())
                .collect();
            let tord: Vec<i32> = order.iter().map(|&s| tok_ids[s]).collect();
            let zod = cuda::DeviceBuf::alloc(zord.len() * 4).unwrap();
            let tord_d = cuda::DeviceBuf::alloc(tord.len() * 4).unwrap();
            zod.copy_from_host(unsafe {
                std::slice::from_raw_parts(zord.as_ptr().cast::<u8>(), zord.len() * 4)
            })
            .unwrap();
            tord_d
                .copy_from_host(unsafe {
                    std::slice::from_raw_parts(tord.as_ptr().cast::<u8>(), tord.len() * 4)
                })
                .unwrap();
            let acc_i64 = cuda::DeviceBuf::alloc(tokens * dim * 8).unwrap();
            let out_f32 = cuda::DeviceBuf::alloc(tokens * dim * 4).unwrap();
            gpu.zero_i64(acc_i64.ptr() as u64, tokens * dim).unwrap();
            gpu.scatter_add_slots_i64(
                zod.ptr() as u64,
                tord_d.ptr() as u64,
                num_slots,
                acc_i64.ptr() as u64,
                dim,
            )
            .unwrap();
            gpu.i64_to_f32_scale(
                acc_i64.ptr() as u64,
                out_f32.ptr() as u64,
                tokens * dim,
            )
            .unwrap();
            gpu.compute.synchronize().unwrap();
            let mut raw = vec![0u8; tokens * dim * 8];
            acc_i64.copy_to_host(&mut raw).unwrap();
            let mut out = vec![0u8; tokens * dim * 4];
            out_f32.copy_to_host(&mut out).unwrap();
            (raw, out)
        };
        let forward: Vec<usize> = (0..num_slots).collect();
        let (raw0, out0) = run(&forward);
        let got_i64: Vec<i64> = raw0
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let got_f32: Vec<f32> = out0
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(got_i64, expect_i64, "i64 accumulator mismatch vs CPU");
        let mut max_err = 0f32;
        for i in 0..expect_f32.len() {
            max_err = max_err.max((got_f32[i] - expect_f32[i]).abs());
        }
        assert!(max_err < 1e-6, "i64 scaled F32 max abs error {max_err}");
        // Reversed and permuted slot orders must be BIT-IDENTICAL.
        let reversed: Vec<usize> = (0..num_slots).rev().collect();
        let permuted: Vec<usize> = (0..num_slots).map(|i| (i * 37 + 13) % num_slots).collect();
        for (name, order) in [("reversed", &reversed), ("permuted", &permuted)] {
            let (raw, out) = run(order);
            assert_eq!(raw, raw0, "i64 accumulator not bit-identical under {name} slot order");
            assert_eq!(out, out0, "F32 output not bit-identical under {name} slot order");
        }
    }

    #[test]
    fn graphs_match_eager_verify_snapshots_and_both_mtp_heads() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut eng = Engine::new(EngineConfig {
            ram_gb: 4.0, ctx: 2048, chunk_size: 32, mtp: true, cuda_graphs: true,
            profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tmp/graphs_parity.bin")),
            ..EngineConfig::default()
        })?;
        eng.suppress_profile_save();
        let lay = eng.scratch.layout;
        let read = |e: &Engine, addr, n| -> EResult<Vec<u8>> {
            let mut bytes = vec![0; n];
            e.gpu.d2h(&mut bytes, addr, &e.gpu.compute)?;
            e.gpu.compute.synchronize()?;
            Ok(bytes)
        };
        let tokens = [447, 924, 13401, 815];
        for rows in 1..=4 {
            for greedy in [true, false] {
                let snapshots = rows != 1;
                let mut reference = None;
                for enabled in [false, true] {
                    eng.graphs.enabled = enabled;
                    eng.reset_sequence(false)?;
                    eng.gather_embed(&tokens[..rows], eng.scratch.p(lay.embed))?;
                    eng.run_main_forward(rows, 0, snapshots, LogitsMode::AllRows { greedy }, false, None)?;
                    assert_eq!(eng.graphs.blocks(rows, snapshots, greedy && rows < 4).is_some(), enabled);
                    let logits = read(&eng, eng.scratch.p(lay.logits), rows * VOCAB * 4)?;
                    if snapshots {
                        eng.states.restore_gdp_snapshot(&eng.gpu, rows - 2)?;
                    }
                    let gdp = read(&eng, eng.states.raw_state().ptr(), eng.states.state_len_bytes())?;
                    if let Some((expected, state)) = reference.take() {
                        assert!(logits == expected, "logits M={rows} greedy={greedy}");
                        assert!(gdp == state, "GDP M={rows} greedy={greedy}");
                    } else {
                        reference = Some((logits, gdp));
                    }
                }
            }
        }

        let short = eng.shortlist.as_ref().unwrap().ids.len();
        let h_final = eng.scratch.p(lay.h_final);
        let h_in = eng.scratch.p(lay.mtp_h_in);
        eng.gpu.d2d(h_in, h_final + (DIM * 2) as u64, DIM * 2, &eng.gpu.compute)?;
        for vocab in [short, VOCAB] {
            eng.draft_vocab = vocab;
            for h in [h_final, h_in] {
                for logits_only in [false, true] {
                    let mut reference = None;
                    for enabled in [false, true] {
                        eng.graphs.enabled = enabled;
                        eng.gpu.zero_f32(eng.scratch.p(lay.logits), VOCAB)?;
                        eng.run_mtp_forward(1, 0, &tokens[..1], h, true, logits_only)?;
                        assert_eq!(eng.mtp_argmax_done, enabled && !logits_only);
                        if !eng.mtp_argmax_done {
                            eng.gpu.argmax_margin(eng.scratch.p(lay.logits), vocab, eng.scratch.p(lay.sample_id))?;
                        }
                        let result = (
                            read(&eng, eng.scratch.p(lay.logits), VOCAB * 4)?,
                            read(&eng, eng.scratch.p(lay.mtp_h_out), DIM * 2)?,
                            eng.read_draft()?,
                        );
                        if let Some(expected) = reference.take() {
                            assert!(result == expected, "MTP vocab={vocab} h={h} logits_only={logits_only}");
                        } else {
                            reference = Some(result);
                        }
                    }
                }
            }
        }

        // A server can alternate generation modes without reloading weights.
        // Reusing the wrong split-K graph can change routing on the next turn.
        for (temperature, prompt) in [(0., "Name two planets."), (0.8, "日本の首都は？"), (0., "Three plus five?")] {
            let ids = eng.tokenizer().encode_ordinary(prompt);
            let opts = GenOptions { max_tokens: 8, temperature, seed: 42, ..GenOptions::default() };
            eng.graphs.enabled = false;
            let eager = eng.generate_stream(&ids, &opts, &mut |_| true)?;
            eng.graphs.enabled = true;
            let captured = eng.generate_stream(&ids, &opts, &mut |_| true)?;
            assert!(captured.used_mtp);
            assert_eq!(eager.tokens, captured.tokens, "prompt={prompt}");
        }
        Ok(())
    }

    #[test]
    fn mtp_cache_and_last_row_match_full_batch() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut eng = Engine::new(EngineConfig {
            ram_gb: 4.0, ctx: 4096, mtp: true, imma_prefill: true,
            profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tmp/mtp_parity.bin")),
            ..EngineConfig::default()
        })?;
        let lay = eng.scratch.layout;
        let h = eng.scratch.p(lay.h_final);
        let cp = eng.states.kv_ptr(crate::state::DSA_MTP_LAYER);
        let tokens: Vec<u32> = (0..512).map(|i| 1000 + 31 * i).collect();
        let input: Vec<u8> = (0..512 * DIM).flat_map(|i| {
            let v = ((i * 71 % 193) as f32 - 96.) / 64.;
            ((v.to_bits() >> 16) as u16).to_ne_bytes()
        }).collect();
        eng.gpu.h2d(h, &input, &eng.gpu.compute)?;
        // Populate a real prefix for the first sparse query.
        for pos in (0..2048).step_by(512) {
            eng.run_mtp_forward(512, pos, &tokens, h, false, true)?;
        }
        for (pos, rows) in [(0, 1), (5, 2), (10, 3), (20, 4), (0, 13), (0, 512),
                            (2044, 4), (2045, 4), (2048, 65), (2048, 512)] {
            let mut regions = Vec::new();
            for (base, width) in [(cp.k_q, 128), (cp.k_s, 32), (cp.v_q, 128),
                                  (cp.v_s, 32), (cp.idx, 132)] {
                regions.push((base + (pos * width) as u64, rows * width));
            }
            regions.push((eng.scratch.p(lay.mtp_h_out) + ((rows-1)*DIM*2) as u64, DIM*2));
            regions.push((eng.scratch.p(lay.logits), VOCAB*4));
            let mut reference = Vec::new();
            for (pass, queries) in [rows, 0, 1].into_iter().enumerate() {
                for &(ptr, size) in &regions {
                    eng.gpu.zero_f32(ptr, size / 4)?;
                }
                eng.run_mtp_suffix(rows, pos, &tokens[..rows], h, queries, true)?;
                eng.gpu.compute.synchronize()?;
                for (i, &(ptr, size)) in regions.iter().enumerate() {
                    let mut bytes = vec![0; size];
                    eng.gpu.d2h(&mut bytes, ptr, &eng.gpu.compute)?;
                    eng.gpu.compute.synchronize()?;
                    if pass == 0 {
                        reference.push(bytes);
                    } else if queries == 0 && i >= 5 {
                        assert!(bytes.iter().all(|&b| b == 0));
                    } else {
                        let diff = bytes.iter().zip(&reference[i]).filter(|(a, b)| a != b).count();
                        assert_eq!(diff, 0, "pos={pos} M={rows} queries={queries} region={i}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn layer_major_group_prefill_parity_with_mtp() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
        std::fs::create_dir_all(&dir).ok();
        let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&profile);
        let config = EngineConfig {
            model_dir: PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR),
            ram_gb: 4.0,
            ctx: 4096,
            mtp: true,
            chunk_size: 64,
            profile_path: Some(profile.clone()),
            prefill_group_chunks: 4,
            pld: false,
            ..EngineConfig::default()
        };
        let mut eng = Engine::new(config).expect("engine init");
        let base = eng.tokenizer().encode_ordinary(
            "Explain in 3 concise sentences why PCIe Gen5 helps MoE offloading on a 12 GB GPU.",
        );
        assert!(!base.is_empty());
        let mut prompt = Vec::new();
        while prompt.len() < 200 {
            prompt.extend_from_slice(&base);
        }
        prompt.truncate(200);
        assert_eq!(prompt.len(), 200);
        eng.capture_prefill_logits = true;
        let mut sink = |_: &GeneratedToken| true;
        for mtp_on in [false, true] {
            let opts = GenOptions {
                max_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(mtp_on),
                reasoning_effort: None,
                prefix_breakpoints: Vec::new(),
            };
            eng.config.prefill_group_chunks = 1;
            let g1 = eng.generate_stream(&prompt, &opts, &mut sink).expect("chunk-major");
            let l1 = eng.last_prefill_logits.clone();
            eng.config.prefill_group_chunks = 4;
            let g4 = eng.generate_stream(&prompt, &opts, &mut sink).expect("layer-major");
            let l4 = eng.last_prefill_logits.clone();
            assert_eq!(l1.len(), VOCAB);
            assert_eq!(l4.len(), VOCAB);
            let mut max_diff = 0f32;
            for i in 0..VOCAB {
                max_diff = max_diff.max((l1[i] - l4[i]).abs());
            }
            println!(
                "LAYER_MAJOR_PARITY mtp={mtp_on} max_logit_diff={max_diff:.6} tokens1={:?} tokens4={:?}",
                g1.tokens, g4.tokens
            );
            assert_eq!(g1.tokens, g4.tokens, "greedy token parity mtp={mtp_on}");
            assert_eq!(g1.used_mtp, g4.used_mtp);
            if mtp_on {
                assert!(g1.used_mtp);
            }
            assert!(
                max_diff < 1e-3,
                "layer-major prefill logit diff {max_diff} >= 1e-3 (mtp={mtp_on})"
            );
        }
        let _ = std::fs::remove_file(&profile);
    }

    #[test]
    fn pld_greedy_decode_bit_exact_and_accepts() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
        std::fs::create_dir_all(&dir).ok();
        let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&profile);
        let config = EngineConfig {
            model_dir: PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR),
            ram_gb: 4.0,
            ctx: 4096,
            mtp: true,
            chunk_size: 64,
            profile_path: Some(profile.clone()),
            prefill_group_chunks: 8,
            pld: true,
            ..EngineConfig::default()
        };
        let mut eng = Engine::new(config).expect("engine init");
        let mut prompt_text = String::new();
        for _ in 0..80 {
            prompt_text.push_str("x = 1\n");
        }
        let prompt = eng.tokenizer().encode_ordinary(&prompt_text);
        assert!(!prompt.is_empty());
        let opts = GenOptions {
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(true),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        let mut sink = |_: &GeneratedToken| true;
        eng.config.pld = false;
        let no_pld = eng.generate_stream(&prompt, &opts, &mut sink).expect("no-pld");
        assert!(no_pld.used_mtp);
        eng.pld_steps = 0;
        eng.pld_proposed = 0;
        eng.pld_accepted = 0;
        eng.config.pld = true;
        let with_pld = eng.generate_stream(&prompt, &opts, &mut sink).expect("pld");
        println!(
            "PLD_PARITY tokens={:?} steps={} proposed={} accepted={}",
            with_pld.tokens, eng.pld_steps, eng.pld_proposed, eng.pld_accepted
        );
        assert_eq!(no_pld.tokens, with_pld.tokens, "PLD greedy tokens must be bit-identical");
        assert!(
            eng.pld_steps > 0 && eng.pld_proposed > 0 && eng.pld_accepted > 0,
            "PLD should propose and accept on a repetitive prompt (steps={} proposed={} accepted={})",
            eng.pld_steps,
            eng.pld_proposed,
            eng.pld_accepted
        );
        let stats = eng.stats();
        assert_eq!(stats.pld_steps, eng.pld_steps);
        assert_eq!(stats.pld_proposed, eng.pld_proposed);
        assert_eq!(stats.pld_accepted, eng.pld_accepted);
        let _ = std::fs::remove_file(&profile);
    }

    #[test]
    fn streamed_prefill_matches_resident_logits_and_mtp_across_turns() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = Engine::new(EngineConfig {
            ram_gb: 4.0, ctx: 2048, chunk_size: 32, mtp: true, imma_prefill: true,
            prefill_group_chunks: 32, pld: false,
            profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tmp/streamed_parity.bin")),
            ..EngineConfig::default()
        })?;
        engine.suppress_profile_save();
        engine.capture_prefill_logits = true;
        let text = engine.tokenizer().encode_ordinary("Order matters for recurrent state, even between groups.");
        // Partial last chunk, ring reuse across two streamed groups with a
        // separate decode-size tail, then a short entirely resident turn.
        let ids: Vec<_> = text.iter().copied().cycle().take(41 * 32 + 7).collect();
        let opts = GenOptions { max_tokens: 7, temperature: 0.0, ..GenOptions::default() };
        for (n, staged, imma) in [
            (31 * 32 + 19, 31 * 32 + 19, true),
            (ids.len(), 41 * 32, true),
            (9 * 32, 9 * 32, false),
            (8 * 32 + 8, 0, false),
            (75, 0, true),
        ] {
            engine.config.imma_prefill = imma;
            engine.config.prefill_group_chunks = 8;
            let reference = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
            let logits = engine.last_prefill_logits.clone();
            let old = engine.cache_stats.group_bytes_per_direction;
            engine.config.prefill_group_chunks = 32;
            let got = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
            assert_eq!(got.tokens, reference.tokens);
            assert!(got.used_mtp);
            assert_eq!(engine.last_prefill_logits.len(), VOCAB);
            if imma && staged != 0 {
                // Fast HostGroup compresses residual streams to BF16 across PCIe.
                let cos = cosine(&logits, &engine.last_prefill_logits);
                assert!(cos > 0.98, "compressed HostGroup cosine {cos} at n={n}");
            } else {
                for (i, (a, b)) in logits.iter().zip(&engine.last_prefill_logits).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "prefill logit {i} at n={n}");
                }
            }
            let transferred = engine.cache_stats.group_bytes_per_direction - old;
            let row_bytes = if imma { DIM * 8 } else { DIM * 14 };
            assert_eq!(transferred, (28 * staged * row_bytes) as u64);
            assert_eq!(engine.cache_stats.nvme_resubmits, 0);
            assert!(engine.wave_pins.iter().all(RamPins::is_empty));
        }
        Ok(())
    }

    #[test]
    fn wide_union_matches_streamed_logits_state_and_mtp() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = Engine::new(EngineConfig {
            ram_gb: 4.0, ctx: 4096, chunk_size: 32, mtp: true, imma_prefill: true,
            prefill_group_chunks: 64, pld: false, profile: true,
            profile_path: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tmp/a22/wide_parity.bin")),
            ..EngineConfig::default()
        })?;
        engine.suppress_profile_save();
        engine.capture_prefill_logits = true;
        let text = engine.tokenizer().encode_ordinary("Across the last bank and into a new group.");
        let ids: Vec<_> = text.iter().copied().cycle().take(73 * 32 + 19).collect();
        let opts = GenOptions { max_tokens: 7, temperature: 0.0, ..GenOptions::default() };
        for (n, imma, chunks) in [(48 * 32 + 19, false, 49), (ids.len(), true, 64)] {
            engine.config.imma_prefill = imma;
            engine.config.prefill_group_chunks = 32;
            let reference = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
            let logits = engine.last_prefill_logits.clone();
            let mut state = vec![0; engine.states.state_len_bytes()];
            engine.gpu.compute.synchronize()?;
            engine.states.raw_state().copy_to_host(&mut state)?;
            engine.config.prefill_group_chunks = 64;
            let got = engine.generate_stream(&ids[..n], &opts, &mut |_| true)?;
            assert_eq!(engine.cache_stats.max_group_chunks, chunks);
            assert_eq!(got.tokens, reference.tokens);
            assert!(got.used_mtp);
            assert_eq!(engine.last_prefill_logits.len(), VOCAB);
            for (i, (a, b)) in logits.iter().zip(&engine.last_prefill_logits).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "prefill logit {i} at n={n}");
            }
            let mut after = vec![0; state.len()];
            engine.gpu.compute.synchronize()?;
            engine.states.raw_state().copy_to_host(&mut after)?;
            assert!(state == after, "different recurrent state at n={n}");
            assert_eq!(engine.cache_stats.nvme_resubmits, 0);
            assert_eq!(engine.store.pending_nvme(), 0);
            assert!(engine.wave_pins.iter().all(RamPins::is_empty));
        }
        // Calibration uses the adjacent saliency slots in the borrowed
        // banks instead of the fused W2 scatter.
        assert!(engine.read_reap_saliency()?.iter().all(|&v| v == 0.0));
        assert_eq!(engine.prefill_tokens(&ids)?, ids.len());
        for layer in engine.read_reap_saliency()?.chunks_exact(512) {
            assert!(layer.iter().all(|&v| v.is_finite() && v >= 0.0));
            assert!(layer.iter().any(|&v| v > 0.0));
        }
        assert_eq!(engine.store.pending_nvme(), 0);
        assert!(engine.wave_pins.iter().all(RamPins::is_empty));
        Ok(())
    }

    #[test]
    fn group_prefill_imma_bit_parity_and_saliency() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let profile = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp")
            .join(format!("group_imma_{}.bin", std::process::id()));
        let mut eng = Engine::new(EngineConfig {
            ram_gb: 4.0,
            ctx: 2048,
            chunk_size: 32,
            prefill_group_chunks: 16,
            imma_prefill: true,
            profile: true,
            profile_path: Some(profile),
            ..EngineConfig::default()
        })?;
        eng.suppress_profile_save();
        eng.capture_prefill_logits = true;
        // Cross the eight-chunk IMMA workspace boundary and end on an
        // exact (<32 row) tail that must not be folded into a quantized tile.
        let text = eng.tokenizer().encode_ordinary("Batched work must preserve token order.");
        let ids: Vec<_> = text.iter().copied().cycle().take(9 * 32 + 17).collect();
        let opts = GenOptions { max_tokens: 1, temperature: 0.0, ..GenOptions::default() };
        eng.config.prefill_group_chunks = 1;
        eng.generate_stream(&ids, &opts, &mut |_| true)?;
        let reference = eng.last_prefill_logits.clone();
        assert_eq!(reference.len(), VOCAB);
        eng.config.prefill_group_chunks = 8;
        eng.generate_stream(&ids, &opts, &mut |_| true)?;
        assert_eq!(eng.last_prefill_logits.len(), VOCAB);
        for (i, (&a, &b)) in reference.iter().zip(&eng.last_prefill_logits).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "IMMA resident grouped logit {i}: {a} vs {b}");
        }
        eng.config.prefill_group_chunks = 16;
        eng.generate_stream(&ids, &opts, &mut |_| true)?;
        assert_eq!(eng.last_prefill_logits.len(), VOCAB);
        let cos = cosine(&reference, &eng.last_prefill_logits);
        assert!(cos > 0.98, "IMMA compressed HostGroup cosine {cos}");
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(argmax(&reference), argmax(&eng.last_prefill_logits));
        assert_eq!(eng.cache_stats.max_group_chunks, 10);
        assert!(eng.read_reap_saliency()?.iter().all(|&v| v == 0.0));
        eng.prefill_tokens(&ids)?;
        for layer in eng.read_reap_saliency()?.chunks_exact(512) {
            assert!(layer.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(layer.iter().any(|&v| v > 0.0));
        }
        assert!(eng.wave_pins.iter().all(RamPins::is_empty));
        assert_eq!(eng.cache_stats.nvme_resubmits, 0);
        Ok(())
    }

    #[test]
    fn group_prefill_small_parity() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
        std::fs::create_dir_all(&dir).ok();
        let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&profile);
        let config = EngineConfig {
            model_dir: PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR),
            ram_gb: 4.0,
            ctx: 4096,
            mtp: false,
            chunk_size: 16,
            profile_path: Some(profile.clone()),
            prefill_group_chunks: 2,
            pld: false,
            ..EngineConfig::default()
        };
        let mut eng = Engine::new(config).expect("engine init");
        let base = eng.tokenizer().encode_ordinary(
            "PCIe Gen5 DMA overlaps sparse MoE expert reads from NVMe.",
        );
        let mut prompt = Vec::new();
        while prompt.len() < 32 {
            prompt.extend_from_slice(&base);
        }
        prompt.truncate(32);
        eng.capture_prefill_logits = true;
        let opts = GenOptions {
            max_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(false),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        let mut sink = |_: &GeneratedToken| true;
        eng.config.prefill_group_chunks = 1;
        let g1 = eng.generate_stream(&prompt, &opts, &mut sink).expect("chunk-major");
        let l1 = eng.last_prefill_logits.clone();
        eng.config.prefill_group_chunks = 2;
        let g2 = eng.generate_stream(&prompt, &opts, &mut sink).expect("layer-major");
        let l2 = eng.last_prefill_logits.clone();
        assert_eq!(g1.tokens, g2.tokens);
        assert_eq!(l1.len(), VOCAB);
        let mut max_diff = 0f32;
        for i in 0..VOCAB {
            max_diff = max_diff.max((l1[i] - l2[i]).abs());
        }
        println!("SMALL_GROUP_PARITY max_logit_diff={max_diff:.6}");
        assert!(max_diff < 1e-3, "small group prefill logit diff {max_diff}");
        // Release the first engine's VRAM/RAM before constructing the alt
        // cache-budget engine.
        let g2_tokens = g2.tokens.clone();
        drop(eng);
        // Cache-invariance: identical G=2 prefill on a fresh engine with a
        // different RAM budget and VRAM budget (ctx changes KV/scratch/hot
        // slots and wave tiering) must be bit-identical.
        let profile2 = dir.join(format!("engine_test_hot2_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&profile2);
        let config2 = EngineConfig {
            model_dir: PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR),
            ram_gb: 6.0,
            ctx: 8192,
            mtp: false,
            chunk_size: 16,
            profile_path: Some(profile2.clone()),
            prefill_group_chunks: 2,
            pld: false,
            ..EngineConfig::default()
        };
        let mut eng2 = Engine::new(config2).expect("engine2 init");
        eng2.capture_prefill_logits = true;
        let g2b = eng2
            .generate_stream(&prompt, &opts, &mut sink)
            .expect("layer-major alt cache budget");
        let l2b = eng2.last_prefill_logits.clone();
        assert_eq!(g2_tokens, g2b.tokens);
        assert_eq!(l2.len(), l2b.len());
        let mut max_diff_cache = 0f32;
        let mut bit_equal = true;
        for i in 0..VOCAB {
            max_diff_cache = max_diff_cache.max((l2[i] - l2b[i]).abs());
            if l2[i].to_bits() != l2b[i].to_bits() {
                bit_equal = false;
            }
        }
        println!(
            "SMALL_GROUP_CACHE_INVARIANCE max_logit_diff={max_diff_cache:.6} bit_equal={bit_equal}"
        );
        assert!(
            bit_equal,
            "G=2 prefill logits not bit-identical across cache budgets (max_diff {max_diff_cache})"
        );
        let _ = std::fs::remove_file(&profile);
        let _ = std::fs::remove_file(&profile2);
    }

    #[test]
    fn greedy_parity_and_stochastic_mtp_determinism() {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
        std::fs::create_dir_all(&dir).ok();
        let profile = dir.join(format!("engine_test_hot_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&profile);
        let config = EngineConfig {
            model_dir: PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR),
            ram_gb: 4.0,
            ctx: 4096,
            mtp: true,
            chunk_size: 64,
            profile_path: Some(profile.clone()),
            ..EngineConfig::default()
        };
        let mut eng = Engine::new(config).expect("engine init");
        let prompt = eng.tokenizer().encode_ordinary(
            "Explain in 3 concise sentences why PCIe Gen5 helps MoE offloading on a 12 GB GPU.",
        );
        assert!(!prompt.is_empty());
        let mut sink = |_: &GeneratedToken| true;

        let greedy = GenOptions {
            max_tokens: 12,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: None,
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        let plain = eng
            .generate_stream(&prompt, &GenOptions { use_mtp: Some(false), ..greedy.clone() }, &mut sink)
            .expect("plain greedy");
        let mtp = eng
            .generate_stream(&prompt, &GenOptions { use_mtp: Some(true), ..greedy }, &mut sink)
            .expect("mtp greedy");
        if mtp.tokens != plain.tokens {
            eprintln!("GREEDY_MISMATCH plain={:?} mtp={:?}", plain.tokens, mtp.tokens);
        }
        assert!(!mtp.used_mtp || mtp.tokens == plain.tokens);
        assert_eq!(plain.tokens, mtp.tokens, "greedy parity plain vs MTP");

        let stoch = GenOptions {
            max_tokens: 12,
            temperature: 0.8,
            top_p: 1.0,
            seed: 7,
            use_mtp: Some(true),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        let s1 = eng.generate_stream(&prompt, &stoch, &mut sink).expect("stoch 1");
        let s2 = eng.generate_stream(&prompt, &stoch, &mut sink).expect("stoch 2");
        assert!(s1.used_mtp, "stochastic MTP must stay enabled");
        assert_eq!(s1.tokens, s2.tokens, "stochastic MTP deterministic per seed");
        assert_eq!(s1.tokens.first().is_some(), true);

        // Exercise the W8A8 IMMA prefill path (rows >= 32, K % 128 == 0) on a
        // multi-chunk prompt and verify it runs cleanly and deterministically.
        eng.config.imma_prefill = true;
        let mut long_prompt = Vec::new();
        for _ in 0..4 {
            long_prompt.extend_from_slice(&prompt);
        }
        let imma_opts = GenOptions {
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(false),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        let ia = eng
            .generate_stream(&long_prompt, &imma_opts, &mut sink)
            .expect("imma prefill run 1");
        let ib = eng
            .generate_stream(&long_prompt, &imma_opts, &mut sink)
            .expect("imma prefill run 2");
        assert_eq!(ia.tokens.len(), 4);
        assert_eq!(ia.tokens, ib.tokens, "imma prefill deterministic");
        eng.config.imma_prefill = false;
        let _ = std::fs::remove_file(&profile);
    }

    #[test]
    fn spec_tree_encoding_and_walk_greedy() {
        let mut linear = SpecTree::new(10);
        let n1 = linear.push(0, 20);
        let n2 = linear.push(n1, 30);
        assert!(linear.is_linear());
        assert!(linear.to_tree_spec().is_none());
        let (path, acc, next) = linear.walk_greedy(&[20, 30, 99]);
        assert_eq!(path.as_slice(), &[0, 1, 2]);
        assert_eq!(acc.as_slice(), &[20, 30]);
        assert_eq!(next, 99);
        assert!(SpecTree::is_contiguous(&path));
        let _ = n2;

        // 2-branch tree: Branch A = 0->1->2->3, Branch B = 0->4->5
        let mut tr = SpecTree::new(100);
        let a1 = tr.push(0, 11);
        let a2 = tr.push(a1, 12);
        let _a3 = tr.push(a2, 13);
        let b1 = tr.push(0, 21);
        let _b2 = tr.push(b1, 22);
        assert!(!tr.is_linear());
        let spec = tr.to_tree_spec().expect("branching tree must emit TreeSpec");
        // parent_packed nibbles: [0]=F, [1]=0, [2]=1, [3]=2, [4]=0, [5]=4
        assert_eq!(spec.parent_packed & 0xF, 0xF);
        assert_eq!((spec.parent_packed >> 4) & 0xF, 0);
        assert_eq!((spec.parent_packed >> 8) & 0xF, 1);
        assert_eq!((spec.parent_packed >> 12) & 0xF, 2);
        assert_eq!((spec.parent_packed >> 16) & 0xF, 0);
        assert_eq!((spec.parent_packed >> 20) & 0xF, 4);
        // mask_packed bytes:
        // node 0: {0}=0x01, node 1: {0,1}=0x03, node 2: {0,1,2}=0x07,
        // node 3: {0,1,2,3}=0x0F, node 4: {0,4}=0x11, node 5: {0,4,5}=0x31
        assert_eq!((spec.mask_packed >> 0) & 0xFF, 0x01);
        assert_eq!((spec.mask_packed >> 8) & 0xFF, 0x03);
        assert_eq!((spec.mask_packed >> 16) & 0xFF, 0x07);
        assert_eq!((spec.mask_packed >> 24) & 0xFF, 0x0F);
        assert_eq!((spec.mask_packed >> 32) & 0xFF, 0x11);
        assert_eq!((spec.mask_packed >> 40) & 0xFF, 0x31);

        // Branch B wins completely (0 -> 4 -> 5 -> 777)
        let (path_b, acc_b, next_b) = tr.walk_greedy(&[21, 99, 99, 99, 22, 777]);
        assert_eq!(path_b.as_slice(), &[0, 4, 5]);
        assert_eq!(acc_b.as_slice(), &[21, 22]);
        assert_eq!(next_b, 777);
        assert!(!SpecTree::is_contiguous(&path_b));
        assert_eq!(SpecTree::nodes_packed(&path_b), 0 | (4 << 4) | (5 << 8));
    }

    #[test]
    fn argmax_top2_and_argmax_rows_match_reference() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let n = 65536usize;
        let rows = 8usize;
        let mut host = vec![0f32; rows * n];
        let expected_top1 = [7u32, 1234, 65535, 0, 32768, 4097, 8191, 50000];
        let expected_top2 = [19u32, 1235, 100, 1, 32767, 4096, 8192, 49999];
        for r in 0..rows {
            for i in 0..n {
                host[r * n + i] = -5.0 + ((i.wrapping_mul(17) ^ r.wrapping_mul(31)) % 100) as f32 * 0.01;
            }
            host[r * n + expected_top1[r] as usize] = 12.5;
            host[r * n + expected_top2[r] as usize] = 10.25;
        }
        let logits = cuda::DeviceBuf::alloc(rows * n * 4)?;
        logits.copy_from_host(unsafe {
            std::slice::from_raw_parts(host.as_ptr().cast(), rows * n * 4)
        })?;
        let out = cuda::DeviceBuf::alloc(256)?;

        // Check argmax_top2 on every row.
        for r in 0..rows {
            gpu.argmax_top2(logits.ptr() + (r * n * 4) as u64, n, out.ptr())?;
            gpu.compute.synchronize()?;
            let mut b = [0u8; 12];
            gpu.d2h(&mut b, out.ptr(), &gpu.compute)?;
            gpu.compute.synchronize()?;
            let id1 = u32::from_le_bytes(b[0..4].try_into().unwrap());
            let margin = f32::from_le_bytes(b[4..8].try_into().unwrap());
            let id2 = u32::from_le_bytes(b[8..12].try_into().unwrap());
            assert_eq!(id1, expected_top1[r], "top1 row {r}");
            assert_eq!(id2, expected_top2[r], "top2 row {r}");
            assert!((margin - 2.25).abs() < 1e-5, "margin row {r}: {margin}");
        }

        // Check argmax_rows for 1..=8 rows.
        for m in 1..=rows {
            gpu.argmax_rows(logits.ptr(), n, m, out.ptr())?;
            gpu.compute.synchronize()?;
            let mut b = vec![0u8; m * 4];
            gpu.d2h(&mut b, out.ptr(), &gpu.compute)?;
            gpu.compute.synchronize()?;
            for r in 0..m {
                let got = u32::from_le_bytes(b[r * 4..(r + 1) * 4].try_into().unwrap());
                assert_eq!(got, expected_top1[r], "argmax_rows m={m} row={r}");
            }
        }
        Ok(())
    }

    #[test]
    fn spec_verify_multi_matches_target_distribution_k1_to_k7() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Gpu::new()?;
        let n = 4096usize;
        let logits_dev = cuda::DeviceBuf::alloc(8 * n * 4)?;
        let draft_probs_dev = cuda::DeviceBuf::alloc(7 * n * 4)?;
        let ws_dev = cuda::DeviceBuf::alloc(n * 4)?;
        let out_dev = cuda::DeviceBuf::alloc(8)?;

        // Construct clean peaked target & draft distributions so rows 0..accept_target
        // match (p == q == 1 at draft[r]) and row accept_target diverges (p[alt] == 1).
        for k in [1usize, 4, 5, 7] {
            for accept_target in [0usize, k / 2, k] {
                let mut logits = vec![-20.0f32; (k + 1) * n];
                let mut q_probs = vec![0.0f32; k * n];
                let drafts: Vec<u32> = (0..k).map(|i| (100 + i * 17) as u32).collect();
                let alt_tok = 2048u32;
                let bonus_tok = 3072u32;
                for r in 0..k {
                    q_probs[r * n + drafts[r] as usize] = 1.0;
                    if r < accept_target {
                        logits[r * n + drafts[r] as usize] = 20.0;
                    } else {
                        logits[r * n + alt_tok as usize] = 20.0;
                    }
                }
                logits[k * n + bonus_tok as usize] = 20.0;
                logits_dev.copy_from_host(unsafe {
                    std::slice::from_raw_parts(logits.as_ptr().cast(), logits.len() * 4)
                })?;
                draft_probs_dev.copy_from_host(unsafe {
                    std::slice::from_raw_parts(q_probs.as_ptr().cast(), q_probs.len() * 4)
                })?;
                gpu.spec_verify_multi(
                    logits_dev.ptr(),
                    draft_probs_dev.ptr(),
                    &drafts,
                    n,
                    n,
                    0,
                    1.0,
                    1.0,
                    12345,
                    (k * 10 + accept_target) as u64,
                    ws_dev.ptr(),
                    out_dev.ptr(),
                )?;
                gpu.compute.synchronize()?;
                let mut res = [0u8; 8];
                out_dev.copy_to_host(&mut res)?;
                let accepted = i32::from_le_bytes(res[0..4].try_into().unwrap()) as usize;
                let next_tok = u32::from_le_bytes(res[4..8].try_into().unwrap());
                assert_eq!(accepted, accept_target, "k={k} accept_target={accept_target}");
                let expected_next = if accept_target == k { bonus_tok } else { alt_tok };
                assert_eq!(next_tok, expected_next, "k={k} accept_target={accept_target}");
            }
        }
        Ok(())
    }

    #[test]
    fn tree_forward_and_kv_compaction_match_linear_branches() -> EResult<()> {
        let _guard = ENGINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
        std::fs::create_dir_all(&dir).ok();
        let profile = dir.join(format!("tree_parity_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&profile);
        let mut eng = Engine::new(EngineConfig {
            model_dir: PathBuf::from(nemochonk_model::DEFAULT_CHECKPOINT_DIR),
            ram_gb: 4.0,
            ctx: 4096,
            mtp: true,
            chunk_size: 256,
            profile_path: Some(profile.clone()),
            ..EngineConfig::default()
        })?;
        eng.suppress_profile_save();
        let lay = eng.scratch.layout;

        let read_all_logits = |e: &Engine, rows: usize| -> EResult<Vec<f32>> {
            let mut bytes = vec![0u8; rows * VOCAB * 4];
            e.gpu.d2h(&mut bytes, e.scratch.p(lay.logits), &e.gpu.compute)?;
            e.gpu.compute.synchronize()?;
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        // 2-branch tree: Branch A = [t0, a1, a2, a3], Branch B = [t0, b1, b2],
        // followed by continuation token `t_cont` after compacting Branch B.
        let mut tr = SpecTree::new(447);
        let a1 = tr.push(0, 924);
        let a2 = tr.push(a1, 13401);
        let _a3 = tr.push(a2, 815);
        let b1 = tr.push(0, 1200);
        let _b2 = tr.push(b1, 2500);
        let tree_spec = tr.to_tree_spec().unwrap();
        let branch_a = [447u32, 924, 13401, 815];
        let branch_b = [447u32, 1200, 2500];
        let t_cont = 777u32;

        // Test BOTH dense (pos0 = 16 < 2048) AND sparse top-2048 (pos0 = 2056 >= 2048).
        for base_pos in [16usize, 2056usize] {
            let prefix_toks: Vec<u32> = (0..base_pos)
                .map(|i| 300 + ((i * 37) % 1000) as u32)
                .collect();

            let prefill_prefix = |e: &mut Engine| -> EResult<()> {
                e.reset_sequence(false)?;
                e.prefix.stable_math = true;
                let mut pos = 0usize;
                while pos < prefix_toks.len() {
                    let m = e.chunk_size.min(prefix_toks.len() - pos);
                    e.gather_embed(&prefix_toks[pos..pos + m], e.scratch.p(lay.embed))?;
                    e.run_main_forward(m, pos, false, LogitsMode::None, false, None)?;
                    pos += m;
                }
                Ok(())
            };

            // 1) Reference Branch A linear forward.
            prefill_prefix(&mut eng)?;
            eng.gather_embed(&branch_a, eng.scratch.p(lay.embed))?;
            eng.run_main_forward(4, base_pos, false, LogitsMode::AllRows { greedy: true }, false, None)?;
            let ref_a = read_all_logits(&eng, 4)?;

            // 2) Reference Branch B linear forward + continuation token.
            prefill_prefix(&mut eng)?;
            eng.gather_embed(&branch_b, eng.scratch.p(lay.embed))?;
            eng.run_main_forward(3, base_pos, false, LogitsMode::AllRows { greedy: true }, false, None)?;
            let ref_b = read_all_logits(&eng, 3)?;
            eng.gather_embed(&[t_cont], eng.scratch.p(lay.embed))?;
            eng.run_main_forward(1, base_pos + 3, false, LogitsMode::LastRow, false, None)?;
            let ref_cont = read_all_logits(&eng, 1)?;

            // 3) Single 6-node Tree forward + in-place Branch B compaction + continuation token!
            prefill_prefix(&mut eng)?;
            eng.gather_embed(&tr.tokens[..6], eng.scratch.p(lay.embed))?;
            eng.run_main_forward(6, base_pos, true, LogitsMode::AllRows { greedy: true }, false, Some(tree_spec))?;
            let tree_logits = read_all_logits(&eng, 6)?;

            let compare = |a: &[f32], b: &[f32]| {
                let mut max_d = 0f32;
                let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                let (mut arg_a, mut best_a) = (0usize, f32::NEG_INFINITY);
                let (mut arg_b, mut best_b) = (0usize, f32::NEG_INFINITY);
                for v in 0..VOCAB {
                    let xa = a[v];
                    let xb = b[v];
                    max_d = max_d.max((xa - xb).abs());
                    dot += (xa as f64) * (xb as f64);
                    na += (xa as f64) * (xa as f64);
                    nb += (xb as f64) * (xb as f64);
                    if xa > best_a { best_a = xa; arg_a = v; }
                    if xb > best_b { best_b = xb; arg_b = v; }
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                (cos, max_d, arg_a, arg_b)
            };

            // Compare all 4 Branch A nodes (0, 1, 2, 3) and Branch B nodes (4, 5).
            for (r, node) in [(0, 0), (1, 1), (2, 2), (3, 3)] {
                let (cos, max_d, aa, ab) = compare(
                    &tree_logits[node * VOCAB..(node + 1) * VOCAB],
                    &ref_a[r * VOCAB..(r + 1) * VOCAB],
                );
                assert!(max_d == 0.0 && aa == ab,
                    "base_pos={base_pos} branch A node={node} cos={cos} max_diff={max_d}");
            }
            for (r, node) in [(1, 4), (2, 5)] {
                let (cos, max_d, aa, ab) = compare(
                    &tree_logits[node * VOCAB..(node + 1) * VOCAB],
                    &ref_b[r * VOCAB..(r + 1) * VOCAB],
                );
                assert!(max_d == 0.0 && aa == ab,
                    "base_pos={base_pos} branch B node={node} cos={cos} max_diff={max_d}");
            }

            // Compact Branch B [0, 4, 5] (note: node 5 == mv - 1, so live GDP state is ALREADY node 5!).
            eng.compact_winning_path(base_pos, &[0, 4, 5])?;
            eng.gather_embed(&[t_cont], eng.scratch.p(lay.embed))?;
            eng.run_main_forward(1, base_pos + 3, false, LogitsMode::LastRow, false, None)?;
            let got_cont = read_all_logits(&eng, 1)?;
            let (cos, max_cont, aa, ab) = compare(&got_cont, &ref_cont);
            assert!(
                max_cont == 0.0 && aa == ab,
                "base_pos={base_pos} post-compaction continuation cos={cos} max_diff={max_cont}"
            );
        }

        let _ = std::fs::remove_file(&profile);
        Ok(())
    }

    #[test]
    fn dynamic_topk_routing_renormalizes_protects_top_and_piggybacks() {
        use crate::forward::apply_dynamic_topk_routing;
        // Two tokens in one batch (rows=2, TOPK=10).
        // Resident set: experts 0..100 are in VRAM/RAM; experts >= 100 are NvmeOnly.
        let mut ids = [0i32; 2 * TOPK];
        let mut w = [0.0f32; 2 * TOPK];
        // Token 0:
        //   rank 0: e=101 (NVMe, share=0.25 -> protected by min_rank AND >= threshold)
        //   rank 1: e=1   (res,  share=0.20)
        //   rank 2: e=2   (res,  share=0.15)
        //   rank 3: e=102 (NVMe, share=0.12 -> kept because >= 0.10)
        //   rank 4: e=3   (res,  share=0.08)
        //   rank 5: e=103 (NVMe, share=0.06 -> DROPPED!)
        //   rank 6: e=4   (res,  share=0.05)
        //   rank 7: e=104 (NVMe, share=0.04 -> DROPPED!)
        //   rank 8: e=105 (NVMe, share=0.03 -> DROPPED, then PIGGYBACKED by token 1? No, test 102!)
        //   rank 9: e=106 (NVMe, share=0.02 -> DROPPED!)
        let t0_ids = [101, 1, 2, 102, 3, 103, 4, 104, 105, 106];
        let t0_shares = [0.25, 0.20, 0.15, 0.12, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02];
        // Token 1:
        //   rank 0: e=105 (NVMe, share=0.30 -> KEPT -> forces e=105 to be fetched, so token 0 MUST piggyback e=105!)
        //   rank 1..8: resident
        //   rank 9: e=200 (NVMe, share=0.03 -> DROPPED!)
        let t1_ids = [105, 10, 11, 12, 13, 14, 15, 16, 17, 200];
        let t1_shares = [0.30, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03];
        for r in 0..TOPK {
            ids[r] = t0_ids[r];
            w[r] = t0_shares[r] * 3.16;
            ids[TOPK + r] = t1_ids[r];
            w[TOPK + r] = t1_shares[r] * 3.16;
        }
        let (keep, eff, dropped, mass_sum, pruned_toks) =
            apply_dynamic_topk_routing(2, &ids, &w, 0.10, 6, 2, 0.40, |e| e < 100);

        // Token 0: 101 kept (rank 0), 102 kept (>=0.10), 105 PIGGYBACKED via token 1!
        // Dropped on token 0: 103 (r=5), 104 (r=7), 106 (r=9) => 3 dropped, 7 kept.
        assert!(keep[0] && keep[3] && keep[8], "t0 must keep 101, 102, and piggybacked 105");
        assert!(!keep[5] && !keep[7] && !keep[9], "t0 must drop 103, 104, 106");
        // Token 1: 105 kept (rank 0), 200 dropped (r=9).
        assert!(keep[TOPK] && !keep[TOPK + 9]);
        assert_eq!(dropped, 4);
        assert_eq!(pruned_toks, 2);
        assert!((mass_sum - (0.06 + 0.04 + 0.02 + 0.03)).abs() < 1e-5);
        // Exact weight-sum preservation (3.16) on BOTH tokens!
        let s0: f32 = eff[..TOPK].iter().sum();
        let s1: f32 = eff[TOPK..2 * TOPK].iter().sum();
        assert!((s0 - 3.16).abs() < 1e-5, "t0 sum={s0}");
        assert!((s1 - 3.16).abs() < 1e-5, "t1 sum={s1}");
        assert_eq!(eff[5], 0.0);
        assert_eq!(eff[TOPK + 9], 0.0);

        // Verify k_min floor prevents dropping below k_min even if all tail slots are NVMe.
        let all_nvme = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209];
        let uniform = [0.316f32; TOPK];
        let (keep_u, _, dropped_u, _, _) =
            apply_dynamic_topk_routing(1, &all_nvme, &uniform, 0.50, 7, 2, 1.0, |_| false);
        assert_eq!(dropped_u, 3);
        assert_eq!(keep_u.iter().filter(|&&k| k).count(), 7);
    }
}
