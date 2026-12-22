//! NemoChonk-Nano-95B-A7B-Siphon-5090 inference engine.

pub mod cache;
pub mod forward;
mod generate;
pub mod hot_profile;
pub mod ops;
pub mod pld;
mod prefix_cache;
pub use prefix_cache::PrefixTier;
pub mod profiler;
pub mod scratch;
mod spec;
pub mod staging;
pub mod state;
pub mod weights;

#[cfg(test)]
mod tests;

use crate::cache::{CacheStats, HotCache, RamPins};
use crate::hot_profile::{HotProfile, PROFILE_BYTES};
use crate::ops::{EResult, Gpu};
use crate::pld::SuffixDrafter;
use crate::profiler::{GpuTimers, Profiler};
use crate::scratch::{Scratch, TOPK, VOCAB};
use crate::spec::{DraftShortlist, DRAFT_SHORTLIST_CAP};
use crate::staging::PrefillStaging;
use crate::state::StateManager;
use crate::weights::ModelWeights;
use nemochonk_cuda as cuda;
use nemochonk_cuda::{Event, PinnedBuf};
use nemochonk_model::config::{Config, ExpertFormat};
use nemochonk_model::pack::{
    mask_contains, pack_experts, subset_mask_to_u32, PackOptions, FLAG_REAP_SUBSET, FULL_MASK,
};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_store::{ExpertState, ExpertStore, StoreConfig};
use nemochonk_tokenizer::{ReasoningEffort, Tekken};
use std::path::PathBuf;
use std::sync::Arc;

pub use nemochonk_tokenizer as tokenizer;
pub use nemochonk_tokenizer::{
    ChatMessage as TokenizerChatMessage, ReasoningEffort as TokenizerReasoningEffort,
};

// Affinity is per calling thread. Restore the caller's mask after inference
// (in particular, do not constrain threads subsequently spawned by a server).
pub(crate) struct InferenceAffinity(libc::cpu_set_t);

impl InferenceAffinity {
    pub(crate) fn enter() -> Option<Self> {
        static FAST: std::sync::LazyLock<Vec<usize>> = std::sync::LazyLock::new(|| {
            let mut freqs = Vec::new();
            if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let Some(id) = name
                        .to_str()
                        .and_then(|s| s.strip_prefix("cpu"))
                        .and_then(|s| s.parse::<usize>().ok())
                    else {
                        continue;
                    };
                    let path = entry.path().join("cpufreq/cpuinfo_max_freq");
                    if let Some(khz) = std::fs::read_to_string(path)
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        freqs.push((id, khz));
                    }
                }
            }
            let peak = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
            freqs
                .into_iter()
                .filter(|&(_, f)| f * 100 >= peak * 95)
                .map(|(id, _)| id)
                .collect()
        });
        if FAST.is_empty() {
            return None;
        }
        unsafe {
            let mut old: libc::cpu_set_t = std::mem::zeroed();
            let mut mask: libc::cpu_set_t = std::mem::zeroed();
            let size = std::mem::size_of_val(&old);
            if libc::sched_getaffinity(0, size, &mut old) != 0 {
                return None;
            }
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
        unsafe {
            libc::sched_setaffinity(0, std::mem::size_of_val(&self.0), &self.0);
        }
    }
}

pub(crate) const GIB: u64 = 1 << 30;
pub(crate) const MIB: u64 = 1 << 20;

pub type EngineResult<T> = EResult<T>;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub nchk_path: Option<PathBuf>,
    pub ram_gb: f64,
    pub ctx: usize,
    /// Keep the NVFP4 payload in mapped host memory and the indexer on device.
    /// Automatically enabled when `ctx > 131_072`.
    pub kv_ram_active: bool,
    pub mtp: bool,
    pub profile: bool,
    pub chunk_size: usize,
    pub ram_gb_auto: bool,
    /// Opt in to reduced-precision prefill (INT8 dense/expert activations
    /// and FP8 indexer queries). Never changes the decode sampling rule.
    pub imma_prefill: bool,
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
        let model_dir = if cfg!(test) {
            nemochonk_model::test_checkpoint_dir()
        } else {
            nemochonk_model::default_checkpoint_dir()
        };
        EngineConfig {
            model_dir,
            nchk_path: None,
            ram_gb: 10.0,
            ctx: 32768,
            kv_ram_active: false,
            mtp: false,
            profile: false,
            chunk_size: 512,
            ram_gb_auto: false,
            imma_prefill: false,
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
    pub ram_slots_absvq: usize,
    pub ram_slots_mxfp4: usize,
    pub prewarm_ram_experts: usize,
    pub prewarm_hot_experts: usize,
    pub effective_chunk_size: usize,
    pub cache: CacheStats,
    pub profiler: Profiler,
    pub vram_free_min: usize,
    pub ram_avail_min: u64,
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
    pub down_event: Event,
    pub stage_dma_done: [Event; 2],
    pub stage_compute_done: [Event; 2],
    pub wave_pins: [RamPins; 2],
    pub staging: PrefillStaging,
    pub router_host_ids: PinnedBuf,
    pub router_host_weights: PinnedBuf,
    pub group_router_host_ids: PinnedBuf,
    pub group_router_host_weights: PinnedBuf,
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
    pub(crate) rng_counter: u64,
    pub(crate) draft_rng_counter: u64,
    pub(crate) draft_vocab: usize,
    pub(crate) shortlist: Option<DraftShortlist>,
    decode_step_counter: u64,
    pub(crate) pld_drafter: SuffixDrafter,
    pub(crate) pld_proposed: u64,
    pub(crate) pld_accepted: u64,
    pub(crate) pld_steps: u64,
    pub(crate) pld_streak: usize,
    pub(crate) capture_prefill_logits: bool,
    pub(crate) last_prefill_logits: Vec<f32>,
    pub(crate) prefix: prefix_cache::PrefixCache,
    pub(crate) decode_graphs: forward::DecodeGraphs,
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
pub(crate) fn prewarm_capacity(
    kept: usize,
    hot: usize,
    ram_slots: usize,
    max_routed_rows: usize,
) -> (usize, usize) {
    let rest = kept - hot;
    // No scan FIFO is necessary when all records fit across the two
    // tiers and even the largest simultaneous decode batch can be staged.
    let covered = ram_slots >= rest + hot.min(max_routed_rows * TOPK);
    let reserve = if !covered {
        (scratch::PREFILL_FIFO_WAVES * scratch::PREFILL_WAVE_SLOTS).max(max_routed_rows * TOPK)
    } else {
        0
    };
    let usable = ram_slots.saturating_sub(reserve);
    (rest.min(usable), usable.saturating_sub(rest).min(hot))
}

pub(crate) fn prewarm_class(
    gpu: &Gpu,
    store: &mut ExpertStore,
    hot: &mut HotCache,
    profile: Option<&HotProfile>,
    ranked: &[(usize, usize)],
    max_routed_rows: usize,
) -> EResult<(usize, usize)> {
    let Some(&(layer, _)) = ranked.first() else {
        return Ok((0, 0));
    };
    let class = store.ledger().class_of_layer(layer);
    let ram_slots = store.ledger().ram_slots(class);
    let hot_slots = hot.slots_class(class);
    let hot_count = hot_slots.min(ranked.len());
    let (ram_count, mirrors) =
        prewarm_capacity(ranked.len(), hot_count, ram_slots, max_routed_rows);
    let (hot_set, rest) = ranked.split_at(hot_count);

    // Keep the least popular (first to be evicted) hot records. Once the
    // suffix starts, all remaining hot records together fit in RAM, including
    // when it straddles a batch boundary. No re-read or VRAM->RAM copy.
    let release_count = hot_count - mirrors;
    let streaming = ram_count < rest.len();
    let rec_len = hot.record_size(class);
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
            gpu.h2d(
                hot.slot_ptr(layer, slot),
                unsafe { std::slice::from_raw_parts(src, rec_len) },
                &gpu.dma,
            )?;
            if !streaming && j < release && !hot.protect(layer, expert) {
                return Err("failed to protect VRAM-only prewarm record".into());
            }
        }
        gpu.dma.synchronize()?;
        for &(layer, expert) in batch.iter().take(release) {
            if !store.release_ram_expert(layer, expert) {
                return Err(format!(
                    "failed to release prewarmed hot expert {layer}:{expert}"
                )
                .into());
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
                return Err(
                    format!("prewarm lost coverage for layer {layer} expert {expert}").into(),
                );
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
    max_routed_rows: usize,
) -> EResult<(usize, usize)> {
    let cold = profile.nonzero_count() == 0;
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
            gpu,
            store,
            hot,
            (!cold).then_some(profile),
            &ranked,
            max_routed_rows,
        )?;
        total_ram += ram_count;
        total_hot += hot_count;
    }
    if store.pending_nvme() != 0 {
        return Err(format!("prewarm left {} pending NVMe reads", store.pending_nvme()).into());
    }
    gpu.dma.synchronize()?;
    Ok((total_ram, total_hot))
}

impl Engine {
    pub fn new(mut config: EngineConfig) -> EResult<Engine> {
        if !(2048..=state::MAX_CONTEXT).contains(&config.ctx) {
            return Err("context size must be between 2048 and 1048576".into());
        }
        if config.ctx > 131_072 {
            config.kv_ram_active = true;
        }
        if config.chunk_size == 0 {
            config.chunk_size = 256;
        }
        if config.chunk_size > 512 {
            config.chunk_size = 512;
        }
        config.prefill_group_chunks = config
            .prefill_group_chunks
            .clamp(1, crate::scratch::PREFILL_GROUP_MAX);
        let model_dir = config.model_dir.clone();
        let nchk_path = config
            .nchk_path
            .clone()
            .unwrap_or_else(|| model_dir.join("experts.nchk"));
        if config.nchk_path.is_none()
            && !nchk_path.exists()
            && model_dir.join("model.safetensors.index.json").exists()
        {
            eprintln!(
                "[nemochonk] {} missing — packing routed experts once (takes ~15s)...",
                nchk_path.display()
            );
            let stats = pack_experts(&model_dir, &nchk_path, &PackOptions::default())?;
            eprintln!(
                "[nemochonk] packed {} experts ({:.2} GiB) in {:.2}s",
                stats.experts,
                stats.total_bytes as f64 / GIB as f64,
                stats.total_elapsed.as_secs_f64()
            );
        }

        let cfg = Config::load(&model_dir)?;
        let tekken = Arc::new(Tekken::from_file(model_dir.join("tekken.json"))?);
        let gpu = Gpu::new()?;

        // Allocate before sizing the hot slabs so the maps count against VRAM.
        let shortlist = config
            .mtp
            .then(|| DraftShortlist::new(&tekken, DRAFT_SHORTLIST_CAP))
            .transpose()?;
        let ckpt = Checkpoint::open(&model_dir)?;
        let m_cap = config.chunk_size.max(8);
        let host_group_chunks = config.prefill_group_chunks.max(1);
        let mut weights = ModelWeights::load_dense(&gpu, &cfg, &ckpt, m_cap)?;

        let scratch_b = scratch::scratch_bytes(m_cap, config.ctx, host_group_chunks);
        let kv = state::KvPlan::new(config.ctx, config.mtp, config.kv_ram_active);
        let state_b = state::state_bytes();
        let snap_b = if config.mtp && !scratch::fits_snapshots(m_cap, host_group_chunks) {
            state::snapshot_bytes()
        } else {
            0
        };
        let mtp_b = if config.mtp { 512 * weights.mtp_layout.record_size } else { 0 };
        let fixed_total = scratch_b + kv.device + state_b + snap_b + mtp_b;
        // Budget for transient display allocations as well as the device
        // buffers created after the hot slabs. Neither is free headroom.
        let reserve = (1.45 * GIB as f64) as usize + (96 * MIB) as usize;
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
                    config.ctx,
                    kv.host,
                    room / MIB,
                    avail / MIB,
                )
                .into());
            }
        }
        let states = StateManager::allocate(
            &gpu,
            config.ctx,
            config.mtp,
            config.kv_ram_active,
            Some(&scratch),
        )?;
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
                gpu.h2d(
                    scratch.p(scratch.layout.group_slot_ids),
                    ids.as_slice(),
                    &gpu.compute,
                )?;
                gpu.compute.synchronize()?;
            }
        }

        // Pinned RAM budget: min(cli_ram_gb, MemAvailable - 4.5 GiB), or
        // --ram-gb auto = min(24 GiB, MemAvailable - 4.5 GiB).
        let avail = cuda::mem_available_bytes()?;
        let ram_room = room.min(avail.saturating_sub(ram_floor));
        if config.kv_ram_active && !config.ram_gb_auto && requested_ram > ram_room {
            return Err(format!(
                "MemAvailable changed after pinning KV. Reduce --ram-gb to fit {} MiB of expert RAM",
                ram_room / MIB
            )
            .into());
        }
        let ram_budget = requested_ram.min(ram_room);
        if ram_budget < 2 * 2_285_568 {
            return Err(format!("pinned RAM budget too small: {ram_budget} B (avail={avail})").into());
        }
        let mut hdr_counts = [0usize; 2];
        let mut hdr_sizes = [0usize; 2];
        for m in &cfg.moe_blocks {
            let class = match m.w1 {
                ExpertFormat::AbsVq4d256 => 0,
                ExpertFormat::Mxfp4 | ExpertFormat::AbsVq8d256 => 1,
                other => return Err(format!("unsupported W1 format {other:?}").into()),
            };
            let (w1w, w1s) = m.w1.main_w1_layout()?;
            let (w2w, w2s) = m.w2.main_w2_layout()?;
            hdr_counts[class] += 1;
            hdr_sizes[class] = (w1w + w1s + w2w + w2s).next_multiple_of(4096);
        }
        let store_cfg = StoreConfig::new(&nchk_path).with_budgets(ram_budget, 0);
        // Size RAM before pinning. The final hot allocation below still uses
        // a fresh free-memory sample, and prewarm checks actual slot counts.
        let mut store = if config.ram_gb_auto {
            let (free, _) = cuda::mem_get_info()?;
            let hot = HotCache::capacity(
                free.saturating_sub(reserve),
                hdr_counts,
                hdr_sizes,
                config.chunk_size,
                config.mtp,
            )?;
            ExpertStore::open_with_hot_coverage(store_cfg, hot.map(|n| n.saturating_sub(8 * TOPK)))?
        } else {
            ExpertStore::open(store_cfg)?
        };
        let avail_after = cuda::mem_available_bytes()?;
        if avail_after < 4 * GIB {
            return Err(format!("pinned RAM safety floor violated: MemAvailable={avail_after}").into());
        }

        // Two-class exact-slab VRAM hot pool (store layer classes).
        let layer_classes: [u8; 28] =
            std::array::from_fn(|l| store.ledger().class_of_layer(l) as u8);
        let record_sizes = [store.ledger().record_size(0), store.ledger().record_size(1)];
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
            record_sizes,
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

        // GPU router masks: 28 x 16 u32 (1,792 B) uploaded once.
        let mut mask_bytes = Vec::with_capacity(28 * 16 * 4);
        let unpruned = store.header().flags & FLAG_REAP_SUBSET == 0;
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

        let effective_chunk = config.chunk_size;
        let profile_path = config
            .profile_path
            .clone()
            .unwrap_or_else(|| HotProfile::default_path(&model_dir));
        let hot_profile = HotProfile::load(&profile_path);
        let (prewarm_ram, prewarm_hot) = {
            let _affinity = InferenceAffinity::enter();
            prewarm_store(&gpu, &mut store, &mut hot, &hot_profile, 8)?
        };
        let avail_after_prewarm = cuda::mem_available_bytes()?;
        if avail_after_prewarm < 4 * GIB {
            return Err(format!("MemAvailable below 4 GiB after prewarm: {avail_after_prewarm}").into());
        }
        let pins = RamPins::new()?;
        let timers =
            GpuTimers::new(if config.profile && host_group_chunks > 1 { 4096 } else { 1024 })?;
        let router_event = Event::new_sync()?;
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
        let group_rb = host_group_chunks.min(config.prefill_group_chunks) * m_cap * TOPK * 4;
        let group_router_host_ids = PinnedBuf::alloc(group_rb)?;
        let group_router_host_weights = PinnedBuf::alloc(group_rb)?;
        let mut prof = Profiler::new(config.profile);
        prof.sample_headroom();
        let revision = store.header().revision_str();
        let model_id = "nemochonk-nano-95b-a7b-siphon-5090".to_string();
        let prefix = prefix_cache::PrefixCache::new(&config, &store.header().encode())?;
        let engine = Engine {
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
            down_event,
            stage_dma_done,
            stage_compute_done,
            wave_pins,
            staging,
            router_host_ids,
            router_host_weights,
            group_router_host_ids,
            group_router_host_weights,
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
            pld_drafter: SuffixDrafter::new(),
            pld_proposed: 0,
            pld_accepted: 0,
            pld_steps: 0,
            pld_streak: 0,
            capture_prefill_logits: false,
            last_prefill_logits: Vec::new(),
            prefix,
            decode_graphs: forward::DecodeGraphs::new(),
        };
        let kept_total: usize = kept_class_counts(&engine.store).iter().sum();
        let resident_total = engine.hot.slots_total()
            + engine.store.ledger().ram_slots(0)
            + engine.store.ledger().ram_slots(1);
        if engine.config.dynamic_topk || resident_total * 100 >= kept_total * 62 {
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
            mtp_experts_bytes: self.weights.mtp_experts.as_ref().map_or(0, |b| b.len()),
            hot_vram_bytes: self.hot.bytes(),
            hot_slots: self.hot.slots_total(),
            hot_slots_absvq: self.hot.slots_class(0),
            hot_slots_mxfp4: self.hot.slots_class(1),
            hot_budget_bytes: self.hot_budget_bytes,
            ram_budget_bytes: self.ram_budget_bytes,
            profile_path: self.hot_profile.path.display().to_string(),
            profile_nonzero: self.hot_profile.nonzero_count(),
            ram_slots_absvq: self.store.ledger().ram_slots(0),
            ram_slots_mxfp4: self.store.ledger().ram_slots(1),
            prewarm_ram_experts: self.prewarm_ram,
            prewarm_hot_experts: self.prewarm_hot,
            effective_chunk_size: self.chunk_size,
            cache: self.cache_stats.clone(),
            profiler: self.prof.clone(),
            vram_free_min,
            ram_avail_min,
            ram_gb_auto: self.config.ram_gb_auto,
            prefill_group_chunks: self.config.prefill_group_chunks,
            pld_proposed: self.pld_proposed,
            pld_accepted: self.pld_accepted,
            pld_steps: self.pld_steps,
        }
    }

    /// Advance runtime decode maintenance counters: ExpertLedger EMA decay +
    /// store maintenance every 64 decoded tokens, and LFU halving every 512.
    pub(crate) fn decode_runtime_step(&mut self, tokens_advanced: usize) -> EResult<()> {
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
        self.gpu
            .d2h(&mut counters, self.scratch.counters(), &self.gpu.compute)?;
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
        self.gpu
            .d2h(&mut bytes, self.scratch.reap_saliency(), &self.gpu.compute)?;
        self.gpu.compute.synchronize()?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.save_profile();
    }
}
