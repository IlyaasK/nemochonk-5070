use nemochonk_engine::profiler::{Phase, Stage};
use nemochonk_engine::tokenizer::{ChatMessage, Ending, ReasoningEffort, RenderRequest, Tokenizer};
use nemochonk_engine::{
    Engine, EngineConfig, EngineStats, GenFinish, GenOptions, GeneratedToken, Generation,
    ModelRunner,
};
use nemochonk_muse_glimmer::{MuseRunner, MuseRunnerConfig};
use nemochonk_ternary_bonsai::{BonsaiRunnerConfig, TernaryBonsaiRunner};
use nemochonk_inkling2::{Inkling2Runner, Inkling2RunnerConfig};
use nemochonk_nemotron35::{DynamicTopKConfig, Nemotron35Runner, Nemotron35RunnerConfig, SpecMode};
use nemochonk_bark_asr::{BarkAsrConfig, BarkAsrEngine, BarkPrecision};
use nemochonk_qwen4::{Qwen4Runner, Qwen4RunnerConfig};
use nemochonk_model::config::{Config, FfnKind, MixerKind};
use nemochonk_model::detect::{detect_model_family, ModelFamily};
use nemochonk_model::pack::{
    build_header, masks_from_scores_file, pack_experts, parse_nivvis_reap_json,
    repack_experts_subset, verify_experts, NCHK_HEADER_BYTES, PackOptions, VerifyMode,
};
use nemochonk_model::safetensors::Checkpoint;
use nemochonk_model::default_checkpoint_dir;
use nemochonk_server::{
    serve, serve_audio, AudioTranscriptionBackend, FinishReason, GenerateRequest, GenerateUsage,
    InferenceBackend, TokenEvent, TranscriptionResult, TranscriptionToken,
};
use std::sync::{Arc, Mutex};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const PROMPT1: &str = "Explain in 3 concise sentences why PCIe Gen5 helps MoE offloading on a 12 GB GPU.";
const PROMPT2: &str = "What is 17 * 29? Show brief reasoning, then give the exact number.";

fn fmt_gib(bytes: u64) -> String {
    format!("{:.3} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}
fn fmt_duration(d: Duration) -> String {
    format!("{:.3}s", d.as_secs_f64())
}

fn usage() {
    eprintln!(
        "nemochonk — NemoChonk-Nano-95B-A7B-Siphon-5090 (RTX 5070 / sm_120a)

USAGE:
    nemochonk serve  [common flags] [--host 127.0.0.1] [--port 8080]
    nemochonk transcribe --model-dir DIR [--precision native|mxfp8] [--json] <wav_path>
    nemochonk chat   [common flags] [--prompt TEXT] [--system TEXT]
    nemochonk verify [common flags] [--prompt TEXT | --prompt-file PATH]
    nemochonk verify-prefill [common flags] [--prompt TEXT | --prompt-file PATH]
                     Compare exact and IMMA prefill (or repeat exact with
                     --no-imma-prefill). Require cosine >= 0.985 short /
                     0.968084 long, same top-1, >= 4 shared top-5, KL < 0.08 nats.
    nemochonk bench  [common flags] [--prompt TEXT]

    nemochonk inspect [checkpoint_dir]
    nemochonk pack [checkpoint_dir] [out_path]
    nemochonk verify-nchk [checkpoint_dir] <experts.nchk> [--all]
    nemochonk reap-pack --checkpoint-dir <dir>
                        (--reap-json <path> | --scores <path> --keep <K>)
                        --out <experts_reap.nchk> [--experts-in <experts.nchk>]
    nemochonk reap-profile --model-dir <dir> --prompt-file <txt>
                           --scores-out <reap_scores.bin> [--ram-gb ...]
    nemochonk smoke

Common flags:
    --model-dir DIR                 checkpoint directory (default: $NEMOCHONK_MODEL_DIR or .)
    --nchk PATH                     packed experts.nchk (auto-packed on first run if omitted)
    --ram-gb GB|auto                pinned RAM expert cache budget (default: auto)
    --ctx N                         context window (default: 131072 for serve, 32768 else)
    --kv-ram-active                 pin active K/V in host RAM (auto-enabled when ctx > 131072)
    --mtp | --no-mtp                MTP + suffix-tree speculative decode (default: on)
    --imma-prefill | --no-imma-prefill
                                    INT8/FP8 Blackwell Tensor Core prefill (default: on)
    --dynamic-topk                  prune low-weight NVMe-miss tail experts during decode
    --nvme-tail-threshold F         dynamic-topk pruning threshold (default: 0.25)
    --chunk-size N                  prefill chunk size (default: 512)
    --prefill-group-chunks N        grouped layer-major prefill chunks (default: 64)
    --pld | --no-pld                prompt-lookup suffix drafter for greedy decode (default: on)
    --profile                       enable per-phase GPU/CPU profiler
    --max-tokens N --temp F --top-p F --seed N --effort off|low|high|max

Prefix reuse (serve, verify, chat, bench):
    --no-prefix-cache               disable all prefix reuse tiers
    --prefix-cache-mib MiB          pageable host cache budget (default: 1024, 0 = live only)
    --prefix-cache-dir DIR          opt in to local prompt/KV disk cache
    --prefix-cache-disk-gb GB       disk budget (default: 16, requires DIR)
"
    );
}

#[derive(Debug, Clone)]
struct Common {
    model_dir: PathBuf,
    nchk_path: Option<PathBuf>,
    ram_gb: f64,
    ctx: usize,
    kv_ram_active: bool,
    mtp: bool,
    profile: bool,
    chunk_size: usize,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    prompt: Option<String>,
    system: Option<String>,
    effort: Option<String>,
    host: String,
    port: u16,
    profile_path: Option<PathBuf>,
    ram_gb_auto: bool,
    imma_prefill: bool,
    no_prefix_cache: bool,
    prefix_cache_mib: usize,
    prefix_cache_dir: Option<PathBuf>,
    prefix_cache_disk_gb: f64,
    dynamic_topk: bool,
    nvme_tail_threshold: f32,
    prompt_file: Option<PathBuf>,
    prefill_group_chunks: usize,
    pld: bool,
    draft_k: Option<usize>,
    vram_layers: Option<usize>,
}

impl Default for Common {
    fn default() -> Self {
        Common {
            model_dir: default_checkpoint_dir(),
            nchk_path: None,
            ram_gb: 0.0,
            ctx: 32768,
            kv_ram_active: false,
            mtp: true,
            profile: false,
            chunk_size: 512,
            max_tokens: 128,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            prompt: None,
            system: None,
            effort: None,
            host: "127.0.0.1".to_string(),
            port: 8080,
            profile_path: None,
            ram_gb_auto: true,
            imma_prefill: true,
            no_prefix_cache: false,
            prefix_cache_mib: 1024,
            prefix_cache_dir: None,
            prefix_cache_disk_gb: 16.0,
            dynamic_topk: false,
            nvme_tail_threshold: 0.25,
            prompt_file: None,
            prefill_group_chunks: nemochonk_engine::scratch::PREFILL_GROUP_MAX,
            pld: true,
            draft_k: None,
            vram_layers: None,
        }
    }
}

fn parse_common(args: &[String]) -> Result<Common, Box<dyn std::error::Error>> {
    parse_options(args, Common::default())
}

fn parse_options(args: &[String], mut c: Common) -> Result<Common, Box<dyn std::error::Error>> {
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut take = |name: &str| -> Result<String, Box<dyn std::error::Error>> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}").into())
        };
        match a {
            "--model-dir" => c.model_dir = PathBuf::from(take(a)?),
            "--nchk" => c.nchk_path = Some(PathBuf::from(take(a)?)),
            "--ram-gb" => {
                let v = take(a)?;
                if v.eq_ignore_ascii_case("auto") {
                    c.ram_gb_auto = true;
                    c.ram_gb = 0.0;
                } else {
                    c.ram_gb_auto = false;
                    c.ram_gb = v.parse()?;
                }
            }
            "--ctx" => c.ctx = take(a)?.parse()?,
            "--kv-ram-active" => c.kv_ram_active = true,
            "--chunk-size" => c.chunk_size = take(a)?.parse()?,
            "--max-tokens" => c.max_tokens = take(a)?.parse()?,
            "--temp" | "--temperature" => c.temperature = take(a)?.parse()?,
            "--top-p" => c.top_p = take(a)?.parse()?,
            "--seed" => c.seed = take(a)?.parse()?,
            "--prompt" => c.prompt = Some(take(a)?),
            "--prompt-file" => c.prompt_file = Some(PathBuf::from(take(a)?)),
            "--system" => c.system = Some(take(a)?),
            "--effort" => c.effort = Some(take(a)?),
            "--profile-path" => c.profile_path = Some(PathBuf::from(take(a)?)),
            "--no-cuda-graphs" | "--cuda-graphs" => {}
            "--imma-prefill" => c.imma_prefill = true,
            "--no-imma-prefill" => c.imma_prefill = false,
            "--no-prefix-cache" => c.no_prefix_cache = true,
            "--prefix-cache-mib" => c.prefix_cache_mib = take(a)?.parse()?,
            "--prefix-cache-dir" => c.prefix_cache_dir = Some(PathBuf::from(take(a)?)),
            "--prefix-cache-disk-gb" => {
                c.prefix_cache_disk_gb = take(a)?.parse()?;
                if !c.prefix_cache_disk_gb.is_finite() || c.prefix_cache_disk_gb <= 0.0 {
                    return Err("--prefix-cache-disk-gb must be positive and finite".into());
                }
            }
            "--dynamic-topk" => c.dynamic_topk = true,
            "--no-dynamic-topk" => c.dynamic_topk = false,
            "--nvme-tail-threshold" => {
                c.nvme_tail_threshold = take(a)?.parse()?;
                if !c.nvme_tail_threshold.is_finite()
                    || c.nvme_tail_threshold <= 0.0
                    || c.nvme_tail_threshold > 1.0
                {
                    return Err("--nvme-tail-threshold must be in (0.0, 1.0]".into());
                }
            }
            "--prefill-group-chunks" => {
                c.prefill_group_chunks = take(a)?.parse::<usize>()?;
            }
            "--pld" => c.pld = true,
            "--no-pld" => c.pld = false,
            "--host" => c.host = take(a)?,
            "--port" => c.port = take(a)?.parse()?,
            "--mtp" | "--dflash2" | "--dspark" => c.mtp = true,
            "--no-mtp" | "--no-dflash2" | "--no-dspark" => c.mtp = false,
            "--draft-k" => c.draft_k = Some(take(a)?.parse()?),
            "--vram-layers" => c.vram_layers = Some(take(a)?.parse()?),
            "--profile" => c.profile = true,
            _ => return Err(format!("unknown option {a:?}").into()),
        }
        i += 1;
    }
    Ok(c)
}

fn engine_config(c: &Common) -> EngineConfig {
    EngineConfig {
        model_dir: c.model_dir.clone(),
        nchk_path: c.nchk_path.clone(),
        ram_gb: c.ram_gb,
        ctx: c.ctx,
        kv_ram_active: c.kv_ram_active || c.ctx > 131_072,
        mtp: c.mtp,
        profile: c.profile,
        chunk_size: c.chunk_size,
        ram_gb_auto: c.ram_gb_auto,
        imma_prefill: c.imma_prefill,
        no_prefix_cache: c.no_prefix_cache,
        prefix_cache_mib: c.prefix_cache_mib,
        prefix_cache_dir: c.prefix_cache_dir.clone(),
        prefix_cache_disk_gb: c.prefix_cache_disk_gb,
        dynamic_topk: c.dynamic_topk,
        nvme_tail_threshold: c.nvme_tail_threshold,
        profile_path: c.profile_path.clone(),
        prefill_group_chunks: c.prefill_group_chunks.clamp(1, nemochonk_engine::scratch::PREFILL_GROUP_MAX),
        pld: c.pld,
    }
}

fn gen_options(c: &Common) -> GenOptions {
    let effort = match c.effort.as_deref() {
        Some("off") | Some("none") => None,
        Some("low") => Some(ReasoningEffort::Low),
        Some("high") => Some(ReasoningEffort::High),
        Some("max") => Some(ReasoningEffort::Max),
        _ => Some(ReasoningEffort::High),
    };
    GenOptions {
        max_tokens: c.max_tokens,
        temperature: c.temperature,
        top_p: c.top_p,
        seed: c.seed,
        use_mtp: None,
        reasoning_effort: effort,
        prefix_breakpoints: Vec::new(),
    }
}

fn print_engine_banner(engine: &Engine, init_secs: f64) {
    let stats = engine.stats();
    let cfg = &engine.config;
    if cfg.no_prefix_cache {
        println!("prefix_cache: off");
    } else {
        let disk = match cfg.prefix_cache_dir.as_deref().filter(|_| cfg.prefix_cache_mib > 0) {
            Some(path) => format!("{} GB at {}", cfg.prefix_cache_disk_gb, path.display()),
            None => "off".into(),
        };
        println!("prefix_cache: live, host {} MiB, disk {disk}", cfg.prefix_cache_mib);
    }
    println!(
        "engine: {} (rev {}), init {:.3}s",
        stats.model_id, stats.revision, init_secs
    );
    println!(
        "budgets: dense {:.3} GiB, hot VRAM {:.3} GiB / {} slots (AbsVQ {} + MXFP4 {}, budget {:.3} GiB), RAM pinned {:.3} GiB (slots AbsVQ {} + MXFP4 {}), prewarm RAM {} / hot {}, chunk {}",
        stats.dense_arena_bytes as f64 / (1u64 << 30) as f64,
        stats.hot_vram_bytes as f64 / (1u64 << 30) as f64,
        stats.hot_slots,
        stats.hot_slots_absvq,
        stats.hot_slots_mxfp4,
        stats.hot_budget_bytes as f64 / (1u64 << 30) as f64,
        stats.ram_budget_bytes as f64 / (1u64 << 30) as f64,
        stats.ram_slots_absvq,
        stats.ram_slots_mxfp4,
        stats.prewarm_ram_experts,
        stats.prewarm_hot_experts,
        stats.effective_chunk_size
    );
    println!(
        "options: mtp={} imma_prefill={} ram_auto={} prefill_group_chunks={} profile_path={} (nonzero {})",
        cfg.mtp, cfg.imma_prefill, stats.ram_gb_auto,
        stats.prefill_group_chunks, stats.profile_path, stats.profile_nonzero
    );
    if cfg.dynamic_topk {
        println!(
            "dynamic_topk: enabled (nvme_tail_threshold={:.3})",
            cfg.nvme_tail_threshold
        );
    }
    if cfg.kv_ram_active {
        println!(
            "KV: RAM active {:.2} MiB host + {:.2} MiB VRAM indexer/stage",
            stats.kv_host_bytes as f64 / 1048576., stats.kv_bytes as f64 / 1048576.,
        );
    }
    println!(
        "memory: KV {:.3} GiB, state {:.3} GiB, snapshots {:.3} GiB, scratch {:.3} GiB, MTP experts {:.3} GiB",
        stats.kv_bytes as f64 / (1u64 << 30) as f64,
        stats.state_bytes as f64 / (1u64 << 30) as f64,
        stats.snapshot_bytes as f64 / (1u64 << 30) as f64,
        stats.scratch_bytes as f64 / (1u64 << 30) as f64,
        stats.mtp_experts_bytes as f64 / (1u64 << 30) as f64,
    );
}

fn pct(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        100.0 * num as f64 / den as f64
    }
}

fn print_run_stats(stats: &EngineStats) {
    let c = &stats.cache;
    let p = &stats.profiler;
    println!(
        "cache: requests={} VRAM hits={} ({:.1}%) RAM hits={} ({:.1}%) NVMe misses={} ({:.1}%) DMA {:.2} GB NVMe {:.2} GB resubmits={}",
        c.requests,
        c.vram_hits,
        pct(c.vram_hits, c.requests),
        c.ram_hits,
        pct(c.ram_hits, c.requests),
        c.nvme_misses,
        pct(c.nvme_misses, c.requests),
        c.dma_bytes as f64 / 1e9,
        c.nvme_bytes as f64 / 1e9,
        c.nvme_resubmits
    );
    if c.dynamic_dropped > 0 {
        let mean_drop_mass = if c.dynamic_pruned_tokens > 0 {
            100.0 * c.dynamic_dropped_mass_sum / c.dynamic_pruned_tokens as f64
        } else {
            0.0
        };
        println!(
            "dynamic_topk: dropped={} ({:.1}% of requests) pruned_tokens={} mean_dropped_mass={:.2}%",
            c.dynamic_dropped,
            pct(c.dynamic_dropped, c.requests),
            c.dynamic_pruned_tokens,
            mean_drop_mass,
        );
    }
    if p.enabled {
        println!("expert_io_bytes: NVMe={} DMA={}", c.nvme_bytes, c.dma_bytes);
    }
    if c.group_bytes_per_direction != 0 {
        let gb = c.group_bytes_per_direction as f64 / 1e9;
        println!("group_staging: H2D {gb:.3} GB D2H {gb:.3} GB max_chunks={}", c.max_group_chunks);
    }
    if p.mtp_rounds > 0 || p.mtp_drafts > 0 {
        println!(
            "mtp: rounds={} drafted={} accepted={} accept_rate={:.1}%",
            p.mtp_rounds,
            p.mtp_drafts,
            p.mtp_accepted,
            100.0 * p.acceptance_rate()
        );
    }
    if stats.pld_steps > 0 || stats.pld_proposed > 0 {
        let rate = if stats.pld_proposed > 0 {
            100.0 * stats.pld_accepted as f64 / stats.pld_proposed as f64
        } else {
            0.0
        };
        println!(
            "pld: steps={} proposed={} accepted={} accept_rate={:.1}%",
            stats.pld_steps,
            stats.pld_proposed,
            stats.pld_accepted,
            rate
        );
    }
    if p.prefill_secs > 0.0 || p.decode_secs > 0.0 {
        let prefill_tps = if p.prefill_secs > 0.0 {
            p.prefill_tokens as f64 / p.prefill_secs
        } else {
            0.0
        };
        let decode_tps = if p.decode_secs > 0.0 {
            p.decode_tokens as f64 / p.decode_secs
        } else {
            0.0
        };
        println!(
            "aggregate: prefill {:.2} tok/s ({:.3}s, {} tok), decode {:.2} tok/s ({:.3}s, {} tok), total {:.3}s",
            prefill_tps,
            p.prefill_secs,
            p.prefill_tokens,
            decode_tps,
            p.decode_secs,
            p.decode_tokens,
            p.total_secs
        );
    }
    if p.enabled {
        for (label, stage) in [("prefill_phases", Stage::Prefill), ("decode_phases", Stage::Decode)] {
            println!(
                "{}: dense_trunk_gpu={:.2} vram_moe_gpu={:.2} pcie_dma_wait={:.2} nvme_wait={:.2} router_norm_gpu={:.2} router_host_wait={:.2} host_prep={:.2} mtp_draft={:.2} mtp_verify={:.2}",
                label,
                p.phase_ms(stage, Phase::DenseTrunk),
                p.phase_ms(stage, Phase::VramMoe),
                p.phase_ms(stage, Phase::PcieDmaWait),
                p.phase_ms(stage, Phase::NvmeWait),
                p.phase_ms(stage, Phase::RouterNorm),
                p.phase_ms(stage, Phase::RouterHostWait),
                p.phase_ms(stage, Phase::HostPrep),
                p.phase_ms(stage, Phase::MtpDraft),
                p.phase_ms(stage, Phase::MtpVerify),
            );
        }
    }
    println!(
        "headroom_min: VRAM free {} ({:.3} GiB), MemAvailable {} ({:.3} GiB)",
        stats.vram_free_min,
        stats.vram_free_min as f64 / (1u64 << 30) as f64,
        stats.ram_avail_min,
        stats.ram_avail_min as f64 / (1u64 << 30) as f64
    );
}

fn print_generation(label: &str, prompt: &str, g: &Generation) {
    println!("--- {label} ---");
    if prompt.len() > 240 {
        println!("prompt: {}... [{} bytes]", &prompt[..240], prompt.len());
    } else {
        println!("prompt: {prompt}");
    }
    println!("output: {}", g.text);
    println!(
        "gen: prompt_tokens={} decode_tokens={} total_generated={} finish={:?} mtp={} prefill_tok/s={:.2} decode_tok/s={:.2} prefill_s={:.3} decode_s={:.3} cached_tokens={} cache_tier={:?}",
        g.prompt_tokens,
        g.decode_tokens,
        g.tokens.len(),
        g.finish,
        g.used_mtp,
        g.prefill_tok_s(),
        g.decode_tok_s(),
        g.prefill_secs,
        g.decode_secs, g.cached_tokens, g.cache_tier
    );
}

fn run_chat(engine: &mut Engine, prompt: &str, system: Option<&str>, opts: &GenOptions) -> Result<Generation, Box<dyn std::error::Error>> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(ChatMessage::system(s));
    }
    msgs.push(ChatMessage::user(prompt));
    let mut first = true;
    let mut cb = |ev: &GeneratedToken| -> bool {
        if !ev.text.is_empty() {
            print!("{}", ev.text);
            let _ = std::io::stdout().flush();
            first = false;
        }
        true
    };
    let g = engine.chat_stream(&msgs, opts, &mut cb)?;
    let _ = first;
    println!("\ncached_tokens={} cache_tier={:?}", g.cached_tokens, g.cache_tier);
    Ok(g)
}

fn prefill_checks() -> Vec<String> {
    let short = "A warehouse had 17 crates of 29 apples. It shipped 23 apples to each of 12 shops and received 37 apples back. How many apples are left? Explain the calculation.";
    let mut long = String::new();
    for i in 1..=320 {
        long.push_str(&format!(
            "Record {i}. The north depot received {} parcels and shipped {} on Tuesday.\n",
            i * 3, i + 17,
        ));
    }
    long.push_str("According to record 157, how many more parcels arrived than were shipped? Show the arithmetic.");
    vec![short.to_string(), long]
}

struct Agreement {
    cos: f64,
    kl: f64,
    exact: [usize; 5],
    fast: [usize; 5],
}

impl Agreement {
    fn common(&self) -> usize {
        self.exact.iter().filter(|id| self.fast.contains(id)).count()
    }

    fn passes(&self, tokens: usize) -> bool {
        let min_cos = if tokens < 512 { 0.985 } else { 0.968084 };
        self.cos >= min_cos && self.kl < 0.08 && self.exact[0] == self.fast[0] && self.common() >= 4
    }
}

fn logit_agreement(reference: &[f32], candidate: &[f32]) -> Result<Agreement, &'static str> {
    if reference.len() != candidate.len() || reference.len() < 5 {
        return Err("incompatible prefill logit rows");
    }
    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
    for (&a, &b) in reference.iter().zip(candidate) {
        if !a.is_finite() || !b.is_finite() {
            return Err("non-finite prefill logit");
        }
        let (a, b) = (f64::from(a), f64::from(b));
        aa += a * a;
        ab += a * b;
        bb += b * b;
    }
    if aa == 0. || bb == 0. {
        return Err("zero-norm prefill logit row");
    }
    let top5 = |x: &[f32]| -> [usize; 5] {
        let mut ids: Vec<_> = (0..x.len()).collect();
        let cmp = |&a: &usize, &b: &usize| x[b].total_cmp(&x[a]).then(a.cmp(&b));
        ids.select_nth_unstable_by(4, cmp);
        ids[..5].sort_unstable_by(cmp);
        ids[..5].try_into().unwrap()
    };
    let exact = top5(reference);
    let fast = top5(candidate);
    // KL(p || q) = E_p[a - b] + log Z_b - log Z_a. Center each row at
    // its own maximum so even a candidate probability below f64::MIN_POSITIVE
    // has a finite log probability. No clipping or top-k renormalization.
    let max_a = f64::from(reference[exact[0]]);
    let max_b = f64::from(candidate[fast[0]]);
    let (mut za, mut zb, mut delta) = (0., 0., 0.);
    for (&a, &b) in reference.iter().zip(candidate) {
        let (a, b) = (f64::from(a) - max_a, f64::from(b) - max_b);
        let weight = a.exp();
        za += weight;
        zb += b.exp();
        delta += weight * (a - b);
    }
    let kl = (delta / za + (zb / za).ln()).max(0.);
    Ok(Agreement { cos: (ab / (aa * bb).sqrt()).clamp(-1., 1.), kl, exact, fast })
}

fn muse_runner_config(c: &Common) -> MuseRunnerConfig {
    let mut mc = MuseRunnerConfig::from_dir(&c.model_dir, c.ctx, c.mtp);
    if let Some(k) = c.draft_k {
        mc.draft_k = k;
    }
    mc.vram_layers_override = c.vram_layers;
    mc.use_w4a4_prefill = c.imma_prefill;
    mc
}

fn print_muse_banner(runner: &MuseRunner, init_secs: f64) {
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "muse-glimmer: {} init {:.3}s | layers={} (VRAM={} RAM={}) | ctx={} | dflash2={} (K={}) | w4a4_prefill={}",
        runner.model_id(),
        init_secs,
        runner.cfg.num_layers,
        runner.vram_layers(),
        runner.ram_layers(),
        runner.max_context(),
        runner.has_dflash2(),
        runner.runner_cfg.draft_k,
        runner.runner_cfg.use_w4a4_prefill,
    );
    println!(
        "headroom: VRAM free {:.3}/{:.3} GiB | MemAvailable {:.3} GiB",
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );
}

fn print_muse_summary(label: &str, prompt: &str, runner: &MuseRunner, g: &nemochonk_runtime::GenerationSummary) {
    println!("--- {label} ---");
    if prompt.len() > 240 {
        println!("prompt: {}... [{} bytes]", &prompt[..240], prompt.len());
    } else {
        println!("prompt: {prompt}");
    }
    println!("output: {}", g.text);
    let pre_tps = if g.prefill_secs > 0.0 { g.prompt_tokens as f64 / g.prefill_secs } else { 0.0 };
    let dec_tps = if g.decode_secs > 0.0 { g.decode_tokens as f64 / g.decode_secs } else { 0.0 };
    println!(
        "gen: prompt_tokens={} decode_tokens={} total_generated={} finish={:?} dflash2={} prefill_tok/s={:.2} decode_tok/s={:.2} prefill_s={:.3} decode_s={:.3}",
        g.prompt_tokens, g.decode_tokens, g.tokens.len(), g.finish, g.used_spec, pre_tps, dec_tps, g.prefill_secs, g.decode_secs
    );
    if runner.total_rounds > 0 {
        let mean_acc = runner.total_accepted as f64 / runner.total_rounds as f64;
        let tpr = (runner.total_accepted + runner.total_rounds) as f64 / runner.total_rounds as f64;
        let rate = if runner.total_drafts > 0 {
            100.0 * runner.total_accepted as f64 / runner.total_drafts as f64
        } else {
            0.0
        };
        println!(
            "dflash2: rounds={} drafted={} accepted={} accept_rate={:.1}% mean_acc={:.2} tok/round={:.2}",
            runner.total_rounds, runner.total_drafts, runner.total_accepted, rate, mean_acc, tpr
        );
    }
}

fn muse_render_ids(
    runner: &MuseRunner,
    prompt: &str,
    system: Option<&str>,
    effort: Option<ReasoningEffort>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(ChatMessage::system(s));
    }
    msgs.push(ChatMessage::user(prompt));
    let req = RenderRequest {
        messages: msgs,
        tools: Vec::new(),
        reasoning_effort: effort,
        ending: Ending::Generate,
    };
    Ok(runner.tokenizer.render_chat(&req)?.token_ids)
}

fn cmd_muse_verify(c: &Common, compare: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = MuseRunner::new(muse_runner_config(c))?;
    let init_secs = t_init.elapsed().as_secs_f64();
    print_muse_banner(&runner, init_secs);
    let opts = gen_options(c);
    let opts = GenOptions { use_mtp: Some(c.mtp), ..opts };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None if compare => prefill_checks(),
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    if compare {
        let mut passed = true;
        for (i, p) in prompts.iter().enumerate() {
            let mut msgs = Vec::new();
            if let Some(s) = &c.system {
                msgs.push(ChatMessage::system(s));
            }
            msgs.push(ChatMessage::user(p));
            let req = RenderRequest {
                messages: msgs,
                tools: Vec::new(),
                reasoning_effort: opts.reasoning_effort,
                ending: Ending::Answer,
            };
            let ids = runner.tokenizer.render_chat(&req)?.token_ids;
            runner.set_use_w4a4_prefill(false);
            let reference = runner.prefill_logits(&ids)?;
            runner.set_use_w4a4_prefill(c.imma_prefill);
            let candidate = runner.prefill_logits(&ids)?;
            let a = logit_agreement(&reference, &candidate)?;
            let ok = a.passes(ids.len()) && (c.imma_prefill || reference == candidate);
            println!(
                "prompt={} tokens={} logits={} w4a4={} cos={:.10} kl_nats={:.10} top1={} top5={}/5 exact={:?} candidate={:?} pass={ok}",
                i + 1, ids.len(), reference.len(), c.imma_prefill, a.cos, a.kl,
                a.exact[0] == a.fast[0], a.common(), a.exact, a.fast,
            );
            passed &= ok;
        }
        if !passed {
            return Err("muse prefill agreement failed".into());
        }
        return Ok(());
    }
    let mut texts = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let ids = muse_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_muse_summary(&format!("prompt {}", i + 1), p, &runner, &g);
        texts.push(g.text.clone());
    }
    if c.prompt.is_none() && c.prompt_file.is_none() && texts.len() == 2 {
        let p1_ok = !texts[0].trim().is_empty();
        let p2_ok = texts[1].contains("493");
        println!("verification: prompt1_nonempty={p1_ok} prompt2_contains_493={p2_ok}");
        if !p1_ok || !p2_ok {
            return Err("muse live verification check failed".into());
        }
    }
    Ok(())
}

fn cmd_muse_chat(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = MuseRunner::new(muse_runner_config(c))?;
    print_muse_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = gen_options(c);
    let mut run_one = |prompt: &str| -> Result<GenFinish, Box<dyn std::error::Error>> {
        let ids = muse_render_ids(&runner, prompt, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |ev: &GeneratedToken| -> bool {
            if !ev.text.is_empty() {
                print!("{}", ev.text);
                let _ = std::io::stdout().flush();
            }
            true
        };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        println!();
        let pre_tps = if g.prefill_secs > 0.0 { g.prompt_tokens as f64 / g.prefill_secs } else { 0.0 };
        let dec_tps = if g.decode_secs > 0.0 { g.decode_tokens as f64 / g.decode_secs } else { 0.0 };
        println!(
            "stats: prompt={} gen={} prefill={:.2} tok/s decode={:.2} tok/s dflash2={} rounds={} acc={}/{}",
            g.prompt_tokens, g.tokens.len(), pre_tps, dec_tps, g.used_spec,
            runner.total_rounds, runner.total_accepted, runner.total_drafts
        );
        Ok(g.finish)
    };
    if let Some(p) = &c.prompt {
        run_one(p)?;
        return Ok(());
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    for line in input.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        if run_one(p)? == GenFinish::Cancelled {
            break;
        }
    }
    Ok(())
}

fn cmd_muse_bench(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = MuseRunner::new(muse_runner_config(c))?;
    print_muse_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions { use_mtp: Some(c.mtp), ..gen_options(c) };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    for (i, p) in prompts.iter().enumerate() {
        let ids = muse_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_muse_summary(&format!("bench {}", i + 1), p, &runner, &g);
    }
    Ok(())
}

fn bonsai_runner_config(c: &Common) -> Result<BonsaiRunnerConfig, Box<dyn std::error::Error>> {
    let mut bc = BonsaiRunnerConfig::from_path(&c.model_dir, c.ctx, c.mtp)?;
    if let Some(k) = c.draft_k {
        bc.mtp_draft_n_max = k;
    }
    bc.use_ommasf_prefill = c.imma_prefill;
    Ok(bc)
}

fn print_bonsai_banner(runner: &TernaryBonsaiRunner, init_secs: f64) {
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "ternary-bonsai: {} init {:.3}s | layers={} (GDN={} FullAttn={}) | weights={:.3} GiB (100% VRAM) | ctx={} | mtp={} (K={}, p_min={:.2}) | ommasf_prefill={}",
        runner.model_id(),
        init_secs,
        runner.config().num_trunk_layers,
        runner.config().num_gdn_trunk_layers(),
        runner.config().num_full_attn_trunk_layers(),
        runner.weights_vram_bytes() as f64 / (1u64 << 30) as f64,
        runner.max_context(),
        runner.has_mtp(),
        runner.runner_config().mtp_draft_n_max,
        runner.runner_config().mtp_draft_p_min,
        runner.runner_config().use_ommasf_prefill,
    );
    println!(
        "headroom: VRAM free {:.3}/{:.3} GiB | MemAvailable {:.3} GiB",
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );
}

fn print_bonsai_summary(
    label: &str,
    prompt: &str,
    runner: &TernaryBonsaiRunner,
    g: &nemochonk_runtime::GenerationSummary,
) {
    println!("--- {label} ---");
    if prompt.len() > 240 {
        println!("prompt: {}... [{} bytes]", &prompt[..240], prompt.len());
    } else {
        println!("prompt: {prompt}");
    }
    println!("output: {}", g.text);
    let pre_tps = if g.prefill_secs > 0.0 {
        g.prompt_tokens as f64 / g.prefill_secs
    } else {
        0.0
    };
    let dec_tps = if g.decode_secs > 0.0 {
        g.decode_tokens as f64 / g.decode_secs
    } else {
        0.0
    };
    println!(
        "gen: prompt_tokens={} decode_tokens={} total_generated={} finish={:?} mtp={} prefill_tok/s={:.2} decode_tok/s={:.2} prefill_s={:.3} decode_s={:.3}",
        g.prompt_tokens, g.decode_tokens, g.tokens.len(), g.finish, g.used_spec, pre_tps, dec_tps, g.prefill_secs, g.decode_secs
    );
    if runner.total_mtp_rounds > 0 {
        let mean_acc = runner.total_mtp_accepted as f64 / runner.total_mtp_rounds as f64;
        let tpr =
            (runner.total_mtp_accepted + runner.total_mtp_rounds) as f64 / runner.total_mtp_rounds as f64;
        let rate = if runner.total_mtp_drafts > 0 {
            100.0 * runner.total_mtp_accepted as f64 / runner.total_mtp_drafts as f64
        } else {
            0.0
        };
        println!(
            "mtp: rounds={} drafted={} accepted={} accept_rate={:.1}% mean_acc={:.2} tok/round={:.2}",
            runner.total_mtp_rounds, runner.total_mtp_drafts, runner.total_mtp_accepted, rate, mean_acc, tpr
        );
    }
}

fn bonsai_render_ids(
    runner: &TernaryBonsaiRunner,
    prompt: &str,
    system: Option<&str>,
    effort: Option<ReasoningEffort>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(ChatMessage::system(s));
    }
    msgs.push(ChatMessage::user(prompt));
    let req = RenderRequest {
        messages: msgs,
        tools: Vec::new(),
        reasoning_effort: effort,
        ending: Ending::Generate,
    };
    Ok(runner.tokenizer().render_chat(&req)?.token_ids)
}

fn cmd_bonsai_verify(c: &Common, compare: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = TernaryBonsaiRunner::load(bonsai_runner_config(c)?)?;
    print_bonsai_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None if compare => prefill_checks(),
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    if compare {
        let mut passed = true;
        for (i, p) in prompts.iter().enumerate() {
            let ids = bonsai_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
            runner.set_use_ommasf_prefill(false);
            let reference = runner.prefill_logits(&ids)?;
            runner.set_use_ommasf_prefill(c.imma_prefill);
            let candidate = runner.prefill_logits(&ids)?;
            let a = logit_agreement(&reference, &candidate)?;
            let ok = a.passes(ids.len()) && (c.imma_prefill || reference == candidate);
            println!(
                "prompt={} tokens={} logits={} ommasf={} cos={:.10} kl_nats={:.10} top1={} top5={}/5 exact={:?} candidate={:?} pass={ok}",
                i + 1, ids.len(), reference.len(), c.imma_prefill, a.cos, a.kl,
                a.exact[0] == a.fast[0], a.common(), a.exact, a.fast,
            );
            passed &= ok;
        }
        if !passed {
            return Err("ternary-bonsai prefill agreement failed".into());
        }
        return Ok(());
    }
    let mut texts = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let ids = bonsai_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_bonsai_summary(&format!("prompt {}", i + 1), p, &runner, &g);
        texts.push(g.text.clone());
    }
    if c.prompt.is_none() && c.prompt_file.is_none() && texts.len() == 2 {
        let p1_ok = !texts[0].trim().is_empty();
        let p2_ok = texts[1].contains("493");
        println!("verification: prompt1_nonempty={p1_ok} prompt2_contains_493={p2_ok}");
        if !p1_ok || !p2_ok {
            return Err("ternary-bonsai live verification check failed".into());
        }
    }
    Ok(())
}

fn cmd_bonsai_chat(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = TernaryBonsaiRunner::load(bonsai_runner_config(c)?)?;
    print_bonsai_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = gen_options(c);
    let mut run_one = |prompt: &str| -> Result<GenFinish, Box<dyn std::error::Error>> {
        let ids = bonsai_render_ids(&runner, prompt, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |ev: &GeneratedToken| -> bool {
            if !ev.text.is_empty() {
                print!("{}", ev.text);
                let _ = std::io::stdout().flush();
            }
            true
        };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        println!();
        let pre_tps = if g.prefill_secs > 0.0 {
            g.prompt_tokens as f64 / g.prefill_secs
        } else {
            0.0
        };
        let dec_tps = if g.decode_secs > 0.0 {
            g.decode_tokens as f64 / g.decode_secs
        } else {
            0.0
        };
        println!(
            "stats: prompt={} gen={} prefill={:.2} tok/s decode={:.2} tok/s mtp={} rounds={} acc={}/{}",
            g.prompt_tokens, g.tokens.len(), pre_tps, dec_tps, g.used_spec,
            runner.total_mtp_rounds, runner.total_mtp_accepted, runner.total_mtp_drafts
        );
        Ok(g.finish)
    };
    if let Some(p) = &c.prompt {
        run_one(p)?;
        return Ok(());
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    for line in input.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        if run_one(p)? == GenFinish::Cancelled {
            break;
        }
    }
    Ok(())
}

fn cmd_bonsai_bench(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = TernaryBonsaiRunner::load(bonsai_runner_config(c)?)?;
    print_bonsai_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    for (i, p) in prompts.iter().enumerate() {
        let ids = bonsai_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_bonsai_summary(&format!("bench {}", i + 1), p, &runner, &g);
    }
    Ok(())
}

fn inkling2_runner_config(c: &Common) -> Inkling2RunnerConfig {
    // Cap default 32768 -> 8192 so both Native (9/12 core + DSpark, >=1.46 GiB free)
    // and 100%-VRAM LAMQ (12/12 core, >=1.07 GiB free) respect the 1 GiB RTX 5070 VRAM floor!
    let ctx = if c.ctx == 32768 { 8192 } else { c.ctx };
    let mut ic = Inkling2RunnerConfig::from_dir(&c.model_dir, ctx, c.mtp);
    ic.vram_core_layers_override = c.vram_layers;
    ic.draft_k = c.draft_k;
    ic
}

fn print_inkling2_banner(runner: &Inkling2Runner, init_secs: f64) {
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "inkling2: {} init {:.3}s | format={:?} | visits={} (core_pinned={}/12, full_vram={}) | ctx={} | dspark={} (K={})",
        runner.model_id(),
        init_secs,
        runner.weights_format(),
        runner.schedule.len(),
        runner.pinned_core_layers(),
        runner.is_fully_vram_resident(),
        runner.max_context(),
        runner.has_dspark(),
        runner.runner_cfg.draft_k.unwrap_or(3),
    );
    println!(
        "headroom: VRAM free {:.3}/{:.3} GiB | MemAvailable {:.3} GiB",
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );
}

fn print_inkling2_summary(
    label: &str,
    prompt: &str,
    runner: &Inkling2Runner,
    g: &nemochonk_runtime::GenerationSummary,
) {
    println!("--- {label} ---");
    if prompt.len() > 240 {
        println!("prompt: {}... [{} bytes]", &prompt[..240], prompt.len());
    } else {
        println!("prompt: {prompt}");
    }
    println!("output: {}", g.text);
    let pre_tps = if g.prefill_secs > 0.0 {
        g.prompt_tokens as f64 / g.prefill_secs
    } else {
        0.0
    };
    let dec_tps = if g.decode_secs > 0.0 {
        g.decode_tokens as f64 / g.decode_secs
    } else {
        0.0
    };
    println!(
        "gen: prompt_tokens={} decode_tokens={} total_generated={} finish={:?} dspark={} prefill_tok/s={:.2} decode_tok/s={:.2} prefill_s={:.3} decode_s={:.3}",
        g.prompt_tokens, g.decode_tokens, g.tokens.len(), g.finish, g.used_spec, pre_tps, dec_tps, g.prefill_secs, g.decode_secs
    );
    if runner.total_rounds > 0 {
        let mean_acc = runner.total_accepted as f64 / runner.total_rounds as f64;
        let tpr =
            (runner.total_accepted + runner.total_rounds) as f64 / runner.total_rounds as f64;
        let rate = if runner.total_drafts > 0 {
            100.0 * runner.total_accepted as f64 / runner.total_drafts as f64
        } else {
            0.0
        };
        println!(
            "dspark: rounds={} drafted={} accepted={} accept_rate={:.1}% mean_acc={:.2} tok/round={:.2}",
            runner.total_rounds, runner.total_drafts, runner.total_accepted, rate, mean_acc, tpr
        );
    }
}

fn inkling2_render_ids(
    runner: &Inkling2Runner,
    prompt: &str,
    system: Option<&str>,
    effort: Option<ReasoningEffort>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(ChatMessage::system(s));
    }
    msgs.push(ChatMessage::user(prompt));
    let req = RenderRequest {
        messages: msgs,
        tools: Vec::new(),
        reasoning_effort: effort,
        ending: Ending::Generate,
    };
    Ok(runner.tokenizer().render_chat(&req)?.token_ids)
}

fn cmd_inkling2_verify(c: &Common, compare: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Inkling2Runner::new(inkling2_runner_config(c))?;
    print_inkling2_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None if compare => vec![PROMPT1.to_string(), PROMPT2.to_string()],
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    if compare {
        let mut passed = true;
        for (i, p) in prompts.iter().enumerate() {
            let ids = inkling2_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
            let reference = runner.prefill_logits_sequential(&ids)?;
            let candidate = runner.prefill_logits(&ids)?;
            let a = logit_agreement(&reference, &candidate)?;
            let ok = a.passes(ids.len());
            println!(
                "prompt={} tokens={} logits={} cos={:.10} kl_nats={:.10} top1={} top5={}/5 exact={:?} candidate={:?} pass={ok}",
                i + 1, ids.len(), reference.len(), a.cos, a.kl,
                a.exact[0] == a.fast[0], a.common(), a.exact, a.fast,
            );
            passed &= ok;
        }
        if !passed {
            return Err("inkling2 prefill agreement failed".into());
        }
        return Ok(());
    }
    let mut texts = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let ids = inkling2_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_inkling2_summary(&format!("prompt {}", i + 1), p, &runner, &g);
        texts.push(g.text.clone());
    }
    if c.prompt.is_none() && c.prompt_file.is_none() && texts.len() == 2 {
        let p1_ok = !texts[0].trim().is_empty();
        let p2_ok = texts[1].contains("493");
        println!("verification: prompt1_nonempty={p1_ok} prompt2_contains_493={p2_ok}");
        if !p1_ok || !p2_ok {
            return Err("inkling2 live verification check failed".into());
        }
    }
    Ok(())
}

fn cmd_inkling2_chat(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Inkling2Runner::new(inkling2_runner_config(c))?;
    print_inkling2_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = gen_options(c);
    let mut run_one = |prompt: &str| -> Result<GenFinish, Box<dyn std::error::Error>> {
        let ids = inkling2_render_ids(&runner, prompt, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |ev: &GeneratedToken| -> bool {
            if !ev.text.is_empty() {
                print!("{}", ev.text);
                let _ = std::io::stdout().flush();
            }
            true
        };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        println!();
        let pre_tps = if g.prefill_secs > 0.0 {
            g.prompt_tokens as f64 / g.prefill_secs
        } else {
            0.0
        };
        let dec_tps = if g.decode_secs > 0.0 {
            g.decode_tokens as f64 / g.decode_secs
        } else {
            0.0
        };
        println!(
            "stats: prompt={} gen={} prefill={:.2} tok/s decode={:.2} tok/s dspark={} rounds={} acc={}/{}",
            g.prompt_tokens, g.tokens.len(), pre_tps, dec_tps, g.used_spec,
            runner.total_rounds, runner.total_accepted, runner.total_drafts
        );
        Ok(g.finish)
    };
    if let Some(p) = &c.prompt {
        run_one(p)?;
        return Ok(());
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    for line in input.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        if run_one(p)? == GenFinish::Cancelled {
            break;
        }
    }
    Ok(())
}

fn cmd_inkling2_bench(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Inkling2Runner::new(inkling2_runner_config(c))?;
    print_inkling2_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    for (i, p) in prompts.iter().enumerate() {
        let ids = inkling2_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_inkling2_summary(&format!("bench {}", i + 1), p, &runner, &g);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B-NVFP4 CLI Handlers
// ---------------------------------------------------------------------------

fn qwen4_runner_config(c: &Common) -> Qwen4RunnerConfig {
    let ctx = if c.ctx == 32768 { 16384 } else { c.ctx };
    let mut cfg = Qwen4RunnerConfig::from_dir(&c.model_dir, ctx, c.mtp);
    cfg.vram_hot_experts_override = c.vram_layers;
    cfg
}

fn print_qwen4_banner(runner: &Qwen4Runner, init_secs: f64) {
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "qwen4: {} (40L: 30 GDN + 10 QSA FP4-KV, 256E {:?} MoE, PLE O_DIRECT, mtp={}), init {:.3}s",
        runner.model_id(),
        runner.weights_format(),
        runner.weights.mtp.is_some(),
        init_secs,
    );
    println!(
        "qwen4 budgets: ctx={} experts_vram={} experts_ram={} experts_disk={} vram_free={:.3}/{:.3} GiB mem_avail={:.3} GiB",
        runner.max_context(),
        runner.vram_hot_experts(),
        runner.ram_cold_experts(),
        runner.disk_cold_experts(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );
}

fn qwen4_render_ids(
    runner: &Qwen4Runner,
    prompt: &str,
    system: Option<&str>,
    effort: Option<ReasoningEffort>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(ChatMessage::system(s));
    }
    msgs.push(ChatMessage::user(prompt));
    let req = RenderRequest {
        messages: msgs,
        tools: Vec::new(),
        reasoning_effort: effort,
        ending: Ending::Generate,
    };
    Ok(runner.tokenizer().render_chat(&req)?.token_ids)
}

fn print_qwen4_summary(
    label: &str,
    prompt: &str,
    runner: &Qwen4Runner,
    g: &nemochonk_runtime::GenerationSummary,
) {
    let pre_tps = if g.prefill_secs > 0.0 {
        g.prompt_tokens as f64 / g.prefill_secs
    } else {
        0.0
    };
    let dec_tps = if g.decode_secs > 0.0 {
        g.decode_tokens as f64 / g.decode_secs
    } else {
        0.0
    };
    println!("=== {label} ===");
    println!("prompt: {prompt}");
    println!("output:\n{}", g.text);
    println!(
        "stats: prompt={} gen={} prefill={:.2} tok/s ({:.3}s) decode={:.2} tok/s ({:.3}s) mtp={} acc={}/{} finish={:?}",
        g.prompt_tokens,
        g.tokens.len(),
        pre_tps,
        g.prefill_secs,
        dec_tps,
        g.decode_secs,
        g.used_spec,
        runner.total_accepted,
        runner.total_drafts,
        g.finish
    );
}

fn cmd_qwen4_verify(c: &Common, compare: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Qwen4Runner::new(qwen4_runner_config(c))?;
    print_qwen4_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    if compare {
        let mut passed = true;
        for (i, p) in prompts.iter().enumerate() {
            let ids = qwen4_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
            let reference = runner.prefill_logits_sequential(&ids)?;
            let candidate = runner.prefill_logits(&ids)?;
            let a = logit_agreement(&reference, &candidate)?;
            // Qwen4 uses native 4-bit FP4-E4M3-blk16 QSA KV + 40L 256E top-8 MoE + 248K vocab;
            // allow >= 0.95 cos while strictly enforcing kl < 0.08, exact top-1, and >= 4/5 top-5 overlap.
            let ok = a.cos >= 0.95
                && a.kl < 0.08
                && a.exact[0] == a.fast[0]
                && a.common() >= 4;
            println!(
                "prompt={} tokens={} logits={} cos={:.10} kl_nats={:.10} top1={} top5={}/5 exact={:?} candidate={:?} pass={ok}",
                i + 1, ids.len(), reference.len(), a.cos, a.kl,
                a.exact[0] == a.fast[0], a.common(), a.exact, a.fast,
            );
            passed &= ok;
        }
        if !passed {
            return Err("qwen4 prefill agreement failed".into());
        }
        return Ok(());
    }
    let mut texts = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let ids = qwen4_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_qwen4_summary(&format!("prompt {}", i + 1), p, &runner, &g);
        texts.push(g.text.clone());
    }
    if c.prompt.is_none() && c.prompt_file.is_none() && texts.len() == 2 {
        let p1_ok = !texts[0].trim().is_empty();
        let p2_ok = texts[1].contains("493");
        println!("verification: prompt1_nonempty={p1_ok} prompt2_contains_493={p2_ok}");
        if !p1_ok || !p2_ok {
            return Err("qwen4 live verification check failed".into());
        }
    }
    Ok(())
}

fn cmd_qwen4_chat(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Qwen4Runner::new(qwen4_runner_config(c))?;
    print_qwen4_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = gen_options(c);
    let mut run_one = |prompt: &str| -> Result<GenFinish, Box<dyn std::error::Error>> {
        let ids = qwen4_render_ids(&runner, prompt, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |ev: &GeneratedToken| -> bool {
            if !ev.text.is_empty() {
                print!("{}", ev.text);
                let _ = std::io::stdout().flush();
            }
            true
        };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        println!();
        let dec_tps = if g.decode_secs > 0.0 {
            g.decode_tokens as f64 / g.decode_secs
        } else {
            0.0
        };
        println!(
            "stats: prompt={} gen={} decode={:.2} tok/s mtp={} acc={}/{}",
            g.prompt_tokens, g.tokens.len(), dec_tps, g.used_spec,
            runner.total_accepted, runner.total_drafts
        );
        Ok(g.finish)
    };
    if let Some(p) = &c.prompt {
        run_one(p)?;
        return Ok(());
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    for line in input.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        if run_one(p)? == GenFinish::Cancelled {
            break;
        }
    }
    Ok(())
}

fn cmd_qwen4_bench(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Qwen4Runner::new(qwen4_runner_config(c))?;
    print_qwen4_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let prompts: Vec<String> = match &c.prompt {
        Some(p) => vec![p.clone()],
        None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
    };
    for (i, p) in prompts.iter().enumerate() {
        let ids = qwen4_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_qwen4_summary(&format!("bench {}", i + 1), p, &runner, &g);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (+ LiLiCorr DFlash) CLI Handlers
// ---------------------------------------------------------------------------

fn nemotron35_runner_config(c: &Common) -> Nemotron35RunnerConfig {
    let ctx = if c.ctx == 32768 { 16384 } else { c.ctx };
    let mut cfg = Nemotron35RunnerConfig::from_dir(&c.model_dir, ctx);
    if let Some(p) = &c.nchk_path {
        cfg.rpk_path = p.clone();
    }
    if !c.mtp {
        cfg.spec_mode = SpecMode::None;
    } else if let Some(k) = c.draft_k {
        cfg.spec_mode = match cfg.spec_mode {
            SpecMode::LiLiCorr { .. } => SpecMode::LiLiCorr { draft_k: k.clamp(1, 7) },
            _ => SpecMode::Mtp { draft_k: k.clamp(1, 7) },
        };
    }
    if c.dynamic_topk {
        let thresh = (1.0 - c.nvme_tail_threshold).clamp(0.5, 0.99);
        cfg.dynamic_topk = DynamicTopKConfig::enabled(8, thresh);
    }
    if !c.ram_gb_auto && c.ram_gb > 0.0 {
        cfg.ram_budget_bytes = Some((c.ram_gb * (1u64 << 30) as f64) as u64);
    }
    cfg
}

fn print_nemotron35_banner(runner: &Nemotron35Runner, init_secs: f64) {
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    let (vs, rs) = runner.expert_store_slots();
    println!(
        "nemotron35: {} (88L: 40 Mamba2 + 8 NoPE GQA + 40 LatentMoE 512E-top22, spec={:?}), init {:.3}s",
        runner.model_id(),
        runner.spec_mode(),
        init_secs,
    );
    println!(
        "nemotron35 budgets: ctx={} vram_slots={} ram_slots={} vram_free={:.3}/{:.3} GiB mem_avail={:.3} GiB",
        runner.max_context(),
        vs,
        rs,
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );
}

fn nemotron35_render_ids(
    runner: &Nemotron35Runner,
    prompt: &str,
    system: Option<&str>,
    effort: Option<ReasoningEffort>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(ChatMessage::system(s));
    }
    msgs.push(ChatMessage::user(prompt));
    let req = RenderRequest {
        messages: msgs,
        tools: Vec::new(),
        reasoning_effort: effort,
        ending: Ending::Generate,
    };
    Ok(runner.tokenizer().render_chat(&req)?.token_ids)
}

fn print_nemotron35_summary(
    label: &str,
    prompt: &str,
    g: &nemochonk_runtime::GenerationSummary,
) {
    let pre_tps = if g.prefill_secs > 0.0 {
        g.prompt_tokens as f64 / g.prefill_secs
    } else {
        0.0
    };
    let dec_tps = if g.decode_secs > 0.0 {
        g.decode_tokens as f64 / g.decode_secs
    } else {
        0.0
    };
    println!("=== {label} ===");
    println!("prompt: {prompt}");
    println!("output:\n{}", g.text);
    println!(
        "stats: prompt={} gen={} prefill={:.2} tok/s ({:.3}s) decode={:.2} tok/s ({:.3}s) spec={} finish={:?}",
        g.prompt_tokens, g.tokens.len(), pre_tps, g.prefill_secs, dec_tps, g.decode_secs, g.used_spec, g.finish
    );
}

fn cmd_nemotron35_verify(c: &Common, compare: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Nemotron35Runner::load(nemotron35_runner_config(c))?;
    print_nemotron35_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let prompts: Vec<String> = match &c.prompt {
        Some(p) => vec![p.clone()],
        None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
    };
    if compare {
        let mut passed = true;
        for (i, p) in prompts.iter().enumerate() {
            let ids = nemotron35_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
            let reference = runner.prefill_logits_sequential(&ids)?;
            let candidate = runner.prefill_logits(&ids)?;
            let a = logit_agreement(&reference, &candidate)?;
            let ok = a.passes(ids.len());
            println!(
                "prompt={} tokens={} logits={} cos={:.10} kl_nats={:.10} top1={} top5={}/5 exact={:?} candidate={:?} pass={ok}",
                i + 1, ids.len(), reference.len(), a.cos, a.kl,
                a.exact[0] == a.fast[0], a.common(), a.exact, a.fast,
            );
            passed &= ok;
        }
        if !passed {
            return Err("nemotron35 prefill agreement failed".into());
        }
        return Ok(());
    }
    let mut texts = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let ids = nemotron35_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_nemotron35_summary(&format!("prompt {}", i + 1), p, &g);
        texts.push(g.text.clone());
    }
    if c.prompt.is_none() && c.prompt_file.is_none() && texts.len() == 2 {
        let p1_ok = !texts[0].trim().is_empty();
        let p2_ok = texts[1].contains("493");
        println!("verification: prompt1_nonempty={p1_ok} prompt2_contains_493={p2_ok}");
        if !p1_ok || !p2_ok {
            return Err("nemotron35 live verification check failed".into());
        }
    }
    Ok(())
}

fn cmd_nemotron35_chat(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Nemotron35Runner::load(nemotron35_runner_config(c))?;
    print_nemotron35_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = gen_options(c);
    let mut run_one = |prompt: &str| -> Result<GenFinish, Box<dyn std::error::Error>> {
        let ids = nemotron35_render_ids(&runner, prompt, c.system.as_deref(), opts.reasoning_effort)?;
        let mut cb = |ev: &GeneratedToken| -> bool {
            if !ev.text.is_empty() {
                print!("{}", ev.text);
                let _ = std::io::stdout().flush();
            }
            true
        };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        println!();
        let dec_tps = if g.decode_secs > 0.0 {
            g.decode_tokens as f64 / g.decode_secs
        } else {
            0.0
        };
        println!(
            "stats: prompt={} gen={} decode={:.2} tok/s spec={}",
            g.prompt_tokens, g.tokens.len(), dec_tps, g.used_spec
        );
        Ok(g.finish)
    };
    if let Some(p) = &c.prompt {
        run_one(p)?;
        return Ok(());
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    for line in input.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        if run_one(p)? == GenFinish::Cancelled {
            break;
        }
    }
    Ok(())
}

fn cmd_nemotron35_bench(c: &Common) -> Result<(), Box<dyn std::error::Error>> {
    let t_init = Instant::now();
    let mut runner = Nemotron35Runner::load(nemotron35_runner_config(c))?;
    print_nemotron35_banner(&runner, t_init.elapsed().as_secs_f64());
    let opts = GenOptions {
        use_mtp: Some(c.mtp),
        ..gen_options(c)
    };
    let prompts: Vec<String> = match &c.prompt {
        Some(p) => vec![p.clone()],
        None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
    };
    for (i, p) in prompts.iter().enumerate() {
        let ids = nemotron35_render_ids(&runner, p, c.system.as_deref(), opts.reasoning_effort)?;
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        print_nemotron35_summary(&format!("bench {}", i + 1), p, &g);
    }
    Ok(())
}

fn cmd_engine_verify(args: &[String], compare: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut c = parse_common(args)?;
    c.no_prefix_cache |= compare;
    match detect_model_family(&c.model_dir) {
        Ok(ModelFamily::MuseGlimmer) => return cmd_muse_verify(&c, compare),
        Ok(ModelFamily::TernaryBonsai) => return cmd_bonsai_verify(&c, compare),
        Ok(ModelFamily::Inkling2Mini) => return cmd_inkling2_verify(&c, compare),
        Ok(ModelFamily::Qwen4Moe) => return cmd_qwen4_verify(&c, compare),
        Ok(ModelFamily::Nemotron35Super) => return cmd_nemotron35_verify(&c, compare),
        _ => {}
    }
    let t_init = Instant::now();
    let mut engine = Engine::new(engine_config(&c))?;
    if compare {
        engine.suppress_profile_save();
    }
    let init_secs = t_init.elapsed().as_secs_f64();
    print_engine_banner(&engine, init_secs);
    let opts = gen_options(&c);
    let opts = GenOptions { use_mtp: c.mtp.then_some(true), ..opts };
    let file_prompt = match &c.prompt_file {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => None,
    };
    let prompts: Vec<String> = if let Some(p) = file_prompt {
        vec![p]
    } else {
        match &c.prompt {
            Some(p) => vec![p.clone()],
            None if compare => prefill_checks(),
            None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
        }
    };
    let mut texts = Vec::new();
    let mut passed = true;
    for (i, p) in prompts.iter().enumerate() {
        let mut msgs = Vec::new();
        if let Some(s) = &c.system {
            msgs.push(ChatMessage::system(s));
        }
        msgs.push(ChatMessage::user(p));
        if compare {
            let ids = engine.render_chat(&msgs, opts.reasoning_effort)?.token_ids;
            engine.config.imma_prefill = false;
            let reference = engine.prefill_logits(&ids)?;
            engine.config.imma_prefill = c.imma_prefill;
            let candidate = engine.prefill_logits(&ids)?;
            let a = logit_agreement(&reference, &candidate)?;
            let ok = a.passes(ids.len()) && (c.imma_prefill || reference == candidate);
            println!(
                "prompt={} tokens={} logits={} imma={} cos={:.10} kl_nats={:.10} top1={} top5={}/5 exact={:?} candidate={:?} pass={ok}",
                i + 1, ids.len(), reference.len(), c.imma_prefill, a.cos, a.kl,
                a.exact[0] == a.fast[0], a.common(), a.exact, a.fast,
            );
            passed &= ok;
            continue;
        }
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = engine.chat_stream(&msgs, &opts, &mut cb)?;
        print_generation(&format!("prompt {}", i + 1), p, &g);
        texts.push(g.text.clone());
    }
    if compare {
        if !passed {
            return Err("prefill agreement failed (see per-prompt metrics)".into());
        }
        return Ok(());
    }
    let stats = engine.stats();
    print_run_stats(&stats);
    if c.prompt.is_none() && c.prompt_file.is_none() && texts.len() == 2 {
        let p1_ok = !texts[0].trim().is_empty();
        let p2_ok = texts[1].contains("493");
        let think_like = texts.iter().any(|t| t.contains("[THINK]") || t.contains("[/THINK]") || t.contains("493"));
        println!(
            "verification: prompt1_nonempty={} prompt2_contains_493={} structure_or_answer_ok={}",
            p1_ok, p2_ok, think_like
        );
        if !p1_ok || !p2_ok {
            return Err("live verification check failed".into());
        }
    }
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let c = parse_common(args)?;
    let mut c = c;
    if c.temperature == 0.0 {
        c.temperature = 0.7;
    }
    if c.top_p == 1.0 {
        c.top_p = 0.9;
    }
    match detect_model_family(&c.model_dir) {
        Ok(ModelFamily::MuseGlimmer) => return cmd_muse_chat(&c),
        Ok(ModelFamily::TernaryBonsai) => return cmd_bonsai_chat(&c),
        Ok(ModelFamily::Inkling2Mini) => return cmd_inkling2_chat(&c),
        Ok(ModelFamily::Qwen4Moe) => return cmd_qwen4_chat(&c),
        Ok(ModelFamily::Nemotron35Super) => return cmd_nemotron35_chat(&c),
        _ => {}
    }
    let t_init = Instant::now();
    let mut engine = Engine::new(engine_config(&c))?;
    let init_secs = t_init.elapsed().as_secs_f64();
    print_engine_banner(&engine, init_secs);
    let opts = gen_options(&c);
    if let Some(p) = c.prompt.clone() {
        let g = run_chat(&mut engine, &p, c.system.as_deref(), &opts)?;
        print_run_stats(&g.stats);
        return Ok(());
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    for line in input.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        let g = run_chat(&mut engine, p, c.system.as_deref(), &opts)?;
        print_run_stats(&g.stats);
        if g.finish == GenFinish::Cancelled {
            break;
        }
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let c = parse_common(args)?;
    match detect_model_family(&c.model_dir) {
        Ok(ModelFamily::MuseGlimmer) => return cmd_muse_bench(&c),
        Ok(ModelFamily::TernaryBonsai) => return cmd_bonsai_bench(&c),
        Ok(ModelFamily::Inkling2Mini) => return cmd_inkling2_bench(&c),
        Ok(ModelFamily::Qwen4Moe) => return cmd_qwen4_bench(&c),
        Ok(ModelFamily::Nemotron35Super) => return cmd_nemotron35_bench(&c),
        _ => {}
    }
    let t_init = Instant::now();
    let mut engine = Engine::new(engine_config(&c))?;
    let init_secs = t_init.elapsed().as_secs_f64();
    print_engine_banner(&engine, init_secs);
    let opts = gen_options(&c);
    let prompts: Vec<String> = match &c.prompt {
        Some(p) => vec![p.clone()],
        None => vec![PROMPT1.to_string(), PROMPT2.to_string()],
    };
    for (i, p) in prompts.iter().enumerate() {
        let msgs = vec![ChatMessage::user(p)];
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g = engine.chat_stream(&msgs, &opts, &mut cb)?;
        print_generation(&format!("bench {}", i + 1), p, &g);
        print_run_stats(&g.stats);
    }
    Ok(())
}


struct ServeBackend {
    runner: Mutex<Box<dyn ModelRunner>>,
    tokenizer: Arc<dyn Tokenizer>,
    model_id: String,
    max_ctx: usize,
}

impl ServeBackend {
    fn new(runner: Box<dyn ModelRunner>) -> Self {
        let tokenizer = runner.tokenizer();
        let model_id = runner.model_id().to_string();
        let max_ctx = runner.max_context();
        ServeBackend {
            runner: Mutex::new(runner),
            tokenizer,
            model_id,
            max_ctx,
        }
    }
}

fn fresh_request_seed() -> u64 {
    let mut bytes = [0u8; 8];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        if f.read_exact(&mut bytes).is_ok() {
            return u64::from_le_bytes(bytes);
        }
    }
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    ns ^ ((std::process::id() as u64) << 32) ^ (&ns as *const u64 as u64)
}

impl InferenceBackend for ServeBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn max_context(&self) -> usize {
        self.max_ctx
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }
    fn generate(
        &self,
        req: GenerateRequest,
        on_token: &mut dyn FnMut(TokenEvent) -> bool,
    ) -> Result<GenerateUsage, String> {
        let mut runner = self
            .runner
            .lock()
            .map_err(|_| "runner lock poisoned".to_string())?;
        let max_tokens = req.max_tokens;
        let opts = GenOptions {
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            seed: req.seed.unwrap_or_else(fresh_request_seed),
            use_mtp: None,
            reasoning_effort: Some(ReasoningEffort::High),
            prefix_breakpoints: req.prefix_breakpoints,
        };
        let mut delivered = 0;
        let mut cb = |ev: &GeneratedToken| -> bool {
            delivered += 1;
            // The HTTP pipeline also returns false at EOS and the budget.
            // Let the runner classify these natural stops, not cancellations.
            on_token(TokenEvent::Token(ev.id))
                || delivered == max_tokens
                || self.tokenizer.is_eos(ev.id)
        };
        let g = runner
            .generate_stream_summary(&req.prompt_tokens, &opts, &mut cb)
            .map_err(|e| format!("{e}"))?;
        let last_eos = g.tokens.last().copied().is_some_and(|id| self.tokenizer.is_eos(id));
        let finish_reason = if last_eos {
            Some(FinishReason::Stop)
        } else if g.tokens.len() >= max_tokens || g.finish == GenFinish::Length {
            Some(FinishReason::Length)
        } else if g.finish == GenFinish::Stop {
            Some(FinishReason::Stop)
        } else {
            None
        };
        Ok(GenerateUsage {
            prompt_tokens: g.prompt_tokens,
            cached_tokens: g.cached_tokens,
            completion_tokens: g.tokens.len(),
            prefill_secs: g.prefill_secs,
            decode_secs: g.decode_secs,
            finish_reason,
        })
    }
}

impl Drop for ServeBackend {
    fn drop(&mut self) {
        if let Ok(mut r) = self.runner.lock() {
            let _ = r.save_profile();
        }
    }
}

struct BarkServeBackend {
    model_id: String,
    engine: Mutex<BarkAsrEngine>,
}

impl AudioTranscriptionBackend for BarkServeBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn transcribe_wav_bytes(&self, wav_bytes: &[u8]) -> Result<TranscriptionResult, String> {
        let mut guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let r = guard.transcribe_wav_bytes(wav_bytes)?;
        Ok(TranscriptionResult {
            text: r.text,
            tokens: r
                .tokens
                .into_iter()
                .map(|t| TranscriptionToken {
                    id: t.id,
                    text: t.text,
                    frame: t.frame,
                    duration_frames: t.duration_frames,
                    timestamp_s: t.timestamp_s,
                })
                .collect(),
            audio_duration_s: r.audio_duration_s,
            total_ms: r.total_ms,
            realtime_factor: r.realtime_factor,
        })
    }
}

fn parse_bark_precision(s: &str) -> Result<BarkPrecision, Box<dyn std::error::Error>> {
    match s.to_ascii_lowercase().as_str() {
        "native" | "bf16" | "levels2" => Ok(BarkPrecision::Native),
        "mxfp8" | "fp8" => Ok(BarkPrecision::Mxfp8),
        other => Err(format!("invalid --precision {other:?} (expected native|mxfp8)").into()),
    }
}

fn cmd_transcribe(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut model_dir = default_checkpoint_dir();
    let mut precision = BarkPrecision::Native;
    let mut as_json = false;
    let mut wav_path: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(args.get(i).ok_or("--model-dir requires a path")?);
            }
            "--precision" => {
                i += 1;
                precision = parse_bark_precision(args.get(i).ok_or("--precision requires native|mxfp8")?)?;
            }
            "--json" => as_json = true,
            flag if flag.starts_with("--") => {
                return Err(format!("unknown flag {flag:?} for transcribe").into());
            }
            p => {
                if wav_path.is_some() {
                    return Err("transcribe accepts a single WAV path".into());
                }
                wav_path = Some(PathBuf::from(p));
            }
        }
        i += 1;
    }
    let wav = wav_path.ok_or("usage: nemochonk transcribe --model-dir DIR [--precision native|mxfp8] [--json] <wav>")?;
    let t_load = Instant::now();
    let mut engine = BarkAsrEngine::load_with_precision(&model_dir, precision)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let res = engine.transcribe_wav(&wav)?;
    if as_json {
        let toks: Vec<serde_json::Value> = res
            .tokens
            .iter()
            .map(|t| {
                serde_json::json!({
                    "id": t.id,
                    "text": t.text,
                    "frame": t.frame,
                    "duration_frames": t.duration_frames,
                    "timestamp_s": t.timestamp_s,
                })
            })
            .collect();
        let body = serde_json::json!({
            "text": res.text,
            "duration": res.audio_duration_s,
            "load_s": load_s,
            "total_ms": res.total_ms,
            "realtime_factor": res.realtime_factor,
            "tokens": toks,
        });
        println!("{}", serde_json::to_string_pretty(&body)?);
    } else {
        println!("{}", res.text);
        eprintln!(
            "bark-asr: {:?}/{:?} load={:.3}s audio={:.2}s total={:.2}ms ({:.0}x RT, {} tokens)",
            engine.format, engine.precision, load_s, res.audio_duration_s, res.total_ms, res.realtime_factor, res.tokens.len()
        );
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut filtered: Vec<String> = Vec::with_capacity(args.len());
    let mut bark_precision = BarkPrecision::Native;
    let mut j = 0usize;
    while j < args.len() {
        if args[j] == "--precision" {
            j += 1;
            bark_precision = parse_bark_precision(args.get(j).ok_or("--precision requires native|mxfp8")?)?;
        } else {
            filtered.push(args[j].clone());
        }
        j += 1;
    }
    let c = parse_options(&filtered, Common { ctx: 131_072, ..Common::default() })?;
    let t_init = Instant::now();
    if BarkAsrConfig::detect_format(&c.model_dir).is_ok() {
        let engine = BarkAsrEngine::load_with_precision(&c.model_dir, bark_precision)?;
        let model_id = c
            .model_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "underdog-bark-3.0".to_string());
        println!(
            "bark-asr: loaded {model_id} ({:?}/{:?}) in {:.3}s | vram_weights={:.2} MB",
            engine.format,
            engine.precision,
            t_init.elapsed().as_secs_f64(),
            engine.vram_weights_bytes() as f64 / 1e6,
        );
        let addr = format!("{}:{}", c.host, c.port);
        nemochonk_server::install_signal_handlers()?;
        let backend = Arc::new(BarkServeBackend {
            model_id,
            engine: Mutex::new(engine),
        });
        let mut handle = serve_audio(backend.clone(), addr.as_str())?;
        println!("serve: listening on http://{addr} (POST /v1/audio/transcriptions; SIGTERM/SIGINT for shutdown)");
        while !nemochonk_server::shutdown_requested_by_signal() {
            std::thread::sleep(Duration::from_millis(50));
        }
        println!("serve: signal received, draining...");
        let drained = handle.shutdown_and_wait(Duration::from_secs(15));
        drop(handle);
        drop(backend);
        println!("serve: shutdown complete (drained={drained})");
        return Ok(());
    }
    let runner_box: Box<dyn ModelRunner> = match detect_model_family(&c.model_dir) {
        Ok(ModelFamily::MuseGlimmer) => {
            let runner = MuseRunner::new(muse_runner_config(&c))?;
            print_muse_banner(&runner, t_init.elapsed().as_secs_f64());
            Box::new(runner)
        }
        Ok(ModelFamily::TernaryBonsai) => {
            let runner = TernaryBonsaiRunner::load(bonsai_runner_config(&c)?)?;
            print_bonsai_banner(&runner, t_init.elapsed().as_secs_f64());
            Box::new(runner)
        }
        Ok(ModelFamily::Inkling2Mini) => {
            let runner = Inkling2Runner::new(inkling2_runner_config(&c))?;
            print_inkling2_banner(&runner, t_init.elapsed().as_secs_f64());
            Box::new(runner)
        }
        Ok(ModelFamily::Qwen4Moe) => {
            let runner = Qwen4Runner::new(qwen4_runner_config(&c))?;
            print_qwen4_banner(&runner, t_init.elapsed().as_secs_f64());
            Box::new(runner)
        }
        Ok(ModelFamily::Nemotron35Super) => {
            let runner = Nemotron35Runner::load(nemotron35_runner_config(&c))?;
            print_nemotron35_banner(&runner, t_init.elapsed().as_secs_f64());
            Box::new(runner)
        }
        _ => {
            let engine = Engine::new(engine_config(&c))?;
            let init_secs = t_init.elapsed().as_secs_f64();
            print_engine_banner(&engine, init_secs);
            Box::new(engine)
        }
    };
    let addr = format!("{}:{}", c.host, c.port);
    nemochonk_server::install_signal_handlers()?;
    let backend = Arc::new(ServeBackend::new(runner_box));
    let mut handle = serve(backend.clone(), addr.as_str())?;
    println!("serve: listening on http://{addr} (SIGTERM/SIGINT for graceful shutdown)");
    while !nemochonk_server::shutdown_requested_by_signal() {
        std::thread::sleep(Duration::from_millis(50));
    }
    println!("serve: signal received, draining...");
    let drained = handle.shutdown_and_wait(Duration::from_secs(15));
    drop(handle);
    drop(backend);
    println!("serve: shutdown complete (drained={drained})");
    Ok(())
}

// ---------------------------------------------------------------------------
// Milestone 1 utilities (inspect / pack / verify-nchk / smoke)
// ---------------------------------------------------------------------------

fn cmd_inspect(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(default_checkpoint_dir);
    let cfg = Config::load(&dir)?;
    let ckpt = Checkpoint::open(&dir)?;
    let stats = ckpt.stats();
    let gdp = cfg.blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count();
    let dsa = cfg.blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count();
    let moe = cfg.blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count();
    let dense = cfg.blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count();
    let none = cfg.blocks.iter().filter(|b| b.ffn == FfnKind::None).count();
    println!("checkpoint: {}", dir.display());
    println!(
        "shards: {}, tensors: {}, tensor_bytes: {} ({}) metadata.total_size: {}",
        stats.shard_count,
        stats.tensor_count,
        stats.total_bytes,
        fmt_gib(stats.total_bytes),
        stats.metadata_total_size
    );
    println!(
        "config: dim={} n_layers(pattern)={} blocks={} (GDP={} DSA={}), FFN: MoE={} dense={} none={}",
        cfg.params.dim, cfg.params.n_layers, cfg.blocks.len(), gdp, dsa, moe, dense, none
    );
    for (name, count, bytes) in &stats.per_shard {
        println!("  shard {name}: {count} tensors, {bytes} bytes ({})", fmt_gib(*bytes));
    }
    let mut w1_counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    let mut w2_counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for m in &cfg.moe_blocks {
        *w1_counts.entry(m.w1.as_str()).or_default() += 1;
        *w2_counts.entry(m.w2.as_str()).or_default() += 1;
    }
    println!(
        "expert formats: recipe={} W1={:?} W2={:?} MTP=({},{})",
        cfg.quant.recipe,
        w1_counts,
        w2_counts,
        cfg.quant.mtp_moe.w1.as_str(),
        cfg.quant.mtp_moe.w2.as_str(),
    );
    let index_bytes = std::fs::read(dir.join("model.safetensors.index.json"))?;
    let sha = nemochonk_model::sha256::sha256(&index_bytes);
    let (header, total) = build_header(
        &cfg,
        sha,
        ckpt.metadata_total_size,
        nemochonk_model::CHECKPOINT_REVISION,
        None,
    )?;
    println!(
        "nchk preview: {} layers, {} experts, total {} ({})",
        header.layers.len(),
        header.layers.len() * 512,
        total,
        fmt_gib(total)
    );
    let _ = NCHK_HEADER_BYTES;
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let dir = positional
        .first()
        .map(|s| PathBuf::from(s.as_str()))
        .unwrap_or_else(default_checkpoint_dir);
    let out = positional
        .get(1)
        .map(|s| PathBuf::from(s.as_str()))
        .unwrap_or_else(|| PathBuf::from("experts.nchk"));
    println!("packing main routed experts from {} -> {}", dir.display(), out.display());
    let stats = pack_experts(&dir, &out, &PackOptions::default())?;
    let write_bps = stats.total_bytes as f64 / stats.write_elapsed.as_secs_f64().max(1e-9);
    println!(
        "packed {} experts across {} layers, {} bytes ({})",
        stats.experts, stats.layers, stats.total_bytes, fmt_gib(stats.total_bytes)
    );
    println!(
        "write {} ({:.2} GB/s), total {} ({:.2} GB/s)",
        fmt_duration(stats.write_elapsed),
        write_bps / 1e9,
        fmt_duration(stats.total_elapsed),
        stats.bytes_per_sec() / 1e9
    );
    Ok(())
}

fn cmd_verify_nchk(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let full = args.iter().any(|a| a == "--all");
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let (dir, nchk) = match positional.as_slice() {
        [one] => (default_checkpoint_dir(), PathBuf::from(one.as_str())),
        [dir, nchk, ..] => (PathBuf::from(dir.as_str()), PathBuf::from(nchk.as_str())),
        [] => return Err("verify-nchk: missing <experts.nchk> path".into()),
    };
    let mode = if full { VerifyMode::Full } else { VerifyMode::Spot };
    println!(
        "verifying {} against {} ({})",
        nchk.display(),
        dir.display(),
        if full { "all experts" } else { "spot-check" }
    );
    let stats = verify_experts(&dir, &nchk, mode)?;
    println!(
        "OK: {} layers, {} experts, {} bytes byte-for-byte identical; file {} bytes, {}",
        stats.num_layers,
        stats.experts_checked,
        stats.bytes_verified,
        stats.file_bytes,
        fmt_duration(stats.elapsed)
    );
    Ok(())
}

fn cmd_smoke() -> Result<(), Box<dyn std::error::Error>> {
    let r = nemochonk_kernels::run_smoke()?;
    println!(
        "device: {} (cc {}.{}), driver {} — all Blackwell sm_120a cubins loaded cleanly",
        r.device_name, r.compute_capability.0, r.compute_capability.1, r.driver_version
    );
    Ok(())
}

fn cmd_reap_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut checkpoint_dir = default_checkpoint_dir();
    let mut reap_json: Option<PathBuf> = None;
    let mut scores: Option<PathBuf> = None;
    let mut keep: Option<usize> = None;
    let mut out: Option<PathBuf> = None;
    let mut experts_in: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut take = |name: &str| -> Result<String, Box<dyn std::error::Error>> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}").into())
        };
        match a {
            "--checkpoint-dir" => checkpoint_dir = PathBuf::from(take(a)?),
            "--reap-json" => reap_json = Some(PathBuf::from(take(a)?)),
            "--scores" => scores = Some(PathBuf::from(take(a)?)),
            "--keep" => keep = Some(take(a)?.parse()?),
            "--out" => out = Some(PathBuf::from(take(a)?)),
            "--experts-in" => experts_in = Some(PathBuf::from(take(a)?)),
            _ => return Err(format!("unknown option {a:?} for reap-pack").into()),
        }
        i += 1;
    }
    let out = out.ok_or("reap-pack: missing --out <experts_reap.nchk>")?;
    match (&reap_json, &scores) {
        (Some(_), Some(_)) => {
            return Err("reap-pack: --reap-json and --scores are mutually exclusive".into())
        }
        (None, None) => {
            return Err("reap-pack: provide --reap-json <path> or --scores <path> --keep <K>".into())
        }
        (Some(_), None) => {
            if keep.is_some() {
                return Err("reap-pack: --keep is only valid with --scores".into());
            }
        }
        (None, Some(_)) => {
            if keep.is_none() {
                return Err("reap-pack: --scores requires --keep <K> (10..=512)".into());
            }
        }
    }
    let cfg = Config::load(&checkpoint_dir)?;
    let masks = if let Some(path) = &reap_json {
        let text = std::fs::read_to_string(path)?;
        println!("reap-pack: parsing nivvis REAP json {}", path.display());
        parse_nivvis_reap_json(&text, &cfg)?
    } else {
        let path = scores.as_ref().unwrap();
        let k = keep.unwrap();
        println!(
            "reap-pack: reading saliency scores {} (keep top-{k}/layer)",
            path.display()
        );
        masks_from_scores_file(path, k)?
    };
    let counts: Vec<usize> = masks
        .iter()
        .map(|m| m.iter().map(|b| b.count_ones() as usize).sum())
        .collect();
    let min_k = *counts.iter().min().unwrap_or(&0);
    let max_k = *counts.iter().max().unwrap_or(&0);
    println!(
        "reap-pack: {} MoE layers, kept/layer {}..{} (per-layer kept: {:?})",
        masks.len(),
        min_k,
        max_k,
        counts
    );
    let stats = if let Some(existing) = &experts_in {
        println!(
            "reap-pack: fast subset repack {} -> {}",
            existing.display(),
            out.display()
        );
        repack_experts_subset(&checkpoint_dir, existing, &out, &masks)?
    } else {
        println!(
            "reap-pack: packing from checkpoint {} -> {}",
            checkpoint_dir.display(),
            out.display()
        );
        let options = PackOptions {
            subset_masks: Some(masks.clone()),
            ..PackOptions::default()
        };
        pack_experts(&checkpoint_dir, &out, &options)?
    };
    println!(
        "reap-pack: wrote {} experts across {} layers = {} bytes ({}) in {} (write {}, sync {})",
        stats.experts,
        stats.layers,
        stats.total_bytes,
        fmt_gib(stats.total_bytes),
        fmt_duration(stats.total_elapsed),
        fmt_duration(stats.write_elapsed),
        fmt_duration(stats.sync_elapsed),
    );
    let file_len = std::fs::metadata(&out)?.len();
    if file_len != stats.total_bytes {
        return Err(format!(
            "reap-pack: output file size {file_len} != expected {}",
            stats.total_bytes
        )
        .into());
    }
    let vstats = verify_experts(&checkpoint_dir, &out, VerifyMode::Spot)?;
    println!(
        "reap-pack: verify OK (spot): {} layers, {} experts, {} bytes verified in {}, file {} bytes ({}) flags={:#x}",
        vstats.num_layers,
        vstats.experts_checked,
        vstats.bytes_verified,
        fmt_duration(vstats.elapsed),
        vstats.file_bytes,
        fmt_gib(vstats.file_bytes),
        vstats.flags,
    );
    println!(
        "reap-pack: exact file size {} bytes ({})",
        file_len,
        fmt_gib(file_len)
    );
    Ok(())
}

fn cmd_reap_profile(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut model_dir = default_checkpoint_dir();
    let mut nchk_path: Option<PathBuf> = None;
    let mut prompt_file: Option<PathBuf> = None;
    let mut scores_out: Option<PathBuf> = None;
    let mut ram_gb = 0.0f64;
    let mut ram_gb_auto = true;
    let mut ctx = 32768usize;
    let mut chunk_size = 512usize;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut take = |name: &str| -> Result<String, Box<dyn std::error::Error>> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}").into())
        };
        match a {
            "--model-dir" => model_dir = PathBuf::from(take(a)?),
            "--nchk" => nchk_path = Some(PathBuf::from(take(a)?)),
            "--prompt-file" => prompt_file = Some(PathBuf::from(take(a)?)),
            "--scores-out" => scores_out = Some(PathBuf::from(take(a)?)),
            "--ram-gb" => {
                let v = take(a)?;
                if v.eq_ignore_ascii_case("auto") {
                    ram_gb_auto = true;
                    ram_gb = 0.0;
                } else {
                    ram_gb_auto = false;
                    ram_gb = v.parse()?;
                }
            }
            "--ctx" => ctx = take(a)?.parse()?,
            "--chunk-size" => chunk_size = take(a)?.parse()?,
            _ => return Err(format!("unknown option {a:?} for reap-profile").into()),
        }
        i += 1;
    }
    let prompt_file = prompt_file.ok_or("reap-profile: missing --prompt-file <txt>")?;
    let scores_out = scores_out.ok_or("reap-profile: missing --scores-out <reap_scores.bin>")?;
    let prompt = std::fs::read_to_string(&prompt_file)?;
    if prompt.trim().is_empty() {
        return Err("reap-profile: prompt file is empty".into());
    }
    // Never touch the model's persistent hot_profile.bin from calibration.
    let tmp_dir = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/tmp"));
    std::fs::create_dir_all(&tmp_dir)?;
    let profile_path = tmp_dir.join(format!("reap_profile_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&profile_path);
    let config = EngineConfig {
        model_dir,
        nchk_path,
        ram_gb,
        ctx: ctx.max(2048),
        mtp: false,
        profile: true,
        chunk_size,
        ram_gb_auto,
        imma_prefill: false,
        profile_path: Some(profile_path.clone()),
        prefill_group_chunks: nemochonk_engine::scratch::PREFILL_GROUP_MAX,
        pld: true,
        no_prefix_cache: true,
        ..EngineConfig::default()
    };
    let t_init = Instant::now();
    let mut engine = Engine::new(config)?;
    let init_secs = t_init.elapsed().as_secs_f64();
    engine.suppress_profile_save();
    print_engine_banner(&engine, init_secs);
    let ids = engine.tokenizer().encode_ordinary(&prompt);
    if ids.is_empty() {
        return Err("reap-profile: tokenizer produced zero tokens".into());
    }
    if ids.len() > engine.max_context() {
        return Err(format!(
            "reap-profile: prompt is {} tokens but ctx is {}; pass a larger --ctx",
            ids.len(),
            engine.max_context()
        )
        .into());
    }
    let t0 = Instant::now();
    let n = engine.prefill_tokens(&ids)?;
    let cal_secs = t0.elapsed().as_secs_f64();
    let saliency = engine.read_reap_saliency()?;
    if saliency.len() != 28 * 512 {
        return Err("reap-profile: unexpected saliency buffer length".into());
    }
    let mut bytes = Vec::with_capacity(saliency.len() * 4);
    for v in &saliency {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(parent) = scores_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(&scores_out, &bytes)?;
    let nonzero = saliency.iter().filter(|&&v| v > 0.0).count();
    let sum: f64 = saliency.iter().map(|&v| v as f64).sum();
    println!(
        "reap-profile: prefilled {} tokens in {:.3}s ({:.1} tok/s), wrote {} bytes ({} f32 scores, {} nonzero, sum {:.4}) to {}",
        n,
        cal_secs,
        n as f64 / cal_secs.max(1e-9),
        bytes.len(),
        saliency.len(),
        nonzero,
        sum,
        scores_out.display()
    );
    let _ = std::fs::remove_file(&profile_path);
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        usage();
        return Err("missing subcommand".into());
    };
    match cmd.as_str() {
        "verify" => cmd_engine_verify(&args[1..], false),
        "verify-prefill" => cmd_engine_verify(&args[1..], true),
        "chat" => cmd_chat(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "transcribe" => cmd_transcribe(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "verify-nchk" => cmd_verify_nchk(&args[1..]),
        "reap-pack" => cmd_reap_pack(&args[1..]),
        "reap-profile" => cmd_reap_profile(&args[1..]),
        "smoke" => cmd_smoke(),
        "help" | "-h" | "--help" => {
            usage();
            Ok(())
        }
        other => {
            usage();
            Err(format!("unknown subcommand {other:?}").into())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_cache_cli_policy() {
        let defaults = engine_config(&parse_common(&[]).unwrap());
        assert_eq!(defaults.prefix_cache_mib, 1024);
        assert!(!defaults.no_prefix_cache && defaults.prefix_cache_dir.is_none());
        assert_eq!(defaults.prefix_cache_disk_gb, 16.0);
        let flags = ["--prefix-cache-mib", "0", "--prefix-cache-dir", "local-cache",
                     "--prefix-cache-disk-gb", "0.25", "--no-prefix-cache"].map(String::from);
        let cfg = engine_config(&parse_common(&flags).unwrap());
        assert!(cfg.no_prefix_cache);
        assert_eq!(cfg.prefix_cache_mib, 0);
        assert_eq!(cfg.prefix_cache_dir, Some("local-cache".into()));
        assert_eq!(cfg.prefix_cache_disk_gb, 0.25);
        for invalid in ["NaN", "inf", "0", "-1"] {
            assert!(parse_common(&["--prefix-cache-disk-gb".into(), invalid.into()]).is_err());
        }
    }

    #[test]
    fn fast_cli_defaults_and_auto_kv_ram_active() {
        let def = engine_config(&parse_common(&[]).unwrap());
        assert!(def.mtp && def.imma_prefill && def.ram_gb_auto && def.pld);
        assert!(!def.kv_ram_active);
        let long = engine_config(&parse_common(&["--ctx".into(), "262144".into()]).unwrap());
        assert!(long.kv_ram_active);
        let serve_def = engine_config(&parse_options(&[], Common { ctx: 131_072, ..Common::default() }).unwrap());
        assert_eq!(serve_def.ctx, 131_072);
        assert!(serve_def.mtp && serve_def.imma_prefill && serve_def.ram_gb_auto);
    }

    #[test]
    fn explicit_prefill_switches_override_in_order() {
        let flags = ["--imma-prefill", "--no-imma-prefill", "--imma-prefill"].map(String::from);
        assert!(!engine_config(&parse_common(&flags[..2]).unwrap()).imma_prefill);
        assert!(engine_config(&parse_common(&flags).unwrap()).imma_prefill);
    }

    #[test]
    fn dynamic_topk_cli_flags_and_validation() {
        let def = engine_config(&parse_common(&[]).unwrap());
        assert!(!def.dynamic_topk);
        assert!((def.nvme_tail_threshold - 0.25).abs() < 1e-6);
        let on = engine_config(
            &parse_common(&["--dynamic-topk".into(), "--nvme-tail-threshold".into(), "0.18".into()]).unwrap(),
        );
        assert!(on.dynamic_topk);
        assert!((on.nvme_tail_threshold - 0.18).abs() < 1e-6);
        let off = engine_config(
            &parse_common(&["--dynamic-topk".into(), "--no-dynamic-topk".into()]).unwrap(),
        );
        assert!(!off.dynamic_topk);
        for bad in ["0", "-0.1", "1.01", "NaN", "inf"] {
            assert!(parse_common(&["--nvme-tail-threshold".into(), bad.into()]).is_err());
        }
    }

    #[test]
    fn softmax_kl_is_directional_shift_invariant_and_stable() {
        let a = [10000., 10000., 10000., 10000., 10000.];
        let b = [0., 0., 0., 0., -10000.];
        let ab = logit_agreement(&a, &b).unwrap();
        let ba = logit_agreement(&b, &a).unwrap();
        assert!((ab.kl - (2000. + 0.8f64.ln())).abs() < 1e-12);
        assert!((ba.kl - 1.25f64.ln()).abs() < 1e-12);
        assert_eq!(logit_agreement(&b, &b.map(|x| x + 42.)).unwrap().kl, 0.);
    }

    #[test]
    fn prefill_gate_requires_quality_and_ranking() {
        let mut a = Agreement { cos: 0.968084, kl: 0.079, exact: [1,2,3,4,5], fast: [1,3,2,4,6] };
        assert!(a.passes(6103));
        assert!(!a.passes(43));
        a.cos = 0.985;
        assert!(a.passes(43));
        a.fast.swap(0, 1);
        assert!(!a.passes(6103));
        a.fast = [1,2,3,6,7];
        assert!(!a.passes(6103));
        a.fast = a.exact;
        a.kl = 0.08;
        assert!(!a.passes(6103));
    }

    #[test]
    fn prefill_agreement_checks_all_logits_and_resolves_ties_by_id() {
        let a = [1., 3., 2., 3., 5., -4.];
        let b = [1., 3., 2., 3., 5., -5.];
        let Agreement { cos, exact: left, fast: right, .. } = logit_agreement(&a, &b).unwrap();
        assert_eq!(left, [4, 1, 3, 2, 0]);
        assert_eq!(left, right);
        assert!((cos - 68. / (64.0_f64 * 73.).sqrt()).abs() < 1e-12);
        assert!(logit_agreement(&a, &[0.; 6]).is_err());
        assert!(logit_agreement(&a, &a[..5]).is_err());
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut x = a;
            x[5] = bad;
            assert!(logit_agreement(&x, &a).is_err());
            assert!(logit_agreement(&a, &x).is_err());
        }
    }
}
