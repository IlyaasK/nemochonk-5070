use nemochonk_muse_glimmer::{MuseRunner, MuseRunnerConfig};
use nemochonk_runtime::{GenOptions, ModelRunner};
use nemochonk_tokenizer::{ChatMessage, Ending, ReasoningEffort, RenderRequest, Tokenizer};
use std::time::Instant;

fn env_bool(key: &str, default: bool) -> bool {
    std::env::var(key)
        .ok()
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| "/home/ilyaas/models/Muse-Glimmer-1.5-30B-NVFP4".to_string());
    let mode = args.get(1).map(String::as_str).unwrap_or("all");

    let ctx = if mode == "prefill"
        || mode == "prefill64k"
        || mode == "prefill64k_nodf"
        || mode == "all"
    {
        65536
    } else {
        16384
    };
    let use_df = mode != "prefill64k_nodf";

    let t0 = Instant::now();
    let mut cfg = MuseRunnerConfig::from_dir(&model_dir, ctx, use_df);
    if let Some(f_arg) = args.get(2) {
        if let Ok(f_val) = f_arg.parse::<usize>() {
            cfg.cpu_f_split = f_val;
        }
    }
    if let Ok(split_s) = std::env::var("MUSE_CPU_SPLIT") {
        let parts: Vec<usize> = split_s
            .split(',')
            .filter_map(|p| p.trim().parse().ok())
            .collect();
        if parts.len() == 3 {
            cfg.cpu_gate_split = parts[0];
            cfg.cpu_o_split = parts[1];
            cfg.cpu_f_split = parts[2];
        }
    }
    cfg.use_w4a4_attn_prefill = env_bool("MUSE_W4A4_ATTN", cfg.use_w4a4_attn_prefill);
    cfg.use_w4a8_attn_prefill = env_bool("MUSE_W4A8_ATTN", cfg.use_w4a8_attn_prefill);
    cfg.use_fp8_attn_prefill = env_bool("MUSE_FP8_ATTN", cfg.use_fp8_attn_prefill);

    let cpu_g = cfg.cpu_gate_split;
    let cpu_o = cfg.cpu_o_split;
    let cpu_f = cfg.cpu_f_split;
    let w4a4_a = cfg.use_w4a4_attn_prefill;
    let w4a8_a = cfg.use_w4a8_attn_prefill;
    let fp8_a = cfg.use_fp8_attn_prefill;

    let mut runner = MuseRunner::new(cfg)?;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info()?;
    let mavail = nemochonk_cuda::mem_available_bytes()?;
    let cpu_mb = runner
        .weights
        .as_ref()
        .and_then(|w| w.cpu_layout)
        .map(|c| c.total_bytes as f64 / 1e6)
        .unwrap_or(0.0);
    let gpu_slab_mb = runner
        .weights
        .as_ref()
        .map(|w| w.ram_layout.total_bytes as f64 / 1e6)
        .unwrap_or(0.0);
    println!(
        "INIT: {:.2}s | VRAM={} RAM={} | split(g={},o={},f={}) gpu={:.1}MB cpu={:.1}MB | w4a4_attn={} w4a8_attn={} fp8_attn={} | ctx={} | df={} | VRAM free={:.2}/{:.2} GiB | MemAvail={:.2} GiB",
        t0.elapsed().as_secs_f64(),
        runner.vram_layers(),
        runner.ram_layers(),
        cpu_g,
        cpu_o,
        cpu_f,
        gpu_slab_mb,
        cpu_mb,
        w4a4_a,
        w4a8_a,
        fp8_a,
        ctx,
        runner.has_dflash2(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    if mode == "all" || mode == "prefill" || mode == "prefill8k" {
        let ids_8k: Vec<u32> = (0..8192).map(|i| 1000 + (i % 4096) as u32).collect();
        let _ = runner.prefill_tokens(&ids_8k[..512])?;
        runner.reset_stats();
        let t = Instant::now();
        runner.prefill_tokens(&ids_8k)?;
        let secs = t.elapsed().as_secs_f64();
        let tps = 8192.0 / secs;
        println!(
            "PREFILL_8K (unprofiled): {:.1} tok/s ({:.3}s) | {:.1}% of 9540 tok/s FP4 ceiling",
            tps,
            secs,
            100.0 * tps / 9540.0
        );

        runner.stage_profile.enabled = true;
        runner.reset_stats();
        let tp = Instant::now();
        runner.prefill_tokens(&ids_8k)?;
        let p_secs = tp.elapsed().as_secs_f64();
        let sp = runner.stage_profile.clone();
        println!(
            "PREFILL_8K_PROFILE ({:.3}s): dma_wait={:.1}ms qkvg_o={:.1}ms attn={:.1}ms ffn={:.1}ms norm={:.1}ms",
            p_secs, sp.dma_wait_ms, sp.qkvg_o_ms, sp.attn_ms, sp.ffn_ms, sp.norm_other_ms
        );
        runner.stage_profile.enabled = false;
    }

    if mode == "all" || mode == "prefill" || mode == "prefill64k" || mode == "prefill64k_nodf" {
        let ids_64k: Vec<u32> = (0..65536).map(|i| 1000 + (i % 8192) as u32).collect();
        runner.reset_stats();
        let t = Instant::now();
        runner.prefill_tokens(&ids_64k)?;
        let secs = t.elapsed().as_secs_f64();
        println!(
            "PREFILL_64K: {:.1} tok/s ({:.3}s)",
            65536.0 / secs,
            secs
        );
    }

    if mode == "all" || mode == "decode" {
        let prompts = [
            (
                "math",
                "What is 17 * 29? Show brief reasoning, then give the exact number.",
                96usize,
            ),
            (
                "code",
                "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals, with docstring and examples.",
                128usize,
            ),
            (
                "json",
                "Return ONLY a valid JSON object with keys \"city\", \"country\", and \"population_millions\" for Tokyo.",
                160usize,
            ),
            (
                "prose",
                "Explain in 4 concise sentences how PCIe Gen5 x16 streaming enables running a 30B dense model on a 12 GB GPU.",
                128usize,
            ),
        ];

        for (pname, ptext, max_tok) in prompts {
            let req = RenderRequest {
                messages: vec![ChatMessage::user(ptext)],
                tools: vec![],
                reasoning_effort: Some(ReasoningEffort::Low),
                ending: Ending::Generate,
            };
            let ids = runner.tokenizer.render_chat(&req)?.token_ids;

            // 1. No-DFlash2 baseline
            runner.reset_stats();
            let opts_no = GenOptions {
                max_tokens: max_tok.min(48),
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(false),
                reasoning_effort: Some(ReasoningEffort::Low),
                prefix_breakpoints: vec![],
            };
            let mut cb0 = |_: &_| true;
            let g0 = runner.generate_stream_summary(&ids, &opts_no, &mut cb0)?;
            let tps0 = g0.decode_tokens as f64 / g0.decode_secs.max(1e-9);
            println!(
                "DECODE [{pname}] no-dflash2: {:.2} tok/s ({:.1} ms/tok, {} toks)",
                tps0,
                1e3 / tps0.max(1e-9),
                g0.decode_tokens
            );

            // 2. Compare K=15 fixed, Adaptive+PLD (default), and always 2-step M=31
            for (label, k1, k2, adap, pld) in [
                ("K=15", 15usize, 0usize, false, false),
                ("Adap+PLD", 15usize, 0usize, true, true),
                ("2step M=31", 15usize, 15usize, false, false),
            ] {
                runner.runner_cfg.draft_k = k1;
                runner.runner_cfg.draft_chain_k2 = k2;
                runner.runner_cfg.adaptive_chain = adap;
                runner.runner_cfg.use_pld_suffix = pld;
                runner.reset_stats();
                let opts = GenOptions {
                    max_tokens: max_tok,
                    use_mtp: Some(true),
                    ..opts_no.clone()
                };
                let mut cb = |_: &_| true;
                let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
                let tps = g.decode_tokens as f64 / g.decode_secs.max(1e-9);
                let tpr = if runner.total_rounds > 0 {
                    (runner.total_accepted + runner.total_rounds) as f64
                        / runner.total_rounds as f64
                } else {
                    0.0
                };
                let ms_per_round = if runner.total_rounds > 0 {
                    g.decode_secs * 1e3 / runner.total_rounds as f64
                } else {
                    0.0
                };
                let sp = runner.stage_profile.clone();
                let r_f = runner.total_rounds.max(1) as f64;
                let d_f = sp.draft_calls.max(1) as f64;
                println!(
                    "DECODE [{pname}] {label:10}: {:.2} tok/s ({:.2}x) | tok/r={:.2} | {:.1} ms/r (dr={:.2}ms mat={:.2}ms ver={:.1}ms cpu={:.1}ms c2={} pld={}) | rounds={} acc={}/{}",
                    tps,
                    tps / tps0.max(1e-9),
                    tpr,
                    ms_per_round,
                    sp.draft_ms / d_f,
                    sp.materialize_ms / r_f,
                    sp.verify_ms / r_f,
                    sp.cpu_fsplit_ms / r_f,
                    sp.chain2_triggers,
                    sp.pld_ext_tokens,
                    runner.total_rounds,
                    runner.total_accepted,
                    runner.total_drafts
                );
            }
        }
    }

    Ok(())
}
