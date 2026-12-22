//! RTX 5070 Hillclimb Benchmark for Ternary-Bonsai-2.5-27B (`PTQ1_0` + `OMMA.SF` + `Q4_0` MTP).
//!
//! Measures:
//! - Prefill throughput: `pp512`, `pp2048`, `pp8192` (`OMMA.SF` vs `Q8_1`)
//! - Decode throughput: `tg128` (`no-mtp` vs `mtp K=1..3` with `p_min=0.0` / `0.1`)
//! - Live VRAM free & MemAvailable headroom

use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_ternary_bonsai::{BonsaiRunnerConfig, TernaryBonsaiRunner};
use nemochonk_tokenizer::{ChatMessage, RenderRequest};
use std::env;
use std::time::Instant;

fn bench_prefill(
    runner: &mut TernaryBonsaiRunner,
    n_tokens: usize,
    use_ommasf: bool,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    runner.set_use_ommasf_prefill(use_ommasf);
    let prompt: Vec<u32> = (0..n_tokens)
        .map(|i| 1000u32 + (i as u32 % 4096))
        .collect();
    // Warmup short pass
    let _ = runner.prefill_tokens(&prompt[..prompt.len().min(64)])?;
    let t0 = Instant::now();
    runner.prefill_tokens(&prompt)?;
    let secs = t0.elapsed().as_secs_f64();
    Ok((n_tokens as f64 / secs, secs))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF");

    let cfg = BonsaiRunnerConfig::from_path(model_path, 16384, true)?;
    let t_init = Instant::now();
    let mut runner = TernaryBonsaiRunner::load(cfg)?;
    let init_s = t_init.elapsed().as_secs_f64();
    let (vfree, vtot) = nemochonk_cuda::mem_get_info()?;
    let mavail = nemochonk_cuda::mem_available_bytes()?;
    println!(
        "Loaded {} in {:.3}s | weights={:.3} GiB | ctx={} | VRAM free {:.3}/{:.3} GiB | MemAvailable {:.3} GiB",
        runner.model_id(),
        init_s,
        runner.weights_vram_bytes() as f64 / (1u64 << 30) as f64,
        runner.max_context(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    println!("\n=== Per-Op GPU Profile Breakdown ===");
    runner.profile_ops(512)?;
    runner.profile_ops(4096)?;
    if args.get(2).map(String::as_str) == Some("profile") {
        return Ok(());
    }

    println!("\n=== Prefill Sweep (OMMA.SF) ===");
    for n in [512usize, 2048, 8192] {
        let (tps, secs) = bench_prefill(&mut runner, n, true)?;
        println!("  pp{n:<4} (OMMA.SF): {tps:8.1} tok/s ({secs:.3}s)");
    }

    println!("\n=== Decode Sweep (tg128, greedy, realistic coding/math prompt) ===");
    let prompt_text = "Write a complete Rust implementation of a thread-safe LRU cache with O(1) get and put, including brief comments explaining the design.";
    let req = RenderRequest::new(vec![
        ChatMessage::system("You are a helpful assistant"),
        ChatMessage::user(prompt_text),
    ])
    .with_reasoning_effort(None);
    let ids = runner.tokenizer().render_chat(&req)?.token_ids;

    // 1. Plain decode (no-mtp)
    let opts_off = GenOptions {
        max_tokens: 128,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        use_mtp: Some(false),
        reasoning_effort: None,
        prefix_breakpoints: Vec::new(),
    };
    let mut cb = |_t: &GeneratedToken| true;
    runner.reset_stats();
    let g_off = runner.generate_stream_summary(&ids, &opts_off, &mut cb)?;
    let raw_tps = g_off.decode_tok_s();
    let bw_gbs = (runner.weights_vram_bytes() as f64 / 1e9) * raw_tps;
    println!(
        "  no-mtp        : {raw_tps:7.2} tok/s ({:.3}s, {} tok) | eff_BW={bw_gbs:.1} GB/s",
        g_off.decode_secs, g_off.decode_tokens
    );

    // 2. MTP sweep (K=1..5, p_min=0.0 and 0.1)
    for (k, pmin) in [
        (1usize, 0.0f32),
        (2, 0.0),
        (3, 0.0),
        (3, 0.1),
        (4, 0.0),
        (4, 0.1),
        (5, 0.0),
    ] {
        runner.set_mtp_params(k, pmin);
        runner.reset_stats();
        let opts_on = GenOptions {
            use_mtp: Some(true),
            ..opts_off.clone()
        };
        let g_on = runner.generate_stream_summary(&ids, &opts_on, &mut cb)?;
        let mtp_tps = g_on.decode_tok_s();
        let tpr = if runner.total_mtp_rounds > 0 {
            (runner.total_mtp_accepted + runner.total_mtp_rounds) as f64
                / runner.total_mtp_rounds as f64
        } else {
            0.0
        };
        let acc = if runner.total_mtp_drafts > 0 {
            100.0 * runner.total_mtp_accepted as f64 / runner.total_mtp_drafts as f64
        } else {
            0.0
        };
        let exact = g_off.tokens == g_on.tokens;
        println!(
            "  mtp K={k} p={pmin:.1}: {mtp_tps:7.2} tok/s ({:.2}x) | exact={exact} | acc={acc:5.1}% ({}/{}) | tok/r={tpr:.2}",
            mtp_tps / raw_tps.max(1e-6),
            runner.total_mtp_accepted,
            runner.total_mtp_drafts
        );
    }

    let (vfree2, _) = nemochonk_cuda::mem_get_info()?;
    let mavail2 = nemochonk_cuda::mem_available_bytes()?;
    println!(
        "\nLive headroom: VRAM free {:.3} GiB | MemAvailable {:.3} GiB",
        vfree2 as f64 / (1u64 << 30) as f64,
        mavail2 as f64 / (1u64 << 30) as f64,
    );
    Ok(())
}
