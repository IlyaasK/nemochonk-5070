//! Live RTX 5070 prefill + decode + DSpark depth hillclimb benchmark for Inkling-2-Mini
//! (works for BOTH native NVFP4/MXFP8 and 100%-VRAM LookAtMyQuant `inkling2-packed-v1`!).

use nemochonk_inkling2::{Inkling2Runner, Inkling2RunnerConfig};
use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_tokenizer::{ChatMessage, Ending, RenderRequest};
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/home/ilyaas/models/Inkling-2-Mini"),
    );
    let ctx: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);

    let t0 = Instant::now();
    let cfg = Inkling2RunnerConfig::from_dir(&model_dir, ctx, true);
    let mut runner = Inkling2Runner::new(cfg)?;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "=== INKLING2 BENCH: {} ({:?}) init={:.2}s core_pinned={}/12 full_vram={} dspark={} | VRAM free={:.3}/{:.3} GiB RAM avail={:.3} GiB ===",
        runner.model_id(),
        runner.weights_format(),
        t0.elapsed().as_secs_f64(),
        runner.pinned_core_layers(),
        runner.is_fully_vram_resident(),
        runner.has_dspark(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    // 1. Prefill benchmarks: pp512 & pp4096
    let seed_toks = runner
        .tokenizer()
        .encode("The PCIe Gen5 x16 interconnect streams active MoE experts asynchronously while Blackwell sm_120a computes looped core layers in VRAM. ");
    for &pp in &[512usize, 4096] {
        if pp + 16 > ctx {
            continue;
        }
        let mut ids = Vec::with_capacity(pp);
        while ids.len() < pp {
            ids.extend_from_slice(&seed_toks);
        }
        ids.truncate(pp);
        // Warmup 16 tokens once
        let _ = runner.prefill_tokens(&ids[..16])?;
        let t = Instant::now();
        let _ = runner.prefill_logits(&ids)?;
        let secs = t.elapsed().as_secs_f64();
        println!("PREFILL pp{pp}: {:.2} tok/s ({secs:.3}s)", pp as f64 / secs);
    }

    // 2. Decode sweep: K = 0 (raw), 1, 2, 3, 5, 7 on math + code + prose
    let prompts = [
        ("math", "What is 17 * 29? Explain step by step and give the exact final answer.", 64usize),
        ("code", "Write a clean Rust implementation of binary search on a sorted slice `&[i32]` with doc comments.", 64usize),
        ("prose", "Explain in 3 concise sentences why pinning looped core layers in VRAM eliminates PCIe traffic.", 64usize),
    ];

    for (label, prompt, max_tok) in prompts {
        let req = RenderRequest {
            messages: vec![ChatMessage::user(prompt)],
            tools: Vec::new(),
            reasoning_effort: None,
            ending: Ending::Generate,
        };
        let ids = runner.tokenizer().render_chat(&req)?.token_ids;
        println!("--- Decode tg{max_tok} [{label}] (prompt={} toks) ---", ids.len());
        let ks: &[usize] = if runner.has_dspark() {
            &[0, 1, 2, 3, 5, 7]
        } else {
            &[0]
        };
        let mut baseline_tps = 0.0f64;
        for &k in ks {
            runner.runner_cfg.draft_k = if k == 0 { None } else { Some(k) };
            let opts = GenOptions {
                max_tokens: max_tok,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(k > 0),
                reasoning_effort: None,
                prefix_breakpoints: Vec::new(),
            };
            runner.reset_stats();
            let mut cb = |_ev: &GeneratedToken| -> bool { true };
            let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
            let dec_tps = g.decode_tokens as f64 / g.decode_secs.max(1e-9);
            if k == 0 {
                baseline_tps = dec_tps;
            }
            let tpr = if runner.total_rounds > 0 {
                (runner.total_accepted + runner.total_rounds) as f64 / runner.total_rounds as f64
            } else {
                1.0
            };
            let acc = if runner.total_drafts > 0 {
                100.0 * runner.total_accepted as f64 / runner.total_drafts as f64
            } else {
                0.0
            };
            println!(
                "  K={k}: {dec_tps:6.2} tok/s ({:.2}x) | gen={} dec={} s={:.3} | rounds={} acc={acc:5.1}% {tpr:.2} tok/r",
                dec_tps / baseline_tps.max(1e-9),
                g.tokens.len(),
                g.decode_tokens,
                g.decode_secs,
                runner.total_rounds,
            );
        }
    }

    let (vfree2, _) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail2 = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "END HEADROOM: VRAM free={:.3} GiB | MemAvailable={:.3} GiB",
        vfree2 as f64 / (1u64 << 30) as f64,
        mavail2 as f64 / (1u64 << 30) as f64,
    );
    Ok(())
}
