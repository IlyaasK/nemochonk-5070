use nemochonk_nemotron35::{DynamicTopKConfig, Nemotron35Runner, Nemotron35RunnerConfig, SpecMode};
use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

fn topk(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    idx.truncate(k);
    idx
}

fn check_oracle(runner: &mut Nemotron35Runner, oracle: &Value, key: &str) {
    let entry = &oracle[key];
    let ids: Vec<u32> = entry["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_top: Vec<(usize, f32)> = entry["trunk_top16"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (o["id"].as_u64().unwrap() as usize, o["logit"].as_f64().unwrap() as f32))
        .collect();
    let gpu_logits = runner.prefill_logits(&ids).expect("prefill_logits");
    let gpu_top = topk(&gpu_logits, 10);
    let top1_match = gpu_top[0].0 == ref_top[0].0;
    let diff = (gpu_top[0].1 - ref_top[0].1).abs();
    let overlap10 = gpu_top
        .iter()
        .filter(|(id, _)| ref_top.iter().take(10).any(|(rid, _)| rid == id))
        .count();
    println!(
        "ORACLE {key}: trunk top1_match={top1_match} gpu=({}, {:.3}) ref=({}, {:.3}) diff={diff:.4} overlap10={overlap10}/10",
        gpu_top[0].0, gpu_top[0].1, ref_top[0].0, ref_top[0].1
    );
    if matches!(runner.spec_mode(), SpecMode::LiLiCorr { .. }) {
        let draft = runner
            .lilicorr_draft_probe(ref_top[0].0 as u32, 7)
            .expect("lilicorr_draft_probe");
        let ref_draft: Vec<u32> = entry["lilicorr_draft"]["draft_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        println!(
            "ORACLE {key}: lilicorr slot0_match={} gpu={draft:?} ref={ref_draft:?}",
            draft.first() == ref_draft.first()
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/ilyaas/models/Nemotron-3.5-Super-VL-120B-A12B-NVFP4");
    let oracle_path = args.get(2).map(String::as_str).unwrap_or(
        "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/nemotron35_ref_logits.json",
    );
    let mode = args.get(3).map(String::as_str).unwrap_or("all");
    let draft_k_ov: Option<usize> = args.get(4).and_then(|s| s.parse().ok());

    let ctx_ov: usize = args
        .get(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);

    let t0 = Instant::now();
    let mut cfg = Nemotron35RunnerConfig::from_dir(model_dir, ctx_ov);
    if let Some(k) = draft_k_ov {
        if let SpecMode::LiLiCorr { ref mut draft_k } = cfg.spec_mode {
            *draft_k = k;
        }
    }
    if mode == "dyn" || mode == "dyn_long" {
        cfg.dynamic_topk = DynamicTopKConfig::enabled(8, 0.90);
    }
    let mut runner = Nemotron35Runner::load(cfg)?;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    let (vs, rs) = runner.expert_store_slots();
    println!(
        "Loaded Nemotron-3.5 in {:.2}s | spec={:?} vram_slots={vs} ram_slots={rs} | VRAM free={:.3}/{:.3} GiB | MemAvail={:.3} GiB",
        t0.elapsed().as_secs_f64(),
        runner.spec_mode(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    if (mode == "all" || mode == "oracle") && Path::new(oracle_path).exists() {
        let oracle: Value = serde_json::from_str(&std::fs::read_to_string(oracle_path)?)?;
        check_oracle(&mut runner, &oracle, "raw_prompt");
        check_oracle(&mut runner, &oracle, "chat_prompt");
    }

    if mode == "all" || mode == "parity" {
        // Also verify super_chunk (>512 toks: exercises shared_expert OMMA.SF + conv1d_fast + PinnedBuf!)
        // against looped forward_backbone (m<=512) on 640 tokens!
        let ids640: Vec<u32> = (0..640).map(|i| 100 + (i as u32 % 5000)).collect();
        let sc_logits = runner.prefill_logits(&ids640)?;
        let ref_logits = runner.prefill_logits_chunked512(&ids640)?;
        let (sc_cos, sc_max) = {
            let (mut dot, mut na, mut nb, mut mx) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&a, &b) in sc_logits.iter().zip(ref_logits.iter()) {
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
                mx = mx.max((a - b).abs());
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-30), mx)
        };
        let sc_top1 = topk(&sc_logits, 1)[0].0 == topk(&ref_logits, 1)[0].0;
        let sc_finite = sc_logits.iter().all(|v| v.is_finite()) && ref_logits.iter().all(|v| v.is_finite());
        println!(
            "PARITY super_chunk_640: finite={sc_finite} top1_match={sc_top1} cos={sc_cos:.6} max_abs={sc_max:.4}"
        );
        assert!(sc_finite && sc_top1 && sc_cos > 0.999, "super_chunk_640 parity failed!");

        let prompt = "<|im_start|>user\nWhat is 17 * 29? Reply briefly with the exact number.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        let ids = runner.tokenizer().encode(prompt);
        let opts_raw = GenOptions {
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(false),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        let opts_spec = GenOptions {
            use_mtp: Some(true),
            ..opts_raw.clone()
        };
        let mut cb = |_: &GeneratedToken| true;
        let g_raw = runner.generate_stream_summary(&ids, &opts_raw, &mut cb)?;
        let raw_tps = g_raw.decode_tokens as f64 / g_raw.decode_secs.max(1e-9);
        let mut cb2 = |_: &GeneratedToken| true;
        let g_spec = runner.generate_stream_summary(&ids, &opts_spec, &mut cb2)?;
        let spec_tps = g_spec.decode_tokens as f64 / g_spec.decode_secs.max(1e-9);
        let exact = g_raw.tokens == g_spec.tokens;
        println!(
            "PARITY math_17x29: exact={exact} len={} raw={raw_tps:.2} tok/s spec={spec_tps:.2} tok/s ({:.2}x) | out={:?}",
            g_raw.tokens.len(),
            spec_tps / raw_tps.max(1e-9),
            g_raw.text.trim(),
        );
        assert!(exact, "greedy(no-spec) != greedy(spec)!");
    }

    if mode == "pp4k" || mode == "pp8k" || mode == "pp32k" || mode == "long" || mode == "dyn_long" {
        let lens: &[usize] = match mode {
            "pp4k" => &[4096],
            "pp8k" => &[8192],
            "pp32k" => &[32768],
            _ => &[512, 4096, 8192],
        };
        for &n in lens {
            if n > runner.max_context() {
                continue;
            }
            let ids_n: Vec<u32> = (0..n).map(|i| 100 + (i as u32 % 5000)).collect();
            let tp = Instant::now();
            runner.prefill_tokens(&ids_n)?;
            let dt = tp.elapsed().as_secs_f64();
            let (vf, vt) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
            let ma = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
            println!(
                "BENCH pp{n}: {:.2} tok/s ({dt:.3}s) | VRAM free={:.3}/{:.3} GiB | MemAvail={:.3} GiB",
                n as f64 / dt,
                vf as f64 / (1u64 << 30) as f64,
                vt as f64 / (1u64 << 30) as f64,
                ma as f64 / (1u64 << 30) as f64,
            );
        }
    }

    if mode == "all" || mode == "bench" || mode == "dyn" {
        let ids512: Vec<u32> = (0..512).map(|i| 100 + (i as u32 % 5000)).collect();
        let tp = Instant::now();
        runner.prefill_tokens(&ids512)?;
        let dt = tp.elapsed().as_secs_f64();
        println!("BENCH pp512: {:.2} tok/s ({dt:.3}s)", 512.0 / dt);

        let prompt = "<|im_start|>user\nWrite a concise Rust quicksort function.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        let ids = runner.tokenizer().encode(prompt);
        for use_spec in [false, true] {
            let opts = GenOptions {
                max_tokens: 32,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(use_spec),
                reasoning_effort: None,
                prefix_breakpoints: Vec::new(),
            };
            let mut cb = |_: &GeneratedToken| true;
            let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
            let tps = g.decode_tokens as f64 / g.decode_secs.max(1e-9);
            println!(
                "BENCH tg32 (mode={mode} spec={use_spec}): {tps:.2} tok/s ({:.3}s, {} toks)",
                g.decode_secs, g.decode_tokens
            );
        }
        let (vfree2, vtot2) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
        let mavail2 = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
        println!(
            "HEADROOM AFTER BENCH: VRAM free={:.3}/{:.3} GiB | MemAvail={:.3} GiB",
            vfree2 as f64 / (1u64 << 30) as f64,
            vtot2 as f64 / (1u64 << 30) as f64,
            mavail2 as f64 / (1u64 << 30) as f64,
        );
    }
    Ok(())
}
