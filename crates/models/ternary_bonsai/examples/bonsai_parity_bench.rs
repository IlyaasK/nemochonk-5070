//! Unified Parity, Roofline & Throughput Benchmark for Ternary-Bonsai-2.5-27B R2.
//!
//! Prints kernel-level & end-to-end `% MFU` (`557.0 TF` `OMMA.SF` / `281.2 TF` `QMMA.SF`)
//! and `% MBU` (`642.7 GB/s` GDDR7), plus CPU FP32 oracle & 4-domain lossless MTP parity.
//!
//! Usage:
//!   bonsai_parity_bench [model_dir] [--profile] [--bench] [--parity] [--mode r2|r1]
//! (If none of `--profile/--bench/--parity` are given, runs all three.)

use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_ternary_bonsai::{
    BonsaiR2Flags, BonsaiRunnerConfig, TernaryBonsaiRunner, BONSAI_GDN_PIN_SAVED_BYTES,
    BONSAI_M1_EXACT_DRAM_BYTES, BONSAI_PEAK_DRAM_GBS, BONSAI_PEAK_OMMA_TF,
};
use nemochonk_tokenizer::{ChatMessage, ReasoningEffort, RenderRequest};
use serde_json::Value;
use std::env;
use std::fs;
use std::time::Instant;

fn l2_norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn cosine_first16(gpu: &[f32], ref16: &[f64]) -> (f64, f64) {
    let mut ab = 0.0f64;
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
    let mut max_diff = 0.0f64;
    for (&g, &r) in gpu.iter().take(16).zip(ref16.iter()) {
        let gf = g as f64;
        ab += gf * r;
        aa += gf * gf;
        bb += r * r;
        max_diff = max_diff.max((gf - r).abs());
    }
    let cos = if aa > 0.0 && bb > 0.0 {
        ab / (aa * bb).sqrt()
    } else {
        0.0
    };
    (cos, max_diff)
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        logits[b].total_cmp(&logits[a]).then(a.cmp(&b))
    });
    idx.truncate(k);
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

/// Exact trunk FLOPs for `m` prefill tokens ending at `start_pos + m`.
fn trunk_prefill_tflops(runner: &TernaryBonsaiRunner, m: usize, start_pos: usize) -> f64 {
    let c = runner.config();
    let h = c.hidden_size as f64;
    let f = c.intermediate_size as f64;
    let conv_dim = c.ssm_conv_dim as f64;
    let v_dim = c.ssm_inner_size as f64;
    let q_dim = (c.num_q_heads * c.head_dim) as f64;
    let kv_dim = (c.num_kv_heads * c.head_dim) as f64;
    let mf = m as f64;
    let n_attn = c.num_full_attn_trunk_layers() as f64;
    let n_gdn = (c.num_trunk_layers - c.num_full_attn_trunk_layers()) as f64;
    let n_tot = c.num_trunk_layers as f64;

    let fl_ffn = n_tot * 6.0 * mf * f * h;
    let fl_gdn = n_gdn * (2.0 * mf * (conv_dim + v_dim + h) * h + 4.0 * mf * 48.0 * h);
    let fl_attn_lin = n_attn * 2.0 * mf * (q_dim * 2.0 + kv_dim * 2.0 + q_dim) * h;
    let fl_attn_core = n_attn
        * (c.num_q_heads as f64)
        * (c.head_dim as f64)
        * 4.0
        * ((m * start_pos + m * (m + 1) / 2) as f64);
    (fl_ffn + fl_gdn + fl_attn_lin + fl_attn_core) / 1e12
}

fn bench_prefill(
    runner: &mut TernaryBonsaiRunner,
    n_tokens: usize,
) -> Result<(f64, f64, f64), Box<dyn std::error::Error>> {
    runner.set_use_ommasf_prefill(true);
    let prompt: Vec<u32> = (0..n_tokens)
        .map(|i| 1000u32 + (i as u32 % 4096))
        .collect();
    let _ = runner.prefill_tokens(&prompt[..prompt.len().min(64)])?;
    let t0 = Instant::now();
    runner.prefill_tokens(&prompt)?;
    let secs = t0.elapsed().as_secs_f64();
    let tps = n_tokens as f64 / secs;
    let tf = trunk_prefill_tflops(runner, n_tokens, 0) / secs;
    Ok((tps, secs, tf))
}

fn check_oracle_entry(
    runner: &mut TernaryBonsaiRunner,
    label: &str,
    entry: &Value,
) -> Result<(), Box<dyn std::error::Error>> {
    runner.set_use_ommasf_prefill(true);
    let ids: Vec<u32> = entry["prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let (embd, l0, l3, fnorm, trunk_logits, mtp_logits) = runner.probe_oracle(&ids)?;
    println!("\n=== Oracle Parity [{label} | R2] ({} toks) ===", ids.len());
    for (name, vec, jnode) in [
        ("token_embd", &embd, &entry["token_embd"]["last"]),
        ("layer_0_gdn", &l0, &entry["layer_0_gdn"]["last"]),
        ("layer_3_full_attn", &l3, &entry["layer_3_full_attn"]["last"]),
        ("final_norm", &fnorm, &entry["final_norm_last"]),
    ] {
        let ref_l2 = jnode["l2_norm"].as_f64().unwrap();
        let ref16: Vec<f64> = jnode["first_16"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let gpu_l2 = l2_norm(vec);
        let (cos16, maxd) = cosine_first16(vec, &ref16);
        println!(
            "  {name:18}: gpu_l2={gpu_l2:.4} ref_l2={ref_l2:.4} rel_l2={:.4}% cos16={cos16:.6} max_diff16={maxd:.5}",
            100.0 * (gpu_l2 - ref_l2).abs() / ref_l2.max(1e-9)
        );
    }
    let check_top = |tag: &str, gpu_logits: &[f32], ref_arr: &Value| {
        let ref_top: Vec<(usize, f32)> = ref_arr
            .as_array()
            .unwrap()
            .iter()
            .take(10)
            .map(|x| (x["id"].as_u64().unwrap() as usize, x["logit"].as_f64().unwrap() as f32))
            .collect();
        let gpu_top = top_k_ids(gpu_logits, 10);
        let overlap10 = ref_top
            .iter()
            .filter(|(id, _)| gpu_top.iter().any(|(gid, _)| gid == id))
            .count();
        let top1_match = ref_top[0].0 == gpu_top[0].0;
        let top1_diff = (gpu_logits[ref_top[0].0] - ref_top[0].1).abs();
        println!(
            "  {tag:18}: top1_match={top1_match} (gpu={} [{:.3}] vs ref={} [{:.3}], diff={top1_diff:.3}) overlap10={overlap10}/10",
            gpu_top[0].0, gpu_top[0].1, ref_top[0].0, ref_top[0].1
        );
    };
    check_top("trunk_logits", &trunk_logits, &entry["trunk_top16"]);
    if let Some(ml) = mtp_logits {
        check_top("mtp_step0", &ml, &entry["mtp_step0_top16"]);
    }
    Ok(())
}

fn run_parity(runner: &mut TernaryBonsaiRunner, oracle_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    if let Ok(raw) = fs::read_to_string(oracle_path) {
        let oracle: Value = serde_json::from_str(&raw)?;
        for key in ["raw", "chatml_think"] {
            check_oracle_entry(runner, key, &oracle["prompts"][key])?;
        }
    } else {
        println!("[parity] oracle JSON missing at {oracle_path}; skipping oracle diff");
    }

    println!("\n=== Greedy Token-for-Token Parity (no-mtp == mtp K=4) ===");
    let cases: [(&str, Option<ReasoningEffort>, &str, usize); 4] = [
        (
            "math_17x29",
            None,
            "What is 17 * 29? Show brief calculation and the exact answer.",
            64,
        ),
        (
            "json_output",
            None,
            "Return ONLY valid JSON with keys city, country, population_millions for Tokyo.",
            64,
        ),
        (
            "rust_code",
            None,
            "Write a concise Rust function `fn is_prime(n: u64) -> bool` with no explanation.",
            96,
        ),
        (
            "tool_call",
            None,
            "Call get_weather for Rome in celsius. Output a JSON object {\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\",\"unit\":\"celsius\"}}.",
            64,
        ),
    ];
    let mut all_exact = true;
    for (name, effort, prompt, max_toks) in cases {
        let req = RenderRequest::new(vec![
            ChatMessage::system("You are a helpful assistant"),
            ChatMessage::user(prompt),
        ])
        .with_reasoning_effort(effort);
        let ids = runner.tokenizer().render_chat(&req)?.token_ids;
        let mut opts = GenOptions {
            max_tokens: max_toks,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(false),
            reasoning_effort: effort,
            prefix_breakpoints: Vec::new(),
        };
        let mut cb = |_t: &GeneratedToken| true;
        runner.reset_stats();
        let g_off = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        opts.use_mtp = Some(true);
        runner.set_mtp_params(4, 0.0);
        runner.reset_stats();
        let g_on = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
        let exact = g_off.tokens == g_on.tokens;
        all_exact &= exact;
        let first_diff = g_off
            .tokens
            .iter()
            .zip(g_on.tokens.iter())
            .position(|(a, b)| a != b);
        let acc = if runner.total_mtp_drafts > 0 {
            100.0 * runner.total_mtp_accepted as f64 / runner.total_mtp_drafts as f64
        } else {
            0.0
        };
        println!(
            "  {name:12}: exact={exact} (diff={first_diff:?}) | no_mtp={:6.2} tok/s vs mtp={:6.2} tok/s ({:.2}x, acc={acc:5.1}% {}/{})",
            g_off.decode_tok_s(),
            g_on.decode_tok_s(),
            g_on.decode_tok_s() / g_off.decode_tok_s().max(1e-6),
            runner.total_mtp_accepted,
            runner.total_mtp_drafts,
        );
    }
    if !all_exact {
        return Err("greedy no-mtp != mtp mismatch detected!".into());
    }
    println!("  ALL 4/4 GREEDY PARITY CHECKS EXACT=TRUE!");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut model_path = "/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF".to_string();
    let mut do_profile = false;
    let mut do_bench = false;
    let mut do_parity = false;
    let mut mode = "r2".to_string();
    let mut oracle_path = "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/ternary_bonsai_ref_logits.json".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => do_profile = true,
            "--bench" => do_bench = true,
            "--parity" => do_parity = true,
            "--mode" => {
                if let Some(m) = args.get(i + 1) {
                    mode = m.clone();
                    i += 1;
                }
            }
            "--oracle" => {
                if let Some(o) = args.get(i + 1) {
                    oracle_path = o.clone();
                    i += 1;
                }
            }
            s if !s.starts_with('-') => model_path = s.to_string(),
            other => return Err(format!("unknown flag: {other}").into()),
        }
        i += 1;
    }
    if !do_profile && !do_bench && !do_parity {
        do_profile = true;
        do_bench = true;
        do_parity = true;
    }

    let mut cfg = BonsaiRunnerConfig::from_path(&model_path, 16384, true)?;
    if mode == "r1" {
        cfg.r2 = BonsaiR2Flags::r1_baseline();
    }
    let t_init = Instant::now();
    let mut runner = TernaryBonsaiRunner::load(cfg)?;
    let init_s = t_init.elapsed().as_secs_f64();
    let (vfree, vtot) = nemochonk_cuda::mem_get_info()?;
    let mavail = nemochonk_cuda::mem_available_bytes()?;
    println!(
        "Loaded {} [{mode}] in {init_s:.3}s | weights={:.3} GiB | ctx={} | l2_pin={} | VRAM free {:.3}/{:.3} GiB | MemAvail {:.3} GiB",
        runner.model_id(),
        runner.weights_vram_bytes() as f64 / (1u64 << 30) as f64,
        runner.max_context(),
        runner.l2_persisting_active(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );
    println!("  R2 flags: {:?}", runner.r2_flags());

    if do_profile {
        println!("\n=== Kernel-Level % MFU (557 TF OMMA.SF / 281.2 TF QMMA.SF / 144 TF HMMA) & % MBU (642.7 GB/s GDDR7) ===");
        runner.profile_ops(512)?;
        runner.profile_ops(4096)?;
    }

    if do_bench {
        println!("\n=== End-to-End Prefill Sweep (OMMA.SF MFU vs 557.0 TF) ===");
        for n in [512usize, 1024, 2048, 8192] {
            let (tps, secs, tf) = bench_prefill(&mut runner, n)?;
            println!(
                "  pp{n:<4}: {tps:8.1} tok/s ({secs:.3}s) | {tf:5.1} TF = {:4.1}% OMMA557 MFU",
                100.0 * tf / BONSAI_PEAK_OMMA_TF
            );
        }

        println!("\n=== End-to-End Decode Sweep (GDDR7 MBU vs 642.7 GB/s) ===");
        let prompt_text = "Write a complete Rust implementation of a thread-safe LRU cache with O(1) get and put, including brief comments explaining the design.";
        let req = RenderRequest::new(vec![
            ChatMessage::system("You are a helpful assistant"),
            ChatMessage::user(prompt_text),
        ])
        .with_reasoning_effort(None);
        let ids = runner.tokenizer().render_chat(&req)?.token_ids;
        let dram_bytes = BONSAI_M1_EXACT_DRAM_BYTES
            - if runner.l2_persisting_active() {
                BONSAI_GDN_PIN_SAVED_BYTES
            } else {
                0.0
            };

        for tg in [64usize, 128] {
            let opts_off = GenOptions {
                max_tokens: tg,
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
            let bw_exact = (dram_bytes / 1e9) * raw_tps;
            let bw_all_unpinned = (BONSAI_M1_EXACT_DRAM_BYTES / 1e9) * raw_tps;
            let bw_legacy = (runner.weights_vram_bytes() as f64 / 1e9) * raw_tps;
            println!(
                "  tg{tg:<3} RAW      : {raw_tps:6.2} tok/s ({:.3}s) | DRAM={bw_exact:5.1} GB/s ({:4.1}% MBU, unpin={bw_all_unpinned:5.1}, wt_legacy={bw_legacy:5.1})",
                g_off.decode_secs,
                100.0 * bw_exact / BONSAI_PEAK_DRAM_GBS,
            );
            for (k, pmin) in [(3usize, 0.0f32), (4, 0.0), (5, 0.0)] {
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
                println!(
                    "  tg{tg:<3} MTP K={k}  : {mtp_tps:6.2} tok/s ({:.2}x) | exact={} | acc={acc:5.1}% ({}/{}) | tok/r={tpr:.2}",
                    mtp_tps / raw_tps.max(1e-6),
                    g_off.tokens == g_on.tokens,
                    runner.total_mtp_accepted,
                    runner.total_mtp_drafts
                );
            }
        }
    }

    if do_parity {
        run_parity(&mut runner, &oracle_path)?;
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
