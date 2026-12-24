use nemochonk_qwen4::{Qwen4Runner, Qwen4RunnerConfig};
use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_tokenizer::Tokenizer as _;
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

fn topk(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    idx.truncate(k);
    idx
}

fn check_oracle(runner: &mut Qwen4Runner, oracle: &Value, key: &str) {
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
    let seq_logits = runner.prefill_logits_sequential(&ids).expect("prefill_logits_seq");
    let (mut aa, mut ab, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in seq_logits.iter().zip(gpu_logits.iter()) {
        aa += (a as f64) * (a as f64);
        ab += (a as f64) * (b as f64);
        bb += (b as f64) * (b as f64);
    }
    let sb_cos = ab / (aa.sqrt() * bb.sqrt());
    let seq_top = topk(&seq_logits, 5);
    let gpu_top = topk(&gpu_logits, 10);
    let top1_match = gpu_top[0].0 == ref_top[0].0;
    let diff = (gpu_top[0].1 - ref_top[0].1).abs();
    let seq_diff = (seq_top[0].1 - ref_top[0].1).abs();
    let overlap10 = gpu_top
        .iter()
        .filter(|(id, _)| ref_top.iter().take(10).any(|(rid, _)| rid == id))
        .count();
    println!(
        "ORACLE {key} (T={}): trunk top1_match={top1_match} gpu=({}, {:.3}) seq=({}, {:.3} sdiff={seq_diff:.4}) ref=({}, {:.3}) diff={diff:.4} seq_vs_batch_cos={sb_cos:.8} overlap10={overlap10}/10",
        ids.len(), gpu_top[0].0, gpu_top[0].1, seq_top[0].0, seq_top[0].1, ref_top[0].0, ref_top[0].1
    );

    if let Some(mtp_logits) = runner.mtp_step0_logits(ref_top[0].0 as u32).expect("mtp_step0") {
        let mref: Vec<(usize, f32)> = entry["mtp_step0"]["top16"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| (o["id"].as_u64().unwrap() as usize, o["logit"].as_f64().unwrap() as f32))
            .collect();
        let mgpu = topk(&mtp_logits, 10);
        let m_match = mgpu[0].0 == mref[0].0;
        let m_diff = (mgpu[0].1 - mref[0].1).abs();
        let m_ov = mgpu
            .iter()
            .filter(|(id, _)| mref.iter().take(10).any(|(rid, _)| rid == id))
            .count();
        println!(
            "ORACLE {key}: mtp0  top1_match={m_match} gpu=({}, {:.3}) ref=({}, {:.3}) diff={m_diff:.4} overlap10={m_ov}/10",
            mgpu[0].0, mgpu[0].1, mref[0].0, mref[0].1
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/ilyaas/models/Qwen4-35B-A3B-NVFP4");
    let oracle_path = args.get(2).map(String::as_str).unwrap_or(
        "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/qwen4_ref_logits.json",
    );
    let mode = args.get(3).map(String::as_str).unwrap_or("all");

    let t0 = Instant::now();
    let cfg = Qwen4RunnerConfig::from_dir(model_dir, 16384, true);
    let mut runner = Qwen4Runner::new(cfg)?;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "Loaded Qwen4 in {:.2}s | vram_e={} ram_e={} disk_e={} thp={} elastic={} | PLE={} ({:.3} GiB) | VRAM free={:.3}/{:.3} GiB | MemAvail={:.3} GiB",
        t0.elapsed().as_secs_f64(),
        runner.vram_hot_experts(),
        runner.ram_cold_experts(),
        runner.disk_cold_experts(),
        runner.pups_thp_arena(),
        runner.pups_elastic_slots(),
        if runner.ple_is_ram_resident() { "RAM-mmap" } else { "SSD-pread" },
        runner.ple_ram_bytes() as f64 / (1u64 << 30) as f64,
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
        let cases = [
            ("math_17x29", "<|im_start|>user\nWhat is 17 * 29? Reply briefly with the exact number.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", 48usize),
            ("json_output", "<|im_start|>user\nReturn a JSON object with keys language=\"Rust\" and sum=42.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", 48usize),
            ("rust_code", "<|im_start|>user\nWrite a concise Rust function fn add(a: i32, b: i32) -> i32.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", 48usize),
        ];
        for (name, rendered, max_tok) in cases {
            let ids = runner.tokenizer.encode(rendered);
            let opts_raw = GenOptions {
                max_tokens: max_tok,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(false),
                reasoning_effort: None,
                prefix_breakpoints: Vec::new(),
            };
            let opts_mtp = GenOptions {
                use_mtp: Some(true),
                ..opts_raw.clone()
            };
            runner.reset_stats();
            let mut cb = |_: &GeneratedToken| true;
            let g_raw = runner.generate_stream_summary(&ids, &opts_raw, &mut cb)?;
            let raw_tps = g_raw.decode_tokens as f64 / g_raw.decode_secs.max(1e-9);

            runner.reset_stats();
            let mut cb2 = |_: &GeneratedToken| true;
            let g_mtp = runner.generate_stream_summary(&ids, &opts_mtp, &mut cb2)?;
            let mtp_tps = g_mtp.decode_tokens as f64 / g_mtp.decode_secs.max(1e-9);
            let exact = g_raw.tokens == g_mtp.tokens;
            println!(
                "PARITY {name}: exact={exact} len={} raw={raw_tps:.2} tok/s mtp={mtp_tps:.2} tok/s ({:.2}x) acc={}/{} | out={:?}",
                g_raw.tokens.len(),
                mtp_tps / raw_tps.max(1e-9),
                runner.total_accepted,
                runner.total_drafts,
                g_raw.text.trim(),
            );
            if !exact {
                eprintln!("  RAW tokens ({}): {:?}", g_raw.tokens.len(), g_raw.tokens);
                eprintln!("  MTP tokens ({}): {:?}", g_mtp.tokens.len(), g_mtp.tokens);
                eprintln!("  MTP text: {:?}", g_mtp.text.trim());
            }
            assert!(exact, "greedy mismatch on {name}!");
        }
    }

    if mode == "all" || mode == "bench" {
        // Exact Qwen4-35B-A3B / Pack-of-Pups active FLOPs/tok (40L dense + HC + 8E MoE + GDN/QSA) and decode bytes/tok:
        //   Active FLOPs/tok (linear + MoE + HC, excl. quadratic QSA): ~11.15 GF/tok!
        //   Decode active bytes/tok (Pack-of-Pups Q8 dense 1.807G + lm_head 0.516G + GDN state 0.120G + 8E*40L ternary 0.274G): 2.717 GB/tok!
        let active_flops_per_tok = 11.15e9f64;
        let is_pups = runner.weights_format() == nemochonk_qwen4::Qwen4WeightsFormat::PackOfPups;
        let decode_bytes_per_tok = if is_pups { 2.717e9f64 } else { 3.5e9f64 };
        let total_e = (runner.vram_hot_experts() + runner.ram_cold_experts() + runner.disk_cold_experts()).max(1);
        let cold_frac = runner.ram_cold_experts() as f64 / total_e as f64;
        let moe_bytes_per_tok = if is_pups { 40.0 * 8.0 * 856_064.0 } else { 40.0 * 8.0 * 1_769_472.0 };
        let pcie_floor_ms = (moe_bytes_per_tok * cold_frac) / (76.5e9) * 1000.0;
        let gddr_floor_ms = (decode_bytes_per_tok - moe_bytes_per_tok * cold_frac) / (642.7e9) * 1000.0;

        // Prefill pp512, pp2048 & pp4096
        for &plen in &[512usize, 2048, 4096] {
            let ids: Vec<u32> = (0..plen).map(|i| 100 + (i as u32 % 5000)).collect();
            let tp = Instant::now();
            runner.prefill_tokens(&ids)?;
            let dt = tp.elapsed().as_secs_f64();
            let tps = plen as f64 / dt;
            // Include causal QSA attention FLOPs (~10L * 2 * 16 * 256 * plen/2 * 2)
            let qsa_flops = 10.0 * (plen as f64) * (plen as f64) * 16.0 * 256.0 * 2.0;
            let eff_tf = (active_flops_per_tok * plen as f64 + qsa_flops) / dt / 1e12;
            println!(
                "BENCH pp{plen}: {tps:.2} tok/s ({dt:.3}s) | eff={eff_tf:.1} TF | MFU: OMMA557={:.1}% QMMA281={:.1}% IMMA284={:.1}% BF16={:.1}%",
                eff_tf / 557.0 * 100.0,
                eff_tf / 281.2 * 100.0,
                eff_tf / 284.0 * 100.0,
                eff_tf / 140.6 * 100.0,
            );
        }
        // tg64 & tg128 raw vs mtp
        let prompt = "<|im_start|>user\nWrite a Rust implementation of quicksort with comments.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        let ids = runner.tokenizer.encode(prompt);
        for &(max_t, use_mtp) in &[(64usize, false), (64usize, true), (128usize, false)] {
            let opts = GenOptions {
                max_tokens: max_t,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(use_mtp),
                reasoning_effort: None,
                prefix_breakpoints: Vec::new(),
            };
            runner.reset_stats();
            let mut cb = |_: &GeneratedToken| true;
            let g = runner.generate_stream_summary(&ids, &opts, &mut cb)?;
            let tps = g.decode_tokens as f64 / g.decode_secs.max(1e-9);
            let bw_gbs = (g.decode_tokens as f64 * decode_bytes_per_tok) / g.decode_secs.max(1e-9) / 1e9;
            let tok_ms = 1000.0 / tps.max(1e-9);
            println!(
                "BENCH tg{max_t} (mtp={use_mtp}): {tps:.2} tok/s ({:.3}s, {tok_ms:.2} ms/tok, {} toks, acc={}/{}) | eff={bw_gbs:.1} GB/s | MBU: GDDR7={:.1}% (floor={gddr_floor_ms:.2}ms+{pcie_floor_ms:.2}ms@76.5GB/s, cold={:.1}%, lru_prom={})",
                g.decode_secs,
                g.decode_tokens,
                runner.total_accepted,
                runner.total_drafts,
                bw_gbs / 642.7 * 100.0,
                cold_frac * 100.0,
                runner.total_lru_promotions,
            );
        }
    }
    Ok(())
}
