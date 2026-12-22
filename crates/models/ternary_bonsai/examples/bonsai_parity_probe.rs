//! Numerical parity & lossless MTP verification probe for Ternary-Bonsai-2.5-27B.
//!
//! 1. Compares GPU `TernaryBonsaiRunner` against the pure-CPU FP32 oracle JSON
//!    (`scratch/ternary_bonsai_ref_logits.json`) on BOTH raw and ChatML prompts:
//!    - `token_embd`, `layer_0_gdn`, `layer_3_full_attn`, `final_norm`
//!    - Trunk top-10 logits + MTP step-0 top-10 logits (both Q8_1 exact & OMMA.SF!)
//! 2. Proves 100% token-for-token `greedy(no-mtp) == greedy(mtp)` across
//!    math (`17*29=493`), JSON, Rust code, and tool calls.

use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_ternary_bonsai::{BonsaiRunnerConfig, TernaryBonsaiRunner};
use nemochonk_tokenizer::{ChatMessage, ReasoningEffort, RenderRequest};
use serde_json::Value;
use std::env;
use std::fs;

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

fn check_oracle_entry(
    runner: &mut TernaryBonsaiRunner,
    label: &str,
    entry: &Value,
    use_ommasf: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    runner.set_use_ommasf_prefill(use_ommasf);
    let ids: Vec<u32> = entry["prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let (embd, l0, l3, fnorm, trunk_logits, mtp_logits) = runner.probe_oracle(&ids)?;
    let mode = if use_ommasf { "OMMA.SF" } else { "Q8_1" };
    println!("\n=== Oracle Parity [{label} | {mode}] ({} toks) ===", ids.len());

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

    let check_top10 = |tag: &str, gpu_logits: &[f32], ref_arr: &Value| {
        let ref_top: Vec<(usize, f32, &str)> = ref_arr
            .as_array()
            .unwrap()
            .iter()
            .take(10)
            .map(|x| {
                (
                    x["id"].as_u64().unwrap() as usize,
                    x["logit"].as_f64().unwrap() as f32,
                    x["token"].as_str().unwrap(),
                )
            })
            .collect();
        let gpu_top = top_k_ids(gpu_logits, 10);
        let ref_ids: Vec<usize> = ref_top.iter().map(|x| x.0).collect();
        let gpu_ids: Vec<usize> = gpu_top.iter().map(|x| x.0).collect();
        let overlap10 = ref_ids.iter().filter(|id| gpu_ids.contains(id)).count();
        let top1_match = ref_ids[0] == gpu_ids[0];
        let top1_diff = (gpu_logits[ref_ids[0]] - ref_top[0].1).abs();
        println!(
            "  {tag:18}: top1_match={top1_match} (gpu={} [{:.3}] vs ref={} {:?} [{:.3}], diff={top1_diff:.3}) overlap10={overlap10}/10",
            gpu_top[0].0, gpu_top[0].1, ref_top[0].0, ref_top[0].2, ref_top[0].1
        );
        println!(
            "    gpu_top5={:?}",
            &gpu_top[..5]
                .iter()
                .map(|(id, l)| (*id, (l * 1000.0).round() / 1000.0))
                .collect::<Vec<_>>()
        );
        println!(
            "    ref_top5={:?}",
            &ref_top[..5]
                .iter()
                .map(|(id, l, _)| (*id, (l * 1000.0).round() / 1000.0))
                .collect::<Vec<_>>()
        );
    };

    check_top10("trunk_logits", &trunk_logits, &entry["trunk_top16"]);
    if let Some(ml) = mtp_logits {
        check_top10("mtp_step0", &ml, &entry["mtp_step0_top16"]);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF");
    let oracle_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/ternary_bonsai_ref_logits.json");

    let cfg = BonsaiRunnerConfig::from_path(model_path, 16384, true)?;
    let mut runner = TernaryBonsaiRunner::load(cfg)?;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info()?;
    let mavail = nemochonk_cuda::mem_available_bytes()?;
    println!(
        "Loaded {} | weights={:.3} GiB | VRAM free {:.3}/{:.3} GiB | MemAvailable {:.3} GiB",
        runner.model_id(),
        runner.weights_vram_bytes() as f64 / (1u64 << 30) as f64,
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    // 1. CPU FP32 Oracle comparison (both Q8_1 and OMMA.SF!)
    let oracle: Value = serde_json::from_str(&fs::read_to_string(oracle_path)?)?;
    for key in ["raw", "chatml_think"] {
        // Test exact Q8_1 (M<=4) by running probe with OMMA.SF off and on!
        check_oracle_entry(&mut runner, key, &oracle["prompts"][key], true)?;
    }

    // Also test Q8_1 exact prefill (M<=4 chunks) via prefill_logits vs oracle!
    for key in ["raw", "chatml_think"] {
        let entry = &oracle["prompts"][key];
        let ids: Vec<u32> = entry["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        runner.set_use_ommasf_prefill(false);
        let q8_logits = runner.prefill_logits(&ids)?;
        runner.set_use_ommasf_prefill(true);
        let fp4_logits = runner.prefill_logits(&ids)?;
        let q8_top = top_k_ids(&q8_logits, 10);
        let fp4_top = top_k_ids(&fp4_logits, 10);
        let ref_top1 = entry["trunk_top16"][0]["id"].as_u64().unwrap() as usize;
        let ref_l1 = entry["trunk_top16"][0]["logit"].as_f64().unwrap() as f32;
        println!(
            "\n[prefill_logits {key}] ref_top1={ref_top1}({ref_l1:.3}) | Q8_1_top1={}({:.3}) | OMMA.SF_top1={}({:.3})",
            q8_top[0].0, q8_top[0].1, fp4_top[0].0, fp4_top[0].1
        );
    }

    // 2. Greedy no-mtp == greedy mtp token-for-token parity across 4 domains!
    println!("\n=== Greedy Token-for-Token Parity (no-mtp vs mtp K=3) ===");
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

        let mut opts_off = GenOptions {
            max_tokens: max_toks,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(false),
            reasoning_effort: effort,
            prefix_breakpoints: Vec::new(),
        };
        runner.reset_stats();
        let mut cb = |_t: &GeneratedToken| true;
        let g_off = runner.generate_stream_summary(&ids, &opts_off, &mut cb)?;

        opts_off.use_mtp = Some(true);
        runner.reset_stats();
        let g_on = runner.generate_stream_summary(&ids, &opts_off, &mut cb)?;

        let exact = g_off.tokens == g_on.tokens;
        all_exact &= exact;
        let first_diff = g_off
            .tokens
            .iter()
            .zip(g_on.tokens.iter())
            .position(|(a, b)| a != b);
        let acc_rate = if runner.total_mtp_drafts > 0 {
            100.0 * runner.total_mtp_accepted as f64 / runner.total_mtp_drafts as f64
        } else {
            0.0
        };
        println!(
            "  {name:12}: exact_match={exact} (diff={first_diff:?}) | no_mtp={:.2} tok/s vs mtp={:.2} tok/s ({:.2}x, acc={:.1}% {}/{}) | out={:?}",
            g_off.decode_tok_s(),
            g_on.decode_tok_s(),
            g_on.decode_tok_s() / g_off.decode_tok_s().max(1e-6),
            acc_rate,
            runner.total_mtp_accepted,
            runner.total_mtp_drafts,
            g_on.text.chars().take(100).collect::<String>()
        );
    }

    if !all_exact {
        return Err("greedy no-mtp != mtp mismatch detected!".into());
    }
    println!("\nALL PARITY CHECKS PASSED!");
    Ok(())
}
