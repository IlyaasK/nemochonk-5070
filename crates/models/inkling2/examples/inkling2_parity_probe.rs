//! Live RTX 5070 numerical parity & speculative-decode probe for Inkling-2-Mini
//! (works for BOTH native NVFP4/MXFP8 and 100%-VRAM LookAtMyQuant `inkling2-packed-v1`!).

use nemochonk_inkling2::{Inkling2Runner, Inkling2RunnerConfig};
use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_tokenizer::{ChatMessage, Ending, RenderRequest};
use serde_json::Value;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let k = k.min(idx.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
    });
    idx.truncate(k);
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

fn cosine_and_maxdiff(a: &[f32], b: &[f32]) -> (f64, f32) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut maxd = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        maxd = maxd.max((x - y).abs());
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-12), maxd)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/home/ilyaas/models/Inkling-2-Mini"),
    );
    let ref_path = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/inkling2_ref_logits.json"),
    );

    let t0 = Instant::now();
    let mut cfg = Inkling2RunnerConfig::from_dir(&model_dir, 8192, true);
    if let Some(k_str) = args.get(3) {
        cfg.draft_k = Some(k_str.parse()?);
    }
    let mut runner = Inkling2Runner::new(cfg)?;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "=== INKLING2 PARITY PROBE: {} ({:?}) init={:.2}s core_pinned={}/12 full_vram={} dspark={} | VRAM free={:.3}/{:.3} GiB RAM avail={:.3} GiB ===",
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

    // 1. Oracle parity (raw + chat)
    let ref_json: Value = serde_json::from_str(&fs::read_to_string(&ref_path)?)?;
    for key in ["raw_prompt", "chat_prompt"] {
        let sec = &ref_json[key];
        let ids: Vec<u32> = sec["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ref_top: Vec<(usize, f32)> = sec["top16_logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| (v["id"].as_u64().unwrap() as usize, v["logit"].as_f64().unwrap() as f32))
            .collect();
        let ref_drafts: Vec<u32> = sec["dspark"]["draft_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();

        let logits = runner.prefill_logits(&ids)?;
        let gpu_top = top_k(&logits, 10);
        let top1_ok = gpu_top[0].0 == ref_top[0].0;
        let overlap5 = gpu_top[..5]
            .iter()
            .filter(|(id, _)| ref_top[..5].iter().any(|(rid, _)| rid == id))
            .count();
        let diff_top1 = (gpu_top[0].1 - ref_top[0].1).abs();
        println!(
            "[oracle:{key}] gpu_top1={} ({:.4}) vs ref_top1={} ({:.4}) | diff={:.4} top1_match={top1_ok} overlap5={overlap5}/5",
            gpu_top[0].0, gpu_top[0].1, ref_top[0].0, ref_top[0].1, diff_top1
        );
        if runner.has_dspark() {
            let anchor = gpu_top[0].0 as u32;
            let drafts = runner.draft_dspark_greedy(anchor, 7)?;
            let draft_match = drafts.iter().zip(ref_drafts.iter()).filter(|(a, b)| a == b).count();
            let draft_txt = runner.tokenizer().decode(&drafts, false).unwrap_or_default();
            println!(
                "  dspark drafts={drafts:?} (ref={ref_drafts:?}) exact={draft_match}/7 text={draft_txt:?}"
            );
        }
        assert!(top1_ok, "oracle {key} top1 mismatch!");
    }

    // 2. Chunked prefill vs sequential T=1 + determinism (T=36)
    let test_str = "The quick brown fox jumps over the lazy dog. ".repeat(4);
    let test_ids = runner.tokenizer().encode(&test_str);
    let seq_logits = runner.prefill_logits_sequential(&test_ids)?;
    let chunk_r1 = runner.prefill_logits(&test_ids)?;
    let chunk_r2 = runner.prefill_logits(&test_ids)?;
    let (cos_sc, max_sc) = cosine_and_maxdiff(&seq_logits, &chunk_r1);
    let (_, max_det) = cosine_and_maxdiff(&chunk_r1, &chunk_r2);
    let seq_t1 = top_k(&seq_logits, 5);
    let chk_t1 = top_k(&chunk_r1, 5);
    println!(
        "[prefill_vs_seq T={}] cos={cos_sc:.7} max_diff={max_sc:.5} det_diff={max_det:.6} top1_eq={} seq={:?} chunk={:?}",
        test_ids.len(),
        seq_t1[0].0 == chk_t1[0].0,
        seq_t1[0],
        chk_t1[0],
    );
    assert!(max_det < 1e-4, "nondeterministic prefill max_det={max_det}");
    assert!(cos_sc > 0.990, "prefill vs seq cosine too low: {cos_sc}");
    assert_eq!(seq_t1[0].0, chk_t1[0].0, "prefill vs seq top1 mismatch");

    // 3. Token-for-token greedy(no-dspark) == greedy(dspark) + real coherence!
    let cases = [
        (
            "math_17x29",
            "What is 17 * 29? Reply concisely with the exact answer.",
            96usize,
            "493",
        ),
        (
            "json_output",
            "Return a compact JSON object with keys language (\"Rust\") and sum (42).",
            96usize,
            "\"Rust\"",
        ),
        (
            "rust_code",
            "Write a short Rust function `fn add(a: i32, b: i32) -> i32` that returns a + b.",
            96usize,
            "fn add",
        ),
    ];

    for (name, prompt, max_tok, must_contain) in cases {
        let req = RenderRequest {
            messages: vec![ChatMessage::user(prompt)],
            tools: Vec::new(),
            reasoning_effort: None,
            ending: Ending::Generate,
        };
        let ids = runner.tokenizer().render_chat(&req)?.token_ids;

        let opts_raw = GenOptions {
            max_tokens: max_tok,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: Some(false),
            reasoning_effort: None,
            prefix_breakpoints: Vec::new(),
        };
        runner.reset_stats();
        let mut cb = |_ev: &GeneratedToken| -> bool { true };
        let g_raw = runner.generate_stream_summary(&ids, &opts_raw, &mut cb)?;
        let raw_tps = g_raw.decode_tokens as f64 / g_raw.decode_secs.max(1e-9);

        let opts_ds = GenOptions {
            use_mtp: Some(true),
            ..opts_raw
        };
        runner.reset_stats();
        let mut cb2 = |_ev: &GeneratedToken| -> bool { true };
        let g_ds = runner.generate_stream_summary(&ids, &opts_ds, &mut cb2)?;
        let ds_tps = g_ds.decode_tokens as f64 / g_ds.decode_secs.max(1e-9);
        let exact = g_raw.tokens == g_ds.tokens;
        let has_expected = g_raw.text.contains(must_contain);
        let acc_rate = if runner.total_drafts > 0 {
            100.0 * runner.total_accepted as f64 / runner.total_drafts as f64
        } else {
            0.0
        };
        let tpr = if runner.total_rounds > 0 {
            (runner.total_accepted + runner.total_rounds) as f64 / runner.total_rounds as f64
        } else {
            1.0
        };
        println!(
            "[{name}] exact_match={exact} ({}/{} toks) contains({must_contain:?})={has_expected} | raw={raw_tps:.2} tok/s vs dspark={ds_tps:.2} tok/s ({:.2}x, acc={acc_rate:.1}%, {tpr:.2} tok/r)",
            g_raw.tokens.len(),
            g_ds.tokens.len(),
            ds_tps / raw_tps.max(1e-9),
        );
        let preview: String = g_raw.text.chars().take(160).collect();
        println!("  text: {preview:?}");
        assert!(exact, "{name}: greedy(no-dspark) != greedy(dspark)!");
        assert!(has_expected, "{name}: output missing {must_contain:?}!");
    }

    println!("ALL INKLING2 PARITY CHECKS PASSED!");
    Ok(())
}
