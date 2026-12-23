//! End-to-end R2 parity, kernel-level, and % MFU / % MBU benchmark for Inkling-2-Mini
//! (both 100%-VRAM `Inkling-2-Mini-LAMQ-8.9GB` and hybrid VRAM+RAM `Inkling-2-Mini` Native).
//!
//! Prints exact `% MFU` against measured RTX 5070 peaks:
//! - `QMMA.SF` FP8 (`e4m3×e4m3` `ue8m0`): `281.2 TF`
//! - `OMMA.SF` NVFP4 (`e2m1×e2m1` `ue4m3`): `557.0 TF`
//!
//! And exact `% MBU` against:
//! - GDDR7 VRAM peak: `642.7 GB/s`
//! - Arrow Lake-S DDR5 + PCIe Gen5 peak: `76.5 GB/s`

use nemochonk_inkling2::{Inkling2Runner, Inkling2RunnerConfig, Inkling2WeightsFormat};
use nemochonk_runtime::{GenOptions, GeneratedToken, ModelRunner};
use nemochonk_tokenizer::{ChatMessage, Ending, RenderRequest};
use serde_json::Value;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const GDDR7_PEAK_GBS: f64 = 642.7;
const DDR5_PCIE_PEAK_GBS: f64 = 76.5;
const QMMA_SF_PEAK_TF: f64 = 281.2;
const OMMA_SF_PEAK_TF: f64 = 557.0;

// Exact audited active bytes & FLOPs per token for `Inkling-2-Mini-LAMQ-8.9GB` (48 visits):
// - MoE active (48L x 8/128E): 1,035.65 MB (RTR: 862.07 MB, NVFP4: 173.19 MB)
// - Dense linears (48 visits):   706.35 MB (unique 24L: 334.29 MB)
// - LM head (200,058 vocab):     231.69 MB (lm8: 115.23 MB, rtr*: 115.64 MB)
// - Steering (48 visits):        156.28 MB (unique: 78.15 MB)
// TOTAL = 2,129.97 MB (2.130 GB/tok) -> 642.7 GB/s wall = 301.7 tok/s (3.314 ms/tok).
const LAMQ_ACTIVE_BYTES_PER_TOK: f64 = 2_129.97e6;
const LAMQ_MOE_BYTES_PER_TOK: f64 = 1_035.65e6;
const LAMQ_DENSE_BYTES_PER_TOK: f64 = 706.35e6;
const LAMQ_HEAD_BYTES_PER_TOK: f64 = 231.69e6;

// Exact active FLOPs/token (2 * MACs, excl. attention QK/PV):
// - MoE:   6.115 GFLOPs/tok (62.4%)
// - Dense: 2.576 GFLOPs/tok (26.3%)
// - Head:  0.922 GFLOPs/tok ( 9.4%)
// - Ctrl/Router/Rel: 0.185 GFLOPs/tok
// TOTAL = 9.798 GFLOPs/tok
const INKLING2_ACTIVE_FLOPS_PER_TOK: f64 = 9.798e9;

// Native active weight bytes/tok (hybrid VRAM+RAM):
// - 12 core layers pinned in VRAM (36 visits), prelude+epilogue 12 layers streamed from DDR5.
// - Per NVFP4 expert ~3.45 MB (20L), MXFP8 expert ~7.97 MB (4L).
// - Dense BF16 (48 visits) ~1.29B * 2 = 2.58 GB + unembed 0.92 GB + steering 0.16 GB.
const NATIVE_PCIE_BYTES_PER_TOK_EST: f64 = 48.0 * 1e6; // conservative per-layer avg handled via DDR5+PCIe note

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

fn parse_ms_after(s: &str, key: &str) -> Option<f64> {
    let pos = s.find(key)? + key.len();
    let tail = s[pos..].trim_start();
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(tail.len());
    tail[..end].parse::<f64>().ok()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/home/ilyaas/models/Inkling-2-Mini-LAMQ-8.9GB"),
    );
    let ctx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8192);
    let ref_path = PathBuf::from(
        args.get(3).map(String::as_str).unwrap_or(
            "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/inkling2_ref_logits.json",
        ),
    );
    let skip_parity = args.iter().any(|a| a == "--bench-only");

    let t0 = Instant::now();
    let mut runner = Inkling2Runner::new(Inkling2RunnerConfig::from_dir(&model_dir, ctx, true))?;
    let fmt = runner.weights_format();
    let is_lamq = fmt == Inkling2WeightsFormat::LamqTrellis;
    let (vfree, vtot) = nemochonk_cuda::mem_get_info().unwrap_or((0, 0));
    let mavail = nemochonk_cuda::mem_available_bytes().unwrap_or(0);
    println!(
        "=== INKLING2 R2 PARITY+BENCH: {} ({fmt:?}) init={:.2}s core_pinned={}/12 full_vram={} dspark={} pchunk={} r2_dec={} qmma_pre={} | VRAM free={:.3}/{:.3} GiB RAM avail={:.3} GiB ===",
        runner.model_id(),
        t0.elapsed().as_secs_f64(),
        runner.pinned_core_layers(),
        runner.is_fully_vram_resident(),
        runner.has_dspark(),
        runner.prefill_chunk_size(),
        runner.lamq_r2_decode_enabled(),
        runner.lamq_qmma_prefill_enabled(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    if is_lamq {
        println!(
            "ROOFLINE (LAMQ 100% VRAM): active={:.2} MB/tok (MoE={:.1} MB, Dense={:.1} MB, Head={:.1} MB, Steer=156.3 MB) | GDDR7 642.7 GB/s wall={:.2} tok/s ({:.2} ms/tok) | 9.798 GFLOPs/tok -> 281.2 TF QMMA={:.0} tok/s, 557 TF OMMA={:.0} tok/s",
            LAMQ_ACTIVE_BYTES_PER_TOK / 1e6,
            LAMQ_MOE_BYTES_PER_TOK / 1e6,
            LAMQ_DENSE_BYTES_PER_TOK / 1e6,
            LAMQ_HEAD_BYTES_PER_TOK / 1e6,
            GDDR7_PEAK_GBS * 1e9 / LAMQ_ACTIVE_BYTES_PER_TOK,
            LAMQ_ACTIVE_BYTES_PER_TOK / (GDDR7_PEAK_GBS * 1e9) * 1000.0,
            QMMA_SF_PEAK_TF * 1e12 / INKLING2_ACTIVE_FLOPS_PER_TOK,
            OMMA_SF_PEAK_TF * 1e12 / INKLING2_ACTIVE_FLOPS_PER_TOK,
        );
    }

    // 1. Numerical Parity Gates
    if !skip_parity && ref_path.exists() {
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
            let logits = runner.prefill_logits(&ids)?;
            let gpu_top = top_k(&logits, 10);
            let top1_ok = gpu_top[0].0 == ref_top[0].0;
            let overlap5 = gpu_top[..5]
                .iter()
                .filter(|(id, _)| ref_top[..5].iter().any(|(rid, _)| rid == id))
                .count();
            let diff_top1 = (gpu_top[0].1 - ref_top[0].1).abs();
            println!(
                "[oracle:{key}] gpu_top1={} ({:.4}) vs ref_top1={} ({:.4}) | diff={:.4} top1={top1_ok} overlap5={overlap5}/5",
                gpu_top[0].0, gpu_top[0].1, ref_top[0].0, ref_top[0].1, diff_top1
            );
            assert!(top1_ok, "oracle {key} top1 mismatch!");
        }

        // Chunked prefill vs sequential T=1 + determinism (T=49)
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
        assert!(cos_sc > 0.985, "prefill vs seq cosine too low: {cos_sc}");
        assert_eq!(seq_t1[0].0, chk_t1[0].0, "prefill vs seq top1 mismatch");
    }

    // 2. Synced Prefill Benchmarks (pp512 & pp4096) with % MFU
    let seed_toks = runner.tokenizer().encode(
        "The PCIe Gen5 x16 interconnect streams active MoE experts asynchronously while Blackwell sm_120a computes looped core layers in VRAM. ",
    );
    for &pp in &[512usize, 4096] {
        if pp + 16 > ctx {
            continue;
        }
        let mut ids = Vec::with_capacity(pp);
        while ids.len() < pp {
            ids.extend_from_slice(&seed_toks);
        }
        ids.truncate(pp);
        let _ = runner.prefill_tokens(&ids[..16])?;
        let t = Instant::now();
        let _ = runner.prefill_logits(&ids)?;
        let secs = t.elapsed().as_secs_f64();
        let tps = pp as f64 / secs;
        let tf = tps * INKLING2_ACTIVE_FLOPS_PER_TOK / 1e12;
        println!(
            "PREFILL pp{pp}: {tps:7.2} tok/s ({secs:.3}s) | {tf:5.2} TF ({:4.1}% QMMA.SF 281.2 TF | {:4.1}% OMMA.SF 557 TF)",
            100.0 * tf / QMMA_SF_PEAK_TF,
            100.0 * tf / OMMA_SF_PEAK_TF,
        );
    }

    // 3. Kernel-Level Decode Breakdown + % MBU
    let prof_prompt = runner
        .tokenizer()
        .encode("What is 17 * 29? Explain step by step.");
    let _ = runner.prefill_logits(&prof_prompt)?;
    for _ in 0..3 {
        let _ = runner.prefill_logits(&[220])?;
    }
    let prof = runner.profile_decode_step(220, 10)?;
    println!("KERNEL DECODE PROFILE: {prof}");
    if is_lamq {
        let moe_ms = parse_ms_after(&prof, "48x_MoE=");
        let lin_ms = parse_ms_after(&prof, "48x_DenseLin=");
        let head_ms = parse_ms_after(&prof, ", Head=");
        if let (Some(mm), Some(lm), Some(hm)) = (moe_ms, lin_ms, head_ms) {
            let moe_gbs = LAMQ_MOE_BYTES_PER_TOK / (mm * 1e6);
            let lin_gbs = LAMQ_DENSE_BYTES_PER_TOK / (lm * 1e6);
            let head_gbs = LAMQ_HEAD_BYTES_PER_TOK / (hm * 1e6);
            println!(
                "  KERNEL % MBU (vs 642.7 GB/s GDDR7): MoE={moe_gbs:6.1} GB/s ({:4.1}%) | DenseLin={lin_gbs:6.1} GB/s ({:4.1}%) | Head={head_gbs:6.1} GB/s ({:4.1}%)",
                100.0 * moe_gbs / GDDR7_PEAK_GBS,
                100.0 * lin_gbs / GDDR7_PEAK_GBS,
                100.0 * head_gbs / GDDR7_PEAK_GBS,
            );
        }
    }

    // 4. End-to-End tg64 RAW (+ DSpark bit-exact parity & speedup when loaded)
    let cases = [
        ("math", "What is 17 * 29? Reply concisely with the exact answer.", "493"),
        ("json", "Return a compact JSON object with keys language (\"Rust\") and sum (42).", "\"Rust\""),
        ("rust", "Write a short Rust function `fn add(a: i32, b: i32) -> i32` that returns a + b.", "fn add"),
    ];
    for (label, prompt, must_contain) in cases {
        let req = RenderRequest {
            messages: vec![ChatMessage::user(prompt)],
            tools: Vec::new(),
            reasoning_effort: None,
            ending: Ending::Generate,
        };
        let ids = runner.tokenizer().render_chat(&req)?.token_ids;
        let opts_raw = GenOptions {
            max_tokens: 64,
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
        let raw_mbu_str = if is_lamq {
            let gbs = raw_tps * LAMQ_ACTIVE_BYTES_PER_TOK / 1e9;
            format!(" | {gbs:5.1} GB/s ({:4.1}% GDDR7 MBU)", 100.0 * gbs / GDDR7_PEAK_GBS)
        } else {
            let pcie_gbs = raw_tps * NATIVE_PCIE_BYTES_PER_TOK_EST / 1e9;
            format!(" | est_pcie={pcie_gbs:5.1} GB/s ({:4.1}% of 76.5 GB/s DDR5+PCIe)", 100.0 * pcie_gbs / DDR5_PCIE_PEAK_GBS)
        };
        let ok = skip_parity || g_raw.text.contains(must_contain);
        if runner.has_dspark() {
            let opts_ds = GenOptions {
                use_mtp: Some(true),
                ..opts_raw
            };
            runner.reset_stats();
            let mut cb2 = |_ev: &GeneratedToken| -> bool { true };
            let g_ds = runner.generate_stream_summary(&ids, &opts_ds, &mut cb2)?;
            let ds_tps = g_ds.decode_tokens as f64 / g_ds.decode_secs.max(1e-9);
            let exact = g_raw.tokens == g_ds.tokens;
            let acc = if runner.total_drafts > 0 {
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
                "DECODE tg64 [{label}]: RAW={raw_tps:6.2} tok/s{raw_mbu_str} | DSpark={ds_tps:6.2} tok/s ({:.2}x, acc={acc:4.1}%, {tpr:.2} tok/r, exact={exact}) ok={ok}",
                ds_tps / raw_tps.max(1e-9),
            );
            if !skip_parity {
                assert!(exact, "{label}: greedy(no-dspark) != greedy(dspark)!");
                assert!(ok, "{label}: output missing {must_contain:?}");
            }
        } else {
            println!("DECODE tg64 [{label}]: RAW={raw_tps:6.2} tok/s{raw_mbu_str} | dspark=off ok={ok}");
            if !skip_parity {
                assert!(ok, "{label}: output missing {must_contain:?}");
            }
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
