//! Live RTX 5070 parity & throughput benchmark for Underdog-Bark-3.0-Pro and Plus.
//! Run when holding a GPU lock:
//!   cargo run --release -p nemochonk-bark-asr --example bark_parity_bench

use nemochonk_bark_asr::{load_wav, resample_linear, BarkAsrEngine, BarkPrecision, SAMPLE_RATE};
use std::path::Path;

const SCRATCH: &str =
    "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch";

fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    (cos, max_abs)
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let raw = std::fs::read(path).expect("read f32 bin");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn bench_variant(
    label: &str,
    model_dir: &Path,
    precision: BarkPrecision,
    ref_enc_bin: &Path,
    ref_key: &str,
    ref_json: &serde_json::Value,
    pcm_10s: &[f32],
    pcm_full: &[f32],
) {
    let t0 = std::time::Instant::now();
    let mut engine = BarkAsrEngine::load_with_precision(model_dir, precision).expect("load engine");
    if precision == BarkPrecision::Nvfp4 {
        println!("\n=== {label} ({precision:?}, mode={}) ===", engine.nvfp4_mode().as_str());
    } else {
        println!("\n=== {label} ({precision:?}) ===");
    }
    println!(
        "loaded in {:.3}s | vram_weights={:.2} MB",
        t0.elapsed().as_secs_f64(),
        engine.vram_weights_bytes() as f64 / 1e6,
    );

    // 1) Encoder numerical parity vs CPU FP32 oracle.
    let ref_ep = read_f32_bin(ref_enc_bin);
    let (got_ep, t_enc, dbg_enc_ms) = engine.encode_pcm_debug(pcm_10s).expect("encode_pcm_debug");
    let (cos, max_abs) = cosine_and_max_abs(&got_ep, &ref_ep);
    println!(
        "enc_proj parity: T_enc={t_enc} cos={cos:.6} max_abs={max_abs:.5} enc_ms={dbg_enc_ms:.3}"
    );

    // 2) Full TDT greedy decode parity vs CPU FP32 oracle.
    let ref_text = ref_json[ref_key]["tdt"]["transcript"].as_str().unwrap();
    let ref_ids: Vec<u32> = ref_json[ref_key]["tdt"]["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    // Warmup + parity check
    let r = engine
        .transcribe_pcm_single_pass(pcm_10s)
        .expect("transcribe 10s");
    let got_ids: Vec<u32> = r.tokens.iter().map(|t| t.id).collect();
    let exact_ids = got_ids == ref_ids;
    let exact_text = r.text == ref_text;
    println!("10s exact_ids={exact_ids} exact_text={exact_text} n_tok={} (ref={})", got_ids.len(), ref_ids.len());
    println!("  REF: {ref_text}");
    println!("  GOT: {}", r.text);

    // 3) 100%-synced median bench (5 runs) on 10s, 30s, 55.15s, 60s (eager + CUDA Graph!).
    let pcm_30s = &pcm_full[..(30 * SAMPLE_RATE).min(pcm_full.len())];
    let mut pcm_60s = pcm_full.to_vec();
    let target_60 = 60 * SAMPLE_RATE;
    while pcm_60s.len() < target_60 {
        let take = (target_60 - pcm_60s.len()).min(pcm_full.len());
        pcm_60s.extend_from_slice(&pcm_full[..take]);
    }
    let only_b32 = std::env::var("BARK_ONLY_B32").as_deref() == Ok("1");
    let cases: Vec<(&str, &[f32], bool, bool)> = if only_b32 {
        vec![("10s_eager", pcm_10s, true, false), ("10s_graph", pcm_10s, true, true)]
    } else {
        vec![
            ("10s_eager", pcm_10s, true, false),
            ("10s_graph", pcm_10s, true, true),
            ("30s_graph", pcm_30s, true, true),
            ("55.15s_eager", pcm_full, true, false),
            ("55.15s_graph", pcm_full, true, true),
            ("60s_graph", pcm_60s.as_slice(), true, true),
            ("55.15s_chunk", pcm_full, false, true),
        ]
    };
    for (clip_name, pcm, single_pass, use_graph) in cases {
        engine.use_cuda_graph = use_graph;
        // Warmup (captures graph when use_graph=true)
        let _ = if single_pass {
            engine.transcribe_pcm_single_pass(pcm).expect("warmup single")
        } else {
            engine.transcribe_pcm(pcm).expect("warmup chunked")
        };
        let mut fe_ms = Vec::new();
        let mut enc_ms = Vec::new();
        let mut dec_ms = Vec::new();
        let mut tot_ms = Vec::new();
        let mut last_rtf = 0.0;
        let mut last_text = String::new();
        for _ in 0..5 {
            let res = if single_pass {
                engine.transcribe_pcm_single_pass(pcm).expect("bench single")
            } else {
                engine.transcribe_pcm(pcm).expect("bench chunked")
            };
            fe_ms.push(res.frontend_ms);
            enc_ms.push(res.encoder_ms);
            dec_ms.push(res.decode_ms);
            tot_ms.push(res.total_ms);
            last_rtf = res.realtime_factor;
            last_text = res.text;
        }
        fe_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        enc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        dec_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        tot_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_tot = tot_ms[2];
        let dur_s = pcm.len() as f64 / SAMPLE_RATE as f64;
        let med_rtf = (dur_s * 1000.0) / med_tot;
        // Exact Parakeet-TDT-0.6B encoder FLOPs (24L d=1024 d_ff=4096 + rel-attn + sub/proj)
        let t_mel = (4000 + pcm.len()) / 160;
        let t_enc = (((t_mel - 1) / 2 + 1) - 1) / 2 + 1;
        let t_enc = (t_enc - 1) / 2 + 1;
        let enc_gflops = 1.2582912 * t_enc as f64 + 0.000196608 * (t_enc * t_enc) as f64 + 0.0217 * t_enc as f64;
        let enc_tflops = enc_gflops / enc_ms[2];
        let peak_tf = precision.peak_tflops();
        let mfu_pct = if !use_graph { 100.0 * enc_tflops / peak_tf } else { 0.0 };
        let mbu_pct = if !use_graph {
            let wt_gb = (engine.vram_weights_bytes() as f64 - 35e6) / 1e9;
            100.0 * (wt_gb / (enc_ms[2] / 1000.0)) / 642.7
        } else {
            0.0
        };
        if !use_graph {
            println!(
                "  [{clip_name:14}] med fe={:.3}ms enc={:.3}ms dec={:.3}ms total={:.3}ms => {:.0}x RT | enc={:.1} TF ({:.1}% of {peak_tf:.1} TF, {:.1}% MBU) (last={:.0}x, len={} chars)",
                fe_ms[2], enc_ms[2], dec_ms[2], med_tot, med_rtf, enc_tflops, mfu_pct, mbu_pct, last_rtf, last_text.len()
            );
        } else {
            println!(
                "  [{clip_name:14}] med fe={:.3}ms enc+dec={:.3}ms total={:.3}ms => {:.0}x RT (last={:.0}x, len={} chars)",
                fe_ms[2], enc_ms[2], med_tot, med_rtf, last_rtf, last_text.len()
            );
        }
    }
    engine.use_cuda_graph = true;

    // 4) Batched 10s encoder + sequential L2-pinned decoder (B=1, 8, 32)
    let peak_tf = precision.peak_tflops();
    for batch in [1usize, 8, 32] {
        let (enc_ms, dec_ms, tot_ms, text0, ids0) =
            engine.bench_batch(pcm_10s, batch).expect("bench_batch");
        let audio_s = batch as f64 * (pcm_10s.len() as f64 / SAMPLE_RATE as f64);
        let rtf = (audio_s * 1000.0) / tot_ms;
        let enc_rtf = (audio_s * 1000.0) / enc_ms;
        let t_enc = 129.0f64;
        let enc_gflops = batch as f64 * (1.2582912 * t_enc + 0.000196608 * t_enc * t_enc + 0.0217 * t_enc);
        let enc_tf = enc_gflops / enc_ms;
        let mfu_pct = 100.0 * enc_tf / peak_tf;
        let ok = text0 == ref_text && ids0 == ref_ids;
        println!(
            "  [batch B={batch:2}x10s] enc={enc_ms:.3}ms ({enc_tf:.1} TF = {mfu_pct:.1}% of {peak_tf:.1} TF, {enc_rtf:.0}x enc-RT) dec={dec_ms:.3}ms tot={tot_ms:.3}ms => {rtf:.0}x RT | item0_exact={ok}"
        );
        if !ok && batch >= 8 {
            println!("    B={batch} GOT: {text0}");
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let scratch = Path::new(SCRATCH);
    let ref_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(scratch.join("bark_ref_outputs.json")).unwrap())
            .unwrap();
    let wav10 = load_wav(&scratch.join("bark_test_10s.wav")).expect("wav10");
    let pcm10 = resample_linear(&wav10.samples, wav10.sample_rate, SAMPLE_RATE as u32);
    let wavf = load_wav(&scratch.join("bark_test_full.wav")).expect("wavf");
    let pcmf = resample_linear(&wavf.samples, wavf.sample_rate, SAMPLE_RATE as u32);

    let pro_dir = Path::new("/home/ilyaas/models/Underdog-Bark-3.0-Pro");
    let plus_dir = Path::new("/home/ilyaas/models/Underdog-Bark-3.0-Plus");
    let pro_bin = scratch.join("bark_pro_enc_proj.bin");
    let plus_bin = scratch.join("bark_plus_enc_proj.bin");

    if mode == "gemm" || mode == "gemm_plus" {
        let (dir, prec) = if mode == "gemm_plus" {
            (plus_dir, BarkPrecision::Native)
        } else {
            (pro_dir, BarkPrecision::Mxfp8)
        };
        let mut eng = BarkAsrEngine::load_with_precision(dir, prec).unwrap();
        eng.bench_gemm_shapes().unwrap();
        if mode == "gemm" {
            let mut eng_plus = BarkAsrEngine::load_with_precision(plus_dir, BarkPrecision::Native).unwrap();
            println!("\n--- Plus Levels2 GEMM Sweep ---");
            eng_plus.bench_gemm_shapes().unwrap();
        }
        return;
    }
    if mode == "gemm_nvfp4" {
        let mut eng = BarkAsrEngine::load_with_precision(pro_dir, BarkPrecision::Nvfp4).unwrap();
        eng.bench_gemm_shapes().unwrap();
        return;
    }
    if mode == "profile_nvfp4" {
        let mut eng = BarkAsrEngine::load_with_precision(pro_dir, BarkPrecision::Nvfp4).unwrap();
        println!("--- Pro NVFP4 ({}) (10s) ---", eng.nvfp4_mode().as_str());
        eng.profile_breakdown(&pcm10).unwrap();
        println!("--- Pro NVFP4 ({}) (55.15s) ---", eng.nvfp4_mode().as_str());
        eng.profile_breakdown(&pcmf).unwrap();
        return;
    }
    if mode == "profile" || mode == "roofline" || mode == "--roofline" {
        for (name, dir, prec) in [
            ("Pro BF16", pro_dir, BarkPrecision::Native),
            ("Pro MXFP8", pro_dir, BarkPrecision::Mxfp8),
            ("Plus Levels2", plus_dir, BarkPrecision::Native),
            ("Plus MXFP8", plus_dir, BarkPrecision::Mxfp8),
        ] {
            let mut eng = BarkAsrEngine::load_with_precision(dir, prec).unwrap();
            println!("--- {name} (10s) ---");
            eng.profile_breakdown(&pcm10).unwrap();
            println!("--- {name} (55.15s) ---");
            eng.profile_breakdown(&pcmf).unwrap();
        }
        return;
    }
    if mode == "all" || mode == "pro_bf16" {
        bench_variant(
            "Underdog-Bark-3.0-Pro",
            pro_dir,
            BarkPrecision::Native,
            &pro_bin,
            "pro",
            &ref_json,
            &pcm10,
            &pcmf,
        );
    }
    if mode == "all" || mode == "pro_mxfp8" {
        bench_variant(
            "Underdog-Bark-3.0-Pro",
            pro_dir,
            BarkPrecision::Mxfp8,
            &pro_bin,
            "pro",
            &ref_json,
            &pcm10,
            &pcmf,
        );
    }
    if mode == "pro_nvfp4" {
        bench_variant(
            "Underdog-Bark-3.0-Pro",
            pro_dir,
            BarkPrecision::Nvfp4,
            &pro_bin,
            "pro",
            &ref_json,
            &pcm10,
            &pcmf,
        );
    }
    if mode == "all" || mode == "plus" {
        bench_variant(
            "Underdog-Bark-3.0-Plus",
            plus_dir,
            BarkPrecision::Native,
            &plus_bin,
            "plus",
            &ref_json,
            &pcm10,
            &pcmf,
        );
    }
    if mode == "all" || mode == "plus_mxfp8" {
        bench_variant(
            "Underdog-Bark-3.0-Plus",
            plus_dir,
            BarkPrecision::Mxfp8,
            &plus_bin,
            "plus",
            &ref_json,
            &pcm10,
            &pcmf,
        );
    }
}
