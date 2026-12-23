use nemochonk_muse_glimmer::{MuseRunner, MuseRunnerConfig};
use nemochonk_runtime::{GenOptions, ModelRunner};
use nemochonk_tokenizer::{
    ChatMessage, Ending, MuseOutputParser, OutputParser, ReasoningEffort, RenderRequest, Tokenizer,
};
use serde_json::{json, Value};
use std::fs;
use std::time::Instant;

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        ab += xd * yd;
        aa += xd * xd;
        bb += yd * yd;
    }
    if aa == 0.0 || bb == 0.0 {
        0.0
    } else {
        (ab / (aa.sqrt() * bb.sqrt())) as f32
    }
}

fn l2_norm(a: &[f32]) -> f64 {
    a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    idx.into_iter().take(k).map(|i| (i, logits[i])).collect()
}

fn check_oracle_case(
    runner: &mut MuseRunner,
    name: &str,
    entry: &Value,
) -> Result<bool, Box<dyn std::error::Error>> {
    let ids: Vec<u32> = entry["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_emb_norm = entry["embed_last_norm"].as_f64().unwrap();
    let ref_l0_norm = entry["layer0_last_norm"].as_f64().unwrap();
    let ref_emb_h8: Vec<f32> = entry["embed_last_head8"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let ref_l0_h8: Vec<f32> = entry["layer0_last_head8"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let ref_top16_ids: Vec<usize> = entry["top16_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let ref_top16_vals: Vec<f32> = entry["top16_logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();

    let (emb, l0, logits) = runner.debug_parity_forward(&ids)?;
    let emb_norm = l2_norm(&emb);
    let l0_norm = l2_norm(&l0);
    let emb_cos8 = cosine(&emb[..8], &ref_emb_h8);
    let l0_cos8 = cosine(&l0[..8], &ref_l0_h8);

    let got_top16 = top_k(&logits, 16);
    let got_top1 = got_top16[0];
    let ref_top1 = (ref_top16_ids[0], ref_top16_vals[0]);
    let got_at_ref: Vec<f32> = ref_top16_ids.iter().map(|&i| logits[i]).collect();
    let top16_cos = cosine(&got_at_ref, &ref_top16_vals);
    let top10_overlap = got_top16
        .iter()
        .take(10)
        .filter(|(i, _)| ref_top16_ids[..10].contains(i))
        .count();
    let diff1 = (got_top1.1 - ref_top1.1).abs();
    let ok = got_top1.0 == ref_top1.0 && top16_cos >= 0.995 && top10_overlap >= 8;
    println!(
        "ORACLE [{name}] T={} | emb_norm={emb_norm:.4}/{ref_emb_norm:.4} cos8={emb_cos8:.6} | l0_norm={l0_norm:.4}/{ref_l0_norm:.4} cos8={l0_cos8:.6}",
        ids.len()
    );
    println!(
        "  top1: got=({}, {:.4}) ref=({}, {:.4}) diff={diff1:.4} match={} | top16_cos={top16_cos:.6} | overlap10={top10_overlap}/10 | PASS={ok}",
        got_top1.0,
        got_top1.1,
        ref_top1.0,
        ref_top1.1,
        got_top1.0 == ref_top1.0,
    );
    Ok(ok)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| "/home/ilyaas/models/Loyal-Puli-30B".to_string());
    let oracle_path = args.get(1).cloned().unwrap_or_else(|| {
        "/home/ilyaas/.gemini/antigravity-cli/brain/f76d2d53-3934-408c-9c48-dd18ff468e40/scratch/loyal_puli_ref_logits.json".to_string()
    });
    let mode = args.get(2).map(String::as_str).unwrap_or("all");

    let ctx = if mode.contains("64k") { 65536 } else { 16384 };
    let use_df = !mode.contains("nodf") && mode != "oracle_only" && mode != "memcheck";
    let t0 = Instant::now();
    let cfg = MuseRunnerConfig::from_dir(&model_dir, ctx, use_df);
    let mut runner = MuseRunner::new(cfg)?;
    if mode.contains("now4a4") {
        runner.set_use_w4a4_prefill(false);
    }
    let (vfree, vtot) = nemochonk_cuda::mem_get_info()?;
    let mavail = nemochonk_cuda::mem_available_bytes()?;
    let puli_gb = runner
        .puli
        .as_ref()
        .map(|p| p.weights.vram_bytes as f64 / 1e9)
        .unwrap_or(0.0);
    println!(
        "INIT: {:.2}s | id={} | puli_vram={:.3}GB | VRAM={}/{} | df={} | VRAM free={:.3}/{:.3} GiB | MemAvail={:.3} GiB | ctx={ctx}",
        t0.elapsed().as_secs_f64(),
        runner.model_id(),
        puli_gb,
        runner.vram_layers(),
        runner.cfg.num_layers,
        runner.has_dflash2(),
        vfree as f64 / (1u64 << 30) as f64,
        vtot as f64 / (1u64 << 30) as f64,
        mavail as f64 / (1u64 << 30) as f64,
    );

    if mode == "all" || mode == "oracle" || mode == "oracle_only" || mode == "memcheck" {
        let oracle: Value = serde_json::from_str(&fs::read_to_string(&oracle_path)?)?;
        let ok_raw = check_oracle_case(&mut runner, "raw", &oracle["raw"])?;
        let ok_chat = check_oracle_case(&mut runner, "chat", &oracle["chat"])?;
        if !ok_raw || !ok_chat {
            return Err(format!("Oracle check failed: raw={ok_raw} chat={ok_chat}").into());
        }
        if mode == "oracle_only" || mode == "memcheck" {
            return Ok(());
        }
    }

    if mode == "all" || mode == "prefill" || mode.starts_with("prefill64k") {
        for &len in &[512usize, 2048, 8192] {
            let ids: Vec<u32> = (0..len).map(|i| 1000 + (i % 4096) as u32).collect();
            let _ = runner.prefill_tokens(&ids[..len.min(512)])?;
            let t = Instant::now();
            runner.prefill_tokens(&ids)?;
            let secs = t.elapsed().as_secs_f64();
            println!(
                "PREFILL_{len}: {:.1} tok/s ({secs:.3}s)",
                len as f64 / secs
            );
        }
        if mode.starts_with("prefill64k") {
            let ids: Vec<u32> = (0..65536).map(|i| 1000 + (i % 8192) as u32).collect();
            let t = Instant::now();
            runner.prefill_tokens(&ids)?;
            let secs = t.elapsed().as_secs_f64();
            println!("PREFILL_65536: {:.1} tok/s ({secs:.3}s)", 65536.0 / secs);
        }
    }

    if mode == "all" || mode == "decode" || mode == "parity" {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        })];

        let cases: Vec<(&str, RenderRequest, usize)> = vec![
            (
                "math_17x29",
                RenderRequest {
                    messages: vec![ChatMessage::user(
                        "What is 17 * 29? Show brief reasoning, then give the exact number.",
                    )],
                    tools: vec![],
                    reasoning_effort: Some(ReasoningEffort::Low),
                    ending: Ending::Generate,
                },
                96,
            ),
            (
                "python_code",
                RenderRequest {
                    messages: vec![ChatMessage::user(
                        "Write a concise Python function `is_prime(n: int) -> bool`.",
                    )],
                    tools: vec![],
                    reasoning_effort: Some(ReasoningEffort::Low),
                    ending: Ending::Generate,
                },
                128,
            ),
            (
                "json_output",
                RenderRequest {
                    messages: vec![ChatMessage::user(
                        "Return ONLY a valid JSON object with keys \"city\", \"country\", and \"population_millions\" for Tokyo.",
                    )],
                    tools: vec![],
                    reasoning_effort: Some(ReasoningEffort::Low),
                    ending: Ending::Generate,
                },
                128,
            ),
            (
                "tool_call",
                RenderRequest {
                    messages: vec![ChatMessage::user(
                        "What is the weather in Rome in celsius right now?",
                    )],
                    tools,
                    reasoning_effort: Some(ReasoningEffort::Low),
                    ending: Ending::Generate,
                },
                128,
            ),
        ];

        for (name, rreq, max_toks) in cases {
            let ids = runner.tokenizer.render_chat(&rreq)?.token_ids;
            let opts_no = GenOptions {
                max_tokens: max_toks,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                use_mtp: Some(false),
                reasoning_effort: Some(ReasoningEffort::Low),
                prefix_breakpoints: vec![],
            };
            runner.reset_stats();
            let mut cb0 = |_: &_| true;
            let g0 = runner.generate_stream_summary(&ids, &opts_no, &mut cb0)?;
            let tps0 = g0.decode_tokens as f64 / g0.decode_secs.max(1e-9);
            println!(
                "DECODE [{name}] raw M=1: {:.2} tok/s ({:.2} ms/tok, {} toks, {:.1}% of 99.2 ceiling)",
                tps0,
                1e3 / tps0.max(1e-9),
                g0.decode_tokens,
                100.0 * tps0 / 99.2
            );

            if runner.has_dflash2() {
                for &(label, k1, adap, pld) in &[
                    ("df_k7", 7usize, false, false),
                    ("df_k15", 15usize, false, false),
                    ("df_adap_pld", 15usize, true, true),
                ] {
                    runner.runner_cfg.draft_k = k1;
                    runner.runner_cfg.draft_chain_k2 = 0;
                    runner.runner_cfg.adaptive_chain = adap;
                    runner.runner_cfg.use_pld_suffix = pld;
                    runner.reset_stats();
                    let opts_df = GenOptions {
                        use_mtp: Some(true),
                        ..opts_no.clone()
                    };
                    let mut cb = |_: &_| true;
                    let gd = runner.generate_stream_summary(&ids, &opts_df, &mut cb)?;
                    let exact = g0.tokens == gd.tokens;
                    let tps = gd.decode_tokens as f64 / gd.decode_secs.max(1e-9);
                    let tpr = if runner.total_rounds > 0 {
                        (runner.total_accepted + runner.total_rounds) as f64
                            / runner.total_rounds as f64
                    } else {
                        1.0
                    };
                    let ms_r = if runner.total_rounds > 0 {
                        gd.decode_secs * 1e3 / runner.total_rounds as f64
                    } else {
                        0.0
                    };
                    let sp = runner.stage_profile.clone();
                    let rf = runner.total_rounds.max(1) as f64;
                    let df = sp.draft_calls.max(1) as f64;
                    println!(
                        "  [{label:11}] exact={exact} | {:.2} tok/s ({:.2}x) | tok/r={tpr:.2} | {ms_r:.1} ms/r (dr={:.2} mat={:.2} ver={:.2} c2={} pld={}) | acc={}/{}",
                        tps,
                        tps / tps0.max(1e-9),
                        sp.draft_ms / df,
                        sp.materialize_ms / rf,
                        sp.verify_ms / rf,
                        sp.chain2_triggers,
                        sp.pld_ext_tokens,
                        runner.total_accepted,
                        runner.total_drafts
                    );
                    if !exact {
                        let first_mm = g0
                            .tokens
                            .iter()
                            .zip(gd.tokens.iter())
                            .position(|(a, b)| a != b);
                        println!("    FIRST MISMATCH at {first_mm:?}");
                    }
                }
                let mut parser = Box::new(MuseOutputParser::new());
                let _ = parser.push_str(&g0.text);
                if let Ok(parsed) = parser.finish() {
                    let preview: String = parsed.content.chars().take(120).collect();
                    println!("  content_preview: {preview:?}");
                    if !parsed.tool_calls.is_empty() {
                        println!("  tool_calls: {:?}", parsed.tool_calls);
                    }
                }
            }
        }
    }

    Ok(())
}
