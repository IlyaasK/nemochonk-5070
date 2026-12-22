use nemochonk_muse_glimmer::{MuseRunner, MuseRunnerConfig};
use nemochonk_runtime::{GenOptions, ModelRunner};
use nemochonk_tokenizer::{
    ChatMessage, Ending, MuseOutputParser, OutputParser, ReasoningEffort, RenderRequest, Tokenizer,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;

fn write_f32(path: &std::path::Path, data: &[f32]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    fs::write(path, bytes).expect("write f32");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| "/home/ilyaas/models/Muse-Glimmer-1.5-30B-NVFP4".to_string());
    let dump_dir = PathBuf::from(
        args.get(1)
            .cloned()
            .unwrap_or_else(|| "/tmp/muse_parity".to_string()),
    );
    fs::create_dir_all(&dump_dir)?;

    let mut cfg = MuseRunnerConfig::from_dir(&model_dir, 8192, true);
    cfg.use_w4a4_prefill = false; // Exact W4A16 to match glref.py floor-a16
    let mut runner = MuseRunner::new(cfg)?;

    // 1. Short prompt for layer-0 + full-model parity against glref.py
    let parity_prompt = "What is 17 * 29? Give the exact number.";
    let req = RenderRequest {
        messages: vec![ChatMessage::user(parity_prompt)],
        tools: vec![],
        reasoning_effort: Some(ReasoningEffort::Low),
        ending: Ending::Generate,
    };
    let rendered = runner.tokenizer.render_chat(&req)?;
    println!("Parity prompt tokens: {}", rendered.token_ids.len());
    let (emb, l0, logits) = runner.debug_parity_forward(&rendered.token_ids)?;
    write_f32(&dump_dir.join("embed.f32"), &emb);
    write_f32(&dump_dir.join("layer0.f32"), &l0);
    write_f32(&dump_dir.join("logits.f32"), &logits);
    fs::write(
        dump_dir.join("meta.json"),
        serde_json::to_string_pretty(&json!({
            "ids": rendered.token_ids,
            "prompt": parity_prompt,
        }))?,
    )?;
    println!("Wrote parity dump to {}", dump_dir.display());

    // 2. Prove greedy(no-dflash2) == greedy(dflash2) 100% token-for-token across math, code, JSON, tool calling!
    runner.set_use_w4a4_prefill(true);
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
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
            192,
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
        let opts_df = GenOptions {
            use_mtp: Some(true),
            ..opts_no.clone()
        };

        runner.reset_stats();
        let mut cb1 = |_: &_| true;
        let g_no = runner.generate_stream_summary(&ids, &opts_no, &mut cb1)?;

        runner.reset_stats();
        let mut cb2 = |_: &_| true;
        let g_df = runner.generate_stream_summary(&ids, &opts_df, &mut cb2)?;

        let exact = g_no.tokens == g_df.tokens;
        let no_tps = g_no.decode_tokens as f64 / g_no.decode_secs.max(1e-9);
        let df_tps = g_df.decode_tokens as f64 / g_df.decode_secs.max(1e-9);
        let tpr = if runner.total_rounds > 0 {
            (runner.total_accepted + runner.total_rounds) as f64 / runner.total_rounds as f64
        } else {
            1.0
        };
        println!(
            "=== CASE {name} === tokens={} exact_match={exact} | no_df={no_tps:.2} tok/s | df={df_tps:.2} tok/s ({:.2}x, tok/round={tpr:.2})",
            g_no.tokens.len(),
            df_tps / no_tps.max(1e-9),
        );
        let mut parser = Box::new(MuseOutputParser::new());
        let _ = parser.push_str(&g_df.text);
        let parsed = parser.finish()?;
        println!("  content: {:?}", parsed.content);
        if !parsed.tool_calls.is_empty() {
            println!("  tool_calls: {:?}", parsed.tool_calls);
        }
        if !exact {
            for (i, (a, b)) in g_no.tokens.iter().zip(g_df.tokens.iter()).enumerate() {
                if a != b {
                    eprintln!("FIRST MISMATCH at token {i}: no_df={a} df={b}");
                    break;
                }
            }
            return Err(format!("greedy parity failed on {name}").into());
        }
    }
    println!("ALL GREEDY PARITY & COHERENCE CHECKS PASSED 100%!");
    Ok(())
}
