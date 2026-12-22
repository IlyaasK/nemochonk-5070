//! Production interactive `chat` CLI & lightweight OpenAI-compatible HTTP `serve` mode
//! for Apple M1 Pro Borealis Vulkan 1.4 (`Ternary-Bonsai-2.5-27B` GGUF & `Inkling-2-Mini-LAMQ` dir).

use crate::models::inkling2_lamq::Inkling2LamqEngine;
use crate::models::ternary_bonsai::TernaryBonsaiEngine;
use crate::vk::VkContext;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct CompletionOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub finish_reason: &'static str,
}

pub enum LoadedEngine {
    TernaryBonsai {
        name: String,
        engine: Box<TernaryBonsaiEngine>,
        default_spec: usize,
    },
    Inkling2Lamq {
        name: String,
        engine: Box<Inkling2LamqEngine>,
        default_spec: usize,
    },
}

impl LoadedEngine {
    pub fn load(model_path: &str, max_ctx: usize) -> Result<Self, String> {
        let path = Path::new(model_path);
        let ctx = VkContext::new()?;
        if path.is_dir() && path.join("manifest.json").exists() {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("inkling2-mini-lamq")
                .to_string();
            let engine = Inkling2LamqEngine::load(ctx, path, max_ctx)?;
            Ok(Self::Inkling2Lamq {
                name,
                engine: Box::new(engine),
                default_spec: 0, // RAW T=1 is optimal on M1 Pro sparse 8/128 MoE
            })
        } else if path.is_file() {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ternary-bonsai-2.5-27b")
                .to_string();
            let engine = TernaryBonsaiEngine::load(ctx, path, max_ctx)?;
            Ok(Self::TernaryBonsai {
                name,
                engine: Box::new(engine),
                default_spec: 3, // MTP K=3 hits 22+ tok/s on M1 Pro
            })
        } else {
            Err(format!(
                "Cannot detect model at `{model_path}` (expected a .gguf file or Inkling-2 LAMQ directory with manifest.json)"
            ))
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::TernaryBonsai { name, .. } | Self::Inkling2Lamq { name, .. } => name,
        }
    }

    pub fn default_spec(&self) -> usize {
        match self {
            Self::TernaryBonsai { default_spec, .. } | Self::Inkling2Lamq { default_spec, .. } => {
                *default_spec
            }
        }
    }

    pub fn complete(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: usize,
        spec_override: Option<usize>,
    ) -> Result<CompletionOutput, String> {
        let k_spec = spec_override.unwrap_or_else(|| self.default_spec());
        match self {
            Self::TernaryBonsai { engine, .. } => {
                let mut prompt = String::new();
                for msg in messages {
                    prompt.push_str(&format!(
                        "<|im_start|>{}\n{}<|im_end|>\n",
                        msg.role, msg.content
                    ));
                }
                prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                let ids = engine.tokenizer.encode(&prompt);
                let prompt_tokens = ids.len();
                let stats = engine.generate_greedy(&ids, max_tokens.max(1), k_spec)?;
                let mut toks = stats.tokens;
                let hit_eos = toks.last() == Some(&engine.tokenizer.eos_id);
                if hit_eos {
                    toks.pop();
                }
                let completion_tokens = toks.len();
                let text = engine.tokenizer.decode(&toks);
                Ok(CompletionOutput {
                    text,
                    prompt_tokens,
                    completion_tokens,
                    prefill_secs: stats.prefill_secs,
                    decode_secs: stats.decode_secs,
                    finish_reason: if hit_eos { "stop" } else { "length" },
                })
            }
            Self::Inkling2Lamq { engine, .. } => {
                let mut prompt = String::new();
                let has_system = messages.iter().any(|m| m.role == "system");
                if !has_system {
                    prompt.push_str(
                        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                    );
                }
                for msg in messages {
                    let tag = match msg.role.as_str() {
                        "system" => "<|message_system|>",
                        "assistant" => "<|message_model|>",
                        _ => "<|message_user|>",
                    };
                    prompt.push_str(&format!(
                        "{tag}<|content_text|>{}<|end_message|>",
                        msg.content
                    ));
                }
                let ids = engine.tokenizer.encode(&prompt);
                let prompt_tokens = ids.len();
                let stats = engine.generate_greedy_ex(&ids, max_tokens.max(1), k_spec)?;
                let completion_tokens = stats.tokens.len();
                let raw_text = engine.tokenizer.decode(&stats.tokens);
                let hit_eos = raw_text.contains("<|content_model_end_sampling|>");
                // Extract clean post-thinking content if present, otherwise strip control tags gracefully
                let text = if let Some((_, after)) = raw_text.split_once("<|content_text|>") {
                    after
                        .split("<|end_message|>")
                        .next()
                        .unwrap_or(after)
                        .to_string()
                } else {
                    raw_text
                        .replace("<|message_model|>", "")
                        .replace("<|content_thinking|>", "")
                        .replace("<|end_message|>", "")
                        .replace("<|content_model_end_sampling|>", "")
                };
                Ok(CompletionOutput {
                    text,
                    prompt_tokens,
                    completion_tokens,
                    prefill_secs: stats.prefill_secs,
                    decode_secs: stats.decode_secs,
                    finish_reason: if hit_eos { "stop" } else { "length" },
                })
            }
        }
    }
}

pub fn run_chat(
    model_path: &str,
    one_shot_prompt: Option<&str>,
    max_tokens: usize,
    spec_override: Option<usize>,
) -> Result<(), String> {
    let mut loaded = LoadedEngine::load(model_path, 4096)?;
    let k_spec = spec_override.unwrap_or_else(|| loaded.default_spec());
    eprintln!(
        "[vk_agx chat] Ready: {} (spec K={k_spec}, max_tokens={max_tokens})",
        loaded.model_name()
    );

    if let Some(prompt) = one_shot_prompt {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }];
        let out = loaded.complete(&msgs, max_tokens, spec_override)?;
        println!("{}", out.text);
        let dec_toks = out.completion_tokens.saturating_sub(1);
        eprintln!(
            "[stats] prompt={} tok ({:.1} tok/s), gen={} tok ({:.2} tok/s)",
            out.prompt_tokens,
            out.prompt_tokens as f64 / out.prefill_secs.max(1e-9),
            out.completion_tokens,
            dec_toks as f64 / out.decode_secs.max(1e-9),
        );
        return Ok(());
    }

    let stdin = std::io::stdin();
    let mut history: Vec<ChatMessage> = Vec::new();
    let mut line = String::new();
    loop {
        print!("\nYou> ");
        std::io::stdout().flush().ok();
        line.clear();
        let n = stdin
            .read_line(&mut line)
            .map_err(|e| format!("stdin read: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/clear" {
            history.clear();
            println!("[history cleared]");
            continue;
        }
        history.push(ChatMessage {
            role: "user".to_string(),
            content: trimmed.to_string(),
        });
        let out = loaded.complete(&history, max_tokens, spec_override)?;
        println!("\nAssistant> {}", out.text);
        let dec_toks = out.completion_tokens.saturating_sub(1);
        eprintln!(
            "[stats] prompt={} tok ({:.1} tok/s), gen={} tok ({:.2} tok/s)",
            out.prompt_tokens,
            out.prompt_tokens as f64 / out.prefill_secs.max(1e-9),
            out.completion_tokens,
            dec_toks as f64 / out.decode_secs.max(1e-9),
        );
        history.push(ChatMessage {
            role: "assistant".to_string(),
            content: out.text,
        });
    }
    Ok(())
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_client(
    mut stream: TcpStream,
    engine: &mut LoadedEngine,
    spec_override: Option<usize>,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        send_http(&mut stream, "400 Bad Request", "application/json", r#"{"error":"bad request"}"#);
        return;
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_length = 0usize;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline).unwrap_or(0) == 0 {
            break;
        }
        let htrim = hline.trim();
        if htrim.is_empty() {
            break;
        }
        if let Some((k, v)) = htrim.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    if method == "GET" && path == "/health" {
        let body = json!({
            "status": "ok",
            "model": engine.model_name(),
            "backend": "vk_agx_borealis_m1pro"
        })
        .to_string();
        send_http(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && path == "/v1/models" {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let body = json!({
            "object": "list",
            "data": [{
                "id": engine.model_name(),
                "object": "model",
                "created": now,
                "owned_by": "vk_agx"
            }]
        })
        .to_string();
        send_http(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "POST" && path == "/v1/chat/completions" {
        if content_length > 4 * 1024 * 1024 {
            send_http(&mut stream, "413 Payload Too Large", "application/json", r#"{"error":"body too large"}"#);
            return;
        }
        let mut body_bytes = vec![0u8; content_length];
        if reader.read_exact(&mut body_bytes).is_err() {
            send_http(&mut stream, "400 Bad Request", "application/json", r#"{"error":"incomplete body"}"#);
            return;
        }
        let req_json: Value = match serde_json::from_slice(&body_bytes) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({"error": format!("invalid json: {e}")}).to_string();
                send_http(&mut stream, "400 Bad Request", "application/json", &err);
                return;
            }
        };

        let max_tokens = req_json["max_tokens"]
            .as_u64()
            .or_else(|| req_json["max_completion_tokens"].as_u64())
            .unwrap_or(256)
            .clamp(1, 2048) as usize;
        let is_stream = req_json["stream"].as_bool().unwrap_or(false);

        let mut msgs = Vec::new();
        if let Some(arr) = req_json["messages"].as_array() {
            for item in arr {
                let role = item["role"].as_str().unwrap_or("user").to_string();
                let content = item["content"].as_str().unwrap_or("").to_string();
                msgs.push(ChatMessage { role, content });
            }
        }
        if msgs.is_empty() {
            send_http(&mut stream, "400 Bad Request", "application/json", r#"{"error":"messages required"}"#);
            return;
        }

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let id = format!("chatcmpl-vkagx-{now}");
        let model_id = engine.model_name().to_string();

        match engine.complete(&msgs, max_tokens, spec_override) {
            Ok(out) => {
                let pp_tps = out.prompt_tokens as f64 / out.prefill_secs.max(1e-9);
                let dec_tps = out.completion_tokens.saturating_sub(1) as f64 / out.decode_secs.max(1e-9);
                if is_stream {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                    let _ = stream.write_all(hdr.as_bytes());
                    let c1 = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": out.text},
                            "finish_reason": Value::Null
                        }]
                    });
                    let c2 = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": out.finish_reason
                        }]
                    });
                    let _ = write!(stream, "data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n");
                    let _ = stream.flush();
                } else {
                    let body = json!({
                        "id": id,
                        "object": "chat.completion",
                        "created": now,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": out.text
                            },
                            "finish_reason": out.finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": out.prompt_tokens,
                            "completion_tokens": out.completion_tokens,
                            "total_tokens": out.prompt_tokens + out.completion_tokens
                        },
                        "timings": {
                            "prefill_tok_s": (pp_tps * 10.0).round() / 10.0,
                            "decode_tok_s": (dec_tps * 100.0).round() / 100.0
                        }
                    })
                    .to_string();
                    send_http(&mut stream, "200 OK", "application/json", &body);
                }
            }
            Err(e) => {
                let err = json!({"error": e}).to_string();
                send_http(&mut stream, "500 Internal Server Error", "application/json", &err);
            }
        }
        return;
    }

    send_http(&mut stream, "404 Not Found", "application/json", r#"{"error":"not found"}"#);
}

pub fn run_serve(
    model_path: &str,
    host: &str,
    port: u16,
    spec_override: Option<usize>,
) -> Result<(), String> {
    let mut loaded = LoadedEngine::load(model_path, 4096)?;
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let k_spec = spec_override.unwrap_or_else(|| loaded.default_spec());
    println!(
        "[vk_agx serve] Listening on http://{addr} | model={} (spec K={k_spec})",
        loaded.model_name()
    );
    println!("[vk_agx serve] Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions");

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => handle_client(stream, &mut loaded, spec_override),
            Err(e) => eprintln!("[vk_agx serve] accept error: {e}"),
        }
    }
    Ok(())
}
