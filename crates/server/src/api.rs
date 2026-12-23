//! OpenAI-compatible API endpoint handling, chat rendering, token streaming,
//! live structured parsing, stop filtering, and SSE response formatting.

use crate::http::{
    write_anthropic_error, write_error, write_json_response, HttpRequest, SseWriter,
};
use crate::{
    AppBackend, AppState, FinishReason, GenerateRequest, GenerateUsage, InferenceBackend,
    OutputParser, SpecialAction, Timings, TokenEvent, Tokenizer, ToolChoice,
};
use nemochonk_tokenizer::{
    AssistantEvent, ChatMessage, Ending, ReasoningEffort, RenderRequest, Role, ToolCall,
};
use serde_json::{json, Map, Value};
use std::io;
use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug)]
struct ApiError {
    status: u16,
    message: String,
    err_type: &'static str,
    code: Option<&'static str>,
}

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        ApiError {
            status: 400,
            message: message.into(),
            err_type: "invalid_request_error",
            code: None,
        }
    }
    fn bad_code(message: impl Into<String>, code: &'static str) -> Self {
        ApiError {
            status: 400,
            message: message.into(),
            err_type: "invalid_request_error",
            code: Some(code),
        }
    }
    fn not_found_model(model: &str) -> Self {
        ApiError {
            status: 404,
            message: format!("The model `{model}` does not exist"),
            err_type: "invalid_request_error",
            code: Some("model_not_found"),
        }
    }
}

fn write_api_error(stream: &mut TcpStream, err: &ApiError) -> io::Result<()> {
    write_error(stream, err.status, err.message.clone(), err.err_type, err.code)
}

pub(crate) fn handle_request(
    state: &AppState,
    mut stream: TcpStream,
    req: HttpRequest,
) -> io::Result<()> {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            write_json_response(&mut stream, 200, &json!({"status": "ok"}))
        }
        ("GET", "/v1/models") => handle_models(state, &mut stream),
        ("POST", "/v1/audio/transcriptions") => handle_audio_transcriptions(state, &mut stream, &req),
        ("POST", "/v1/chat/completions") => handle_chat(state, stream, &req),
        ("POST", "/v1/messages") => handle_messages(state, stream, &req),
        ("POST", "/v1/token/encode")
        | ("POST", "/tokenize")
        | ("POST", "/v1/tokenize") => handle_tokenize(state, &mut stream, &req),
        (method, path) => {
            let known_path = matches!(
                path,
                "/health"
                    | "/v1/models"
                    | "/v1/audio/transcriptions"
                    | "/v1/chat/completions"
                    | "/v1/messages"
                    | "/v1/token/encode"
                    | "/tokenize"
                    | "/v1/tokenize"
            );
            if known_path {
                write_error(
                    &mut stream,
                    405,
                    format!("method {method} not allowed for {path}"),
                    "invalid_request_error",
                    None,
                )
            } else {
                write_error(
                    &mut stream,
                    404,
                    format!("unknown endpoint: {method} {path}"),
                    "invalid_request_error",
                    Some("not_found"),
                )
            }
        }
    }
}

fn handle_models(state: &AppState, stream: &mut TcpStream) -> io::Result<()> {
    let body = match &state.backend {
        AppBackend::Llm(backend) => json!({
            "object": "list",
            "data": [{
                "id": backend.model_id(),
                "object": "model",
                "created": 0,
                "owned_by": "nemochonk",
                "max_model_len": backend.max_context(),
            }]
        }),
        AppBackend::Audio(backend) => json!({
            "object": "list",
            "data": [{
                "id": backend.model_id(),
                "object": "model",
                "created": 0,
                "owned_by": "nemochonk",
            }]
        }),
    };
    write_json_response(stream, 200, &body)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    let lower = content_type.to_ascii_lowercase();
    if !lower.contains("multipart/form-data") {
        return None;
    }
    for param in content_type.split(';').skip(1) {
        let p = param.trim();
        if let Some((k, v)) = p.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let b = v.trim().trim_matches('"');
                if !b.is_empty() {
                    return Some(b.to_string());
                }
            }
        }
    }
    None
}

fn parse_multipart_transcription(body: &[u8], boundary: &str) -> Result<(Vec<u8>, String), String> {
    let delim = format!("--{boundary}").into_bytes();
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut response_format = "json".to_string();
    let mut pos = 0usize;
    while let Some(rel) = find_bytes(&body[pos..], &delim) {
        let part_start = pos + rel + delim.len();
        if body[part_start..].starts_with(b"--") {
            break;
        }
        let content_start = if body[part_start..].starts_with(b"\r\n") {
            part_start + 2
        } else if body[part_start..].starts_with(b"\n") {
            part_start + 1
        } else {
            pos = part_start;
            continue;
        };
        let Some(next_rel) = find_bytes(&body[content_start..], &delim) else {
            break;
        };
        let mut part = &body[content_start..content_start + next_rel];
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        } else if part.ends_with(b"\n") {
            part = &part[..part.len() - 1];
        }
        pos = content_start + next_rel;
        let (head_end, sep_len) = if let Some(p) = find_bytes(part, b"\r\n\r\n") {
            (p, 4)
        } else if let Some(p) = find_bytes(part, b"\n\n") {
            (p, 2)
        } else {
            continue;
        };
        let head = std::str::from_utf8(&part[..head_end]).unwrap_or("");
        let data = &part[head_end + sep_len..];
        let mut name: Option<String> = None;
        for line in head.lines() {
            if line.to_ascii_lowercase().starts_with("content-disposition:") {
                for seg in line.split(';') {
                    let s = seg.trim();
                    if let Some((k, v)) = s.split_once('=') {
                        if k.trim().eq_ignore_ascii_case("name") {
                            name = Some(v.trim().trim_matches('"').to_string());
                        }
                    }
                }
            }
        }
        match name.as_deref() {
            Some("file") => audio_bytes = Some(data.to_vec()),
            Some("response_format") => {
                if let Ok(s) = std::str::from_utf8(data) {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        response_format = trimmed.to_ascii_lowercase();
                    }
                }
            }
            _ => {}
        }
    }
    let audio = audio_bytes.ok_or_else(|| "missing multipart `file` field".to_string())?;
    Ok((audio, response_format))
}

fn handle_audio_transcriptions(
    state: &AppState,
    stream: &mut TcpStream,
    req: &HttpRequest,
) -> io::Result<()> {
    let AppBackend::Audio(backend) = &state.backend else {
        return write_error(
            stream,
            400,
            "this server is running an LLM model, not an audio transcription model",
            "invalid_request_error",
            None,
        );
    };
    let (wav_bytes, response_format) = if let Some(ct) = req.content_type.as_deref() {
        if let Some(boundary) = extract_multipart_boundary(ct) {
            match parse_multipart_transcription(&req.body, &boundary) {
                Ok(pair) => pair,
                Err(msg) => {
                    return write_error(stream, 400, msg, "invalid_request_error", None);
                }
            }
        } else {
            (req.body.clone(), "json".to_string())
        }
    } else {
        (req.body.clone(), "json".to_string())
    };
    if wav_bytes.len() < 12 {
        return write_error(
            stream,
            400,
            "expected multipart `file` WAV upload or raw RIFF/WAVE request body",
            "invalid_request_error",
            None,
        );
    }
    let _guard = state.inference_lock.lock().unwrap_or_else(|e| e.into_inner());
    let res = match backend.transcribe_wav_bytes(&wav_bytes) {
        Ok(r) => r,
        Err(msg) => {
            return write_error(stream, 400, msg, "invalid_request_error", None);
        }
    };
    match response_format.as_str() {
        "text" => crate::http::write_http_response(
            stream,
            200,
            "text/plain; charset=utf-8",
            res.text.as_bytes(),
        ),
        "verbose_json" => {
            let words: Vec<Value> = res
                .tokens
                .iter()
                .map(|t| {
                    json!({
                        "word": t.text,
                        "start": t.timestamp_s,
                        "token_id": t.id,
                        "frame": t.frame,
                        "duration_frames": t.duration_frames,
                    })
                })
                .collect();
            let body = json!({
                "task": "transcribe",
                "language": "en",
                "duration": res.audio_duration_s,
                "text": res.text,
                "tokens": words,
                "usage": {
                    "type": "duration",
                    "seconds": res.audio_duration_s,
                },
                "timings": {
                    "total_ms": res.total_ms,
                    "realtime_factor": res.realtime_factor,
                },
            });
            write_json_response(stream, 200, &body)
        }
        _ => {
            let body = json!({
                "text": res.text,
                "duration": res.audio_duration_s,
                "usage": {
                    "type": "duration",
                    "seconds": res.audio_duration_s,
                },
                "timings": {
                    "total_ms": res.total_ms,
                    "realtime_factor": res.realtime_factor,
                },
            });
            write_json_response(stream, 200, &body)
        }
    }
}

fn handle_tokenize(state: &AppState, stream: &mut TcpStream, req: &HttpRequest) -> io::Result<()> {
    let value: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            return write_error(
                stream,
                400,
                format!("invalid JSON body: {e}"),
                "invalid_request_error",
                None,
            )
        }
    };
    let Some(obj) = value.as_object() else {
        return write_error(
            stream,
            400,
            "request body must be a JSON object",
            "invalid_request_error",
            None,
        );
    };
    let text = ["text", "prompt", "content"]
        .iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_str));
    let Some(text) = text else {
        return write_error(
            stream,
            400,
            "tokenize requires a string field `text`, `prompt`, or `content`",
            "invalid_request_error",
            None,
        );
    };
    let Some(llm) = state.llm() else {
        return write_error(
            stream,
            400,
            "this server is running an audio transcription model; use POST /v1/audio/transcriptions",
            "invalid_request_error",
            None,
        );
    };
    let tokens = llm.tokenizer().encode_ordinary(text);
    let n = tokens.len();
    let body = json!({
        "tokens": tokens,
        "length": n,
        "count": n,
    });
    write_json_response(stream, 200, &body)
}

#[derive(Debug)]
struct ParsedChatRequest {
    messages: Vec<ChatMessage>,
    tools: Vec<Value>,
    tool_choice: Option<ToolChoice>,
    temperature: f32,
    top_p: f32,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    reasoning_effort: Option<ReasoningEffort>,
    seed: Option<u64>,
}

fn opt_string(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ApiError::bad(format!("`{key}` must be a string"))),
    }
}

fn parse_content(value: Option<&Value>, key: &str) -> Result<Option<String>, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(pobj) => {
                        if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        } else {
                            // Non-text parts (e.g. image_url) are ignored by this text-only server.
                            if let Some(typ) = pobj.get("type").and_then(Value::as_str) {
                                if matches!(typ, "text" | "input_text" | "output_text") {
                                    return Err(ApiError::bad(format!(
                                        "`{key}` text part missing string `text`"
                                    )));
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(ApiError::bad(format!(
                            "`{key}` content parts must be strings or objects"
                        )))
                    }
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err(ApiError::bad(format!(
            "`{key}` must be a string, array of parts, or null"
        ))),
    }
}

fn parse_message(value: &Value) -> Result<ChatMessage, ApiError> {
    let Some(obj) = value.as_object() else {
        return Err(ApiError::bad("each message must be a JSON object"));
    };
    let role_str = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad("message missing string `role`"))?;
    let role = match role_str {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => return Err(ApiError::bad(format!("unsupported message role `{other}`"))),
    };
    let content = parse_content(obj.get("content"), "content")?;
    let reasoning_content = match opt_string(obj, "reasoning_content")? {
        Some(s) => Some(s),
        None => opt_string(obj, "reasoning")?,
    };
    let mut tool_calls = Vec::new();
    if let Some(tc) = obj.get("tool_calls") {
        if !tc.is_null() {
            let arr = tc
                .as_array()
                .ok_or_else(|| ApiError::bad("`tool_calls` must be an array"))?;
            for call in arr {
                let Some(cobj) = call.as_object() else {
                    return Err(ApiError::bad("`tool_calls[]` must be objects"));
                };
                let typ = cobj.get("type").and_then(Value::as_str).unwrap_or("function");
                if typ != "function" {
                    return Err(ApiError::bad(format!(
                        "unsupported tool call type `{typ}` (only function)"
                    )));
                }
                let func = cobj
                    .get("function")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        ApiError::bad("tool_calls[].function must be an object")
                    })?;
                let name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad("tool_calls[].function.name required"))?;
                let arguments = match func.get("arguments") {
                    None | Some(Value::Null) => json!({}),
                    Some(Value::String(s)) => {
                        if s.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str::<Value>(s).map_err(|e| {
                                ApiError::bad(format!(
                                    "tool_calls[].function.arguments is not valid JSON: {e}"
                                ))
                            })?
                        }
                    }
                    Some(other) => other.clone(),
                };
                tool_calls.push(ToolCall::new(name, arguments));
            }
        }
    }
    Ok(ChatMessage {
        role,
        content,
        reasoning_content,
        tool_calls,
        prefix: false,
    })
}

fn tool_function_name(tool: &Value) -> Option<&str> {
    tool.get("function")?.get("name")?.as_str()
}

fn parse_tool_choice(
    value: Option<&Value>,
    tools: &[Value],
) -> Result<Option<ToolChoice>, ApiError> {
    let Some(value) = value else {
        return Ok(if tools.is_empty() {
            None
        } else {
            Some(ToolChoice::Auto)
        });
    };
    if value.is_null() {
        return Ok(if tools.is_empty() {
            None
        } else {
            Some(ToolChoice::Auto)
        });
    }
    if let Some(s) = value.as_str() {
        return match s {
            "none" => Ok(Some(ToolChoice::None)),
            "auto" => Ok(if tools.is_empty() {
                None
            } else {
                Some(ToolChoice::Auto)
            }),
            "required" => {
                if tools.is_empty() {
                    Err(ApiError::bad(
                        "tool_choice `required` cannot be used without tools",
                    ))
                } else {
                    Ok(Some(ToolChoice::Required))
                }
            }
            other => Err(ApiError::bad(format!("invalid tool_choice `{other}`"))),
        };
    }
    if let Some(obj) = value.as_object() {
        let typ = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if typ != "function" {
            return Err(ApiError::bad(
                "object tool_choice must have type `function`",
            ));
        }
        let name = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .or_else(|| obj.get("name").and_then(Value::as_str))
            .ok_or_else(|| ApiError::bad("tool_choice function name required"))?;
        if name.is_empty() {
            return Err(ApiError::bad("tool_choice function name must be non-empty"));
        }
        if !tools.iter().any(|t| tool_function_name(t) == Some(name)) {
            return Err(ApiError::bad(format!(
                "tool_choice references unknown tool `{name}`"
            )));
        }
        return Ok(Some(ToolChoice::Function(name.to_string())));
    }
    Err(ApiError::bad(
        "`tool_choice` must be \"none\", \"auto\", \"required\", or a function object",
    ))
}

fn parse_chat_request(body: &[u8], model_id: &str) -> Result<ParsedChatRequest, ApiError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))?;
    let Some(obj) = value.as_object() else {
        return Err(ApiError::bad("request body must be a JSON object"));
    };
    let model = opt_string(obj, "model")?
        .ok_or_else(|| ApiError::bad("`model` is required"))?;
    if model != model_id {
        return Err(ApiError::not_found_model(&model));
    }
    let messages_val = obj
        .get("messages")
        .ok_or_else(|| ApiError::bad("`messages` is required"))?;
    let messages_arr = messages_val
        .as_array()
        .ok_or_else(|| ApiError::bad("`messages` must be an array"))?;
    if messages_arr.is_empty() {
        return Err(ApiError::bad("`messages` must not be empty"));
    }
    let mut messages = Vec::with_capacity(messages_arr.len());
    for m in messages_arr {
        messages.push(parse_message(m)?);
    }
    let tools = match obj.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => arr.clone(),
        Some(_) => return Err(ApiError::bad("`tools` must be an array")),
    };
    let tool_choice = parse_tool_choice(obj.get("tool_choice"), &tools)?;
    let temperature = match obj.get("temperature") {
        None | Some(Value::Null) => 1.0f32,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| ApiError::bad("`temperature` must be a number"))?;
            if !f.is_finite() || f < 0.0 {
                return Err(ApiError::bad("`temperature` must be finite and >= 0"));
            }
            f as f32
        }
    };
    let top_p = match obj.get("top_p") {
        None | Some(Value::Null) => 1.0f32,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| ApiError::bad("`top_p` must be a number"))?;
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(ApiError::bad("`top_p` must be within 0.0..=1.0"));
            }
            f as f32
        }
    };
    let max_completion_tokens = match obj.get("max_completion_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| ApiError::bad("`max_completion_tokens` must be a non-negative integer"))?;
            if n == 0 {
                return Err(ApiError::bad("`max_completion_tokens` must be >= 1"));
            }
            Some(n as usize)
        }
    };
    let max_tokens = match obj.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| ApiError::bad("`max_tokens` must be a non-negative integer"))?;
            if n == 0 {
                return Err(ApiError::bad("`max_tokens` must be >= 1"));
            }
            Some(n as usize)
        }
    };
    let max_tokens = max_completion_tokens.or(max_tokens);
    let stop = match obj.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![s.clone()]
            }
        }
        Some(Value::Array(arr)) => {
            if arr.len() > 4 {
                return Err(ApiError::bad("`stop` accepts at most 4 sequences"));
            }
            let mut out = Vec::new();
            for v in arr {
                let s = v
                    .as_str()
                    .ok_or_else(|| ApiError::bad("`stop` array entries must be strings"))?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            out
        }
        Some(_) => return Err(ApiError::bad("`stop` must be a string or array of strings")),
    };
    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| ApiError::bad("`stream` must be a boolean"))?,
    };
    let include_usage = match obj.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(Value::Object(so)) => match so.get("include_usage") {
            None | Some(Value::Null) => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| ApiError::bad("`stream_options.include_usage` must be a boolean"))?,
        },
        Some(_) => return Err(ApiError::bad("`stream_options` must be an object")),
    };
    let reasoning_effort = match obj.get("reasoning_effort") {
        None | Some(Value::Null) => Some(ReasoningEffort::High),
        Some(Value::String(s)) => match s.as_str() {
            "none" => None,
            "low" => Some(ReasoningEffort::Low),
            "high" => Some(ReasoningEffort::High),
            "max" => Some(ReasoningEffort::Max),
            other => {
                return Err(ApiError::bad(format!(
                    "invalid reasoning_effort `{other}` (expected none/low/high/max)"
                )))
            }
        },
        Some(_) => return Err(ApiError::bad("`reasoning_effort` must be a string")),
    };
    let seed = match obj.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) => Some(n),
            None => {
                return Err(ApiError::bad("`seed` must be a non-negative integer"));
            }
        },
    };
    if let Some(v) = obj.get("parallel_tool_calls") {
        if !v.is_null() && !v.is_boolean() {
            return Err(ApiError::bad("`parallel_tool_calls` must be a boolean"));
        }
    }
    if let Some(rf) = obj.get("response_format") {
        if !rf.is_null() {
            let rf_obj = rf
                .as_object()
                .ok_or_else(|| ApiError::bad("`response_format` must be an object"))?;
            let typ = rf_obj
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::bad("`response_format.type` must be a string"))?;
            let instruction = match typ {
                "text" => None,
                "json_object" => Some("Respond with a single valid JSON object only.".to_string()),
                "json_schema" => {
                    let js = rf_obj
                        .get("json_schema")
                        .and_then(Value::as_object)
                        .ok_or_else(|| ApiError::bad("`response_format.json_schema` must be an object"))?;
                    let schema = js
                        .get("schema")
                        .filter(|v| v.is_object())
                        .ok_or_else(|| ApiError::bad("`response_format.json_schema.schema` must be an object"))?;
                    Some(format!(
                        "Respond with a single valid JSON value matching this JSON schema:\n{}",
                        serde_json::to_string(schema).unwrap_or_default()
                    ))
                }
                other => {
                    return Err(ApiError::bad(format!(
                        "unsupported response_format.type `{other}` (expected text, json_object, or json_schema)"
                    )));
                }
            };
            if let Some(instr) = instruction {
                if let Some(sys) = messages
                    .iter_mut()
                    .find(|m| matches!(m.role, Role::System | Role::Developer))
                {
                    let existing = sys.content.get_or_insert_with(String::new);
                    if !existing.is_empty() {
                        existing.push_str("\n\n");
                    }
                    existing.push_str(&instr);
                } else {
                    messages.insert(0, ChatMessage::system(instr));
                }
            }
        }
    }
    Ok(ParsedChatRequest {
        messages,
        tools,
        tool_choice,
        temperature,
        top_p,
        max_tokens,
        stop,
        stream,
        include_usage,
        reasoning_effort,
        seed,
    })
}

#[derive(Debug)]
struct GenerationPlan {
    gen_req: GenerateRequest,
    allow_tool_calls: bool,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
}

fn build_generation_plan(
    backend: &dyn InferenceBackend,
    tok: &dyn Tokenizer,
    parsed: ParsedChatRequest,
) -> Result<GenerationPlan, ApiError> {
    let model_id = backend.model_id().to_string();
    let tools_for_prompt: Vec<Value> = match &parsed.tool_choice {
        Some(ToolChoice::None) => Vec::new(),
        Some(ToolChoice::Function(name)) => parsed
            .tools
            .iter()
            .filter(|t| tool_function_name(t) == Some(name.as_str()))
            .cloned()
            .collect(),
        Some(ToolChoice::Auto) | Some(ToolChoice::Required) => parsed.tools.clone(),
        None => Vec::new(),
    };
    let render_req = RenderRequest {
        messages: parsed.messages,
        tools: tools_for_prompt,
        reasoning_effort: parsed.reasoning_effort,
        ending: Ending::Generate,
    };
    let rendered = tok
        .render_chat(&render_req)
        .map_err(|e| ApiError::bad(format!("failed to render chat prompt: {e}")))?;
    let prompt_len = rendered.token_ids.len();
    let max_ctx = backend.max_context();
    if prompt_len >= max_ctx {
        return Err(ApiError::bad_code(
            format!(
                "prompt is {prompt_len} tokens which exceeds model context window of {max_ctx}"
            ),
            "context_length_exceeded",
        ));
    }
    let remaining = max_ctx - prompt_len;
    // Match OpenAI/vLLM: an omitted max_tokens may use all remaining context
    // instead of silently truncating long reasoning at 4096 tokens.
    let requested_max = parsed.max_tokens.unwrap_or(remaining);
    let effective_max = requested_max.min(remaining).max(1);
    let forwarded_choice = match parsed.tool_choice {
        Some(ToolChoice::None) => Some(ToolChoice::None),
        Some(choice) if !parsed.tools.is_empty() => Some(choice),
        _ => None,
    };
    let allow_tool_calls = !matches!(forwarded_choice, Some(ToolChoice::None));
    let gen_req = GenerateRequest {
        model: model_id,
        prompt_text: rendered.text,
        prompt_tokens: rendered.token_ids,
        prefix_breakpoints: rendered.prefix_breakpoints,
        max_tokens: effective_max,
        temperature: parsed.temperature,
        top_p: parsed.top_p,
        seed: parsed.seed,
        tool_choice: forwarded_choice,
    };
    Ok(GenerationPlan {
        gen_req,
        allow_tool_calls,
        stops: parsed.stop,
        stream: parsed.stream,
        include_usage: parsed.include_usage,
    })
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn call_id(seq: u64, index: usize) -> String {
    format!("call_{:016x}{:08x}", seq, index)
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": { "cached_tokens": cached_tokens },
    })
}

fn timings_json(prompt_tokens: usize, completion_tokens: usize, t: &Timings) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_secs": t.prefill_secs,
        "cached_tokens": t.cached_tokens,
        "decode_secs": t.decode_secs,
        "prefill_ms": t.prefill_secs * 1000.0,
        "decode_ms": t.decode_secs * 1000.0,
        "prefill_tok_s": t.prefill_tok_s,
        "decode_tok_s": t.decode_tok_s,
    })
}

// ---------------------------------------------------------------------------
// Token decoding + stop filtering + live assistant parsing
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Utf8Pending {
    pending: Vec<u8>,
}

fn append_valid_utf8(pending: &mut Vec<u8>, out: &mut String) {
    loop {
        if pending.is_empty() {
            break;
        }
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&pending[..valid]) });
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        pending.drain(..valid + bad);
                    }
                    None => {
                        pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
}

impl Utf8Pending {
    fn push_bytes(&mut self, bytes: &[u8], out: &mut String) {
        self.pending.extend_from_slice(bytes);
        append_valid_utf8(&mut self.pending, out);
    }
    fn flush_lossy(&mut self) -> String {
        let mut out = String::new();
        append_valid_utf8(&mut self.pending, &mut out);
        if !self.pending.is_empty() {
            out.push('\u{FFFD}');
            self.pending.clear();
        }
        out
    }
}

struct StopFilter {
    stops: Vec<String>,
    pending: String,
    matched: bool,
    matched_seq: Option<String>,
}

impl StopFilter {
    fn new(stops: Vec<String>) -> Self {
        StopFilter {
            stops,
            pending: String::new(),
            matched: false,
            matched_seq: None,
        }
    }
    fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }
    /// Feed text; returns (safe text to emit, stopped_by_stop_sequence).
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.matched || text.is_empty() {
            return (String::new(), self.matched);
        }
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        let combined = if self.pending.is_empty() {
            text.to_string()
        } else {
            let mut s = std::mem::take(&mut self.pending);
            s.push_str(text);
            s
        };
        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(pos) = combined.find(stop.as_str()) {
                if earliest.is_none_or(|(e, _)| pos < e) {
                    earliest = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, seq)) = earliest {
            self.matched = true;
            self.matched_seq = Some(seq.to_string());
            self.pending.clear();
            return (combined[..pos].to_string(), true);
        }
        // Hold back the longest suffix that is a proper prefix of any stop.
        let mut hold = 0usize;
        let cb = combined.as_bytes();
        for stop in &self.stops {
            let sb = stop.as_bytes();
            let max = sb.len().saturating_sub(1).min(cb.len());
            for l in (1..=max).rev() {
                if cb[cb.len() - l..] == sb[..l] {
                    if l > hold {
                        hold = l;
                    }
                    break;
                }
            }
        }
        let keep = combined.len() - hold;
        self.pending = combined[keep..].to_string();
        (combined[..keep].to_string(), false)
    }
    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

#[derive(Debug)]
struct AccToolCall {
    name: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct Accumulated {
    reasoning: String,
    content: String,
    tool_calls: Vec<AccToolCall>,
}

trait EventSink {
    fn on_event(&mut self, event: &AssistantEvent) -> bool;
}

struct Pipeline {
    parser: Option<Box<dyn OutputParser>>,
    utf8: Utf8Pending,
    stop_filter: StopFilter,
    acc: Accumulated,
    allow_tool_calls: bool,
    max_tokens: usize,
    tokens_seen: usize,
    hit_length: bool,
    saw_eos: bool,
    stop_matched: bool,
    client_gone: bool,
    stopped: bool,
    parser_error: Option<String>,
    token_error: Option<String>,
}

impl Pipeline {
    fn new(
        parser: Box<dyn OutputParser>,
        allow_tool_calls: bool,
        max_tokens: usize,
        stops: Vec<String>,
    ) -> Self {
        Pipeline {
            parser: Some(parser),
            utf8: Utf8Pending::default(),
            stop_filter: StopFilter::new(stops),
            acc: Accumulated::default(),
            allow_tool_calls,
            max_tokens: max_tokens.max(1),
            tokens_seen: 0,
            hit_length: false,
            saw_eos: false,
            stop_matched: false,
            client_gone: false,
            stopped: false,
            parser_error: None,
            token_error: None,
        }
    }

    fn emit_events(&mut self, events: Vec<AssistantEvent>, sink: &mut Option<&mut dyn EventSink>) -> bool {
        for ev in &events {
            match ev {
                AssistantEvent::ReasoningDelta(t) => self.acc.reasoning.push_str(t),
                AssistantEvent::ContentDelta(t) => self.acc.content.push_str(t),
                AssistantEvent::ToolCallStart { index, name } => {
                    if !self.allow_tool_calls {
                        continue;
                    }
                    if *index == self.acc.tool_calls.len() {
                        self.acc.tool_calls.push(AccToolCall {
                            name: name.clone(),
                            arguments: String::new(),
                        });
                    } else if *index < self.acc.tool_calls.len() {
                        self.acc.tool_calls[*index] = AccToolCall {
                            name: name.clone(),
                            arguments: String::new(),
                        };
                    } else {
                        while self.acc.tool_calls.len() < *index {
                            self.acc.tool_calls.push(AccToolCall {
                                name: String::new(),
                                arguments: String::new(),
                            });
                        }
                        self.acc.tool_calls.push(AccToolCall {
                            name: name.clone(),
                            arguments: String::new(),
                        });
                    }
                }
                AssistantEvent::ToolCallArgsDelta { index, delta } => {
                    if !self.allow_tool_calls {
                        continue;
                    }
                    if let Some(call) = self.acc.tool_calls.get_mut(*index) {
                        call.arguments.push_str(delta);
                    }
                }
                AssistantEvent::ToolCallEnd { .. } => {
                    if !self.allow_tool_calls {
                        continue;
                    }
                }
            }
            if let Some(s) = sink.as_mut() {
                if !s.on_event(ev) {
                    self.client_gone = true;
                    return false;
                }
            }
        }
        true
    }

    fn feed_parser_text(
        &mut self,
        text: &str,
        sink: &mut Option<&mut dyn EventSink>,
    ) -> bool {
        if text.is_empty() {
            return true;
        }
        let res = match self.parser.as_mut() {
            Some(p) => p.push_str(text),
            None => return false,
        };
        match res {
            Ok(events) => self.emit_events(events, sink),
            Err(e) => {
                self.parser_error = Some(e.to_string());
                false
            }
        }
    }

    fn feed_text(&mut self, text: &str, sink: &mut Option<&mut dyn EventSink>) -> bool {
        if text.is_empty() {
            return true;
        }
        if self.stop_filter.is_empty() {
            return self.feed_parser_text(text, sink);
        }
        let (safe, matched) = self.stop_filter.push(text);
        if !safe.is_empty() && !self.feed_parser_text(&safe, sink) {
            return false;
        }
        if matched {
            self.stop_matched = true;
            return false;
        }
        true
    }

    fn flush_utf8_into(&mut self, sink: &mut Option<&mut dyn EventSink>) -> bool {
        let tail = self.utf8.flush_lossy();
        if tail.is_empty() {
            return true;
        }
        self.feed_text(&tail, sink)
    }

    fn flush_stop_pending(&mut self, sink: &mut Option<&mut dyn EventSink>) -> bool {
        let pending = self.stop_filter.flush();
        if pending.is_empty() {
            return true;
        }
        self.feed_parser_text(&pending, sink)
    }

    fn feed_parser_marker(
        &mut self,
        marker: &str,
        sink: &mut Option<&mut dyn EventSink>,
    ) -> bool {
        if marker.is_empty() {
            return true;
        }
        let res = match self.parser.as_mut() {
            Some(p) => p.push_marker(marker),
            None => return false,
        };
        match res {
            Ok(events) => self.emit_events(events, sink),
            Err(e) => {
                self.parser_error = Some(e.to_string());
                false
            }
        }
    }

    fn on_token(
        &mut self,
        tokenizer: &dyn Tokenizer,
        id: u32,
        sink: &mut Option<&mut dyn EventSink>,
    ) -> bool {
        if self.stopped || self.client_gone {
            return false;
        }
        self.tokens_seen += 1;
        match tokenizer.special_action(id) {
            SpecialAction::Eos => {
                self.saw_eos = true;
                if !self.flush_utf8_into(sink) {
                    self.stopped = true;
                    return false;
                }
                if !self.stop_matched && !self.flush_stop_pending(sink) {
                    self.stopped = true;
                    return false;
                }
                self.stopped = true;
                return false;
            }
            SpecialAction::Marker(marker) => {
                let should_feed = self
                    .parser
                    .as_ref()
                    .is_some_and(|p| p.accepts_marker(marker));
                if should_feed {
                    if !self.flush_utf8_into(sink) {
                        self.stopped = true;
                        return false;
                    }
                    if self.stop_matched || self.client_gone || self.parser_error.is_some() {
                        self.stopped = true;
                        return false;
                    }
                    if !self.flush_stop_pending(sink) || !self.feed_parser_marker(marker, sink) {
                        self.stopped = true;
                        return false;
                    }
                }
            }
            SpecialAction::SkipControl => {}
            SpecialAction::Text => {
                let bytes = match tokenizer.token_bytes(id) {
                    Ok(b) => b,
                    Err(e) => {
                        self.token_error = Some(format!("unknown token id {id}: {e}"));
                        self.stopped = true;
                        return false;
                    }
                };
                let mut chunk = String::new();
                self.utf8.push_bytes(bytes, &mut chunk);
                if !chunk.is_empty() && !self.feed_text(&chunk, sink) {
                    self.stopped = true;
                    return false;
                }
            }
        }
        if self.tokens_seen >= self.max_tokens {
            self.hit_length = true;
            self.stopped = true;
            return false;
        }
        true
    }

    /// Flush held text after generation returns normally (or by length).
    fn finish_flush(&mut self, sink: &mut Option<&mut dyn EventSink>) {
        if self.client_gone
            || self.stop_matched
            || self.parser_error.is_some()
            || self.token_error.is_some()
        {
            return;
        }
        if !self.flush_utf8_into(sink) {
            return;
        }
        if !self.stop_matched {
            let _ = self.flush_stop_pending(sink);
        }
    }
}

struct GenOutcome {
    reasoning: String,
    content: String,
    tool_calls: Vec<AccToolCall>,
    finish_reason: FinishReason,
    stop_sequence: Option<String>,
    prompt_tokens: usize,
    completion_tokens: usize,
    timings: Timings,
    client_gone: bool,
    error: Option<String>,
}

fn execute_generation(
    backend: &dyn InferenceBackend,
    tokenizer: &dyn Tokenizer,
    gen_req: GenerateRequest,
    allow_tool_calls: bool,
    stops: Vec<String>,
    sink: &mut Option<&mut dyn EventSink>,
) -> GenOutcome {
    let prompt_len = gen_req.prompt_tokens.len();
    let max_tokens = gen_req.max_tokens;
    let mut pipeline = Pipeline::new(
        tokenizer.new_output_parser(),
        allow_tool_calls,
        max_tokens,
        stops,
    );
    let started = Instant::now();
    let result = {
        let mut on_token = |ev: TokenEvent| -> bool {
            let id = ev.token_id();
            let keep = pipeline.on_token(tokenizer, id, sink);
            if !keep {
                pipeline.stopped = true;
            }
            keep
        };
        backend.generate(gen_req, &mut on_token)
    };
    let wall_secs = started.elapsed().as_secs_f64();
    if !pipeline.client_gone {
        pipeline.finish_flush(sink);
    }
    let mut error: Option<String> = None;
    let mut backend_usage = GenerateUsage::default();
    match result {
        Ok(u) => backend_usage = u,
        Err(e) => {
            if !pipeline.client_gone {
                error = Some(format!("backend generation failed: {e}"));
            }
        }
    }
    if let Some(e) = pipeline.token_error.take() {
        if !pipeline.client_gone {
            error = Some(e);
        }
    }

    let truncated = pipeline.hit_length
        || backend_usage.finish_reason == Some(FinishReason::Length)
        || pipeline.stop_matched
        || pipeline.client_gone;
    let parsed_res = pipeline
        .parser
        .take()
        .map(|p| p.finish().map_err(|e| e.to_string()));
    match parsed_res {
        Some(Ok(_parsed)) => {
            if let Some(e) = pipeline.parser_error.take() {
                if !truncated && error.is_none() && !pipeline.client_gone {
                    error = Some(format!("assistant parse error: {e}"));
                }
            }
        }
        Some(Err(e)) => {
            let err_text = pipeline
                .parser_error
                .take()
                .unwrap_or_else(|| format!("assistant parse error: {e}"));
            if !truncated && error.is_none() && !pipeline.client_gone {
                error = Some(err_text);
            }
        }
        None => {}
    }

    // Validate / trim tool-call arguments (drop incomplete trailing calls on truncation).
    let mut tool_calls = Vec::new();
    for call in pipeline.acc.tool_calls.drain(..) {
        let trimmed = call.arguments.trim();
        if serde_json::from_str::<Value>(trimmed).is_ok() {
            tool_calls.push(AccToolCall {
                name: call.name,
                arguments: trimmed.to_string(),
            });
        } else if !truncated && error.is_none() && !pipeline.client_gone {
            error = Some(format!(
                "tool call `{}` produced invalid JSON arguments",
                call.name
            ));
        }
    }

    let finish_reason = if pipeline.hit_length
        || backend_usage.finish_reason == Some(FinishReason::Length)
    {
        FinishReason::Length
    } else if !tool_calls.is_empty() && allow_tool_calls {
        FinishReason::ToolCalls
    } else {
        FinishReason::Stop
    };

    let prompt_tokens = if backend_usage.prompt_tokens > 0 {
        backend_usage.prompt_tokens
    } else {
        prompt_len
    };
    let completion_tokens = if backend_usage.completion_tokens > 0 {
        backend_usage.completion_tokens
    } else {
        pipeline.tokens_seen
    };
    let prefill_secs = if backend_usage.prefill_secs.is_finite() && backend_usage.prefill_secs > 0.0 {
        backend_usage.prefill_secs
    } else {
        wall_secs.max(1e-9)
    };
    let decode_secs = if backend_usage.decode_secs.is_finite() && backend_usage.decode_secs > 0.0 {
        backend_usage.decode_secs
    } else {
        wall_secs.max(1e-9)
    };
    let cached_tokens = backend_usage.cached_tokens.min(prompt_tokens);
    let timings = Timings {
        cached_tokens,
        prefill_secs,
        decode_secs,
        prefill_tok_s: if prefill_secs > 0.0 {
            (prompt_tokens - cached_tokens) as f64 / prefill_secs
        } else {
            0.0
        },
        decode_tok_s: if decode_secs > 0.0 {
            completion_tokens as f64 / decode_secs
        } else {
            0.0
        },
    };
    GenOutcome {
        reasoning: pipeline.acc.reasoning,
        content: pipeline.acc.content,
        tool_calls: if allow_tool_calls { tool_calls } else { Vec::new() },
        finish_reason,
        stop_sequence: pipeline.stop_filter.matched_seq.take(),
        prompt_tokens,
        completion_tokens,
        timings,
        client_gone: pipeline.client_gone,
        error,
    }
}

// ---------------------------------------------------------------------------
// SSE sink
// ---------------------------------------------------------------------------

struct StreamSink {
    writer: SseWriter,
    id: String,
    model: String,
    created: u64,
    seq: u64,
    role_sent: bool,
    client_gone: bool,
}

fn chunk_json(
    id: &str,
    model: &str,
    created: u64,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    })
}

impl StreamSink {
    fn new(stream: TcpStream, id: String, model: String, created: u64, seq: u64) -> Self {
        StreamSink {
            writer: SseWriter::new(stream),
            id,
            model,
            created,
            seq,
            role_sent: false,
            client_gone: false,
        }
    }

    fn ensure_role(&mut self) -> bool {
        if self.role_sent {
            return true;
        }
        if self.writer.start().is_err() {
            self.client_gone = true;
            return false;
        }
        let role_chunk = chunk_json(
            &self.id,
            &self.model,
            self.created,
            json!({"role": "assistant", "content": ""}),
            None,
        );
        if self.writer.send_data(&role_chunk).is_err() {
            self.client_gone = true;
            return false;
        }
        self.role_sent = true;
        true
    }

    fn send_delta(&mut self, delta: Value) -> bool {
        if self.client_gone {
            return false;
        }
        if !self.ensure_role() {
            return false;
        }
        let chunk = chunk_json(&self.id, &self.model, self.created, delta, None);
        if self.writer.send_data(&chunk).is_err() {
            self.client_gone = true;
            return false;
        }
        true
    }

    fn finish_success(
        &mut self,
        finish_reason: &str,
        usage: &Value,
        timings: &Value,
        include_usage: bool,
    ) -> io::Result<()> {
        if !self.ensure_role() {
            return Ok(());
        }
        let final_chunk = chunk_json(
            &self.id,
            &self.model,
            self.created,
            json!({}),
            Some(finish_reason),
        );
        self.writer.send_data(&final_chunk)?;
        if include_usage {
            let usage_chunk = json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "usage": usage,
                "timings": timings,
            });
            self.writer.send_data(&usage_chunk)?;
        }
        self.writer.send_done()?;
        self.writer.finish()
    }

    fn write_error_unstarted(
        &mut self,
        status: u16,
        message: String,
        err_type: &str,
        code: Option<&str>,
    ) -> io::Result<()> {
        self.writer
            .write_unstarted_error(status, message, err_type, code)
    }
}

impl EventSink for StreamSink {
    fn on_event(&mut self, event: &AssistantEvent) -> bool {
        match event {
            AssistantEvent::ReasoningDelta(text) => {
                if text.is_empty() {
                    return true;
                }
                self.send_delta(json!({"reasoning_content": text}))
            }
            AssistantEvent::ContentDelta(text) => {
                if text.is_empty() {
                    return true;
                }
                self.send_delta(json!({"content": text}))
            }
            AssistantEvent::ToolCallStart { index, name } => {
                if !self.ensure_role() {
                    return false;
                }
                let delta = json!({
                    "tool_calls": [{
                        "index": index,
                        "id": call_id(self.seq, *index),
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }]
                });
                let chunk = chunk_json(&self.id, &self.model, self.created, delta, None);
                if self.writer.send_data(&chunk).is_err() {
                    self.client_gone = true;
                    return false;
                }
                true
            }
            AssistantEvent::ToolCallArgsDelta { index, delta } => {
                if delta.is_empty() {
                    return true;
                }
                self.send_delta(json!({
                    "tool_calls": [{
                        "index": index,
                        "function": {"arguments": delta},
                    }]
                }))
            }
            AssistantEvent::ToolCallEnd { .. } => true,
        }
    }
}

fn build_completion_response(
    response_id: &str,
    created: u64,
    model: &str,
    outcome: &GenOutcome,
    seq: u64,
) -> Value {
    let mut message = Map::new();
    message.insert("role".into(), Value::String("assistant".into()));
    message.insert("content".into(), Value::String(outcome.content.clone()));
    message.insert(
        "reasoning_content".into(),
        Value::String(outcome.reasoning.clone()),
    );
    if !outcome.tool_calls.is_empty() {
        let calls: Vec<Value> = outcome
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, call)| {
                json!({
                    "id": call_id(seq, i),
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                })
            })
            .collect();
        message.insert("tool_calls".into(), Value::Array(calls));
    }
    let usage = usage_json(outcome.prompt_tokens, outcome.completion_tokens, outcome.timings.cached_tokens);
    let timings = timings_json(outcome.prompt_tokens, outcome.completion_tokens, &outcome.timings);
    json!({
        "id": response_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": outcome.finish_reason.as_str(),
            "logprobs": null,
        }],
        "usage": usage,
        "timings": timings,
    })
}

fn handle_chat(state: &AppState, stream: TcpStream, req: &HttpRequest) -> io::Result<()> {
    let Some(backend_arc) = state.llm() else {
        let mut stream = stream;
        return write_error(
            &mut stream,
            400,
            "this server is running an audio transcription model; use POST /v1/audio/transcriptions",
            "invalid_request_error",
            None,
        );
    };
    let backend = backend_arc.as_ref();
    let parsed = match parse_chat_request(&req.body, backend.model_id()) {
        Ok(p) => p,
        Err(e) => {
            let mut stream = stream;
            return write_api_error(&mut stream, &e);
        }
    };
    let tokenizer = backend.tokenizer();
    let plan = match build_generation_plan(backend, tokenizer, parsed) {
        Ok(p) => p,
        Err(e) => {
            let mut stream = stream;
            return write_api_error(&mut stream, &e);
        }
    };
    let seq = state.next_seq.fetch_add(1, Ordering::Relaxed);
    let created = unix_secs();
    let response_id = format!("chatcmpl-{created:08x}{seq:016x}");
    let model_id = backend.model_id().to_string();

    if plan.stream {
        let mut sink = StreamSink::new(stream, response_id.clone(), model_id.clone(), created, seq);
        let outcome = {
            let _guard = state
                .inference_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut sink_opt: Option<&mut dyn EventSink> = Some(&mut sink);
            execute_generation(
                backend,
                tokenizer,
                plan.gen_req,
                plan.allow_tool_calls,
                plan.stops,
                &mut sink_opt,
            )
        };
        if outcome.client_gone {
            return Ok(());
        }
        if let Some(err) = outcome.error {
            return sink.write_error_unstarted(500, err, "server_error", None);
        }
        let usage = usage_json(outcome.prompt_tokens, outcome.completion_tokens, outcome.timings.cached_tokens);
        let timings = timings_json(outcome.prompt_tokens, outcome.completion_tokens, &outcome.timings);
        sink.finish_success(
            outcome.finish_reason.as_str(),
            &usage,
            &timings,
            plan.include_usage,
        )
    } else {
        let mut stream = stream;
        let outcome = {
            let _guard = state
                .inference_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut sink_opt: Option<&mut dyn EventSink> = None;
            execute_generation(
                backend,
                tokenizer,
                plan.gen_req,
                plan.allow_tool_calls,
                plan.stops,
                &mut sink_opt,
            )
        };
        if let Some(err) = outcome.error {
            return write_error(&mut stream, 500, err, "server_error", None);
        }
        let body = build_completion_response(&response_id, created, &model_id, &outcome, seq);
        write_json_response(&mut stream, 200, &body)
    }
}

// ---------------------------------------------------------------------------
// Anthropic Messages API (`POST /v1/messages`)
// ---------------------------------------------------------------------------

fn anthropic_tool_id(seq: u64, index: usize) -> String {
    format!("toolu_{:016x}{:08x}", seq, index)
}

fn anthropic_stop_reason(outcome: &GenOutcome) -> &'static str {
    if outcome.stop_sequence.is_some() {
        "stop_sequence"
    } else {
        match outcome.finish_reason {
            FinishReason::Length => "max_tokens",
            FinishReason::ToolCalls => "tool_use",
            FinishReason::Stop => "end_turn",
        }
    }
}

fn anthropic_text_from_content(value: Option<&Value>, field: &str) -> Result<String, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for block in arr {
                let obj = block
                    .as_object()
                    .ok_or_else(|| ApiError::bad(format!("`{field}` blocks must be objects")))?;
                if obj.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = obj.get("text").and_then(Value::as_str) {
                        out.push_str(t);
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(ApiError::bad(format!(
            "`{field}` must be a string or array of content blocks"
        ))),
    }
}

fn parse_anthropic_request(body: &[u8]) -> Result<ParsedChatRequest, ApiError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))?;
    let Some(obj) = value.as_object() else {
        return Err(ApiError::bad("request body must be a JSON object"));
    };
    let model = opt_string(obj, "model")?
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ApiError::bad("`model` is required"))?;
    let _ = model;
    let max_tokens = obj
        .get("max_tokens")
        .and_then(Value::as_u64)
        .filter(|&n| n >= 1)
        .ok_or_else(|| ApiError::bad("`max_tokens` must be a positive integer"))?
        as usize;

    let mut messages = Vec::new();
    if let Some(sys_val) = obj.get("system") {
        if !sys_val.is_null() {
            let sys = anthropic_text_from_content(Some(sys_val), "system")?;
            if !sys.is_empty() {
                messages.push(ChatMessage::system(sys));
            }
        }
    }
    let msg_arr = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::bad("`messages` must be a non-empty array"))?;
    for m in msg_arr {
        let mobj = m
            .as_object()
            .ok_or_else(|| ApiError::bad("each message must be a JSON object"))?;
        let role = mobj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("message missing string `role`"))?;
        let content = mobj
            .get("content")
            .ok_or_else(|| ApiError::bad("message missing `content`"))?;
        match role {
            "user" => match content {
                Value::String(s) => messages.push(ChatMessage::user(s.clone())),
                Value::Array(blocks) => {
                    let mut user_text = String::new();
                    for b in blocks {
                        let bobj = b.as_object().ok_or_else(|| {
                            ApiError::bad("user message content blocks must be objects")
                        })?;
                        match bobj.get("type").and_then(Value::as_str).unwrap_or("") {
                            "text" => {
                                if let Some(t) = bobj.get("text").and_then(Value::as_str) {
                                    user_text.push_str(t);
                                }
                            }
                            "tool_result" => {
                                if !user_text.is_empty() {
                                    messages.push(ChatMessage::user(std::mem::take(&mut user_text)));
                                }
                                let res =
                                    anthropic_text_from_content(bobj.get("content"), "tool_result.content")?;
                                messages.push(ChatMessage::tool(res));
                            }
                            _ => {}
                        }
                    }
                    if !user_text.is_empty() || blocks.is_empty() {
                        messages.push(ChatMessage::user(user_text));
                    }
                }
                _ => {
                    return Err(ApiError::bad(
                        "user `content` must be a string or array of blocks",
                    ))
                }
            },
            "assistant" => match content {
                Value::String(s) => messages.push(ChatMessage::assistant(s.clone())),
                Value::Array(blocks) => {
                    let mut reasoning = String::new();
                    let mut text = String::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        let bobj = b.as_object().ok_or_else(|| {
                            ApiError::bad("assistant message content blocks must be objects")
                        })?;
                        match bobj.get("type").and_then(Value::as_str).unwrap_or("") {
                            "thinking" => {
                                if let Some(t) = bobj.get("thinking").and_then(Value::as_str) {
                                    reasoning.push_str(t);
                                }
                            }
                            "text" => {
                                if let Some(t) = bobj.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                            }
                            "tool_use" => {
                                let name = bobj
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| ApiError::bad("tool_use block missing `name`"))?;
                                let input = bobj.get("input").cloned().unwrap_or_else(|| json!({}));
                                tool_calls.push(ToolCall::new(name, input));
                            }
                            _ => {}
                        }
                    }
                    messages.push(ChatMessage {
                        role: Role::Assistant,
                        content: (!text.is_empty()).then_some(text),
                        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                        tool_calls,
                        prefix: false,
                    });
                }
                _ => {
                    return Err(ApiError::bad(
                        "assistant `content` must be a string or array of blocks",
                    ))
                }
            },
            other => {
                return Err(ApiError::bad(format!(
                    "unsupported Anthropic message role `{other}` (expected user or assistant)"
                )))
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(tval) = obj.get("tools") {
        if !tval.is_null() {
            let arr = tval
                .as_array()
                .ok_or_else(|| ApiError::bad("`tools` must be an array"))?;
            for t in arr {
                let tobj = t
                    .as_object()
                    .ok_or_else(|| ApiError::bad("each tool must be an object"))?;
                let name = tobj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::bad("tool missing string `name`"))?;
                let mut func = Map::new();
                func.insert("name".into(), Value::String(name.to_string()));
                if let Some(desc) = tobj.get("description").and_then(Value::as_str) {
                    func.insert("description".into(), Value::String(desc.to_string()));
                }
                let params = tobj
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                func.insert("parameters".into(), params);
                tools.push(json!({"type": "function", "function": Value::Object(func)}));
            }
        }
    }

    let tool_choice = match obj.get("tool_choice") {
        None | Some(Value::Null) => (!tools.is_empty()).then_some(ToolChoice::Auto),
        Some(Value::Object(tc)) => {
            let typ = tc.get("type").and_then(Value::as_str).unwrap_or("");
            match typ {
                "auto" => (!tools.is_empty()).then_some(ToolChoice::Auto),
                "any" => {
                    if tools.is_empty() {
                        return Err(ApiError::bad("tool_choice `any` requires `tools`"));
                    }
                    Some(ToolChoice::Required)
                }
                "none" => Some(ToolChoice::None),
                "tool" => {
                    let name = tc
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| ApiError::bad("tool_choice `tool` requires `name`"))?;
                    if !tools.iter().any(|t| tool_function_name(t) == Some(name)) {
                        return Err(ApiError::bad(format!(
                            "tool_choice references unknown tool `{name}`"
                        )));
                    }
                    Some(ToolChoice::Function(name.to_string()))
                }
                other => {
                    return Err(ApiError::bad(format!(
                        "invalid Anthropic tool_choice.type `{other}`"
                    )))
                }
            }
        }
        Some(_) => return Err(ApiError::bad("`tool_choice` must be an object")),
    };

    let reasoning_effort = match obj.get("thinking") {
        None | Some(Value::Null) => Some(ReasoningEffort::High),
        Some(Value::Object(th)) => match th.get("type").and_then(Value::as_str).unwrap_or("") {
            "disabled" => None,
            "enabled" | "adaptive" => match th.get("budget_tokens").and_then(Value::as_u64) {
                Some(b) if b <= 2048 => Some(ReasoningEffort::Low),
                Some(b) if b >= 16384 => Some(ReasoningEffort::Max),
                _ => Some(ReasoningEffort::High),
            },
            other => {
                return Err(ApiError::bad(format!(
                    "invalid thinking.type `{other}` (expected enabled, adaptive, or disabled)"
                )))
            }
        },
        Some(_) => return Err(ApiError::bad("`thinking` must be an object")),
    };

    let temperature = match obj.get("temperature") {
        None | Some(Value::Null) => 1.0f32,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| ApiError::bad("`temperature` must be a number"))?;
            if !f.is_finite() || f < 0.0 {
                return Err(ApiError::bad("`temperature` must be finite and >= 0"));
            }
            f as f32
        }
    };
    let top_p = match obj.get("top_p") {
        None | Some(Value::Null) => 1.0f32,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| ApiError::bad("`top_p` must be a number"))?;
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(ApiError::bad("`top_p` must be within 0.0..=1.0"));
            }
            f as f32
        }
    };
    let stop = match obj.get("stop_sequences") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v
                    .as_str()
                    .ok_or_else(|| ApiError::bad("`stop_sequences` entries must be strings"))?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            out
        }
        Some(_) => return Err(ApiError::bad("`stop_sequences` must be an array of strings")),
    };
    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| ApiError::bad("`stream` must be a boolean"))?,
    };

    Ok(ParsedChatRequest {
        messages,
        tools,
        tool_choice,
        temperature,
        top_p,
        max_tokens: Some(max_tokens),
        stop,
        stream,
        include_usage: true,
        reasoning_effort,
        seed: None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicBlock {
    Thinking,
    Text,
    ToolUse(usize),
}

struct AnthropicStreamSink {
    writer: SseWriter,
    id: String,
    model: String,
    seq: u64,
    prompt_tokens: usize,
    started: bool,
    open_block: Option<(usize, AnthropicBlock)>,
    next_block: usize,
    client_gone: bool,
}

impl AnthropicStreamSink {
    fn new(stream: TcpStream, id: String, model: String, seq: u64, prompt_tokens: usize) -> Self {
        AnthropicStreamSink {
            writer: SseWriter::new(stream),
            id,
            model,
            seq,
            prompt_tokens,
            started: false,
            open_block: None,
            next_block: 0,
            client_gone: false,
        }
    }

    fn send(&mut self, event: &str, payload: &Value) -> bool {
        if self.client_gone {
            return false;
        }
        if self.writer.send_event(event, payload).is_err() {
            self.client_gone = true;
            return false;
        }
        true
    }

    fn ensure_started(&mut self) -> bool {
        if self.started {
            return true;
        }
        let payload = json!({
            "type": "message_start",
            "message": {
                "id": self.id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": self.prompt_tokens,
                    "output_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            }
        });
        if !self.send("message_start", &payload) {
            return false;
        }
        self.started = true;
        true
    }

    fn close_block(&mut self) -> bool {
        if let Some((idx, _)) = self.open_block.take() {
            return self.send(
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": idx}),
            );
        }
        true
    }

    fn open_kind(&mut self, kind: AnthropicBlock, block_json: Value) -> Option<usize> {
        if !self.ensure_started() {
            return None;
        }
        if let Some((idx, cur)) = self.open_block {
            if cur == kind {
                return Some(idx);
            }
            if !self.close_block() {
                return None;
            }
        }
        let idx = self.next_block;
        self.next_block += 1;
        let payload = json!({
            "type": "content_block_start",
            "index": idx,
            "content_block": block_json,
        });
        if !self.send("content_block_start", &payload) {
            return None;
        }
        self.open_block = Some((idx, kind));
        Some(idx)
    }

    fn finish_success(&mut self, outcome: &GenOutcome) -> io::Result<()> {
        if !self.ensure_started() || !self.close_block() {
            return Ok(());
        }
        let delta = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": anthropic_stop_reason(outcome),
                "stop_sequence": outcome.stop_sequence,
            },
            "usage": {
                "output_tokens": outcome.completion_tokens,
                "cache_read_input_tokens": outcome.timings.cached_tokens,
            }
        });
        self.writer.send_event("message_delta", &delta)?;
        self.writer
            .send_event("message_stop", &json!({"type": "message_stop"}))?;
        self.writer.finish()
    }
}

impl EventSink for AnthropicStreamSink {
    fn on_event(&mut self, event: &AssistantEvent) -> bool {
        match event {
            AssistantEvent::ReasoningDelta(text) => {
                if text.is_empty() {
                    return true;
                }
                let Some(idx) = self.open_kind(
                    AnthropicBlock::Thinking,
                    json!({"type": "thinking", "thinking": ""}),
                ) else {
                    return false;
                };
                self.send(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "thinking_delta", "thinking": text},
                    }),
                )
            }
            AssistantEvent::ContentDelta(text) => {
                if text.is_empty() {
                    return true;
                }
                let Some(idx) =
                    self.open_kind(AnthropicBlock::Text, json!({"type": "text", "text": ""}))
                else {
                    return false;
                };
                self.send(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "text_delta", "text": text},
                    }),
                )
            }
            AssistantEvent::ToolCallStart { index, name } => {
                self.open_kind(
                    AnthropicBlock::ToolUse(*index),
                    json!({
                        "type": "tool_use",
                        "id": anthropic_tool_id(self.seq, *index),
                        "name": name,
                        "input": {},
                    }),
                )
                .is_some()
            }
            AssistantEvent::ToolCallArgsDelta { index, delta } => {
                if delta.is_empty() {
                    return true;
                }
                let Some((idx, AnthropicBlock::ToolUse(cur))) = self.open_block else {
                    return true;
                };
                if cur != *index {
                    return true;
                }
                self.send(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "input_json_delta", "partial_json": delta},
                    }),
                )
            }
            AssistantEvent::ToolCallEnd { .. } => self.close_block(),
        }
    }
}

fn build_anthropic_response(
    response_id: &str,
    model: &str,
    outcome: &GenOutcome,
    seq: u64,
) -> Value {
    let mut content = Vec::new();
    if !outcome.reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": outcome.reasoning}));
    }
    if !outcome.content.is_empty() || (outcome.reasoning.is_empty() && outcome.tool_calls.is_empty()) {
        content.push(json!({"type": "text", "text": outcome.content}));
    }
    for (i, call) in outcome.tool_calls.iter().enumerate() {
        let input = serde_json::from_str::<Value>(&call.arguments).unwrap_or_else(|_| json!({}));
        content.push(json!({
            "type": "tool_use",
            "id": anthropic_tool_id(seq, i),
            "name": call.name,
            "input": input,
        }));
    }
    json!({
        "id": response_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": anthropic_stop_reason(outcome),
        "stop_sequence": outcome.stop_sequence,
        "usage": {
            "input_tokens": outcome.prompt_tokens,
            "output_tokens": outcome.completion_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": outcome.timings.cached_tokens,
        }
    })
}

fn handle_messages(state: &AppState, stream: TcpStream, req: &HttpRequest) -> io::Result<()> {
    let Some(backend_arc) = state.llm() else {
        let mut stream = stream;
        return write_anthropic_error(
            &mut stream,
            400,
            "invalid_request_error",
            "this server is running an audio transcription model; use POST /v1/audio/transcriptions",
        );
    };
    let backend = backend_arc.as_ref();
    let parsed = match parse_anthropic_request(&req.body) {
        Ok(p) => p,
        Err(e) => {
            let mut stream = stream;
            return write_anthropic_error(&mut stream, e.status, e.err_type, e.message);
        }
    };
    let tokenizer = backend.tokenizer();
    let plan = match build_generation_plan(backend, tokenizer, parsed) {
        Ok(p) => p,
        Err(e) => {
            let mut stream = stream;
            return write_anthropic_error(&mut stream, e.status, e.err_type, e.message);
        }
    };
    let seq = state.next_seq.fetch_add(1, Ordering::Relaxed);
    let created = unix_secs();
    let response_id = format!("msg_{created:08x}{seq:016x}");
    let model_id = backend.model_id().to_string();

    if plan.stream {
        let prompt_tokens = plan.gen_req.prompt_tokens.len();
        let mut sink =
            AnthropicStreamSink::new(stream, response_id, model_id, seq, prompt_tokens);
        let outcome = {
            let _guard = state
                .inference_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut sink_opt: Option<&mut dyn EventSink> = Some(&mut sink);
            execute_generation(
                backend,
                tokenizer,
                plan.gen_req,
                plan.allow_tool_calls,
                plan.stops,
                &mut sink_opt,
            )
        };
        if outcome.client_gone {
            return Ok(());
        }
        if let Some(err) = outcome.error {
            return sink
                .writer
                .write_unstarted_anthropic_error(500, "api_error", err);
        }
        sink.finish_success(&outcome)
    } else {
        let mut stream = stream;
        let outcome = {
            let _guard = state
                .inference_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut sink_opt: Option<&mut dyn EventSink> = None;
            execute_generation(
                backend,
                tokenizer,
                plan.gen_req,
                plan.allow_tool_calls,
                plan.stops,
                &mut sink_opt,
            )
        };
        if let Some(err) = outcome.error {
            return write_anthropic_error(&mut stream, 500, "api_error", err);
        }
        let body = build_anthropic_response(&response_id, &model_id, &outcome, seq);
        write_json_response(&mut stream, 200, &body)
    }
}

