//! Loopback HTTP integration tests with a mock `InferenceBackend` (zero GPU).

use crate::{
    serve, FinishReason, GenerateRequest, GenerateUsage, InferenceBackend, TekkenTokenizer,
    TokenEvent, ToolChoice,
};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

struct MockBackend {
    model_id: String,
    max_context: usize,
    tok: TekkenTokenizer,
    scripts: Mutex<VecDeque<Vec<u32>>>,
    requests: Mutex<Vec<GenerateRequest>>,
    active: AtomicUsize,
    max_active: AtomicUsize,
    aborted: AtomicBool,
    started: AtomicBool,
    delay: Mutex<Duration>,
    prefill_secs: f64,
    decode_secs: f64,
}

impl MockBackend {
    fn new(model_id: &str, max_context: usize) -> Self {
        MockBackend {
            model_id: model_id.to_string(),
            max_context,
            tok: TekkenTokenizer::load_test_default().expect("load real tekken.json"),
            scripts: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            started: AtomicBool::new(false),
            delay: Mutex::new(Duration::ZERO),
            prefill_secs: 0.25,
            decode_secs: 0.5,
        }
    }

    fn push_script(&self, text: &str) {
        let ids = self.tok.encode(text);
        self.scripts.lock().unwrap().push_back(ids);
    }

    fn push_script_ids(&self, ids: Vec<u32>) {
        self.scripts.lock().unwrap().push_back(ids);
    }

    fn set_delay(&self, delay: Duration) {
        *self.delay.lock().unwrap() = delay;
    }

    fn requests(&self) -> Vec<GenerateRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn last_request(&self) -> GenerateRequest {
        self.requests.lock().unwrap().last().cloned().expect("request")
    }

    fn max_concurrent_seen(&self) -> usize {
        self.max_active.load(Ordering::SeqCst)
    }

    fn was_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    fn wait_started(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.started.load(Ordering::SeqCst) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        false
    }
}

impl InferenceBackend for MockBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn tokenizer(&self) -> &dyn crate::Tokenizer {
        &self.tok
    }

    fn generate(
        &self,
        req: GenerateRequest,
        on_token: &mut dyn FnMut(TokenEvent) -> bool,
    ) -> Result<GenerateUsage, String> {
        let cur = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(cur, Ordering::SeqCst);
        let prompt_tokens = req.prompt_tokens.len();
        let cached_tokens = {
            let mut requests = self.requests.lock().unwrap();
            let cached = req.prefix_breakpoints.iter().copied().rev().find(|&f| {
                requests.iter().any(|prior| prior.prompt_tokens.starts_with(&req.prompt_tokens[..f]))
            }).unwrap_or(0);
            requests.push(req);
            cached
        };
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| self.tok.encode("ok</s>"));
        let delay = *self.delay.lock().unwrap();
        self.started.store(true, Ordering::SeqCst);
        let mut emitted = 0usize;
        for (i, &id) in script.iter().enumerate() {
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            emitted += 1;
            if !on_token(TokenEvent::Token(id)) {
                if i + 1 < script.len() {
                    self.aborted.store(true, Ordering::SeqCst);
                }
                break;
            }
        }
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(GenerateUsage {
            prompt_tokens,
            cached_tokens,
            completion_tokens: emitted,
            prefill_secs: self.prefill_secs,
            decode_secs: self.decode_secs,
            finish_reason: None,
        })
    }
}

struct TestServer {
    addr: SocketAddr,
    handle: crate::ServerHandle,
    backend: Arc<MockBackend>,
}

impl TestServer {
    fn start(model: &str, max_context: usize) -> Self {
        let backend = Arc::new(MockBackend::new(model, max_context));
        let dyn_backend: Arc<dyn InferenceBackend + Send + Sync> = backend.clone();
        let handle = serve(dyn_backend, "127.0.0.1:0").expect("bind server");
        let addr = handle.local_addr();
        TestServer {
            addr,
            handle,
            backend,
        }
    }
    fn addr(&self) -> SocketAddr {
        self.addr
    }
    fn backend(&self) -> &Arc<MockBackend> {
        &self.backend
    }
    fn shutdown(mut self) {
        assert!(self.handle.shutdown_and_wait(Duration::from_secs(2)));
    }
}

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "invalid JSON response (status {}): {e}: {}",
                self.status,
                String::from_utf8_lossy(&self.body)
            )
        })
    }
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = find_subslice(data, b"\r\n") else {
            panic!("malformed chunked response");
        };
        let line = std::str::from_utf8(&data[..pos]).unwrap();
        let size = usize::from_str_radix(line.split(';').next().unwrap().trim(), 16)
            .expect("chunk size");
        data = &data[pos + 2..];
        if size == 0 {
            break;
        }
        assert!(data.len() >= size + 2);
        out.extend_from_slice(&data[..size]);
        assert_eq!(&data[size..size + 2], b"\r\n");
        data = &data[size + 2..];
    }
    out
}

fn http_request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let body_bytes = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(body_bytes.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let split = find_subslice(&raw, b"\r\n\r\n").expect("response headers");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap();
    let status: u16 = status_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let mut body = raw[split + 4..].to_vec();
    if headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"))
    {
        body = decode_chunked(&body);
    }
    HttpResponse {
        status,
        headers,
        body,
    }
}

fn post_json(addr: SocketAddr, path: &str, body: &Value) -> HttpResponse {
    let text = serde_json::to_string(body).unwrap();
    http_request(addr, "POST", path, Some(&text))
}

fn sse_events(body: &str) -> (Vec<Value>, bool) {
    let mut events = Vec::new();
    let mut done = false;
    for section in body.split("\n\n") {
        let section = section.trim();
        if section.is_empty() {
            continue;
        }
        for line in section.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                let payload = rest.trim();
                if payload == "[DONE]" {
                    done = true;
                } else if !payload.is_empty() {
                    events.push(serde_json::from_str::<Value>(payload).unwrap());
                }
            }
        }
    }
    (events, done)
}

fn tools_weather() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            },
            "strict": true
        }
    }, {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time",
            "parameters": {"type": "object", "properties": {}},
        }
    }])
}

#[test]
fn health_models_and_tokenize_endpoints() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let addr = server.addr();

    let health = http_request(addr, "GET", "/health", None);
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({"status": "ok"}));

    let models = http_request(addr, "GET", "/v1/models", None);
    assert_eq!(models.status, 200);
    let m = models.json();
    assert_eq!(m["object"], "list");
    let data = m["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["id"], "nemochonk-test");
    assert_eq!(data[0]["object"], "model");
    assert_eq!(data[0]["max_model_len"], 131_072);
    assert_eq!(data[0]["owned_by"], "nemochonk");

    // Speed-gate tokenizer count endpoint (lab.py /v1/token/encode).
    let tok_resp = post_json(addr, "/v1/token/encode", &json!({"text": "hello world"}));
    assert_eq!(tok_resp.status, 200);
    let tv = tok_resp.json();
    let expected = server.backend().tok.encode_ordinary("hello world");
    assert_eq!(tv["length"].as_u64().unwrap() as usize, expected.len());
    assert_eq!(tv["count"].as_u64().unwrap() as usize, expected.len());
    assert_eq!(
        tv["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect::<Vec<_>>(),
        expected
    );
    let tok2 = post_json(addr, "/tokenize", &json!({"prompt": "hello"}));
    assert_eq!(tok2.status, 200);
    assert_eq!(tok2.json()["length"], 1);

    let missing = http_request(addr, "GET", "/v1/nope", None);
    assert_eq!(missing.status, 404);
    let bad_method = http_request(addr, "POST", "/health", Some("{}"));
    assert_eq!(bad_method.status, 405);
    server.shutdown();
}

#[test]
fn shared_tool_prefix_reports_cached_usage_and_timing() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let request = |text| post_json(server.addr(), "/v1/chat/completions", &json!({
        "model": "nemochonk-test", "tools": tools_weather(),
        "messages": [{"role":"system", "content":"You are a guide."},
                     {"role":"developer", "content":"Use metric units."},
                     {"role":"user", "content":text}]
    }));
    let first = request("Paris?");
    assert_eq!(first.status, 200, "{}", first.text());
    assert_eq!(first.json()["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let second = request("Berlin?");
    assert_eq!(second.status, 200, "{}", second.text());
    let req = server.backend().last_request();
    let [sys, tools] = req.prefix_breakpoints[..] else { panic!("expected system and tools") };
    assert_eq!(req.prompt_tokens[sys-1], nemochonk_tokenizer::token_ids::END_SYSTEM_PROMPT);
    assert_eq!(req.prompt_tokens[tools-1], nemochonk_tokenizer::token_ids::END_AVAILABLE_TOOLS);
    let response = second.json();
    assert_eq!(response["usage"]["prompt_tokens"], req.prompt_tokens.len());
    assert_eq!(response["usage"]["prompt_tokens_details"]["cached_tokens"], tools);
    assert_eq!(response["timings"]["cached_tokens"], tools);
    server.shutdown();
}

#[test]
fn non_streaming_reasoning_separated_from_content() {
    let server = TestServer::start("nemochonk-test", 131_072);
    server.backend().push_script("[THINK]17*23 = 391[/THINK]391</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "What is 17*23?"}],
            "temperature": 0.0
        }),
    );
    assert_eq!(resp.status, 200, "body: {}", resp.text());
    let v = resp.json();
    assert_eq!(v["object"], "chat.completion");
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(v["model"], "nemochonk-test");
    let choice = &v["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["finish_reason"], "stop");
    let msg = &choice["message"];
    assert_eq!(msg["role"], "assistant");
    assert_eq!(
        msg["reasoning_content"].as_str().unwrap(),
        "17*23 = 391",
        "reasoning must be separated"
    );
    assert_eq!(msg["content"].as_str().unwrap(), "391");
    for forbidden in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"] {
        assert!(!msg["content"].as_str().unwrap().contains(forbidden));
        assert!(!msg["reasoning_content"].as_str().unwrap().contains(forbidden));
    }
    assert!(msg.get("tool_calls").is_none());

    let usage = &v["usage"];
    let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap() as usize;
    let completion_tokens = usage["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap() as usize,
        prompt_tokens + completion_tokens
    );
    assert_eq!(prompt_tokens, server.backend().last_request().prompt_tokens.len());
    assert!(completion_tokens > 0);
    let timings = &v["timings"];
    let prefill_rate = timings["prefill_tok_s"].as_f64().unwrap();
    let decode_rate = timings["decode_tok_s"].as_f64().unwrap();
    assert!((prefill_rate - prompt_tokens as f64 / 0.25).abs() < 1e-3);
    assert!((decode_rate - completion_tokens as f64 / 0.5).abs() < 1e-3);
    assert!(timings["prefill_ms"].as_f64().unwrap() > 0.0);
    assert!(timings["decode_ms"].as_f64().unwrap() > 0.0);
    server.shutdown();
}

#[test]
fn non_streaming_tool_call_parsed_and_finish_reason() {
    let server = TestServer::start("nemochonk-test", 131_072);
    server
        .backend()
        .push_script("[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": tools_weather(),
            "temperature": 0.2
        }),
    );
    assert_eq!(resp.status, 200, "body: {}", resp.text());
    let v = resp.json();
    let choice = &v["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let msg = &choice["message"];
    assert_eq!(msg["content"], "");
    assert_eq!(msg["reasoning_content"], "need weather");
    let calls = msg["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args_str = calls[0]["function"]["arguments"].as_str().unwrap();
    let args: Value = serde_json::from_str(args_str).unwrap();
    assert_eq!(args, json!({"city": "Paris"}));
    for forbidden in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"] {
        assert!(!msg["content"].as_str().unwrap().contains(forbidden));
    }
    if let Some(s) = msg["reasoning_content"].as_str() {
        for forbidden in ["[THINK]", "[TOOL_CALLS]", "[ARGS]"] {
            assert!(!s.contains(forbidden));
        }
    }

    let recorded = server.backend().last_request();
    assert_eq!(recorded.tool_choice, Some(ToolChoice::Auto));
    assert!(recorded.prompt_text.contains("[AVAILABLE_TOOLS]"));
    assert!(recorded.prompt_text.contains("get_weather"));
    assert!(!recorded.prompt_text.contains("\"strict\""));
    assert!(recorded.prompt_text.contains("[INST]Weather in Paris?[/INST]"));
    server.shutdown();
}

#[test]
fn tool_choice_variants_none_required_and_specific() {
    let server = TestServer::start("nemochonk-test", 131_072);

    // specific function => only that tool enters the prompt + backend sees Function(name)
    server.backend().push_script("call</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "time?"}],
            "tools": tools_weather(),
            "tool_choice": {"type": "function", "function": {"name": "get_time"}}
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let req = server.backend().last_request();
    assert_eq!(req.tool_choice, Some(ToolChoice::Function("get_time".into())));
    assert!(req.prompt_text.contains("get_time"));
    assert!(!req.prompt_text.contains("get_weather"));

    // required => forwarded as Required
    server.backend().push_script("[TOOL_CALLS]get_time[ARGS]{}[/s]");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "time?"}],
            "tools": tools_weather(),
            "tool_choice": "required"
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let v = resp.json();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        server.backend().last_request().tool_choice,
        Some(ToolChoice::Required)
    );

    // none => tools stripped from prompt, tool call markers suppressed from output
    server
        .backend()
        .push_script("[TOOL_CALLS]get_time[ARGS]{\"city\":\"x\"}</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools_weather(),
            "tool_choice": "none"
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let v = resp.json();
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(v["choices"][0]["message"].get("tool_calls").is_none());
    assert_eq!(v["choices"][0]["message"]["content"], "");
    let req = server.backend().last_request();
    assert_eq!(req.tool_choice, Some(ToolChoice::None));
    assert!(!req.prompt_text.contains("[AVAILABLE_TOOLS]"));
    server.shutdown();
}

#[test]
fn streaming_sse_chunks_reasoning_content_tool_call_usage() {
    let server = TestServer::start("nemochonk-test", 131_072);
    server
        .backend()
        .push_script("[THINK]think carefully [/THINK]Hello [TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": tools_weather(),
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(resp.status, 200, "body: {}", resp.text());
    assert_eq!(resp.header("content-type").unwrap().split(';').next(), Some("text/event-stream"));
    assert!(resp.header("transfer-encoding").unwrap().contains("chunked"));
    let body = resp.text();
    let (events, done) = sse_events(&body);
    assert!(done, "SSE must end with data: [DONE]");
    assert!(!events.is_empty());

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_name = String::new();
    let mut tool_id = String::new();
    let mut tool_args = String::new();
    let mut reasoning_chunks = 0usize;
    let mut content_chunks = 0usize;
    let mut finish_chunk: Option<Value> = None;
    let mut usage_chunk: Option<Value> = None;

    for ev in &events {
        assert_eq!(ev["object"], "chat.completion.chunk");
        assert!(ev["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert_eq!(ev["model"], "nemochonk-test");
        let choices = ev["choices"].as_array().unwrap();
        if choices.is_empty() {
            if ev.get("usage").is_some() {
                usage_chunk = Some(ev.clone());
            }
            continue;
        }
        let ch = &choices[0];
        let delta = &ch["delta"];
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            if !r.is_empty() {
                reasoning_chunks += 1;
                for forbidden in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"] {
                    assert!(!r.contains(forbidden), "reasoning chunk leaked {forbidden}");
                }
                reasoning.push_str(r);
            }
        }
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            if !c.is_empty() {
                content_chunks += 1;
                for forbidden in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"] {
                    assert!(!c.contains(forbidden), "content chunk leaked {forbidden}");
                }
                content.push_str(c);
            }
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                assert_eq!(tc["index"], 0);
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    assert!(id.starts_with("call_"));
                    tool_id = id.to_string();
                    assert_eq!(tc["type"], "function");
                }
                if let Some(name) = tc["function"].get("name").and_then(Value::as_str) {
                    tool_name.push_str(name);
                }
                if let Some(args) = tc["function"].get("arguments").and_then(Value::as_str) {
                    tool_args.push_str(args);
                }
            }
        }
        if !ch["finish_reason"].is_null() {
            finish_chunk = Some(ev.clone());
        }
    }
    assert_eq!(reasoning, "think carefully ");
    assert_eq!(content, "Hello ");
    assert_eq!(tool_name, "get_weather");
    assert!(tool_id.starts_with("call_"));
    assert_eq!(serde_json::from_str::<Value>(&tool_args).unwrap(), json!({"city": "Paris"}));
    assert!(reasoning_chunks > 1, "reasoning should stream in multiple chunks");
    assert!(content_chunks >= 1);
    assert_eq!(
        finish_chunk.expect("finish chunk")["choices"][0]["finish_reason"],
        "tool_calls"
    );
    let usage_ev = usage_chunk.expect("usage chunk with include_usage");
    assert_eq!(usage_ev["choices"].as_array().unwrap().len(), 0);
    let u = &usage_ev["usage"];
    assert!(u["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        u["total_tokens"].as_u64().unwrap(),
        u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap()
    );
    assert!(usage_ev["timings"]["prefill_tok_s"].as_f64().unwrap() > 0.0);
    assert!(usage_ev["timings"]["decode_tok_s"].as_f64().unwrap() > 0.0);

    // include_usage false => no choices:[] usage chunk, still [DONE].
    server.backend().push_script("plain text</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }),
    );
    assert_eq!(resp.status, 200);
    let (events, done) = sse_events(&resp.text());
    assert!(done);
    assert!(events.iter().all(|e| !e["choices"].as_array().unwrap().is_empty()));
    let text: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "plain text");
    let final_ev = events
        .iter()
        .find(|e| !e["choices"][0]["finish_reason"].is_null())
        .unwrap();
    assert_eq!(final_ev["choices"][0]["finish_reason"], "stop");
    server.shutdown();
}

#[test]
fn tool_result_multi_turn_roundtrip_and_content_parts() {
    let server = TestServer::start("nemochonk-test", 131_072);
    server
        .backend()
        .push_script("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>");

    // Turn 1: user requests weather -> tool call.
    let r1 = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Weather "},
                    {"type": "text", "text": "in Paris?"}
                ]
            }],
            "tools": tools_weather()
        }),
    );
    assert_eq!(r1.status, 200, "{}", r1.text());
    let v1 = r1.json();
    let call = &v1["choices"][0]["message"]["tool_calls"][0];
    let call_id = call["id"].as_str().unwrap().to_string();
    let call_name = call["function"]["name"].as_str().unwrap().to_string();
    let call_args = call["function"]["arguments"].as_str().unwrap().to_string();
    assert_eq!(call_name, "get_weather");
    assert_eq!(serde_json::from_str::<Value>(&call_args).unwrap(), json!({"city": "Paris"}));
    assert!(server.backend().last_request().prompt_text.contains("Weather in Paris?"));

    // Turn 2: assistant tool_calls + tool result are rendered back into the prompt.
    server
        .backend()
        .push_script("[THINK]The weather is sunny[/THINK]It is sunny in Paris.</s>");
    let r2 = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call_name, "arguments": call_args}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "get_weather",
                    "content": "{\"temp_c\":22,\"condition\":\"sunny\"}"
                }
            ],
            "tools": tools_weather()
        }),
    );
    assert_eq!(r2.status, 200, "{}", r2.text());
    let v2 = r2.json();
    assert_eq!(v2["choices"][0]["finish_reason"], "stop");
    assert_eq!(v2["choices"][0]["message"]["content"], "It is sunny in Paris.");
    assert_eq!(
        v2["choices"][0]["message"]["reasoning_content"],
        "The weather is sunny"
    );
    let prompt2 = server.backend().last_request().prompt_text;
    assert!(prompt2.contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}"));
    assert!(prompt2.contains("[TOOL_RESULTS]{\"temp_c\":22,\"condition\":\"sunny\"}[/TOOL_RESULTS]"));
    server.shutdown();
}

#[test]
fn sampling_fields_reasoning_effort_stop_and_stream_truncation() {
    let server = TestServer::start("nemochonk-test", 131_072);

    // reasoning_effort none omits MODEL_SETTINGS; low/max render exact settings.
    server.backend().push_script("hi</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "temperature": 0.2,
            "top_p": 0.9,
            "seed": 12345,
            "max_tokens": 100,
            "max_completion_tokens": 45
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let req = server.backend().last_request();
    assert!(!req.prompt_text.contains("[MODEL_SETTINGS]"));
    assert_eq!(req.max_tokens, 45);
    assert!((req.temperature - 0.2).abs() < 1e-5);
    assert!((req.top_p - 0.9).abs() < 1e-5);
    assert_eq!(req.seed, Some(12345));

    // Omitted max_tokens defaults to all remaining context, not a 4096 cap.
    server.backend().push_script("y</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none"
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let req = server.backend().last_request();
    assert_eq!(req.max_tokens, 131_072 - req.prompt_tokens.len());

    for (effort, label) in [("low", "low"), ("high", "high"), ("max", "max")] {
        server.backend().push_script("x</s>");
        let resp = post_json(
            server.addr(),
            "/v1/chat/completions",
            &json!({
                "model": "nemochonk-test",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": effort
            }),
        );
        assert_eq!(resp.status, 200);
        let prompt = server.backend().last_request().prompt_text;
        assert!(prompt.contains(&format!(
            "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{label}\"}}[/MODEL_SETTINGS]"
        )));
    }

    // stop sequence truncates output, omits stop text, aborts backend cleanly.
    server.backend().push_script("Hello world STOP trailing</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "STOP",
            "reasoning_effort": "none"
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let v = resp.json();
    assert_eq!(v["choices"][0]["message"]["content"], "Hello world ");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(server.backend().was_aborted());

    // max_tokens truncation => finish_reason length.
    server.backend().push_script("one two three four five six</s>");
    let resp = post_json(
        server.addr(),
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "count"}],
            "max_tokens": 2,
            "reasoning_effort": "none"
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert_eq!(resp.json()["choices"][0]["finish_reason"], "length");
    server.shutdown();
}

#[test]
fn validation_errors_and_context_length() {
    let server = TestServer::start("nemochonk-test", 64);
    let addr = server.addr();

    let bad_json = http_request(addr, "POST", "/v1/chat/completions", Some("{not json"));
    assert_eq!(bad_json.status, 400);
    assert_eq!(bad_json.json()["error"]["type"], "invalid_request_error");

    let missing_model = post_json(addr, "/v1/chat/completions", &json!({"messages": [{"role":"user","content":"hi"}]}));
    assert_eq!(missing_model.status, 400);

    let wrong_model = post_json(addr, "/v1/chat/completions", &json!({"model":"other","messages":[{"role":"user","content":"hi"}]}));
    assert_eq!(wrong_model.status, 404);
    assert_eq!(wrong_model.json()["error"]["code"], "model_not_found");

    let empty_msgs = post_json(addr, "/v1/chat/completions", &json!({"model":"nemochonk-test","messages":[]}));
    assert_eq!(empty_msgs.status, 400);

    let bad_role = post_json(addr, "/v1/chat/completions", &json!({"model":"nemochonk-test","messages":[{"role":"alien","content":"hi"}]}));
    assert_eq!(bad_role.status, 400);

    let bad_effort = post_json(addr, "/v1/chat/completions", &json!({"model":"nemochonk-test","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"weird"}));
    assert_eq!(bad_effort.status, 400);

    let bad_choice = post_json(addr, "/v1/chat/completions", &json!({"model":"nemochonk-test","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}));
    assert_eq!(bad_choice.status, 400);

    let unknown_tool_choice = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role":"user","content":"hi"}],
            "tools": tools_weather(),
            "tool_choice": {"type":"function","function":{"name":"missing_tool"}}
        }),
    );
    assert_eq!(unknown_tool_choice.status, 400);

    // 64-token context window; long message exceeds it.
    let long = "hello world this is a long message ".repeat(20);
    let ctx = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": long}]
        }),
    );
    assert_eq!(ctx.status, 400, "{}", ctx.text());
    assert_eq!(ctx.json()["error"]["code"], "context_length_exceeded");
    server.shutdown();
}

#[test]
fn concurrent_requests_are_strictly_serialized() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let backend = server.backend().clone();
    backend.set_delay(Duration::from_millis(8));
    backend.push_script("one two three four</s>");
    backend.push_script("five six seven eight</s>");
    let addr = server.addr();
    let barrier = Arc::new(Barrier::new(3));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let b = barrier.clone();
        let prompt = "hi";
        handles.push(std::thread::spawn(move || {
            b.wait();
            let resp = post_json(
                addr,
                "/v1/chat/completions",
                &json!({
                    "model": "nemochonk-test",
                    "messages": [{"role": "user", "content": prompt}],
                    "reasoning_effort": "none"
                }),
            );
            (resp.status, resp.json())
        }));
    }
    barrier.wait();
    let mut contents = Vec::new();
    for h in handles {
        let (status, v) = h.join().unwrap();
        assert_eq!(status, 200);
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        contents.push(v["choices"][0]["message"]["content"].as_str().unwrap().to_string());
    }
    contents.sort();
    assert_eq!(contents, vec!["five six seven eight".to_string(), "one two three four".to_string()]);
    assert_eq!(backend.max_concurrent_seen(), 1, "requests must serialize around the backend");
    assert_eq!(backend.requests().len(), 2);
    server.shutdown();
}

#[test]
fn client_disconnect_aborts_generation_cleanly() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let backend = server.backend().clone();
    backend.set_delay(Duration::from_millis(1));
    let token_hello = backend.tok.encode_ordinary("hello");
    let hello_id = token_hello[0];
    backend.push_script_ids(vec![hello_id; 5000]);
    backend.push_script("still alive</s>");

    let addr = server.addr();
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        let body = json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "stream then vanish"}],
            "stream": true,
            "max_tokens": 4096,
            "reasoning_effort": "none"
        });
        let body_str = serde_json::to_string(&body).unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_str.len(),
            body_str
        );
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        // Drop client socket immediately without reading the SSE body.
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while !backend.was_aborted() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(backend.was_aborted(), "backend callback must return false on client disconnect");
    // Server and inference lock must remain usable immediately.
    let resp = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "next"}],
            "reasoning_effort": "none"
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert_eq!(resp.json()["choices"][0]["message"]["content"], "still alive");
    server.shutdown();
}

#[test]
fn graceful_shutdown_drains_active_request() {
    let mut server = TestServer::start("nemochonk-test", 131_072);
    let backend = server.backend().clone();
    backend.set_delay(Duration::from_millis(4));
    backend.push_script("slow response</s>");
    let addr = server.addr();
    let request_thread = std::thread::spawn(move || {
        post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "nemochonk-test",
                "messages": [{"role": "user", "content": "slow"}],
                "reasoning_effort": "none"
            }),
        )
    });
    assert!(backend.wait_started(Duration::from_secs(2)), "generation did not start");
    server.handle.shutdown();

    let resp = request_thread.join().unwrap();
    assert_eq!(resp.status, 200, "in-flight request must drain cleanly: {}", resp.text());
    assert_eq!(resp.json()["choices"][0]["message"]["content"], "slow response");
    assert!(server.handle.wait_finished(Duration::from_secs(3)));

    // Listener is closed after drain.
    let mut rejected = false;
    match TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
        Ok(mut s) => {
            // Fallback: if kernel accepted backlog before close, a request fails/EOF.
            let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
            let mut buf = [0u8; 1];
            match s.read(&mut buf) {
                Ok(0) | Err(_) => rejected = true,
                Ok(_) => {}
            }
        }
        Err(_) => rejected = true,
    }
    assert!(rejected, "server should stop accepting new connections after shutdown");
}

#[test]
fn stray_markers_never_leak_into_content_or_reasoning() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let addr = server.addr();
    let cases = [
        ("hello[/THINK] world</s>", "", "hello world"),
        ("[THINK]a[THINK]b[/THINK]c</s>", "ab", "c"),
        ("x[ARGS]y</s>", "", "xy"),
        ("x[TOOL_CALLS]y</s>", "", "x"),
    ];
    for (script, expect_reasoning, expect_content) in cases {
        server.backend().push_script(script);
        let resp = post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "nemochonk-test",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none"
            }),
        );
        // The last malformed tool-name case errors (missing [ARGS]) rather than leaking.
        if script.contains("[TOOL_CALLS]") {
            assert!(resp.status == 500 || resp.status == 400 || resp.status == 200);
            if resp.status == 200 {
                let msg = &resp.json()["choices"][0]["message"];
                assert!(!msg["content"].as_str().unwrap_or("").contains("[TOOL_CALLS]"));
            }
            continue;
        }
        assert_eq!(resp.status, 200, "{}", resp.text());
        let msg = &resp.json()["choices"][0]["message"];
        assert_eq!(msg["content"], expect_content, "script {script}");
        if expect_reasoning.is_empty() {
            assert!(msg.get("reasoning_content").and_then(Value::as_str).unwrap_or("").is_empty());
        } else {
            assert_eq!(msg["reasoning_content"], expect_reasoning, "script {script}");
        }
        for tag in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"] {
            assert!(!msg["content"].as_str().unwrap_or("").contains(tag));
            assert!(!msg["reasoning_content"].as_str().unwrap_or("").contains(tag));
        }
    }
    server.shutdown();
}

#[test]
fn finish_reason_tool_calls_typed() {
    assert_eq!(FinishReason::Stop.as_str(), "stop");
    assert_eq!(FinishReason::Length.as_str(), "length");
    assert_eq!(FinishReason::ToolCalls.as_str(), "tool_calls");
}

#[test]
fn openai_response_format_and_parallel_tool_calls() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let addr = server.addr();
    server.backend().push_script("{\"ok\":true}</s>");
    let resp = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "json please"}],
            "parallel_tool_calls": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            }
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert!(server.backend().last_request().prompt_text.contains("JSON schema"));
    let bad = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "nemochonk-test",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "yaml"}
        }),
    );
    assert_eq!(bad.status, 400);
    server.shutdown();
}

#[test]
fn anthropic_messages_non_streaming_thinking_tools_and_stop_sequence() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let addr = server.addr();
    server.backend().push_script(
        "[THINK]plan read[/THINK]Checking file.[TOOL_CALLS]read_file[ARGS]{\"path\":\"Cargo.toml\"}</s>",
    );
    let resp = post_json(
        addr,
        "/v1/messages",
        &json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 256,
            "system": [{"type": "text", "text": "Be concise."}],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
            }],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "messages": [
                {"role": "user", "content": "Check Cargo.toml"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "prior"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "contents"},
                    {"type": "text", "text": "Now Cargo.toml"}
                ]}
            ]
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["model"], "nemochonk-test");
    assert_eq!(body["stop_reason"], "tool_use");
    let content = body["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    assert_eq!(content[0], json!({"type": "thinking", "thinking": "plan read"}));
    assert_eq!(content[1], json!({"type": "text", "text": "Checking file."}));
    assert_eq!(content[2]["type"], "tool_use");
    assert_eq!(content[2]["name"], "read_file");
    assert_eq!(content[2]["input"], json!({"path": "Cargo.toml"}));
    assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(body["usage"]["output_tokens"].as_u64().unwrap() > 0);

    // Stop sequence returns stop_reason = "stop_sequence" + exact matched sequence.
    server.backend().push_script("hello STOP trailing</s>");
    let resp2 = post_json(
        addr,
        "/v1/messages",
        &json!({
            "model": "nemochonk-test",
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "stop_sequences": ["STOP"],
            "messages": [{"role": "user", "content": "say hello"}]
        }),
    );
    assert_eq!(resp2.status, 200, "{}", resp2.text());
    let b2 = resp2.json();
    assert_eq!(b2["stop_reason"], "stop_sequence");
    assert_eq!(b2["stop_sequence"], "STOP");
    assert_eq!(b2["content"][0], json!({"type": "text", "text": "hello "}));

    // Invalid Anthropic request returns Anthropic error envelope.
    let bad = post_json(addr, "/v1/messages", &json!({"model": "nemochonk-test"}));
    assert_eq!(bad.status, 400);
    assert_eq!(bad.json()["type"], "error");
    assert_eq!(bad.json()["error"]["type"], "invalid_request_error");
    server.shutdown();
}

#[test]
fn anthropic_messages_sse_streaming_events() {
    let server = TestServer::start("nemochonk-test", 131_072);
    let addr = server.addr();
    server.backend().push_script(
        "[THINK]hmm[/THINK]Done.[TOOL_CALLS]bash[ARGS]{\"cmd\":\"ls\"}</s>",
    );
    let resp = post_json(
        addr,
        "/v1/messages",
        &json!({
            "model": "nemochonk-test",
            "max_tokens": 128,
            "stream": true,
            "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "run ls"}]
        }),
    );
    assert_eq!(resp.status, 200, "{}", resp.text());
    let raw = resp.text();
    let mut events: Vec<(String, Value)> = Vec::new();
    for block in raw.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let mut ev = String::new();
        let mut data = String::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event: ") {
                ev = rest.to_string();
            } else if let Some(rest) = line.strip_prefix("data: ") {
                data = rest.to_string();
            }
        }
        if !ev.is_empty() {
            events.push((ev, serde_json::from_str(&data).expect("valid SSE JSON")));
        }
    }
    assert_eq!(events.first().unwrap().0, "message_start");
    assert_eq!(events.last().unwrap().0, "message_stop");
    let mut thinking = String::new();
    let mut text = String::new();
    let mut tool_json = String::new();
    let mut stop_reason = None;
    for (name, val) in &events {
        if name == "content_block_delta" {
            match val["delta"]["type"].as_str().unwrap_or("") {
                "thinking_delta" => thinking.push_str(val["delta"]["thinking"].as_str().unwrap()),
                "text_delta" => text.push_str(val["delta"]["text"].as_str().unwrap()),
                "input_json_delta" => {
                    tool_json.push_str(val["delta"]["partial_json"].as_str().unwrap())
                }
                _ => {}
            }
        } else if name == "message_delta" {
            stop_reason = val["delta"]["stop_reason"].as_str().map(str::to_string);
        }
    }
    assert_eq!(thinking, "hmm");
    assert_eq!(text, "Done.");
    assert_eq!(serde_json::from_str::<Value>(&tool_json).unwrap(), json!({"cmd": "ls"}));
    assert_eq!(stop_reason.as_deref(), Some("tool_use"));
    server.shutdown();
}
