//! Exact Siphon `render_mistral5` chat template (SPEC §4.2, Mistral v15 tokens).

use crate::token_ids::*;
use crate::{Result, Tekken, TokenizerError};
use serde_json::Value;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    pub fn new(name: impl Into<String>, arguments: Value) -> Self {
        ToolCall {
            name: name.into(),
            arguments,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub prefix: bool,
}

impl ChatMessage {
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        ChatMessage {
            role,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            prefix: false,
        }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::text(Role::System, content)
    }
    pub fn developer(content: impl Into<String>) -> Self {
        Self::text(Role::Developer, content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::text(Role::User, content)
    }
    pub fn tool(content: impl Into<String>) -> Self {
        Self::text(Role::Tool, content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::text(Role::Assistant, content)
    }
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> Self {
        self.tool_calls = calls;
        self
    }
    pub fn with_prefix(mut self, prefix: bool) -> Self {
        self.prefix = prefix;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    /// Siphon server effort-float mapping (`chat.rs:366,1837`):
    /// `<=0.0` off, `<=0.35` low, `<=0.95` high, `>0.95` max.
    pub fn from_effort(effort: f32) -> Option<Self> {
        if effort <= 0.0 {
            None
        } else if effort <= 0.35 {
            Some(ReasoningEffort::Low)
        } else if effort <= 0.95 {
            Some(ReasoningEffort::High)
        } else {
            Some(ReasoningEffort::Max)
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ending {
    Generate,
    Answer,
    Continue,
    Bare,
    Call(String),
    AnyCall,
}

#[derive(Debug, Clone)]
pub struct RenderRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Value>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub ending: Ending,
}

impl Default for RenderRequest {
    fn default() -> Self {
        RenderRequest {
            messages: Vec::new(),
            tools: Vec::new(),
            reasoning_effort: Some(ReasoningEffort::High),
            ending: Ending::Generate,
        }
    }
}

impl RenderRequest {
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        RenderRequest {
            messages,
            ..Default::default()
        }
    }
    pub fn with_tools(mut self, tools: Vec<Value>) -> Self {
        self.tools = tools;
        self
    }
    pub fn with_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.reasoning_effort = effort;
        self
    }
    pub fn with_ending(mut self, ending: Ending) -> Self {
        self.ending = ending;
        self
    }
}

#[derive(Debug)]
pub enum ChatError {
    Unsupported(String),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::Unsupported(m) => write!(f, "unsupported chat message: {m}"),
        }
    }
}

impl std::error::Error for ChatError {}

impl From<ChatError> for TokenizerError {
    fn from(e: ChatError) -> Self {
        TokenizerError::Invalid(e.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatRender {
    pub text: String,
    pub token_ids: Vec<u32>,
    /// Exact token offsets after the system/developer block and tooling block.
    pub prefix_breakpoints: Vec<usize>,
}

/// Canonical compact JSON with object keys sorted recursively (SPEC §4.2
/// `write_canonical_map`): no whitespace, standard JSON escapes, arrays in order.
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).expect("string serialization"));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(v, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).expect("key serialization"));
                out.push(':');
                write_canonical(&map[k], out);
            }
            out.push('}');
        }
    }
}

struct Builder<'a> {
    tok: &'a Tekken,
    text: String,
    token_ids: Vec<u32>,
}

impl<'a> Builder<'a> {
    fn new(tok: &'a Tekken) -> Self {
        Builder {
            tok,
            text: String::new(),
            token_ids: Vec::new(),
        }
    }
    fn special(&mut self, id: u32) {
        let s = self.tok.special_text(id).unwrap_or("");
        self.text.push_str(s);
        self.token_ids.push(id);
    }
    fn text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.text.push_str(s);
        self.tok.encode_ordinary_into(s, &mut self.token_ids);
    }
}

impl Tekken {
    /// Render the Mistral v15 / Siphon `render_mistral5` chat template to
    /// both decoded text and exact token IDs.
    pub fn render_mistral5(&self, req: &RenderRequest) -> Result<ChatRender> {
        let mut b = Builder::new(self);
        let mut prefix_breakpoints = Vec::new();
        b.special(BOS);

        // Merge all system/developer text in order with "\n\n".
        let mut system_parts: Vec<&str> = Vec::new();
        for msg in &req.messages {
            if matches!(msg.role, Role::System | Role::Developer) {
                if msg
                    .reasoning_content
                    .as_deref()
                    .map_or(false, |r| !r.is_empty())
                {
                    return Err(ChatError::Unsupported(
                        "thinking chunk in system message".into(),
                    )
                    .into());
                }
                if !msg.tool_calls.is_empty() {
                    return Err(ChatError::Unsupported(
                        "tool calls in system message".into(),
                    )
                    .into());
                }
                if let Some(c) = msg.content.as_deref() {
                    if !c.is_empty() {
                        system_parts.push(c);
                    }
                }
            }
        }
        if !system_parts.is_empty() {
            let merged = system_parts.join("\n\n");
            b.special(SYSTEM_PROMPT);
            b.text(&merged);
            b.special(END_SYSTEM_PROMPT);
            prefix_breakpoints.push(b.token_ids.len());
        }

        // Tools and model settings are emitted once, before the first
        // non-system message (or right after the system block if none).
        if !req.tools.is_empty() {
            let mut tools = req.tools.clone();
            for t in &mut tools {
                if let Some(obj) = t.as_object_mut() {
                    if let Some(func) = obj.get_mut("function").and_then(|f| f.as_object_mut()) {
                        if func.contains_key("strict") {
                            func.shift_remove("strict");
                        }
                    }
                }
            }
            let json = serde_json::to_string(&tools).expect("tool serialization");
            b.special(AVAILABLE_TOOLS);
            b.text(&json);
            b.special(END_AVAILABLE_TOOLS);
            prefix_breakpoints.push(b.token_ids.len());
        }
        if let Some(effort) = req.reasoning_effort {
            if !matches!(req.ending, Ending::Answer) {
                b.special(MODEL_SETTINGS);
                b.text(&format!("{{\"reasoning_effort\": \"{}\"}}", effort.as_str()));
                b.special(END_MODEL_SETTINGS);
            }
        }

        let non_system: Vec<&ChatMessage> = req
            .messages
            .iter()
            .filter(|m| !matches!(m.role, Role::System | Role::Developer))
            .collect();
        let last_idx = non_system.len().saturating_sub(1);
        for (idx, msg) in non_system.iter().enumerate() {
            let is_last = idx == last_idx;
            match msg.role {
                Role::User => {
                    if msg
                        .reasoning_content
                        .as_deref()
                        .map_or(false, |r| !r.is_empty())
                        || !msg.tool_calls.is_empty()
                    {
                        return Err(ChatError::Unsupported(
                            "reasoning/tool calls in user message".into(),
                        )
                        .into());
                    }
                    b.special(INST);
                    if let Some(c) = msg.content.as_deref() {
                        b.text(c);
                    }
                    b.special(END_INST);
                }
                Role::Tool => {
                    if msg
                        .reasoning_content
                        .as_deref()
                        .map_or(false, |r| !r.is_empty())
                        || !msg.tool_calls.is_empty()
                    {
                        return Err(ChatError::Unsupported(
                            "reasoning/tool calls in tool message".into(),
                        )
                        .into());
                    }
                    b.special(TOOL_RESULTS);
                    if let Some(c) = msg.content.as_deref() {
                        b.text(c);
                    }
                    b.special(END_TOOL_RESULTS);
                }
                Role::Assistant => {
                    if let Some(r) = msg.reasoning_content.as_deref() {
                        if !r.is_empty() {
                            b.special(THINK);
                            b.text(r);
                            b.special(END_THINK);
                        }
                    }
                    if let Some(c) = msg.content.as_deref() {
                        b.text(c);
                    }
                    for call in &msg.tool_calls {
                        b.special(TOOL_CALLS);
                        b.text(&call.name);
                        b.special(ARGS);
                        b.text(&canonical_json(&call.arguments));
                    }
                    let suppress_eos =
                        msg.prefix || (is_last && matches!(req.ending, Ending::Continue));
                    if !suppress_eos {
                        b.special(EOS);
                    }
                }
                Role::System | Role::Developer => unreachable!(),
            }
        }

        match &req.ending {
            Ending::Answer => {
                b.special(THINK);
                b.special(END_THINK);
            }
            Ending::Call(name) => {
                b.special(TOOL_CALLS);
                b.text(name);
                b.special(ARGS);
            }
            Ending::AnyCall => {
                b.special(TOOL_CALLS);
            }
            Ending::Generate | Ending::Continue | Ending::Bare => {}
        }

        let Builder { text, token_ids, .. } = b;
        Ok(ChatRender { text, token_ids, prefix_breakpoints })
    }

    /// Convenience alias returning only the rendered text.
    pub fn render_mistral5_text(&self, req: &RenderRequest) -> Result<String> {
        Ok(self.render_mistral5(req)?.text)
    }

    /// Convenience alias returning only token IDs.
    pub fn render_mistral5_tokens(&self, req: &RenderRequest) -> Result<Vec<u32>> {
        Ok(self.render_mistral5(req)?.token_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tok() -> Tekken {
        Tekken::load_default().expect("load real tekken.json")
    }

    #[test]
    fn canonical_json_sorts_recursively() {
        let v = json!({"z": 1, "a": {"y": [3, {"b": 2, "a": 1}], "x": "é\"\n"}, "m": null});
        assert_eq!(
            canonical_json(&v),
            r#"{"a":{"x":"é\"\n","y":[3,{"a":1,"b":2}]},"m":null,"z":1}"#
        );
    }

    #[test]
    fn effort_mapping_and_settings_render() {
        assert_eq!(ReasoningEffort::from_effort(0.0), None);
        assert_eq!(ReasoningEffort::from_effort(0.35), Some(ReasoningEffort::Low));
        assert_eq!(ReasoningEffort::from_effort(0.9), Some(ReasoningEffort::High));
        assert_eq!(ReasoningEffort::from_effort(0.95), Some(ReasoningEffort::High));
        assert_eq!(ReasoningEffort::from_effort(0.96), Some(ReasoningEffort::Max));
        let t = tok();
        for (eff, s) in [
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Max, "max"),
        ] {
            let req = RenderRequest::new(vec![ChatMessage::user("U")])
                .with_reasoning_effort(Some(eff));
            let r = t.render_mistral5(&req).unwrap();
            let settings = format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{s}\"}}[/MODEL_SETTINGS]");
            assert!(r.text.contains(&settings), "{}", r.text);
            // Token id at settings opener
            let pos = r.text.find("[MODEL_SETTINGS]").unwrap();
            assert!(r.token_ids.contains(&MODEL_SETTINGS));
            let _ = pos;
        }
        // Answer ending omits settings and appends [THINK][/THINK].
        let req = RenderRequest::new(vec![ChatMessage::user("U")]).with_ending(Ending::Answer);
        let r = t.render_mistral5(&req).unwrap();
        assert!(!r.text.contains("[MODEL_SETTINGS]"));
        assert_eq!(r.text, "<s>[INST]U[/INST][THINK][/THINK]");
        assert_eq!(
            r.token_ids,
            vec![1, 3, *t.encode_ordinary("U").first().unwrap(), 4, 34, 35]
        );
        // effort None emits no settings
        let req = RenderRequest::new(vec![ChatMessage::user("U")])
            .with_reasoning_effort(None);
        let r = t.render_mistral5(&req).unwrap();
        assert!(!r.text.contains("[MODEL_SETTINGS]"));
    }

    #[test]
    fn exact_chat_template_text_and_tokens() {
        let t = tok();
        let system_parts = "S1\n\nS2";
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "F1",
                "description": "démo",
                "parameters": {"type": "object", "properties": {}},
                "strict": true
            }
        })];
        let msgs = vec![
            ChatMessage::system("S1"),
            ChatMessage::developer(""),
            ChatMessage::developer("S2"),
            ChatMessage::user("U1"),
            ChatMessage::assistant("A1").with_tool_calls(vec![
                ToolCall::new("F1", json!({"b": 2, "a": [1, {"z": true, "y": "x"}]})),
                ToolCall::new("F2", json!({})),
            ]),
            ChatMessage::tool("R1"),
            ChatMessage::tool("R2"),
            ChatMessage::assistant("A2"),
            ChatMessage::user("U2"),
        ];
        let req = RenderRequest::new(msgs)
            .with_tools(tools)
            .with_reasoning_effort(Some(ReasoningEffort::High));
        let r = t.render_mistral5(&req).unwrap();

        let expected_tools = r#"[{"type":"function","function":{"name":"F1","description":"démo","parameters":{"type":"object","properties":{}}}}]"#;
        let expected = format!(
            "<s>[SYSTEM_PROMPT]{system_parts}[/SYSTEM_PROMPT][AVAILABLE_TOOLS]{expected_tools}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]U1[/INST]A1[TOOL_CALLS]F1[ARGS]{{\"a\":[1,{{\"y\":\"x\",\"z\":true}}],\"b\":2}}[TOOL_CALLS]F2[ARGS]{{}}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]A2</s>[INST]U2[/INST]"
        );
        assert_eq!(r.text, expected);
        assert!(!r.text.contains("strict"));

        // Structural token IDs at special markers.
        assert_eq!(r.token_ids[0], BOS);
        // Verify encode of rendered text matches IDs when tool json/content has
        // no special tokens.
        assert_eq!(t.encode(&r.text), r.token_ids);

        // Same structural IDs verified explicitly by locating markers.
        let expected_ids = {
            let mut ids = vec![BOS, SYSTEM_PROMPT];
            t.encode_ordinary_into(system_parts, &mut ids);
            ids.push(END_SYSTEM_PROMPT);
            ids.push(AVAILABLE_TOOLS);
            t.encode_ordinary_into(expected_tools, &mut ids);
            ids.push(END_AVAILABLE_TOOLS);
            ids.push(MODEL_SETTINGS);
            t.encode_ordinary_into("{\"reasoning_effort\": \"high\"}", &mut ids);
            ids.push(END_MODEL_SETTINGS);
            ids.push(INST);
            t.encode_ordinary_into("U1", &mut ids);
            ids.push(END_INST);
            t.encode_ordinary_into("A1", &mut ids);
            ids.push(TOOL_CALLS);
            t.encode_ordinary_into("F1", &mut ids);
            ids.push(ARGS);
            t.encode_ordinary_into("{\"a\":[1,{\"y\":\"x\",\"z\":true}],\"b\":2}", &mut ids);
            ids.push(TOOL_CALLS);
            t.encode_ordinary_into("F2", &mut ids);
            ids.push(ARGS);
            t.encode_ordinary_into("{}", &mut ids);
            ids.push(EOS);
            ids.push(TOOL_RESULTS);
            t.encode_ordinary_into("R1", &mut ids);
            ids.push(END_TOOL_RESULTS);
            ids.push(TOOL_RESULTS);
            t.encode_ordinary_into("R2", &mut ids);
            ids.push(END_TOOL_RESULTS);
            t.encode_ordinary_into("A2", &mut ids);
            ids.push(EOS);
            ids.push(INST);
            t.encode_ordinary_into("U2", &mut ids);
            ids.push(END_INST);
            ids
        };
        assert_eq!(r.token_ids, expected_ids);
    }

    #[test]
    fn assistant_reasoning_and_continue_ending() {
        let t = tok();
        let msgs = vec![
            ChatMessage::user("Q"),
            ChatMessage::assistant("").with_reasoning("step by step"),
        ];
        let req = RenderRequest::new(msgs)
            .with_reasoning_effort(None)
            .with_ending(Ending::Continue);
        let r = t.render_mistral5(&req).unwrap();
        assert_eq!(r.text, "<s>[INST]Q[/INST][THINK]step by step[/THINK]");
        assert_eq!(*r.token_ids.last().unwrap(), END_THINK);
        // Generate ending emits EOS after assistant message
        let req = RenderRequest::new(vec![
            ChatMessage::user("Q"),
            ChatMessage::assistant("").with_reasoning("r"),
        ])
        .with_reasoning_effort(None);
        let r = t.render_mistral5(&req).unwrap();
        assert_eq!(r.text, "<s>[INST]Q[/INST][THINK]r[/THINK]</s>");
        // Call endings
        let req = RenderRequest::new(vec![ChatMessage::user("Q")])
            .with_reasoning_effort(None)
            .with_ending(Ending::Call("F".into()));
        assert_eq!(t.render_mistral5(&req).unwrap().text, "<s>[INST]Q[/INST][TOOL_CALLS]F[ARGS]");
        let req = req.with_ending(Ending::AnyCall);
        assert_eq!(t.render_mistral5(&req).unwrap().text, "<s>[INST]Q[/INST][TOOL_CALLS]");
        let req = req.with_ending(Ending::Bare);
        assert_eq!(t.render_mistral5(&req).unwrap().text, "<s>[INST]Q[/INST]");
    }
}
