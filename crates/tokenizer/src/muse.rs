//! Muse-Glimmer-1.5 chat template renderer and streaming output parser.
//!
//! Matches `meta-models/Muse-Glimmer-1.5-30B-NVFP4/chat_template.jinja` and
//! vLLM / `capy-flash` recipient channels (`to=self` reasoning, `to=user`
//! content, `to=<tool>` + `<atem:function_calls>` tool calls).

use crate::chat::{ChatRender, Ending, ReasoningEffort, RenderRequest, Role};
use crate::hf_bpe::HfBpe;
use crate::parser::{AssistantEvent, AssistantParseError, ParsedAssistant, ParsedToolCall};
use crate::traits::{OutputParser, Tokenizer};
use crate::Result;
use serde_json::{Map, Value};

pub mod muse_token_ids {
    pub const BOS: u32 = 200_000;
    pub const END_OF_TEXT: u32 = 200_001;
    pub const EOM: u32 = 200_007;
    pub const EOT: u32 = 200_008;
    pub const PAD: u32 = 200_018;
    pub const START: u32 = 200_022;
    pub const MESSAGE: u32 = 200_023;
    pub const DFLASH2_MASK: u32 = 201_818;
}

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn render_atem(name: &str, args: &Value) -> String {
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    if let Some(obj) = args.as_object() {
        for (k, v) in obj {
            out.push_str("<atem:parameter name=\"");
            out.push_str(&esc_attr(k));
            out.push_str("\">");
            match v {
                Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(s) => out.push_str(&esc(s)),
                Value::Number(n) => out.push_str(&n.to_string()),
                Value::Array(_) | Value::Object(_) => {
                    out.push_str(&esc(&serde_json::to_string(v).unwrap_or_default()));
                }
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn render_tool_defs(tools: &[Value]) -> String {
    let mut out = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
         ...\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
         Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n\
         // Tool metadata\n\
         {\"name\": \"\", \"description\": \"\"}\n\
         // Function schemas",
    );
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        let desc = f.get("description").and_then(Value::as_str).unwrap_or("");
        let params = f.get("parameters").cloned().unwrap_or_else(|| {
            serde_json::json!({"type": "object", "properties": {}, "additionalProperties": false})
        });
        let p_str = match params {
            Value::Object(mut map) => {
                if map.is_empty() {
                    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                        .to_string()
                } else {
                    map.entry("additionalProperties")
                        .or_insert(Value::Bool(false));
                    serde_json::to_string(&Value::Object(map)).unwrap_or_default()
                }
            }
            other => serde_json::to_string(&other).unwrap_or_default(),
        };
        let n_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into());
        let d_json = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".into());
        out.push_str(&format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            esc(&n_json),
            esc(&d_json),
            esc(&p_str)
        ));
    }
    out.push_str(
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
         (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
         to=example_tool_name_1.example_function_name_1\n\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
         <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         to=example_tool_name_2.example_function_name_2\n\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
         <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
         <atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         Tool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
    out
}

fn render_valid_recipients(tools: &[Value]) -> String {
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if !tools.is_empty() {
        let first = tools[0]
            .get("function")
            .unwrap_or(&tools[0])
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("tool");
        recipients.push(format!("\"[func_name] (e.g., {})\"", esc_header(first)));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: ",
    );
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

pub fn render_muse_glimmer(tok: &HfBpe, req: &RenderRequest) -> Result<ChatRender> {
    let mut text = String::from("<|begin_of_text|>");
    let mut rest = req.messages.as_slice();
    let mut instructions: Option<String> = None;
    if let Some(first) = rest.first() {
        if matches!(first.role, Role::System | Role::Developer) {
            if let Some(c) = &first.content {
                instructions = Some(
                    esc(c)
                        .replace("Reasoning effort", "Reasoning strength")
                        .replace("Reasoning Effort", "Reasoning Strength")
                        .replace("reasoning effort", "reasoning strength")
                        .replace("REASONING EFFORT", "REASONING STRENGTH"),
                );
            }
            rest = &rest[1..];
        }
    }

    let mut sys_parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(inst) = &instructions {
        if !inst.is_empty() {
            sys_parts.push(inst.clone());
        }
    }
    if !req.tools.is_empty() {
        sys_parts.push(render_tool_defs(&req.tools));
    }
    let has_strength = instructions
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_strength {
        let strength = match req.reasoning_effort {
            None => 8,
            Some(ReasoningEffort::Low) => 8,
            Some(ReasoningEffort::High) => 256,
            Some(ReasoningEffort::Max) => 512,
        };
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    sys_parts.push(render_valid_recipients(&req.tools));

    text.push_str("<|start|>system<|message|>");
    text.push_str(&sys_parts.join("\n\n"));
    text.push_str("<|eot|>");

    let breakpoints = vec![tok.encode(&text).len()];

    let mut pending_tool_names: std::collections::VecDeque<String> =
        std::collections::VecDeque::new();
    let mut last_tool_name = String::from("tool");
    for (idx, msg) in rest.iter().enumerate() {
        let same_next = rest
            .get(idx + 1)
            .is_some_and(|next| next.role == msg.role);
        let end_tok = if same_next { "<|eom|>" } else { "<|eot|>" };
        match msg.role {
            Role::System | Role::Developer => {
                let role_s = if msg.role == Role::System {
                    "system"
                } else {
                    "developer"
                };
                text.push_str("<|start|>");
                text.push_str(role_s);
                text.push_str("<|message|>");
                if let Some(c) = &msg.content {
                    text.push_str(&esc(c));
                }
                text.push_str("<|eot|>");
            }
            Role::User => {
                text.push_str("<|start|>user<|message|>");
                if let Some(c) = &msg.content {
                    text.push_str(&esc(c));
                }
                text.push_str("<|eot|>");
            }
            Role::Tool => {
                let tname = pending_tool_names
                    .pop_front()
                    .unwrap_or_else(|| last_tool_name.clone());
                text.push_str("<|start|>tool ");
                text.push_str(&esc_header(&tname));
                text.push_str("<|message|><tool_output name=\"");
                text.push_str(&esc_attr(&tname));
                text.push_str("\">\n");
                if let Some(c) = &msg.content {
                    text.push_str(&esc(c));
                }
                text.push_str("\n</tool_output><|eot|>");
            }
            Role::Assistant => {
                if let Some(r) = &msg.reasoning_content {
                    if !r.is_empty() {
                        text.push_str("<|start|>assistant to=self<|message|>");
                        text.push_str(&esc(r));
                        text.push_str("<|eom|>");
                    }
                }
                let body = msg.content.as_deref().map(esc).unwrap_or_default();
                if !msg.tool_calls.is_empty() {
                    if !body.is_empty() {
                        text.push_str("<|start|>assistant to=commentary<|message|>");
                        text.push_str(&body);
                        text.push_str("<|eom|>");
                    }
                    pending_tool_names.clear();
                    let n = msg.tool_calls.len();
                    for (j, tc) in msg.tool_calls.iter().enumerate() {
                        pending_tool_names.push_back(tc.name.clone());
                        last_tool_name = tc.name.clone();
                        text.push_str("<|start|>assistant to=");
                        text.push_str(&esc_header(&tc.name));
                        text.push_str("<|message|>");
                        text.push_str(&render_atem(&tc.name, &tc.arguments));
                        text.push_str(if j + 1 == n { end_tok } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || msg.reasoning_content.is_none() {
                    text.push_str("<|start|>assistant to=user<|message|>");
                    text.push_str(&body);
                    text.push_str("<|eot|>");
                }
            }
        }
    }

    match &req.ending {
        Ending::Generate => text.push_str("<|start|>assistant"),
        Ending::Answer => text.push_str("<|start|>assistant to=user<|message|>"),
        Ending::Continue | Ending::Bare => {}
        Ending::Call(name) => {
            text.push_str("<|start|>assistant to=");
            text.push_str(&esc_header(name));
            text.push_str("<|message|>");
        }
        Ending::AnyCall => text.push_str("<|start|>assistant"),
    }

    let token_ids = tok.encode(&text);
    Ok(ChatRender {
        text,
        token_ids,
        prefix_breakpoints: breakpoints,
    })
}

/// Streaming parser for Muse-Glimmer-1.5 recipient channels (`to=self`, `to=user`,
/// `to=<tool>` with `<atem:function_calls>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Header,
    SelfReasoning,
    UserContent,
    ToolBody,
}

pub struct MuseOutputParser {
    channel: Channel,
    pending: String,
    tool_buf: String,
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
}

impl Default for MuseOutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MuseOutputParser {
    pub fn new() -> Self {
        MuseOutputParser {
            channel: Channel::Header,
            pending: String::new(),
            tool_buf: String::new(),
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
        }
    }

    fn flush_tool_buf(&mut self, events: &mut Vec<AssistantEvent>) {
        if self.tool_buf.is_empty() {
            return;
        }
        let raw = std::mem::take(&mut self.tool_buf);
        // Extract `<atem:invoke name="...">...<atem:parameter name="...">val</atem:parameter>...</atem:invoke>`
        let mut cursor = raw.as_str();
        while let Some(inv_start) = cursor.find("<atem:invoke") {
            cursor = &cursor[inv_start..];
            let Some(name_start) = cursor.find("name=\"") else {
                break;
            };
            let after_name = &cursor[name_start + 6..];
            let Some(name_end) = after_name.find('"') else {
                break;
            };
            let fn_name = after_name[..name_end].to_string();
            let Some(body_start) = after_name[name_end..].find('>') else {
                break;
            };
            let body_rest = &after_name[name_end + body_start + 1..];
            let (body, next_cursor) = match body_rest.find("</atem:invoke>") {
                Some(end) => (&body_rest[..end], &body_rest[end + "</atem:invoke>".len()..]),
                None => (body_rest, ""),
            };
            let mut args = Map::new();
            let mut pcur = body;
            while let Some(ps) = pcur.find("<atem:parameter") {
                pcur = &pcur[ps..];
                let Some(pns) = pcur.find("name=\"") else {
                    break;
                };
                let after_pn = &pcur[pns + 6..];
                let Some(pne) = after_pn.find('"') else {
                    break;
                };
                let pname = after_pn[..pne].to_string();
                let Some(pvs) = after_pn[pne..].find('>') else {
                    break;
                };
                let val_rest = &after_pn[pne + pvs + 1..];
                let Some(pve) = val_rest.find("</atem:parameter>") else {
                    break;
                };
                let raw_val = &val_rest[..pve];
                let parsed_val = serde_json::from_str::<Value>(raw_val)
                    .unwrap_or_else(|_| Value::String(raw_val.to_string()));
                args.insert(pname, parsed_val);
                pcur = &val_rest[pve + "</atem:parameter>".len()..];
            }
            let index = self.tool_calls.len();
            let args_val = Value::Object(args);
            let args_str = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".into());
            self.tool_calls.push(ParsedToolCall {
                name: fn_name.clone(),
                arguments: args_val,
            });
            events.push(AssistantEvent::ToolCallStart {
                index,
                name: fn_name,
            });
            events.push(AssistantEvent::ToolCallArgsDelta {
                index,
                delta: args_str,
            });
            events.push(AssistantEvent::ToolCallEnd { index });
            cursor = next_cursor;
        }
    }

    fn process(&mut self, events: &mut Vec<AssistantEvent>, at_finish: bool) {
        const M_MSG: &str = "<|message|>";
        const M_EOM: &str = "<|eom|>";
        const M_START: &str = "<|start|>";
        loop {
            match self.channel {
                Channel::Header => {
                    if let Some(pos) = self.pending.find(M_MSG) {
                        let header: String = self.pending.drain(..pos).collect();
                        self.pending.drain(..M_MSG.len());
                        let rcpt = header
                            .split("to=")
                            .nth(1)
                            .map(|s| s.trim())
                            .unwrap_or("user");
                        self.channel = match rcpt {
                            "self" => Channel::SelfReasoning,
                            "" | "user" | "commentary" => Channel::UserContent,
                            _ => Channel::ToolBody,
                        };
                        continue;
                    }
                    if at_finish {
                        let rest = std::mem::take(&mut self.pending);
                        if !rest.is_empty() && !rest.trim_start().starts_with("to=") && !rest.trim_start().starts_with("<|start|>") {
                            self.content.push_str(&rest);
                            events.push(AssistantEvent::ContentDelta(rest));
                        }
                        return;
                    }
                    // If raw text arrived without any header framing and exceeds header length, fall back to UserContent.
                    if self.pending.len() > 64 && !self.pending.contains("to=") && !self.pending.contains(M_START) {
                        let text = std::mem::take(&mut self.pending);
                        self.content.push_str(&text);
                        events.push(AssistantEvent::ContentDelta(text));
                        self.channel = Channel::UserContent;
                    }
                    return;
                }
                Channel::SelfReasoning | Channel::UserContent | Channel::ToolBody => {
                    if let Some(pos) = self.pending.find(M_EOM) {
                        let body: String = self.pending.drain(..pos).collect();
                        self.pending.drain(..M_EOM.len());
                        self.emit_body(&body, events);
                        if self.channel == Channel::ToolBody {
                            self.flush_tool_buf(events);
                        }
                        self.channel = Channel::Header;
                        continue;
                    }
                    if at_finish {
                        let body = std::mem::take(&mut self.pending);
                        self.emit_body(&body, events);
                        if self.channel == Channel::ToolBody {
                            self.flush_tool_buf(events);
                        }
                        return;
                    }
                    let mb = M_EOM.as_bytes();
                    let pb = self.pending.as_bytes();
                    let max = mb.len().saturating_sub(1).min(pb.len());
                    let mut hold = 0usize;
                    for l in (1..=max).rev() {
                        if pb[pb.len() - l..] == mb[..l] {
                            hold = l;
                            break;
                        }
                    }
                    let safe = self.pending.len() - hold;
                    if safe > 0 {
                        let chunk: String = self.pending.drain(..safe).collect();
                        self.emit_body(&chunk, events);
                    }
                    return;
                }
            }
        }
    }

    fn emit_body(&mut self, text: &str, events: &mut Vec<AssistantEvent>) {
        if text.is_empty() {
            return;
        }
        match self.channel {
            Channel::SelfReasoning => {
                self.reasoning.push_str(text);
                events.push(AssistantEvent::ReasoningDelta(text.to_string()));
            }
            Channel::UserContent => {
                self.content.push_str(text);
                events.push(AssistantEvent::ContentDelta(text.to_string()));
            }
            Channel::ToolBody => {
                self.tool_buf.push_str(text);
            }
            Channel::Header => {}
        }
    }
}

impl OutputParser for MuseOutputParser {
    fn push_str(
        &mut self,
        chunk: &str,
    ) -> std::result::Result<Vec<AssistantEvent>, AssistantParseError> {
        self.pending.push_str(chunk);
        let mut events = Vec::new();
        self.process(&mut events, false);
        Ok(events)
    }

    fn finish(mut self: Box<Self>) -> std::result::Result<ParsedAssistant, AssistantParseError> {
        let mut events = Vec::new();
        self.process(&mut events, true);
        Ok(ParsedAssistant {
            reasoning_content: self.reasoning,
            content: self.content,
            tool_calls: self.tool_calls,
        })
    }
}
