//! GGUF-backed Qwen3.8 Byte-Level BPE tokenizer + ChatML/Think renderer.
//!
//! Constructs a pure-Rust [`HfBpe`] directly from the GGUF file's embedded
//! `tokenizer.ggml.{tokens,merges,token_type,eos_token_id}` metadata, so zero
//! external `tokenizer.json` file or Python runtime is needed.

use crate::gguf::GgufFile;
use nemochonk_tokenizer::{
    ChatRender, HfBpe, HfChatDialect, OutputParser, ReasoningEffort, RenderRequest, Result, Role,
    SpecialAction, ThinkTagParser, Tokenizer, TokenizerError,
};
use serde_json::{json, Map, Value};
use std::sync::Arc;

/// Qwen3.8 / Ternary-Bonsai tokenizer constructed from embedded GGUF metadata.
#[derive(Debug)]
pub struct BonsaiTokenizer {
    inner: HfBpe,
    eos_ids: Vec<u32>,
    im_start_id: Option<u32>,
    im_end_id: Option<u32>,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
}

impl BonsaiTokenizer {
    /// Build a [`BonsaiTokenizer`] directly from a loaded [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf.meta_str_array("tokenizer.ggml.tokens").ok_or_else(|| {
            TokenizerError::Invalid("GGUF missing tokenizer.ggml.tokens".into())
        })?;
        let merges = gguf
            .meta_str_array("tokenizer.ggml.merges")
            .unwrap_or_default();
        let token_types = gguf
            .meta_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_default();

        let mut vocab_map = Map::with_capacity(tokens.len());
        let mut added_tokens = Vec::new();
        for (idx, &tok_str) in tokens.iter().enumerate() {
            let id = idx as u32;
            vocab_map.insert(tok_str.to_string(), Value::from(id));
            // GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
            let ttype = token_types.get(idx).copied().unwrap_or(1);
            if ttype == 3 || ttype == 4 {
                added_tokens.push(json!({
                    "id": id,
                    "content": tok_str,
                    "special": ttype == 3,
                }));
            }
        }

        let mut eos_ids = Vec::new();
        if let Some(eos) = gguf.meta_u32("tokenizer.ggml.eos_token_id") {
            eos_ids.push(eos);
        }
        // Always treat `<|im_end|>` and `<|endoftext|>` as EOS if present.
        for special_eos in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|&s| s == special_eos) {
                let id = id as u32;
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }
        if eos_ids.is_empty() {
            eos_ids.push(0);
        }

        let merges_json: Vec<Value> = merges.into_iter().map(Value::from).collect();
        let synth_json = json!({
            "added_tokens": added_tokens,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": "|\\p{N}|" }
                    }
                ]
            },
            "model": {
                "ignore_merges": false,
                "vocab": Value::Object(vocab_map),
                "merges": merges_json
            }
        });
        let inner = HfBpe::from_json_str(
            &synth_json.to_string(),
            HfChatDialect::ChatMlThink,
            eos_ids.clone(),
        )?;

        let im_start_id = inner.token_id_by_str("<|im_start|>");
        let im_end_id = inner.token_id_by_str("<|im_end|>");
        let think_open_id = inner.token_id_by_str("<think>");
        let think_close_id = inner.token_id_by_str("</think>");

        Ok(BonsaiTokenizer {
            inner,
            eos_ids,
            im_start_id,
            im_end_id,
            think_open_id,
            think_close_id,
        })
    }

    pub fn into_arc(self) -> Arc<dyn Tokenizer> {
        Arc::new(self)
    }

    pub fn im_start_id(&self) -> Option<u32> {
        self.im_start_id
    }

    pub fn im_end_id(&self) -> Option<u32> {
        self.im_end_id
    }

    pub fn think_open_id(&self) -> Option<u32> {
        self.think_open_id
    }

    pub fn think_close_id(&self) -> Option<u32> {
        self.think_close_id
    }
}

impl Tokenizer for BonsaiTokenizer {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.inner.encode_ordinary(text)
    }

    fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.inner.token_bytes(id)
    }

    fn decode(&self, ids: &[u32], skip_control: bool) -> Result<String> {
        self.inner.decode(ids, skip_control)
    }

    fn render_chat(&self, req: &RenderRequest) -> Result<ChatRender> {
        // Qwen3.8 ChatML template with `<think>` block support and optional tools.
        let mut text = String::new();
        let mut has_system = false;
        let mut prefix_breakpoints = Vec::new();

        for msg in &req.messages {
            if matches!(msg.role, Role::System | Role::Developer) {
                has_system = true;
                break;
            }
        }

        if has_system || !req.tools.is_empty() {
            text.push_str("<|im_start|>system\n");
            let mut first = true;
            for msg in &req.messages {
                if matches!(msg.role, Role::System | Role::Developer) {
                    if let Some(c) = msg.content.as_deref() {
                        if !c.is_empty() {
                            if !first {
                                text.push_str("\n\n");
                            }
                            text.push_str(c);
                            first = false;
                        }
                    }
                }
            }
            if !req.tools.is_empty() {
                if !first {
                    text.push_str("\n\n");
                }
                text.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n<tools>\n");
                for tool in &req.tools {
                    text.push_str(&serde_json::to_string(tool).unwrap_or_default());
                    text.push('\n');
                }
                text.push_str("</tools>");
            }
            text.push_str("<|im_end|>\n");
            prefix_breakpoints.push(self.inner.encode(&text).len());
        }

        for msg in &req.messages {
            if matches!(msg.role, Role::System | Role::Developer) {
                continue;
            }
            let role = match msg.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "user",
                Role::System | Role::Developer => unreachable!(),
            };
            text.push_str("<|im_start|>");
            text.push_str(role);
            text.push('\n');
            if msg.role == Role::Tool {
                text.push_str("<tool_response>\n");
                if let Some(c) = msg.content.as_deref() {
                    text.push_str(c);
                }
                text.push_str("\n</tool_response>");
            } else {
                if let Some(r) = msg.reasoning_content.as_deref() {
                    if !r.is_empty() {
                        text.push_str("<think>\n");
                        text.push_str(r);
                        text.push_str("\n</think>\n\n");
                    }
                }
                if let Some(c) = msg.content.as_deref() {
                    text.push_str(c);
                }
            }
            text.push_str("<|im_end|>\n");
        }

        // Open assistant generation turn. When reasoning is disabled (None),
        // pre-close an empty `<think>\n\n</think>\n\n` block per Qwen3 convention.
        text.push_str("<|im_start|>assistant\n");
        match req.reasoning_effort {
            None => text.push_str("<think>\n\n</think>\n\n"),
            Some(ReasoningEffort::Low)
            | Some(ReasoningEffort::High)
            | Some(ReasoningEffort::Max) => text.push_str("<think>\n"),
        }

        let token_ids = self.inner.encode(&text);
        Ok(ChatRender {
            text,
            token_ids,
            prefix_breakpoints,
        })
    }

    fn new_output_parser(&self) -> Box<dyn OutputParser> {
        Box::new(ThinkTagParser::new(true))
    }

    fn special_action(&self, id: u32) -> SpecialAction {
        if self.eos_ids.contains(&id) {
            return SpecialAction::Eos;
        }
        if Some(id) == self.think_open_id {
            return SpecialAction::Marker("<think>");
        }
        if Some(id) == self.think_close_id {
            return SpecialAction::Marker("</think>");
        }
        self.inner.special_action(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BonsaiConfig;
    use nemochonk_tokenizer::ChatMessage;
    use std::path::Path;

    #[test]
    fn loads_real_gguf_tokenizer_and_roundtrips_chat() {
        let dir = Path::new("/home/ilyaas/models/Ternary-Bonsai-2.5-27B-GGUF");
        let Ok(path) = BonsaiConfig::resolve_gguf_path(dir) else {
            return;
        };
        let gguf = GgufFile::open(&path).unwrap();
        let tok = BonsaiTokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tok.vocab_size(), 248_320);
        assert!(tok.is_eos(248_046));
        assert_eq!(tok.im_end_id(), Some(248_046));

        let sample = "What is 17 * 29? Answer: 493.";
        let ids = tok.encode(sample);
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids, false).unwrap();
        assert_eq!(decoded, sample);

        let req = RenderRequest::new(vec![
            ChatMessage::system("You are a helpful assistant"),
            ChatMessage::user("Hi"),
        ]);
        let rendered = tok.render_chat(&req).unwrap();
        assert!(rendered.text.contains("<|im_start|>system\nYou are a helpful assistant<|im_end|>"));
        assert!(rendered.text.ends_with("<|im_start|>assistant\n<think>\n"));
        assert!(!rendered.token_ids.is_empty());
    }
}
