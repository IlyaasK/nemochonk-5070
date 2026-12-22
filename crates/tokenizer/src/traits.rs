//! Model-agnostic tokenizer, chat-rendering, and streaming output-parser traits.
//!
//! Inspired by `ekzhang/resin`'s `resin-recipe` boundary: the HTTP server and
//! runtime engine interact exclusively with [`Tokenizer`] and [`OutputParser`],
//! allowing Tekken v15 (NemoChonk-Nano), HuggingFace o200k BPE (Muse-Glimmer-1.5),
//! Qwen4, Inkling-2-Mini, and Nemotron-3.5 to share the exact same OpenAI and
//! Anthropic endpoints without any hardcoded token IDs in the server crate.

use crate::chat::{ChatRender, RenderRequest};
use crate::parser::{AssistantEvent, AssistantParseError, AssistantParser, ParsedAssistant};
use crate::{token_ids, Result, Tekken};

/// How the streaming assistant pipeline should classify a generated token ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialAction {
    /// End-of-generation stop token (e.g. `</s>`, `<|eot|>`, `<|end_of_text|>`, `<|im_end|>`).
    Eos,
    /// Structured marker token delivered to [`OutputParser::push_marker`].
    Marker(&'static str),
    /// Non-text control token silently suppressed in assistant output.
    SkipControl,
    /// Ordinary vocab token decoded via [`Tokenizer::token_bytes`].
    Text,
}

/// Streaming parser that splits decoded assistant text into reasoning, content,
/// and structured tool calls.
pub trait OutputParser: Send {
    fn push_str(
        &mut self,
        chunk: &str,
    ) -> std::result::Result<Vec<AssistantEvent>, AssistantParseError>;

    /// Whether a special marker token emitted by [`Tokenizer::special_action`]
    /// should be flushed and delivered to [`Self::push_marker`].
    fn accepts_marker(&self, _marker: &str) -> bool {
        true
    }

    /// Feed a special marker token into the parser.
    fn push_marker(
        &mut self,
        marker: &str,
    ) -> std::result::Result<Vec<AssistantEvent>, AssistantParseError> {
        self.push_str(marker)
    }

    fn finish(self: Box<Self>) -> std::result::Result<ParsedAssistant, AssistantParseError>;
}

/// Model-agnostic tokenizer + chat template + output parser factory.
pub trait Tokenizer: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn eos_token_ids(&self) -> &[u32];
    fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids().contains(&id)
    }
    fn encode(&self, text: &str) -> Vec<u32>;
    fn encode_ordinary(&self, text: &str) -> Vec<u32>;
    fn token_bytes(&self, id: u32) -> Result<&[u8]>;
    fn decode(&self, ids: &[u32], skip_control: bool) -> Result<String>;
    fn render_chat(&self, req: &RenderRequest) -> Result<ChatRender>;
    fn new_output_parser(&self) -> Box<dyn OutputParser>;
    fn special_action(&self, id: u32) -> SpecialAction;
}

impl OutputParser for AssistantParser {
    fn push_str(
        &mut self,
        chunk: &str,
    ) -> std::result::Result<Vec<AssistantEvent>, AssistantParseError> {
        AssistantParser::push_str(self, chunk)
    }

    fn finish(self: Box<Self>) -> std::result::Result<ParsedAssistant, AssistantParseError> {
        (*self).finish()
    }
}

/// Tekken v15 streaming parser with duplicate/unmatched special-marker guards
/// so malformed `[THINK]`/`[/THINK]`/`[ARGS]` tokens never leak into text.
struct TekkenStreamParser {
    inner: AssistantParser,
    think_open: bool,
    in_tool_name: bool,
}

impl TekkenStreamParser {
    fn new() -> Self {
        TekkenStreamParser {
            inner: AssistantParser::new(),
            think_open: false,
            in_tool_name: false,
        }
    }
}

impl OutputParser for TekkenStreamParser {
    fn push_str(
        &mut self,
        chunk: &str,
    ) -> std::result::Result<Vec<AssistantEvent>, AssistantParseError> {
        self.inner.push_str(chunk)
    }

    fn accepts_marker(&self, marker: &str) -> bool {
        match marker {
            "[THINK]" => !self.think_open,
            "[/THINK]" => self.think_open,
            "[TOOL_CALLS]" => true,
            "[ARGS]" => self.in_tool_name,
            _ => true,
        }
    }

    fn push_marker(
        &mut self,
        marker: &str,
    ) -> std::result::Result<Vec<AssistantEvent>, AssistantParseError> {
        match marker {
            "[THINK]" => {
                if self.think_open {
                    return Ok(Vec::new());
                }
                self.think_open = true;
            }
            "[/THINK]" => {
                if !self.think_open {
                    return Ok(Vec::new());
                }
                self.think_open = false;
            }
            "[TOOL_CALLS]" => {
                self.think_open = false;
                self.in_tool_name = true;
            }
            "[ARGS]" => {
                if !self.in_tool_name {
                    return Ok(Vec::new());
                }
                self.in_tool_name = false;
            }
            _ => {}
        }
        self.inner.push_str(marker)
    }

    fn finish(self: Box<Self>) -> std::result::Result<ParsedAssistant, AssistantParseError> {
        self.inner.finish()
    }
}

const TEKKEN_EOS_IDS: [u32; 1] = [token_ids::EOS];

impl Tokenizer for Tekken {
    fn vocab_size(&self) -> usize {
        Tekken::vocab_size(self)
    }

    fn eos_token_ids(&self) -> &[u32] {
        &TEKKEN_EOS_IDS
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        Tekken::encode(self, text)
    }

    fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        Tekken::encode_ordinary(self, text)
    }

    fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        Tekken::token_bytes(self, id)
    }

    fn decode(&self, ids: &[u32], skip_control: bool) -> Result<String> {
        Tekken::decode(self, ids, skip_control)
    }

    fn render_chat(&self, req: &RenderRequest) -> Result<ChatRender> {
        Tekken::render_mistral5(self, req)
    }

    fn new_output_parser(&self) -> Box<dyn OutputParser> {
        Box::new(TekkenStreamParser::new())
    }

    fn special_action(&self, id: u32) -> SpecialAction {
        if id == token_ids::EOS {
            return SpecialAction::Eos;
        }
        if (id as usize) < self.num_special_tokens() {
            match id {
                token_ids::THINK => SpecialAction::Marker("[THINK]"),
                token_ids::END_THINK => SpecialAction::Marker("[/THINK]"),
                token_ids::TOOL_CALLS => SpecialAction::Marker("[TOOL_CALLS]"),
                token_ids::ARGS => SpecialAction::Marker("[ARGS]"),
                _ => SpecialAction::SkipControl,
            }
        } else {
            SpecialAction::Text
        }
    }
}
