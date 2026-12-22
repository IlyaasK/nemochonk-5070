//! Coarse-grained [`ModelRunner`] boundary.
//!
//! Called once per request (never inside layer or token loops), matching
//! `ekzhang/resin`'s asymmetric Engine/Runner architecture so every model
//! family executes flat, monomorphized, zero-overhead kernels.

use crate::EResult;
use nemochonk_tokenizer::{ChatMessage, ReasoningEffort, Tokenizer};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenFinish {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct GenOptions {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub use_mtp: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Token offsets immediately following reusable chat-template sections.
    pub prefix_breakpoints: Vec<usize>,
}

impl Default for GenOptions {
    fn default() -> Self {
        GenOptions {
            max_tokens: 128,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            use_mtp: None,
            reasoning_effort: Some(ReasoningEffort::High),
            prefix_breakpoints: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedToken {
    pub id: u32,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct GenerationSummary {
    pub tokens: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub used_spec: bool,
    pub finish: GenFinish,
}

impl GenerationSummary {
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            self.prompt_tokens.saturating_sub(self.cached_tokens) as f64 / self.prefill_secs
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_secs > 0.0 {
            self.decode_tokens as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

/// Coarse-grained multi-model execution boundary.
pub trait ModelRunner: Send {
    fn model_id(&self) -> &str;
    fn max_context(&self) -> usize;
    fn tokenizer(&self) -> Arc<dyn Tokenizer>;

    fn generate_stream_summary(
        &mut self,
        prompt_ids: &[u32],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary>;

    fn chat_stream_summary(
        &mut self,
        messages: &[ChatMessage],
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&GeneratedToken) -> bool,
    ) -> EResult<GenerationSummary> {
        let mut req = nemochonk_tokenizer::RenderRequest::new(messages.to_vec());
        req.reasoning_effort = opts.reasoning_effort;
        let rendered = self.tokenizer().render_chat(&req)?;
        let mut opts = opts.clone();
        if opts.prefix_breakpoints.is_empty() {
            opts.prefix_breakpoints = rendered.prefix_breakpoints;
        }
        self.generate_stream_summary(&rendered.token_ids, &opts, on_token)
    }

    fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> EResult<usize>;
    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> EResult<Vec<f32>>;

    fn save_profile(&mut self) -> EResult<()> {
        Ok(())
    }

    fn suppress_profile_save(&mut self) {}
}
