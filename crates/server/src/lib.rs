//! OpenAI-compatible HTTP server for NemoChonk-Nano (Milestone 3, Track B).
//!
//! Pure Rust HTTP/1.1 implementation with strict single-request inference
//! serialization, live SSE streaming, and graceful shutdown/drain. The server
//! is decoupled from the GPU engine via [`InferenceBackend`].

mod api;
pub mod http;
mod server;
#[cfg(test)]
mod tests;

pub use nemochonk_tokenizer::{OutputParser, SpecialAction, Tekken as TekkenTokenizer, Tokenizer};
pub use server::{
    install_signal_handlers, serve, serve_audio, serve_audio_listener, serve_listener,
    shutdown_requested_by_signal, ServerHandle,
};

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

/// OpenAI/OpenRouter-style finish reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

/// Normalized `tool_choice` forwarded to the backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Function(String),
}

/// Decoupled generation request (already rendered/encoded by the HTTP layer).
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub model: String,
    /// Rendered Mistral v15 chat prompt text.
    pub prompt_text: String,
    /// Rendered prompt token IDs (same encoding the model consumes).
    pub prompt_tokens: Vec<u32>,
    pub prefix_breakpoints: Vec<usize>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub tool_choice: Option<ToolChoice>,
}

/// Token stream event emitted by the backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenEvent {
    /// Generated token ID.
    Token(u32),
}

impl TokenEvent {
    pub fn token_id(&self) -> u32 {
        match self {
            TokenEvent::Token(id) => *id,
        }
    }
}

/// Generation accounting + timing info returned by the backend.
#[derive(Debug, Clone, Default)]
pub struct GenerateUsage {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// Prefill wall time in seconds (0 = server measures total wall time fallback).
    pub prefill_secs: f64,
    /// Decode wall time in seconds (0 = server measures total wall time fallback).
    pub decode_secs: f64,
    /// Optional backend-reported finish reason (e.g. Length when stopped by budget).
    pub finish_reason: Option<FinishReason>,
}

/// Tokens/sec timing block returned in OpenAI responses.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    pub cached_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
}

/// Decoupled inference backend (no GPU dependency in this crate).
pub trait InferenceBackend {
    fn model_id(&self) -> &str;
    fn max_context(&self) -> usize;
    fn tokenizer(&self) -> &dyn Tokenizer;
    /// Generate from `req`, invoking `on_token` for each generated token.
    /// Returning `false` from `on_token` aborts/cancels generation cleanly
    /// (client disconnect, stop sequence, budget, or EOS).
    fn generate(
        &self,
        req: GenerateRequest,
        on_token: &mut dyn FnMut(TokenEvent) -> bool,
    ) -> Result<GenerateUsage, String>;
}

#[derive(Debug, Clone)]
pub struct TranscriptionToken {
    pub id: u32,
    pub text: String,
    pub frame: u32,
    pub duration_frames: u32,
    pub timestamp_s: f32,
}

#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub text: String,
    pub tokens: Vec<TranscriptionToken>,
    pub audio_duration_s: f32,
    pub total_ms: f64,
    pub realtime_factor: f64,
}

/// Decoupled ASR transcription backend for `POST /v1/audio/transcriptions`.
pub trait AudioTranscriptionBackend {
    fn model_id(&self) -> &str;
    fn transcribe_wav_bytes(&self, wav_bytes: &[u8]) -> Result<TranscriptionResult, String>;
}

pub(crate) enum AppBackend {
    Llm(Arc<dyn InferenceBackend + Send + Sync>),
    Audio(Arc<dyn AudioTranscriptionBackend + Send + Sync>),
}

pub(crate) struct AppState {
    pub backend: AppBackend,
    /// Strict single-request serialization lock around generation/transcription.
    pub inference_lock: Mutex<()>,
    pub next_seq: AtomicU64,
}

impl AppState {
    pub(crate) fn new(backend: Arc<dyn InferenceBackend + Send + Sync>) -> Self {
        AppState {
            backend: AppBackend::Llm(backend),
            inference_lock: Mutex::new(()),
            next_seq: AtomicU64::new(1),
        }
    }

    pub(crate) fn new_audio(backend: Arc<dyn AudioTranscriptionBackend + Send + Sync>) -> Self {
        AppState {
            backend: AppBackend::Audio(backend),
            inference_lock: Mutex::new(()),
            next_seq: AtomicU64::new(1),
        }
    }

    pub(crate) fn llm(&self) -> Option<&Arc<dyn InferenceBackend + Send + Sync>> {
        match &self.backend {
            AppBackend::Llm(b) => Some(b),
            AppBackend::Audio(_) => None,
        }
    }
}
