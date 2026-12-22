//! Pure Rust Tekken v15 BPE tokenizer + Mistral v15 chat renderer/parser.
//!
//! Token ID mapping (SPEC §4): special tokens use ranks `0..1000`; BPE vocab
//! entry at rank `r` maps to `ID = r + 1000` (covering `1000..262144`).
//! Decode omits control special tokens when `skip_control = true` while
//! preserving `[THINK]` (34) and `[/THINK]` (35).

mod chat;
pub mod hf_bpe;
pub mod muse;
mod parser;
mod traits;

pub use hf_bpe::{HfBpe, HfChatDialect, SplitFlavor, ThinkTagParser};
pub use muse::{muse_token_ids, MuseOutputParser};
pub use traits::{OutputParser, SpecialAction, Tokenizer};

pub mod token_ids {
    pub const UNK: u32 = 0;
    pub const BOS: u32 = 1;
    pub const EOS: u32 = 2;
    pub const INST: u32 = 3;
    pub const END_INST: u32 = 4;
    pub const AVAILABLE_TOOLS: u32 = 5;
    pub const END_AVAILABLE_TOOLS: u32 = 6;
    pub const TOOL_RESULTS: u32 = 7;
    pub const END_TOOL_RESULTS: u32 = 8;
    pub const TOOL_CALLS: u32 = 9;
    pub const IMG: u32 = 10;
    pub const PAD: u32 = 11;
    pub const IMG_BREAK: u32 = 12;
    pub const IMG_END: u32 = 13;
    pub const PREFIX: u32 = 14;
    pub const MIDDLE: u32 = 15;
    pub const SUFFIX: u32 = 16;
    pub const SYSTEM_PROMPT: u32 = 17;
    pub const END_SYSTEM_PROMPT: u32 = 18;
    pub const TOOL_CONTENT: u32 = 19;
    pub const AUDIO: u32 = 24;
    pub const BEGIN_AUDIO: u32 = 25;
    pub const ARGS: u32 = 32;
    pub const CALL_ID: u32 = 33;
    pub const THINK: u32 = 34;
    pub const END_THINK: u32 = 35;
    pub const MODEL_SETTINGS: u32 = 36;
    pub const END_MODEL_SETTINGS: u32 = 37;
}

pub use chat::{
    canonical_json, ChatError, ChatMessage, ChatRender, Ending, ReasoningEffort, RenderRequest,
    Role, ToolCall,
};
pub use parser::{
    parse_assistant, AssistantEvent, AssistantParseError, AssistantParser, ParsedAssistant,
    ParsedToolCall,
};

use regex::Regex;
use serde::Deserialize;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

pub const DEFAULT_TEKKEN_PATH: &str = "tekken.json";

pub const TEKKEN_VERSION: &str = "v15";
pub const TEKKEN_NUM_SPECIAL_TOKENS: usize = 1000;
pub const TEKKEN_NUM_BPE_TOKENS: usize = 261_144;
pub const TEKKEN_VOCAB_SIZE: usize = 262_144;

/// Exact split pattern from `tekken.json` / SPEC §4.
pub const TEKKEN_SPLIT_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Same pattern without lookaround, used by the `regex` crate. The digit
/// lookahead is reproduced by splitting maximal `\p{N}+` runs into groups from
/// the right (1..3 digits) and the `\s+(?!\S)` branch by splitting a
/// non-newline whitespace run not at end-of-text into `n-1` + `1`.
const RUST_SPLIT_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+";

static SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(RUST_SPLIT_PATTERN).expect("valid tekken split regex"));

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Invalid(String),
    UnknownTokenId(u32),
    Parse(AssistantParseError),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Io(e) => write!(f, "I/O error: {e}"),
            TokenizerError::Json(e) => write!(f, "JSON error: {e}"),
            TokenizerError::Invalid(m) => write!(f, "invalid tekken data: {m}"),
            TokenizerError::UnknownTokenId(id) => write!(f, "unknown token id {id}"),
            TokenizerError::Parse(e) => write!(f, "assistant parse error: {e}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        TokenizerError::Io(e)
    }
}
impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        TokenizerError::Json(e)
    }
}
impl From<AssistantParseError> for TokenizerError {
    fn from(e: AssistantParseError) -> Self {
        TokenizerError::Parse(e)
    }
}

pub type Result<T, E = TokenizerError> = std::result::Result<T, E>;

#[derive(Debug, Clone, Deserialize)]
struct TekkenConfigJson {
    pattern: String,
    num_vocab_tokens: usize,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    version: String,
}

#[derive(Debug, Clone, Deserialize)]
struct VocabEntryJson {
    rank: u32,
    token_bytes: String,
}

#[derive(Debug, Clone, Deserialize)]
struct SpecialEntryJson {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct TekkenFileJson {
    config: TekkenConfigJson,
    vocab: Vec<VocabEntryJson>,
    special_tokens: Vec<SpecialEntryJson>,
}

#[derive(Debug, Clone)]
pub struct SpecialToken {
    pub id: u32,
    pub text: String,
    pub is_control: bool,
}

/// Flat, allocation-free-on-lookup byte-slice -> BPE rank table.
pub(crate) struct VocabIndex {
    flat: Vec<u8>,
    /// `(offset, len)` into `flat`, indexed by BPE rank.
    spans: Vec<(u32, u32)>,
    /// Open-addressed table storing `rank + 1`; 0 = empty.
    table: Vec<u32>,
    mask: usize,
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ (bytes.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ v).wrapping_mul(0x100000001b3);
        h ^= h >> 29;
    }
    for &b in chunks.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h ^= h >> 32;
    h = h.wrapping_mul(0xd6e8feb86659fd93);
    h ^ (h >> 32)
}

impl VocabIndex {
    pub(crate) fn new(entries: &[Vec<u8>]) -> Result<Self> {
        let total: usize = entries.iter().map(|e| e.len()).sum();
        let mut flat = Vec::with_capacity(total);
        let mut spans = Vec::with_capacity(entries.len());
        let mut cap = 1usize;
        while cap < entries.len().saturating_mul(4) {
            cap <<= 1;
        }
        let mut table = vec![0u32; cap];
        let mask = cap - 1;
        for (rank, bytes) in entries.iter().enumerate() {
            let off = flat.len() as u32;
            let len = bytes.len() as u32;
            flat.extend_from_slice(bytes);
            spans.push((off, len));
            let mut slot = (hash_bytes(bytes) as usize) & mask;
            let stored = rank as u32 + 1;
            loop {
                let cur = table[slot];
                if cur == 0 {
                    table[slot] = stored;
                    break;
                }
                let prev = (cur - 1) as usize;
                let (po, pl) = spans[prev];
                if &flat[po as usize..(po + pl) as usize] == bytes.as_slice() {
                    return Err(TokenizerError::Invalid(format!(
                        "duplicate vocab bytes at ranks {prev} and {rank}"
                    )));
                }
                slot = (slot + 1) & mask;
            }
        }
        Ok(VocabIndex {
            flat,
            spans,
            table,
            mask,
        })
    }

    #[inline]
    pub(crate) fn lookup(&self, bytes: &[u8]) -> Option<u32> {
        let mut slot = (hash_bytes(bytes) as usize) & self.mask;
        loop {
            let cur = self.table[slot];
            if cur == 0 {
                return None;
            }
            let rank = (cur - 1) as usize;
            let (off, len) = self.spans[rank];
            if len as usize == bytes.len()
                && &self.flat[off as usize..(off + len) as usize] == bytes
            {
                return Some(rank as u32);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    fn bytes(&self, rank: u32) -> &[u8] {
        let (off, len) = self.spans[rank as usize];
        &self.flat[off as usize..(off + len) as usize]
    }
}

/// Tekken v15 tokenizer.
pub struct Tekken {
    specials: Vec<SpecialToken>,
    special_by_first: Vec<Vec<u32>>,
    vocab: VocabIndex,
    byte_ranks: [u32; 256],
    /// Number of special tokens (1000); BPE rank `r` has ID `r + special_offset`.
    special_offset: u32,
}

impl fmt::Debug for Tekken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tekken")
            .field("specials", &self.specials.len())
            .field("vocab", &self.vocab.spans.len())
            .field("special_offset", &self.special_offset)
            .finish()
    }
}

impl Tekken {
    /// Load `tekken.json` from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Load from `NEMOCHONK_TEKKEN_PATH`, `$NEMOCHONK_MODEL_DIR/tekken.json`,
    /// or `DEFAULT_TEKKEN_PATH`.
    pub fn load_default() -> Result<Self> {
        if let Ok(path) = std::env::var("NEMOCHONK_TEKKEN_PATH") {
            return Self::from_file(path);
        }
        if let Ok(dir) = std::env::var("NEMOCHONK_MODEL_DIR") {
            let candidate = std::path::PathBuf::from(dir).join(DEFAULT_TEKKEN_PATH);
            if candidate.exists() {
                return Self::from_file(candidate);
            }
        }
        Self::from_file(DEFAULT_TEKKEN_PATH)
    }

    /// Test helper: checks `NEMOCHONK_TEKKEN_PATH`, `$NEMOCHONK_MODEL_DIR/tekken.json`,
    /// `$HOME/models/nemochonk-nano-siphon-5090-8d90b7b0/tekken.json`, then `DEFAULT_TEKKEN_PATH`.
    pub fn load_test_default() -> Result<Self> {
        if let Ok(t) = Self::load_default() {
            return Ok(t);
        }
        if let Ok(home) = std::env::var("HOME") {
            let local = std::path::PathBuf::from(home)
                .join("models")
                .join("nemochonk-nano-siphon-5090-8d90b7b0")
                .join(DEFAULT_TEKKEN_PATH);
            if local.exists() {
                return Self::from_file(local);
            }
        }
        Self::from_file(DEFAULT_TEKKEN_PATH)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let file: TekkenFileJson = serde_json::from_str(text)?;
        let cfg = &file.config;
        if cfg.version != TEKKEN_VERSION {
            return Err(TokenizerError::Invalid(format!(
                "unsupported tekken version {:?}",
                cfg.version
            )));
        }
        if cfg.pattern != TEKKEN_SPLIT_PATTERN {
            return Err(TokenizerError::Invalid(
                "tekken split pattern differs from SPEC §4".into(),
            ));
        }
        if cfg.num_vocab_tokens != TEKKEN_VOCAB_SIZE
            || cfg.default_vocab_size != TEKKEN_VOCAB_SIZE
            || cfg.default_num_special_tokens != TEKKEN_NUM_SPECIAL_TOKENS
        {
            return Err(TokenizerError::Invalid(format!(
                "unexpected tekken sizes: num_vocab_tokens={} default_vocab_size={} default_num_special_tokens={}",
                cfg.num_vocab_tokens, cfg.default_vocab_size, cfg.default_num_special_tokens
            )));
        }
        if file.special_tokens.len() != TEKKEN_NUM_SPECIAL_TOKENS {
            return Err(TokenizerError::Invalid(format!(
                "expected {} special tokens, got {}",
                TEKKEN_NUM_SPECIAL_TOKENS,
                file.special_tokens.len()
            )));
        }
        if file.vocab.len() != TEKKEN_NUM_BPE_TOKENS {
            return Err(TokenizerError::Invalid(format!(
                "expected {} BPE vocab entries, got {}",
                TEKKEN_NUM_BPE_TOKENS,
                file.vocab.len()
            )));
        }

        let mut specials = Vec::with_capacity(file.special_tokens.len());
        for (i, sp) in file.special_tokens.iter().enumerate() {
            if sp.rank as usize != i {
                return Err(TokenizerError::Invalid(format!(
                    "special token rank {} not in order (expected {i})",
                    sp.rank
                )));
            }
            validate_special(i as u32, &sp.token_str, sp.is_control)?;
            specials.push(SpecialToken {
                id: i as u32,
                text: sp.token_str.clone(),
                is_control: sp.is_control,
            });
        }

        let mut special_by_first: Vec<Vec<u32>> = vec![Vec::new(); 256];
        for sp in &specials {
            let first = sp.text.as_bytes()[0] as usize;
            special_by_first[first].push(sp.id);
        }
        for list in &mut special_by_first {
            list.sort_by(|a, b| {
                let la = specials[*a as usize].text.len();
                let lb = specials[*b as usize].text.len();
                lb.cmp(&la).then(a.cmp(b))
            });
        }

        let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(file.vocab.len());
        for (i, entry) in file.vocab.iter().enumerate() {
            if entry.rank as usize != i {
                return Err(TokenizerError::Invalid(format!(
                    "vocab rank {} not in order (expected {i})",
                    entry.rank
                )));
            }
            let bytes = base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                &entry.token_bytes,
            )
            .map_err(|e| {
                TokenizerError::Invalid(format!("vocab rank {i}: bad base64: {e}"))
            })?;
            decoded.push(bytes);
        }
        let vocab = VocabIndex::new(&decoded)?;

        let mut byte_ranks = [0u32; 256];
        for (b, slot) in byte_ranks.iter_mut().enumerate() {
            let r = vocab.lookup(&[b as u8]).ok_or_else(|| {
                TokenizerError::Invalid(format!("missing single-byte token 0x{b:02x}"))
            })?;
            *slot = r;
        }

        Ok(Tekken {
            specials,
            special_by_first,
            vocab,
            byte_ranks,
            special_offset: TEKKEN_NUM_SPECIAL_TOKENS as u32,
        })
    }

    pub fn num_special_tokens(&self) -> usize {
        self.specials.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.specials.len() + self.vocab.spans.len()
    }

    pub fn special_token(&self, id: u32) -> Option<&SpecialToken> {
        self.specials.get(id as usize)
    }

    pub fn special_text(&self, id: u32) -> Option<&str> {
        self.specials.get(id as usize).map(|s| s.text.as_str())
    }

    /// Decoded raw bytes for a token id (either special token UTF-8 text or BPE bytes).
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        if (id as usize) < self.specials.len() {
            Ok(self.specials[id as usize].text.as_bytes())
        } else {
            let rank = id - self.special_offset;
            if (rank as usize) >= self.vocab.spans.len() {
                return Err(TokenizerError::UnknownTokenId(id));
            }
            Ok(self.vocab.bytes(rank))
        }
    }

    /// Encode text, recognizing embedded special-token strings as single IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched: Option<(u32, usize)> = None;
            for &id in &self.special_by_first[bytes[i] as usize] {
                let s = self.specials[id as usize].text.as_bytes();
                if bytes[i..].starts_with(s) {
                    matched = Some((id, s.len()));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                if seg_start < i {
                    self.encode_ordinary_into(&text[seg_start..i], &mut out);
                }
                out.push(id);
                i += len;
                seg_start = i;
            } else {
                let ch = text[i..].chars().next().expect("char boundary");
                i += ch.len_utf8();
            }
        }
        if seg_start < bytes.len() {
            self.encode_ordinary_into(&text[seg_start..], &mut out);
        }
        out
    }

    /// Encode text with pure BPE (special-token strings are tokenized as ordinary text).
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_ordinary_into(text, &mut out);
        out
    }

    pub fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        for piece in split_pieces(text) {
            self.encode_piece_into(piece, out);
        }
    }

    fn encode_piece_into(&self, piece: &str, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        let len = bytes.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            out.push(self.byte_ranks[bytes[0] as usize] + self.special_offset);
            return;
        }

        #[derive(Clone, Copy)]
        struct Node {
            start: u32,
            end: u32,
            prev: i32,
            next: i32,
            rank: u32,
            alive: bool,
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(len);
        for (i, &b) in bytes.iter().enumerate() {
            nodes.push(Node {
                start: i as u32,
                end: i as u32 + 1,
                prev: i as i32 - 1,
                next: if i + 1 < len { i as i32 + 1 } else { -1 },
                rank: self.byte_ranks[b as usize],
                alive: true,
            });
        }
        // (rank, left node index), min-heap via Reverse.
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, u32)>> =
            std::collections::BinaryHeap::new();
        for i in 0..len - 1 {
            if let Some(rank) = self.vocab.lookup(&bytes[i..i + 2]) {
                heap.push(std::cmp::Reverse((rank, i as u32)));
            }
        }
        while let Some(std::cmp::Reverse((rank, left))) = heap.pop() {
            let li = left as usize;
            if !nodes[li].alive {
                continue;
            }
            let ri = nodes[li].next;
            if ri < 0 {
                continue;
            }
            let ri = ri as usize;
            if !nodes[ri].alive {
                continue;
            }
            let span = (nodes[li].start as usize, nodes[ri].end as usize);
            let Some(cur_rank) = self.vocab.lookup(&bytes[span.0..span.1]) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            nodes[li].end = nodes[ri].end;
            nodes[li].rank = cur_rank;
            nodes[ri].alive = false;
            let after = nodes[ri].next;
            nodes[li].next = after;
            if after >= 0 {
                nodes[after as usize].prev = li as i32;
            }
            if nodes[li].prev >= 0 {
                let pi = nodes[li].prev as usize;
                if let Some(r) = self
                    .vocab
                    .lookup(&bytes[nodes[pi].start as usize..nodes[li].end as usize])
                {
                    heap.push(std::cmp::Reverse((r, pi as u32)));
                }
            }
            if after >= 0 {
                let ai = after as usize;
                if let Some(r) = self
                    .vocab
                    .lookup(&bytes[nodes[li].start as usize..nodes[ai].end as usize])
                {
                    heap.push(std::cmp::Reverse((r, li as u32)));
                }
            }
        }
        let mut i = 0usize;
        while i < len {
            let node = nodes[i];
            out.push(node.rank + self.special_offset);
            let next = node.next;
            i = next as usize;
        }
    }

    /// Decode token IDs into a string. With `skip_control = true`, control
    /// special tokens are omitted while `[THINK]` / `[/THINK]` are preserved.
    pub fn decode(&self, ids: &[u32], skip_control: bool) -> Result<String> {
        let mut dec = StreamDecoder::new(self, skip_control);
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push(id)?);
        }
        out.push_str(&dec.finish());
        Ok(out)
    }

    /// Parse non-streaming assistant output text (special markers as strings).
    pub fn parse_assistant(&self, text: &str) -> Result<ParsedAssistant> {
        parse_assistant(text).map_err(TokenizerError::Parse)
    }

    /// Parse assistant output token IDs directly into structured fields.
    pub fn parse_assistant_tokens(&self, ids: &[u32]) -> Result<ParsedAssistant> {
        let mut parser = AssistantParser::new();
        let mut pending_utf8: Vec<u8> = Vec::new();
        for &id in ids {
            if (id as usize) < self.specials.len() {
                let sp = &self.specials[id as usize];
                let marker = match id {
                    token_ids::THINK => Some("[THINK]"),
                    token_ids::END_THINK => Some("[/THINK]"),
                    token_ids::TOOL_CALLS => Some("[TOOL_CALLS]"),
                    token_ids::ARGS => Some("[ARGS]"),
                    token_ids::EOS => Some("</s>"),
                    _ => None,
                };
                if let Some(marker) = marker {
                    if !pending_utf8.is_empty() {
                        let flushed = flush_pending_lossy(&mut pending_utf8);
                        if !flushed.is_empty() {
                            let _ = parser.push_str(&flushed)?;
                        }
                    }
                    parser.push_str(marker)?;
                } else {
                    // Skip other special tokens (control or placeholders) in assistant output.
                    let _ = sp;
                }
            } else {
                let rank = id - self.special_offset;
                let bytes = if (rank as usize) < self.vocab.spans.len() {
                    self.vocab.bytes(rank)
                } else {
                    return Err(TokenizerError::UnknownTokenId(id));
                };
                pending_utf8.extend_from_slice(bytes);
                let mut chunk = String::new();
                append_valid_utf8(&mut pending_utf8, &mut chunk);
                if !chunk.is_empty() {
                    parser.push_str(&chunk)?;
                }
            }
        }
        if !pending_utf8.is_empty() {
            let flushed = flush_pending_lossy(&mut pending_utf8);
            if !flushed.is_empty() {
                parser.push_str(&flushed)?;
            }
        }
        parser.finish().map_err(TokenizerError::Parse)
    }
}

fn validate_special(id: u32, text: &str, is_control: bool) -> Result<()> {
    const NAMED: &[(u32, &str, bool)] = &[
        (0, "<unk>", true),
        (1, "<s>", true),
        (2, "</s>", true),
        (3, "[INST]", true),
        (4, "[/INST]", true),
        (5, "[AVAILABLE_TOOLS]", true),
        (6, "[/AVAILABLE_TOOLS]", true),
        (7, "[TOOL_RESULTS]", true),
        (8, "[/TOOL_RESULTS]", true),
        (9, "[TOOL_CALLS]", true),
        (10, "[IMG]", true),
        (11, "<pad>", true),
        (12, "[IMG_BREAK]", true),
        (13, "[IMG_END]", true),
        (14, "[PREFIX]", true),
        (15, "[MIDDLE]", true),
        (16, "[SUFFIX]", true),
        (17, "[SYSTEM_PROMPT]", true),
        (18, "[/SYSTEM_PROMPT]", true),
        (19, "[TOOL_CONTENT]", true),
        (24, "[AUDIO]", true),
        (25, "[BEGIN_AUDIO]", true),
        (32, "[ARGS]", true),
        (33, "[CALL_ID]", true),
        (34, "[THINK]", false),
        (35, "[/THINK]", false),
        (36, "[MODEL_SETTINGS]", true),
        (37, "[/MODEL_SETTINGS]", true),
    ];
    if let Some(&(_, expected, expected_control)) = NAMED.iter().find(|(i, _, _)| *i == id) {
        if text != expected || is_control != expected_control {
            return Err(TokenizerError::Invalid(format!(
                "special token {id}: got {:?} (control={is_control}), expected {:?} (control={expected_control})",
                text, expected
            )));
        }
        return Ok(());
    }
    let placeholder = format!("<SPECIAL_{id}>");
    if text != placeholder || !is_control {
        return Err(TokenizerError::Invalid(format!(
            "special token {id}: got {:?} (control={is_control}), expected placeholder {placeholder:?} control=true",
            text
        )));
    }
    Ok(())
}

/// Split text with the exact Tekken v15 regex semantics.
pub fn split_pieces(text: &str) -> Vec<&str> {
    let raw: Vec<(usize, usize, &str)> = SPLIT_RE
        .find_iter(text)
        .map(|m| (m.start(), m.end(), m.as_str()))
        .collect();
    let mut out: Vec<&str> = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let (mstart, mend, piece) = raw[i];
        if piece.is_empty() {
            i += 1;
            continue;
        }
        // Maximal numeric run: regroup from the right into chunks of 3.
        if piece.chars().all(|c| c.is_numeric()) {
            let boundaries: Vec<usize> = piece
                .char_indices()
                .map(|(p, _)| p)
                .chain(std::iter::once(piece.len()))
                .collect();
            let n = boundaries.len() - 1;
            let mut pos = 0usize;
            while pos < n {
                let remaining = n - pos;
                let take = if remaining.is_multiple_of(3) { 3 } else { remaining % 3 };
                out.push(&piece[boundaries[pos]..boundaries[pos + take]]);
                pos += take;
            }
            i += 1;
            continue;
        }
        // `\s+(?!\S)` semantics for a pure (no newline) whitespace run of
        // >= 2 chars not at end of text: the full regex consumes n-1 chars and
        // re-matches the final whitespace char, where word/punct alternatives
        // can absorb it as their optional leading char.
        let is_pure_ws = piece.chars().all(|c| c.is_whitespace())
            && !piece.contains('\r')
            && !piece.contains('\n');
        if is_pure_ws && mend < text.len() && piece.chars().count() >= 2 {
            let last_start = piece.char_indices().last().unwrap().0;
            out.push(&text[mstart..mstart + last_start]);
            let last_ws_pos = mstart + last_start;
            if i + 1 < raw.len() {
                let (nstart, nend, npiece) = raw[i + 1];
                debug_assert_eq!(nstart, mend);
                let next_first = npiece.chars().next().unwrap();
                if !next_first.is_numeric() && !next_first.is_whitespace() {
                    // The trailing whitespace char joins the next word/punct match.
                    out.push(&text[last_ws_pos..nend]);
                    i += 2;
                    continue;
                }
            }
            out.push(&text[last_ws_pos..mend]);
            i += 1;
            continue;
        }
        out.push(piece);
        i += 1;
    }
    out
}

pub(crate) fn append_valid_utf8(pending: &mut Vec<u8>, out: &mut String) {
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
                    // SAFETY: `valid_up_to` guarantees valid UTF-8.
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

pub(crate) fn flush_pending_lossy(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    append_valid_utf8(pending, &mut out);
    if !pending.is_empty() {
        out.push('\u{FFFD}');
        pending.clear();
    }
    out
}

/// Streaming UTF-8 decoder that handles multi-byte sequences split across token boundaries.
pub struct StreamDecoder<'a> {
    tokenizer: &'a Tekken,
    pending: Vec<u8>,
    skip_control: bool,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tokenizer: &'a Tekken, skip_control: bool) -> Self {
        StreamDecoder {
            tokenizer,
            pending: Vec::new(),
            skip_control,
        }
    }

    pub fn push(&mut self, id: u32) -> Result<String> {
        if (id as usize) < self.tokenizer.specials.len() {
            let sp = &self.tokenizer.specials[id as usize];
            if sp.is_control && self.skip_control {
                return Ok(String::new());
            }
            let mut out = flush_pending_lossy(&mut self.pending);
            out.push_str(&sp.text);
            return Ok(out);
        }
        let rank = id - self.tokenizer.special_offset;
        if (rank as usize) >= self.tokenizer.vocab.spans.len() {
            return Err(TokenizerError::UnknownTokenId(id));
        }
        let bytes = self.tokenizer.vocab.bytes(rank);
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        append_valid_utf8(&mut self.pending, &mut out);
        Ok(out)
    }

    pub fn feed(&mut self, ids: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            out.push_str(&self.push(id)?);
        }
        Ok(out)
    }

    /// Flush any incomplete trailing UTF-8 sequence with U+FFFD.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            flush_pending_lossy(&mut self.pending)
        }
    }

    /// Raw byte ranks for constructing arbitrary token splits (e.g. tests).
    pub fn single_byte_token_ids(&self) -> [u32; 256] {
        let mut ids = [0u32; 256];
        for (b, slot) in ids.iter_mut().enumerate() {
            *slot = self.tokenizer.byte_ranks[b] + self.tokenizer.special_offset;
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tekken {
        Tekken::load_test_default().expect("load real tekken.json")
    }

    #[test]
    fn loads_real_tekken_v15() {
        let t = tok();
        assert_eq!(t.num_special_tokens(), 1000);
        assert_eq!(t.vocab_size(), 262_144);
        assert_eq!(t.special_text(1), Some("<s>"));
        assert_eq!(t.special_text(34), Some("[THINK]"));
        assert!(!t.special_token(34).unwrap().is_control);
        assert!(t.special_token(3).unwrap().is_control);
        assert_eq!(t.token_bytes(1000).unwrap(), b"\x00");
        // hello -> rank 34909 -> id 35909
        assert_eq!(t.encode("hello"), vec![35_909]);
        assert_eq!(t.encode(" world"), vec![7_451]);
        assert_eq!(t.encode("hello world"), vec![35_909, 7_451]);
        assert_eq!(t.encode("->"), vec![2_000]);
        assert_eq!(t.encode("123"), vec![9_768]);
    }

    #[test]
    fn split_semantics_match_lookaround_pattern() {
        assert_eq!(split_pieces("1234567"), vec!["1", "234", "567"]);
        assert_eq!(split_pieces("1234"), vec!["1", "234"]);
        assert_eq!(split_pieces("12345"), vec!["12", "345"]);
        assert_eq!(split_pieces("12"), vec!["12"]);
        assert_eq!(split_pieces("   abc"), vec!["  ", " abc"]);
        assert_eq!(split_pieces("a  b"), vec!["a", " ", " b"]);
        assert_eq!(split_pieces("a\n\n  b"), vec!["a", "\n\n", " ", " b"]);
        assert_eq!(split_pieces("a   "), vec!["a", "   "]);
        assert_eq!(
            split_pieces("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
        assert_eq!(split_pieces("a\t\tb"), vec!["a", "\t", "\tb"]);
        assert_eq!(split_pieces("a \n b"), vec!["a", " \n", " b"]);
        assert_eq!(split_pieces("  123"), vec![" ", " ", "123"]);
        let three = format!("{}123", " ".repeat(3));
        assert_eq!(split_pieces(&three), vec!["  ", " ", "123"]);
    }

    #[test]
    fn roundtrip_encode_decode_ascii_unicode_code_json() {
        let t = tok();
        let samples = [
            "Hello, world!",
            "héllo 世界 👋🏽 — naïve café",
            "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
            r#"{"key": [1, 2, 3], "nested": {"a": true, "b": null}}"#,
            "\t\t  multiple   spaces\nand\nnewlines  \n",
            "numbers 1234567890123 and 42 and 1000",
            "emoji 😀🚀👨‍👩‍👧‍👦 mixed with ascii",
        ];
        for s in samples {
            let ids = t.encode_ordinary(s);
            assert_eq!(t.decode(&ids, true).unwrap(), s, "roundtrip {s:?}");
            assert_eq!(t.decode(&ids, false).unwrap(), s, "roundtrip {s:?}");
            let ids2 = t.encode(s);
            assert_eq!(ids2, ids, "encode vs encode_ordinary {s:?}");
        }
    }

    #[test]
    fn special_tokens_encode_decode_and_control_skip() {
        let t = tok();
        let text = "<s>[INST]hi[THINK]x[/THINK][/INST]</s>";
        let ids = t.encode(text);
        assert_eq!(ids[0], 1);
        assert!(ids.contains(&3));
        assert!(ids.contains(&34));
        assert!(ids.contains(&35));
        assert!(ids.contains(&4));
        assert_eq!(*ids.last().unwrap(), 2);
        // decode without skipping controls preserves everything
        assert_eq!(t.decode(&ids, false).unwrap(), text);
        // decode skipping controls omits [INST]/<s>/</s> but keeps [THINK] pair
        let skipped = t.decode(&ids, true).unwrap();
        assert_eq!(skipped, "hi[THINK]x[/THINK]");
        // encode ordinary treats special marker strings as ordinary text
        let ordinary = t.encode_ordinary("[INST]");
        assert!(!ordinary.contains(&3));
        assert_eq!(t.decode(&ordinary, true).unwrap(), "[INST]");
    }

    #[test]
    fn streaming_decoder_handles_split_multibyte_utf8() {
        let t = tok();
        // Byte-by-byte token ids split the 4-byte emoji across token boundaries.
        let dec = StreamDecoder::new(&t, true);
        let byte_ids = dec.single_byte_token_ids();
        let emoji = "😀";
        let bytes = emoji.as_bytes();
        assert_eq!(bytes.len(), 4);
        let ids: Vec<u32> = bytes.iter().map(|&b| byte_ids[b as usize]).collect();
        let mut stream = StreamDecoder::new(&t, true);
        assert_eq!(stream.push(ids[0]).unwrap(), "");
        assert_eq!(stream.push(ids[1]).unwrap(), "");
        assert_eq!(stream.push(ids[2]).unwrap(), "");
        assert_eq!(stream.push(ids[3]).unwrap(), "😀");
        assert_eq!(stream.finish(), "");
        // Partial sequence followed by finish yields replacement char once.
        let mut partial = StreamDecoder::new(&t, true);
        assert_eq!(partial.push(ids[0]).unwrap(), "");
        assert_eq!(partial.finish(), "\u{FFFD}");
    }

    #[test]
    fn streaming_decoder_matches_full_decode_on_all_samples() {
        let t = tok();
        let text = "héllo 世界 👋🏽 def f(x):\n  return x*2  # comment\n{\"a\":1}";
        let ids = t.encode_ordinary(text);
        let mut stream = StreamDecoder::new(&t, true);
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&stream.push(id).unwrap());
        }
        out.push_str(&stream.finish());
        assert_eq!(out, text);
        // Feeding chunks of 1 byte forces partial UTF-8 across every boundary.
        let mut out2 = String::new();
        let mut stream2 = StreamDecoder::new(&t, true);
        for &id in &ids {
            for &b in t.token_bytes(id).unwrap() {
                let bid = stream2.single_byte_token_ids()[b as usize];
                out2.push_str(&stream2.push(bid).unwrap());
            }
        }
        out2.push_str(&stream2.finish());
        assert_eq!(out2, text);
    }

    #[test]
    fn parse_assistant_tokens_handles_special_markers_and_split_utf8() {
        let t = tok();
        let text = "[THINK]plan[/THINK]Hi[TOOL_CALLS]fn[ARGS]{\"a\":1}</s>";
        let ids = t.encode(text);
        let parsed = t.parse_assistant_tokens(&ids).unwrap();
        assert_eq!(parsed.reasoning_content, "plan");
        assert_eq!(parsed.content, "Hi");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "fn");
        assert_eq!(parsed.tool_calls[0].arguments, serde_json::json!({"a": 1}));

        // Multibyte UTF-8 split byte-by-byte across token boundaries in both
        // reasoning and content, framed by raw special-token IDs.
        let dec = StreamDecoder::new(&t, true);
        let byte_ids = dec.single_byte_token_ids();
        let mut raw: Vec<u32> = vec![token_ids::THINK];
        raw.extend("😀 世界".as_bytes().iter().map(|&b| byte_ids[b as usize]));
        raw.push(token_ids::END_THINK);
        raw.extend("héllo 👋".as_bytes().iter().map(|&b| byte_ids[b as usize]));
        raw.push(token_ids::EOS);
        let parsed = t.parse_assistant_tokens(&raw).unwrap();
        assert_eq!(parsed.reasoning_content, "😀 世界");
        assert_eq!(parsed.content, "héllo 👋");
        assert!(parsed.tool_calls.is_empty());
    }
}
