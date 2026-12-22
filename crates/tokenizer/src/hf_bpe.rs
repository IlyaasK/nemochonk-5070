//! Pure-Rust HuggingFace `tokenizer.json` Byte-Level BPE tokenizer.
//!
//! Supports `Muse-Glimmer-1.5` (o200k), `Inkling-2-Mini` (o200k), `Qwen4-35B-A3B`,
//! and `Nemotron-3.5-Super-VL` with zero Python/C++ dependencies and fast
//! open-addressed vocab + merge lookup tables.

use crate::chat::{ChatRender, RenderRequest};
use crate::muse::{render_muse_glimmer, MuseOutputParser};
use crate::parser::{AssistantEvent, AssistantParseError, ParsedAssistant};
use crate::traits::{OutputParser, SpecialAction, Tokenizer};
use crate::{append_valid_utf8, flush_pending_lossy, Result, TokenizerError, VocabIndex};
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

/// Pre-tokenizer regex flavor detected from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitFlavor {
    /// OpenAI o200k (Muse-Glimmer-1.5, Inkling-2-Mini).
    O200k,
    /// Qwen2/3/4 pre-tokenizer regex.
    Qwen,
    /// Nemotron / Llama-3 / GPT-4 cl100k style.
    Cl100k,
}

/// Chat template + output parser dialect bound to an [`HfBpe`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfChatDialect {
    MuseGlimmer,
    ChatMlThink,
    Inkling2,
    Nemotron,
}

// Lookahead-free regexes; `\s+(?!\S)` is handled identically in `split_hf_pieces`.
const O200K_RUST_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|",
    r"\s*[\r\n]+|",
    r"\s+"
);

const QWEN_RUST_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|",
    r"\p{N}|",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r"\s+"
);

const CL100K_RUST_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
    r"[^\r\n\p{L}\p{N}]?\p{L}+|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r"\s+"
);

static O200K_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(O200K_RUST_PATTERN).expect("valid o200k regex"));
static QWEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(QWEN_RUST_PATTERN).expect("valid qwen regex"));
static CL100K_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(CL100K_RUST_PATTERN).expect("valid cl100k regex"));

/// GPT-2 byte-to-unicode mapping (inverse table: unicode codepoint <= 512 -> original byte).
static GPT2_CHAR_TO_BYTE: LazyLock<[u16; 512]> = LazyLock::new(|| {
    let mut rev = [u16::MAX; 512];
    let mut used = [false; 256];
    for b in (33u16..=126).chain(161..=172).chain(174..=255) {
        used[b as usize] = true;
        rev[b as usize] = b;
    }
    let mut n = 0usize;
    for (b, &is_direct) in used.iter().enumerate() {
        if !is_direct {
            rev[256 + n] = b as u16;
            n += 1;
        }
    }
    rev
});

fn decode_gpt2_token_bytes(s: &str) -> Vec<u8> {
    let rev = &*GPT2_CHAR_TO_BYTE;
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as usize;
        if cp < rev.len() && rev[cp] != u16::MAX {
            out.push(rev[cp] as u8);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

/// Flat open-addressed merge pair table: `(left_id, right_id) -> (merge_rank, merged_id)`.
struct MergeTable {
    keys: Vec<u64>,
    vals: Vec<(u32, u32)>,
    mask: usize,
}

impl MergeTable {
    fn new(entries: &[(u32, u32, u32, u32)]) -> Self {
        let mut cap = 16usize;
        while cap < entries.len().saturating_mul(2).saturating_add(16) {
            cap <<= 1;
        }
        let mut keys = vec![u64::MAX; cap];
        let mut vals = vec![(0u32, 0u32); cap];
        let mask = cap - 1;
        for &(l, r, rank, merged) in entries {
            let k = ((l as u64) << 32) | (r as u64);
            let mut slot = (hash_u64(k) as usize) & mask;
            loop {
                if keys[slot] == u64::MAX {
                    keys[slot] = k;
                    vals[slot] = (rank, merged);
                    break;
                }
                if keys[slot] == k {
                    // Keep earliest (lowest rank) merge.
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        MergeTable { keys, vals, mask }
    }

    #[inline]
    fn lookup(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let k = ((left as u64) << 32) | (right as u64);
        let mut slot = (hash_u64(k) as usize) & self.mask;
        loop {
            let cur = self.keys[slot];
            if cur == u64::MAX {
                return None;
            }
            if cur == k {
                return Some(self.vals[slot]);
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Debug, Deserialize)]
struct AddedTokenJson {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfModelJson {
    #[serde(default)]
    ignore_merges: bool,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    model: HfModelJson,
}

#[derive(Debug, Clone)]
pub struct HfAddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

/// Pure-Rust HuggingFace byte-level BPE tokenizer.
pub struct HfBpe {
    vocab_size: usize,
    /// Raw byte sequence for every token ID `0..vocab_size` (specials store UTF-8 text).
    id_bytes: Vec<Vec<u8>>,
    /// Byte slice -> token ID lookup for ordinary BPE vocabulary (`ignore_merges` fast path + single bytes).
    bpe_index: VocabIndex,
    /// Maps VocabIndex dense rank -> actual token ID.
    rank_to_id: Vec<u32>,
    /// Single-byte token IDs (`byte_ids[b]`).
    byte_ids: [u32; 256],
    merges: MergeTable,
    ignore_merges: bool,
    flavor: SplitFlavor,
    added_tokens: Vec<HfAddedToken>,
    added_by_id: HashMap<u32, usize>,
    added_by_first: Vec<Vec<usize>>,
    eos_ids: Vec<u32>,
    dialect: HfChatDialect,
}

impl std::fmt::Debug for HfBpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfBpe")
            .field("vocab_size", &self.vocab_size)
            .field("flavor", &self.flavor)
            .field("dialect", &self.dialect)
            .field("eos_ids", &self.eos_ids)
            .finish()
    }
}

fn extract_regex_str(v: &Value) -> Option<&str> {
    if let Some(s) = v.get("pattern").and_then(|p| p.get("Regex")).and_then(Value::as_str) {
        return Some(s);
    }
    if let Some(arr) = v.get("pretokenizers").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = extract_regex_str(item) {
                return Some(s);
            }
        }
    }
    None
}

fn detect_split_flavor(pre: Option<&Value>) -> SplitFlavor {
    let s = pre.and_then(extract_regex_str).unwrap_or("");
    if s.contains(r"\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}") {
        SplitFlavor::O200k
    } else if s.contains(r"|\p{N}|") {
        SplitFlavor::Qwen
    } else {
        SplitFlavor::Cl100k
    }
}

impl HfBpe {
    pub fn from_file(
        path: impl AsRef<Path>,
        dialect: HfChatDialect,
        eos_ids: Vec<u32>,
    ) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text, dialect, eos_ids)
    }

    pub fn from_json_str(
        text: &str,
        dialect: HfChatDialect,
        eos_ids: Vec<u32>,
    ) -> Result<Self> {
        let file: HfTokenizerJson = serde_json::from_str(text)?;
        let flavor = detect_split_flavor(file.pre_tokenizer.as_ref());

        let mut max_id = 0usize;
        for &id in file.model.vocab.values() {
            max_id = max_id.max(id as usize + 1);
        }
        for at in &file.added_tokens {
            max_id = max_id.max(at.id as usize + 1);
        }

        let mut id_bytes = vec![Vec::new(); max_id];
        let mut vocab_entries: Vec<(u32, Vec<u8>)> = Vec::with_capacity(file.model.vocab.len());
        let mut added_set: HashMap<u32, &AddedTokenJson> = HashMap::new();
        for at in &file.added_tokens {
            added_set.insert(at.id, at);
        }

        // Decode BPE vocab strings using GPT-2 byte-level decoder.
        for (tok_str, &id) in &file.model.vocab {
            if added_set.contains_key(&id) {
                continue;
            }
            let bytes = decode_gpt2_token_bytes(tok_str);
            id_bytes[id as usize] = bytes.clone();
            vocab_entries.push((id, bytes));
        }
        vocab_entries.sort_by_key(|(id, _)| *id);

        // Deduplicate byte entries (some tokenizers have aliases; keep lowest ID).
        let mut raw_list: Vec<Vec<u8>> = Vec::with_capacity(vocab_entries.len());
        let mut rank_to_id: Vec<u32> = Vec::with_capacity(vocab_entries.len());
        let mut seen_bytes: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_entries.len());
        for (id, bytes) in vocab_entries {
            if let std::collections::hash_map::Entry::Vacant(e) = seen_bytes.entry(bytes.clone()) {
                e.insert(id);
                raw_list.push(bytes);
                rank_to_id.push(id);
            }
        }
        let bpe_index = VocabIndex::new(&raw_list)?;

        let mut byte_ids = [0u32; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            let r = bpe_index.lookup(&[b as u8]).ok_or_else(|| {
                TokenizerError::Invalid(format!("HF BPE vocab missing byte 0x{b:02x}"))
            })?;
            *slot = rank_to_id[r as usize];
        }

        // Register added tokens.
        let mut added_tokens = Vec::with_capacity(file.added_tokens.len());
        let mut added_by_id = HashMap::with_capacity(file.added_tokens.len());
        let mut added_by_first: Vec<Vec<usize>> = vec![Vec::new(); 256];
        for at in file.added_tokens {
            if !at.content.is_empty() {
                id_bytes[at.id as usize] = at.content.as_bytes().to_vec();
                let idx = added_tokens.len();
                added_by_id.insert(at.id, idx);
                added_by_first[at.content.as_bytes()[0] as usize].push(idx);
                added_tokens.push(HfAddedToken {
                    id: at.id,
                    content: at.content,
                    special: at.special,
                });
            }
        }
        for list in &mut added_by_first {
            list.sort_by(|&a, &b| {
                added_tokens[b]
                    .content
                    .len()
                    .cmp(&added_tokens[a].content.len())
                    .then(added_tokens[a].id.cmp(&added_tokens[b].id))
            });
        }

        // Parse merges (supports both `"a b"` string and `["a", "b"]` pair array).
        let mut merge_entries: Vec<(u32, u32, u32, u32)> =
            Vec::with_capacity(file.model.merges.len());
        for (rank, val) in file.model.merges.iter().enumerate() {
            let pair = match val {
                Value::String(s) => s.split_once(' '),
                Value::Array(arr) if arr.len() == 2 => {
                    arr[0].as_str().zip(arr[1].as_str())
                }
                _ => None,
            };
            let Some((a, b)) = pair else {
                continue;
            };
            let Some(&lid) = file.model.vocab.get(a) else {
                continue;
            };
            let Some(&rid) = file.model.vocab.get(b) else {
                continue;
            };
            let mut merged_str = String::with_capacity(a.len() + b.len());
            merged_str.push_str(a);
            merged_str.push_str(b);
            let Some(&mid) = file.model.vocab.get(&merged_str) else {
                continue;
            };
            merge_entries.push((lid, rid, rank as u32, mid));
        }
        let merges = MergeTable::new(&merge_entries);

        Ok(HfBpe {
            vocab_size: max_id,
            id_bytes,
            bpe_index,
            rank_to_id,
            byte_ids,
            merges,
            ignore_merges: file.model.ignore_merges,
            flavor,
            added_tokens,
            added_by_id,
            added_by_first,
            eos_ids,
            dialect,
        })
    }

    pub fn token_id_by_str(&self, s: &str) -> Option<u32> {
        if let Some(&first) = s.as_bytes().first() {
            for &idx in &self.added_by_first[first as usize] {
                if self.added_tokens[idx].content == s {
                    return Some(self.added_tokens[idx].id);
                }
            }
        }
        self.bpe_index
            .lookup(s.as_bytes())
            .map(|r| self.rank_to_id[r as usize])
    }

    pub fn flavor(&self) -> SplitFlavor {
        self.flavor
    }

    pub fn dialect(&self) -> HfChatDialect {
        self.dialect
    }

    pub fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        for piece in split_hf_pieces(text, self.flavor) {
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
            out.push(self.byte_ids[bytes[0] as usize]);
            return;
        }
        if self.ignore_merges {
            if let Some(rank) = self.bpe_index.lookup(bytes) {
                out.push(self.rank_to_id[rank as usize]);
                return;
            }
        }

        #[derive(Clone, Copy)]
        struct Node {
            id: u32,
            prev: i32,
            next: i32,
            alive: bool,
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(len);
        for (i, &b) in bytes.iter().enumerate() {
            nodes.push(Node {
                id: self.byte_ids[b as usize],
                prev: i as i32 - 1,
                next: if i + 1 < len { i as i32 + 1 } else { -1 },
                alive: true,
            });
        }
        let mut heap: BinaryHeap<std::cmp::Reverse<(u32, u32)>> = BinaryHeap::new();
        for i in 0..len - 1 {
            if let Some((rank, _)) = self.merges.lookup(nodes[i].id, nodes[i + 1].id) {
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
            let Some((cur_rank, merged_id)) = self.merges.lookup(nodes[li].id, nodes[ri].id) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            nodes[li].id = merged_id;
            nodes[ri].alive = false;
            let after = nodes[ri].next;
            nodes[li].next = after;
            if after >= 0 {
                nodes[after as usize].prev = li as i32;
            }
            if nodes[li].prev >= 0 {
                let pi = nodes[li].prev as usize;
                if let Some((r, _)) = self.merges.lookup(nodes[pi].id, nodes[li].id) {
                    heap.push(std::cmp::Reverse((r, pi as u32)));
                }
            }
            if after >= 0 {
                let ai = after as usize;
                if let Some((r, _)) = self.merges.lookup(nodes[li].id, nodes[ai].id) {
                    heap.push(std::cmp::Reverse((r, li as u32)));
                }
            }
        }
        let mut i = 0i32;
        while i >= 0 {
            let node = nodes[i as usize];
            out.push(node.id);
            i = node.next;
        }
    }
}

/// Split text with exact lookahead semantics (`\s+(?!\S)`) for o200k / Qwen / cl100k.
pub fn split_hf_pieces(text: &str, flavor: SplitFlavor) -> Vec<&str> {
    let re = match flavor {
        SplitFlavor::O200k => &*O200K_RE,
        SplitFlavor::Qwen => &*QWEN_RE,
        SplitFlavor::Cl100k => &*CL100K_RE,
    };
    let raw: Vec<(usize, usize, &str)> = re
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
        let is_pure_ws = piece.chars().all(|c| c.is_whitespace())
            && !piece.contains('\r')
            && !piece.contains('\n');
        if is_pure_ws && mend < text.len() && piece.chars().count() >= 2 {
            let last_start = piece.char_indices().last().unwrap().0;
            out.push(&text[mstart..mstart + last_start]);
            let last_ws_pos = mstart + last_start;
            let last_ws_char = text[last_ws_pos..mend].chars().next().unwrap();
            if i + 1 < raw.len() {
                let (nstart, nend, npiece) = raw[i + 1];
                debug_assert_eq!(nstart, mend);
                let next_first = npiece.chars().next().unwrap();
                let next_is_letter = next_first.is_alphabetic();
                let next_is_digit = next_first.is_numeric();
                let next_is_ws = next_first.is_whitespace();
                // Contractions in Qwen/Cl100k start with `'` and don't absorb leading space.
                let next_is_contraction = matches!(flavor, SplitFlavor::Qwen | SplitFlavor::Cl100k)
                    && matches!(
                        npiece.to_ascii_lowercase().as_str(),
                        "'s" | "'t" | "'re" | "'ve" | "'m" | "'ll" | "'d"
                    );
                // Word branch absorbs ANY single non-\r\n\p{L}\p{N} char;
                // Punct branch (` ?[^\s\p{L}\p{N}]+`) absorbs ONLY ASCII space `' '`.
                let absorbs = if next_is_letter && !next_is_contraction {
                    true
                } else if !next_is_digit && !next_is_ws && !next_is_contraction {
                    last_ws_char == ' '
                } else {
                    false
                };
                if absorbs {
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

/// Simple `<think>...</think>` streaming parser for ChatML-style models (Qwen4 / Nemotron / Inkling2).
pub struct ThinkTagParser {
    in_think: bool,
    pending: String,
    reasoning: String,
    content: String,
}

impl ThinkTagParser {
    pub fn new(start_in_think: bool) -> Self {
        ThinkTagParser {
            in_think: start_in_think,
            pending: String::new(),
            reasoning: String::new(),
            content: String::new(),
        }
    }

    fn process(&mut self, events: &mut Vec<AssistantEvent>, at_finish: bool) {
        const OPEN: &str = "<think>";
        const CLOSE: &str = "</think>";
        loop {
            let tag = if self.in_think { CLOSE } else { OPEN };
            if let Some(pos) = self.pending.find(tag) {
                let prefix: String = self.pending.drain(..pos).collect();
                self.pending.drain(..tag.len());
                if !prefix.is_empty() {
                    if self.in_think {
                        self.reasoning.push_str(&prefix);
                        events.push(AssistantEvent::ReasoningDelta(prefix));
                    } else {
                        self.content.push_str(&prefix);
                        events.push(AssistantEvent::ContentDelta(prefix));
                    }
                }
                self.in_think = !self.in_think;
                continue;
            }
            if at_finish {
                let all = std::mem::take(&mut self.pending);
                if !all.is_empty() {
                    if self.in_think {
                        self.reasoning.push_str(&all);
                        events.push(AssistantEvent::ReasoningDelta(all));
                    } else {
                        self.content.push_str(&all);
                        events.push(AssistantEvent::ContentDelta(all));
                    }
                }
                return;
            }
            let tb = tag.as_bytes();
            let pb = self.pending.as_bytes();
            let max = tb.len().saturating_sub(1).min(pb.len());
            let mut hold = 0usize;
            for l in (1..=max).rev() {
                if pb[pb.len() - l..] == tb[..l] {
                    hold = l;
                    break;
                }
            }
            let safe = self.pending.len() - hold;
            if safe > 0 {
                let chunk: String = self.pending.drain(..safe).collect();
                if self.in_think {
                    self.reasoning.push_str(&chunk);
                    events.push(AssistantEvent::ReasoningDelta(chunk));
                } else {
                    self.content.push_str(&chunk);
                    events.push(AssistantEvent::ContentDelta(chunk));
                }
            }
            return;
        }
    }
}

impl OutputParser for ThinkTagParser {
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
            tool_calls: Vec::new(),
        })
    }
}

fn render_chatml_basic(tok: &HfBpe, req: &RenderRequest) -> Result<ChatRender> {
    let mut text = String::new();
    for msg in &req.messages {
        let role = match msg.role {
            crate::Role::System | crate::Role::Developer => "system",
            crate::Role::User => "user",
            crate::Role::Assistant => "assistant",
            crate::Role::Tool => "tool",
        };
        text.push_str("<|im_start|>");
        text.push_str(role);
        text.push('\n');
        if let Some(r) = &msg.reasoning_content {
            if !r.is_empty() {
                text.push_str("<think>\n");
                text.push_str(r);
                text.push_str("\n</think>\n");
            }
        }
        if let Some(c) = &msg.content {
            text.push_str(c);
        }
        text.push_str("<|im_end|>\n");
    }
    text.push_str("<|im_start|>assistant\n");
    let token_ids = tok.encode(&text);
    Ok(ChatRender {
        text,
        token_ids,
        prefix_breakpoints: Vec::new(),
    })
}

impl Tokenizer for HfBpe {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched: Option<(u32, usize)> = None;
            for &idx in &self.added_by_first[bytes[i] as usize] {
                let s = self.added_tokens[idx].content.as_bytes();
                if bytes[i..].starts_with(s) {
                    matched = Some((self.added_tokens[idx].id, s.len()));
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

    fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        self.encode_ordinary_into(text, &mut out);
        out
    }

    fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.id_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .ok_or(TokenizerError::UnknownTokenId(id))
    }

    fn decode(&self, ids: &[u32], skip_control: bool) -> Result<String> {
        let mut out = String::new();
        let mut pending = Vec::new();
        for &id in ids {
            if let Some(&idx) = self.added_by_id.get(&id) {
                let at = &self.added_tokens[idx];
                if skip_control && at.special {
                    continue;
                }
                if !pending.is_empty() {
                    out.push_str(&flush_pending_lossy(&mut pending));
                }
                out.push_str(&at.content);
            } else {
                let bytes = self.token_bytes(id)?;
                pending.extend_from_slice(bytes);
                append_valid_utf8(&mut pending, &mut out);
            }
        }
        if !pending.is_empty() {
            out.push_str(&flush_pending_lossy(&mut pending));
        }
        Ok(out)
    }

    fn render_chat(&self, req: &RenderRequest) -> Result<ChatRender> {
        match self.dialect {
            HfChatDialect::MuseGlimmer => render_muse_glimmer(self, req),
            HfChatDialect::ChatMlThink | HfChatDialect::Inkling2 | HfChatDialect::Nemotron => {
                render_chatml_basic(self, req)
            }
        }
    }

    fn new_output_parser(&self) -> Box<dyn OutputParser> {
        match self.dialect {
            HfChatDialect::MuseGlimmer => Box::new(MuseOutputParser::new()),
            HfChatDialect::ChatMlThink | HfChatDialect::Inkling2 | HfChatDialect::Nemotron => {
                Box::new(ThinkTagParser::new(false))
            }
        }
    }

    fn special_action(&self, id: u32) -> SpecialAction {
        if self.eos_ids.contains(&id) {
            return SpecialAction::Eos;
        }
        if let Some(&idx) = self.added_by_id.get(&id) {
            let at = &self.added_tokens[idx];
            match self.dialect {
                HfChatDialect::MuseGlimmer => match at.content.as_str() {
                    "<|start|>" => SpecialAction::Marker("<|start|>"),
                    "<|message|>" => SpecialAction::Marker("<|message|>"),
                    "<|eom|>" => SpecialAction::Marker("<|eom|>"),
                    _ if at.special => SpecialAction::SkipControl,
                    _ => SpecialAction::Text,
                },
                HfChatDialect::ChatMlThink | HfChatDialect::Inkling2 | HfChatDialect::Nemotron => {
                    match at.content.as_str() {
                        "<think>" => SpecialAction::Marker("<think>"),
                        "</think>" => SpecialAction::Marker("</think>"),
                        _ if at.special => SpecialAction::SkipControl,
                        _ => SpecialAction::Text,
                    }
                }
            }
        } else {
            SpecialAction::Text
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatMessage, RenderRequest};

    #[test]
    fn split_hf_pieces_handles_lookahead_and_contractions() {
        assert_eq!(
            split_hf_pieces("hello   world", SplitFlavor::O200k),
            vec!["hello", "  ", " world"]
        );
        assert_eq!(
            split_hf_pieces("It's 123456\n\n  foo", SplitFlavor::O200k),
            vec!["It's", " ", "123", "456", "\n\n", " ", " foo"]
        );
        assert_eq!(
            split_hf_pieces("It's 123   bar", SplitFlavor::Qwen),
            vec!["It", "'s", " ", "1", "2", "3", "  ", " bar"]
        );
    }

    #[test]
    fn loads_real_hf_tokenizers_if_present() {
        let cases = [
            (
                "/home/ilyaas/models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json",
                HfChatDialect::MuseGlimmer,
                vec![200_001, 200_008],
                202_048usize,
                SplitFlavor::O200k,
            ),
            (
                "/home/ilyaas/models/Inkling-2-Mini-Strata-04996a1e/tokenizer.json",
                HfChatDialect::Inkling2,
                vec![200_006],
                200_058usize,
                SplitFlavor::O200k,
            ),
            (
                "/home/ilyaas/models/qwen4-strata-e41f3637/tokenizer/tokenizer.json",
                HfChatDialect::ChatMlThink,
                vec![248_044, 248_046],
                248_077usize,
                SplitFlavor::Qwen,
            ),
        ];
        let samples = [
            "Hello, world! 17 * 29 = 493.",
            "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
            "UTF-8 test: café 🚀 日本語 — em-dash",
            "   leading spaces   and\ttabs\r\nnewlines",
        ];
        for (path, dialect, eos, min_vocab, flavor) in cases {
            if !Path::new(path).exists() {
                continue;
            }
            let tok = HfBpe::from_file(path, dialect, eos).expect("load real HF tokenizer");
            assert!(
                tok.vocab_size() >= min_vocab,
                "{path}: vocab {} < {min_vocab}",
                tok.vocab_size()
            );
            assert_eq!(tok.flavor(), flavor, "{path} flavor");
            for s in samples {
                let ids = tok.encode_ordinary(s);
                assert!(!ids.is_empty());
                let dec = tok.decode(&ids, false).expect("decode");
                assert_eq!(dec, s, "{path} roundtrip failed for {s:?}");
            }
            if dialect == HfChatDialect::MuseGlimmer {
                let req = RenderRequest::new(vec![ChatMessage::user("What is 2+2?")]);
                let rendered = tok.render_chat(&req).expect("render muse");
                assert_eq!(rendered.token_ids[0], crate::muse_token_ids::BOS);
                assert!(rendered.text.ends_with("<|start|>assistant"));
                assert_eq!(
                    tok.special_action(crate::muse_token_ids::EOT),
                    SpecialAction::Eos
                );
                assert_eq!(
                    tok.special_action(crate::muse_token_ids::EOM),
                    SpecialAction::Marker("<|eom|>")
                );
            }
        }
    }

    #[test]
    fn muse_output_parser_streams_reasoning_content_and_tools() {
        let raw = " to=self<|message|>thinking step 1<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Roma</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|>Sunny in Roma!";
        let mut p = Box::new(MuseOutputParser::new());
        let mut events = Vec::new();
        for ch in raw.chars() {
            let mut s = String::new();
            s.push(ch);
            events.extend(p.push_str(&s).unwrap());
        }
        let parsed = p.finish().unwrap();
        assert_eq!(parsed.reasoning_content, "thinking step 1");
        assert_eq!(parsed.content, "Sunny in Roma!");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            serde_json::json!({"city": "Roma", "days": 2})
        );
        assert!(!events.is_empty());
    }
}

