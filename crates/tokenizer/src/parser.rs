//! Streaming + non-streaming Mistral v15 assistant output parser.
//!
//! Separates `reasoning_content` (`[THINK]`..`[/THINK]`), `content`, and
//! `tool_calls` (`[TOOL_CALLS] name [ARGS] json` repeated, terminated by `</s>`).

use serde_json::Value;
use std::fmt;

const M_THINK: &str = "[THINK]";
const M_END_THINK: &str = "[/THINK]";
const M_TOOL_CALLS: &str = "[TOOL_CALLS]";
const M_ARGS: &str = "[ARGS]";
const M_EOS: &str = "</s>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantParseError {
    MissingArgs(String),
    InvalidJson(String),
    Malformed(String),
}

impl fmt::Display for AssistantParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AssistantParseError::MissingArgs(m) => {
                write!(f, "tool call missing [ARGS]: {m}")
            }
            AssistantParseError::InvalidJson(m) => write!(f, "invalid tool arguments JSON: {m}"),
            AssistantParseError::Malformed(m) => write!(f, "malformed assistant output: {m}"),
        }
    }
}

impl std::error::Error for AssistantParseError {}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAssistant {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AssistantEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCallStart { index: usize, name: String },
    ToolCallArgsDelta { index: usize, delta: String },
    ToolCallEnd { index: usize },
}

#[derive(Debug, Clone)]
enum ValueScan {
    NotStarted,
    ObjectArray {
        depth: i32,
        in_string: bool,
        escape: bool,
    },
    StringLit {
        escape: bool,
    },
    Scalar,
}

#[derive(Debug, Clone)]
enum State {
    Content,
    Reasoning,
    ToolName {
        index: usize,
        name: String,
    },
    ToolArgs {
        index: usize,
        name: String,
        args: String,
        scan: ValueScan,
    },
    PostTool,
    Done,
}

pub struct AssistantParser {
    state: State,
    pending: String,
    reasoning_content: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
}

impl Default for AssistantParser {
    fn default() -> Self {
        Self::new()
    }
}

fn find_marker(buf: &str, markers: &[&'static str]) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for &m in markers {
        if let Some(pos) = buf.find(m) {
            match best {
                None => best = Some((pos, m)),
                Some((bp, bm)) => {
                    if pos < bp || (pos == bp && m.len() > bm.len()) {
                        best = Some((pos, m));
                    }
                }
            }
        }
    }
    best
}

/// Longest suffix of `buf` that is a proper prefix of one of `markers`.
fn partial_marker_suffix_len(buf: &str, markers: &[&'static str]) -> usize {
    let bytes = buf.as_bytes();
    let mut best = 0usize;
    for &m in markers {
        let mb = m.as_bytes();
        let max = mb.len().saturating_sub(1).min(bytes.len());
        for l in (1..=max).rev() {
            if bytes[bytes.len() - l..] == mb[..l] {
                if l > best {
                    best = l;
                }
                break;
            }
        }
    }
    best
}

impl AssistantParser {
    pub fn new() -> Self {
        AssistantParser {
            state: State::Content,
            pending: String::new(),
            reasoning_content: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
        }
    }

    /// Feed decoded text; returns structured streaming deltas.
    pub fn push_str(&mut self, chunk: &str) -> Result<Vec<AssistantEvent>, AssistantParseError> {
        self.pending.push_str(chunk);
        let mut events = Vec::new();
        self.process(&mut events, false)?;
        Ok(events)
    }

    /// Non-streaming parse of an entire assistant output string.
    pub fn parse_all(text: &str) -> Result<ParsedAssistant, AssistantParseError> {
        let mut p = AssistantParser::new();
        let _ = p.push_str(text)?;
        p.finish()
    }

    /// Finish parsing, flushing held-back text and finalizing the last tool call.
    pub fn finish(mut self) -> Result<ParsedAssistant, AssistantParseError> {
        let mut events = Vec::new();
        self.process(&mut events, true)?;
        if !self.pending.is_empty() {
            return Err(AssistantParseError::Malformed(format!(
                "unprocessed trailing data: {:?}",
                self.pending
            )));
        }
        Ok(ParsedAssistant {
            reasoning_content: self.reasoning_content,
            content: self.content,
            tool_calls: self.tool_calls,
        })
    }

    fn process(
        &mut self,
        events: &mut Vec<AssistantEvent>,
        at_finish: bool,
    ) -> Result<(), AssistantParseError> {
        loop {
            let state = std::mem::replace(&mut self.state, State::Done);
            match state {
                State::Done => {
                    self.pending.clear();
                    self.state = State::Done;
                    return Ok(());
                }
                State::Content => {
                    const MARKERS: &[&str] = &[M_THINK, M_TOOL_CALLS, M_EOS];
                    if let Some((pos, marker)) = find_marker(&self.pending, MARKERS) {
                        let prefix: String = self.pending.drain(..pos).collect();
                        self.pending.drain(..marker.len());
                        if !prefix.is_empty() {
                            self.content.push_str(&prefix);
                            events.push(AssistantEvent::ContentDelta(prefix));
                        }
                        self.state = match marker {
                            M_THINK => State::Reasoning,
                            M_TOOL_CALLS => State::ToolName {
                                index: self.tool_calls.len(),
                                name: String::new(),
                            },
                            M_EOS => State::Done,
                            _ => State::Content,
                        };
                        continue;
                    }
                    if at_finish {
                        let all = std::mem::take(&mut self.pending);
                        if !all.is_empty() {
                            self.content.push_str(&all);
                            events.push(AssistantEvent::ContentDelta(all));
                        }
                        self.state = State::Content;
                        return Ok(());
                    }
                    let hold = partial_marker_suffix_len(&self.pending, MARKERS);
                    let safe = self.pending.len() - hold;
                    if safe > 0 {
                        let piece: String = self.pending.drain(..safe).collect();
                        self.content.push_str(&piece);
                        events.push(AssistantEvent::ContentDelta(piece));
                    }
                    self.state = State::Content;
                    return Ok(());
                }
                State::Reasoning => {
                    const MARKERS: &[&str] = &[M_END_THINK, M_TOOL_CALLS, M_EOS];
                    if let Some((pos, marker)) = find_marker(&self.pending, MARKERS) {
                        let prefix: String = self.pending.drain(..pos).collect();
                        self.pending.drain(..marker.len());
                        if !prefix.is_empty() {
                            self.reasoning_content.push_str(&prefix);
                            events.push(AssistantEvent::ReasoningDelta(prefix));
                        }
                        self.state = match marker {
                            M_END_THINK => State::Content,
                            M_TOOL_CALLS => State::ToolName {
                                index: self.tool_calls.len(),
                                name: String::new(),
                            },
                            M_EOS => State::Done,
                            _ => State::Reasoning,
                        };
                        continue;
                    }
                    if at_finish {
                        let all = std::mem::take(&mut self.pending);
                        if !all.is_empty() {
                            self.reasoning_content.push_str(&all);
                            events.push(AssistantEvent::ReasoningDelta(all));
                        }
                        self.state = State::Reasoning;
                        return Ok(());
                    }
                    let hold = partial_marker_suffix_len(&self.pending, MARKERS);
                    let safe = self.pending.len() - hold;
                    if safe > 0 {
                        let piece: String = self.pending.drain(..safe).collect();
                        self.reasoning_content.push_str(&piece);
                        events.push(AssistantEvent::ReasoningDelta(piece));
                    }
                    self.state = State::Reasoning;
                    return Ok(());
                }
                State::ToolName { index, mut name } => {
                    const MARKERS: &[&str] = &[M_ARGS, M_EOS];
                    if let Some((pos, marker)) = find_marker(&self.pending, MARKERS) {
                        name.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + marker.len());
                        if marker == M_EOS {
                            return Err(AssistantParseError::MissingArgs(format!(
                                "tool call #{index} ({:?}) ended at </s> before [ARGS]",
                                name.trim()
                            )));
                        }
                        let trimmed = name.trim().to_string();
                        events.push(AssistantEvent::ToolCallStart {
                            index,
                            name: trimmed.clone(),
                        });
                        self.state = State::ToolArgs {
                            index,
                            name: trimmed,
                            args: String::new(),
                            scan: ValueScan::NotStarted,
                        };
                        continue;
                    }
                    if at_finish {
                        name.push_str(&self.pending);
                        self.pending.clear();
                        return Err(AssistantParseError::MissingArgs(format!(
                            "tool call #{index} ({:?}) missing [ARGS]",
                            name.trim()
                        )));
                    }
                    let hold = partial_marker_suffix_len(&self.pending, MARKERS);
                    let safe = self.pending.len() - hold;
                    if safe > 0 {
                        name.push_str(&self.pending.drain(..safe).collect::<String>());
                    }
                    self.state = State::ToolName { index, name };
                    return Ok(());
                }
                State::ToolArgs {
                    index,
                    name,
                    mut args,
                    mut scan,
                } => {
                    let mut consumed = 0usize;
                    let mut completed = false;
                    while consumed < self.pending.len() {
                        let ch = self.pending[consumed..].chars().next().unwrap();
                        let clen = ch.len_utf8();
                        match scan {
                            ValueScan::NotStarted => {
                                if ch.is_whitespace() {
                                    consumed += clen;
                                    continue;
                                }
                                match ch {
                                    '{' | '[' => {
                                        scan = ValueScan::ObjectArray {
                                            depth: 1,
                                            in_string: false,
                                            escape: false,
                                        };
                                        args.push(ch);
                                        events.push(AssistantEvent::ToolCallArgsDelta {
                                            index,
                                            delta: ch.to_string(),
                                        });
                                        consumed += clen;
                                    }
                                    '"' => {
                                        scan = ValueScan::StringLit { escape: false };
                                        args.push(ch);
                                        events.push(AssistantEvent::ToolCallArgsDelta {
                                            index,
                                            delta: ch.to_string(),
                                        });
                                        consumed += clen;
                                    }
                                    _ => {
                                        scan = ValueScan::Scalar;
                                        args.push(ch);
                                        events.push(AssistantEvent::ToolCallArgsDelta {
                                            index,
                                            delta: ch.to_string(),
                                        });
                                        consumed += clen;
                                    }
                                }
                            }
                            ValueScan::ObjectArray {
                                ref mut depth,
                                ref mut in_string,
                                ref mut escape,
                            } => {
                                if *in_string {
                                    args.push(ch);
                                    events.push(AssistantEvent::ToolCallArgsDelta {
                                        index,
                                        delta: ch.to_string(),
                                    });
                                    if *escape {
                                        *escape = false;
                                    } else if ch == '\\' {
                                        *escape = true;
                                    } else if ch == '"' {
                                        *in_string = false;
                                    }
                                    consumed += clen;
                                } else if ch.is_whitespace() && *depth > 0 {
                                    // Whitespace inside object/array is part of JSON.
                                    args.push(ch);
                                    events.push(AssistantEvent::ToolCallArgsDelta {
                                        index,
                                        delta: ch.to_string(),
                                    });
                                    consumed += clen;
                                } else {
                                    args.push(ch);
                                    events.push(AssistantEvent::ToolCallArgsDelta {
                                        index,
                                        delta: ch.to_string(),
                                    });
                                    consumed += clen;
                                    match ch {
                                        '"' => *in_string = true,
                                        '{' | '[' => *depth += 1,
                                        '}' | ']' => {
                                            *depth -= 1;
                                            if *depth == 0 {
                                                completed = true;
                                                break;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            ValueScan::StringLit { ref mut escape } => {
                                args.push(ch);
                                events.push(AssistantEvent::ToolCallArgsDelta {
                                    index,
                                    delta: ch.to_string(),
                                });
                                consumed += clen;
                                if *escape {
                                    *escape = false;
                                } else if ch == '\\' {
                                    *escape = true;
                                } else if ch == '"' {
                                    completed = true;
                                    break;
                                }
                            }
                            ValueScan::Scalar => {
                                if ch.is_whitespace() || ch == '[' || ch == '<' || ch == '{' {
                                    completed = true;
                                    break;
                                }
                                args.push(ch);
                                events.push(AssistantEvent::ToolCallArgsDelta {
                                    index,
                                    delta: ch.to_string(),
                                });
                                consumed += clen;
                            }
                        }
                    }
                    self.pending.drain(..consumed);

                    if completed {
                        let trimmed = args.trim();
                        let value: Value = serde_json::from_str(trimmed).map_err(|e| {
                            AssistantParseError::InvalidJson(format!(
                                "tool call #{index} ({name:?}): {e} in {trimmed:?}"
                            ))
                        })?;
                        self.tool_calls.push(ParsedToolCall {
                            name,
                            arguments: value,
                        });
                        events.push(AssistantEvent::ToolCallEnd { index });
                        self.state = State::PostTool;
                        continue;
                    }

                    if at_finish {
                        let trimmed = args.trim();
                        match scan {
                            ValueScan::Scalar if !args.trim().is_empty() => {
                                let trimmed = args.trim();
                                let value: Value = serde_json::from_str(trimmed).map_err(|e| {
                                    AssistantParseError::InvalidJson(format!(
                                        "tool call #{index} ({name:?}): {e} in {trimmed:?}"
                                    ))
                                })?;
                                self.tool_calls.push(ParsedToolCall {
                                    name,
                                    arguments: value,
                                });
                                events.push(AssistantEvent::ToolCallEnd { index });
                                self.state = State::PostTool;
                                continue;
                            }
                            ValueScan::NotStarted => {
                                return Err(AssistantParseError::MissingArgs(format!(
                                    "tool call #{index} ({name:?}) has no arguments JSON"
                                )));
                            }
                            _ => {
                                return Err(AssistantParseError::InvalidJson(format!(
                                    "tool call #{index} ({name:?}) incomplete JSON {trimmed:?}"
                                )));
                            }
                        }
                    }
                    self.state = State::ToolArgs {
                        index,
                        name,
                        args,
                        scan,
                    };
                    return Ok(());
                }
                State::PostTool => {
                    // Skip inter-tool whitespace.
                    let ws_len = self
                        .pending
                        .chars()
                        .take_while(|c| c.is_whitespace())
                        .map(|c| c.len_utf8())
                        .sum::<usize>();
                    if ws_len > 0 {
                        self.pending.drain(..ws_len);
                    }
                    if self.pending.is_empty() {
                        self.state = State::PostTool;
                        return Ok(());
                    }
                    const MARKERS: &[&str] = &[M_TOOL_CALLS, M_THINK, M_EOS];
                    if let Some((pos, marker)) = find_marker(&self.pending, MARKERS) {
                        if pos == 0 {
                            self.pending.drain(..marker.len());
                            self.state = match marker {
                                M_TOOL_CALLS => State::ToolName {
                                    index: self.tool_calls.len(),
                                    name: String::new(),
                                },
                                M_THINK => State::Reasoning,
                                M_EOS => State::Done,
                                _ => State::PostTool,
                            };
                            continue;
                        }
                        // Non-marker content after a tool call: return to content state.
                        self.state = State::Content;
                        continue;
                    }
                    if at_finish {
                        self.state = State::Content;
                        continue;
                    }
                    let hold = partial_marker_suffix_len(&self.pending, MARKERS);
                    let safe = self.pending.len() - hold;
                    if safe > 0 {
                        self.state = State::Content;
                        continue;
                    }
                    self.state = State::PostTool;
                    return Ok(());
                }
            }
        }
    }
}

/// Non-streaming parse of assistant output text.
pub fn parse_assistant(text: &str) -> Result<ParsedAssistant, AssistantParseError> {
    AssistantParser::parse_all(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_reasoning_content_and_tool_calls() {
        let text = "[THINK]plan\nstep[/THINK]Hi![TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"n\":2}[TOOL_CALLS]noop[ARGS]{}</s>";
        let parsed = parse_assistant(text).unwrap();
        assert_eq!(parsed.reasoning_content, "plan\nstep");
        assert_eq!(parsed.content, "Hi!");
        assert_eq!(
            parsed.tool_calls,
            vec![
                ParsedToolCall {
                    name: "get_weather".into(),
                    arguments: json!({"city": "Paris", "n": 2})
                },
                ParsedToolCall {
                    name: "noop".into(),
                    arguments: json!({})
                }
            ]
        );
    }

    #[test]
    fn parses_content_only_and_open_reasoning() {
        let p = parse_assistant("hello world").unwrap();
        assert_eq!(p.content, "hello world");
        assert!(p.reasoning_content.is_empty());
        assert!(p.tool_calls.is_empty());

        let p = parse_assistant("[THINK]still thinking").unwrap();
        assert_eq!(p.reasoning_content, "still thinking");
        assert!(p.content.is_empty());
    }

    #[test]
    fn json_string_containing_markers_does_not_split() {
        let text = r#"A[TOOL_CALLS]f[ARGS]{"s":"[TOOL_CALLS]x[ARGS]{}[/s]"}</s>"#;
        let p = parse_assistant(text).unwrap();
        assert_eq!(p.content, "A");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(
            p.tool_calls[0].arguments,
            json!({"s": "[TOOL_CALLS]x[ARGS]{}[/s]"})
        );
    }

    #[test]
    fn streaming_char_by_char_matches_non_streaming() {
        let text = "[THINK]why?[/THINK]Answer [TOOL_CALLS]fn1[ARGS]{\"b\":2,\"a\":\"é\"}[TOOL_CALLS]fn2[ARGS]{\"x\":[1,2,3]}[/s]";
        let expected = parse_assistant(text).unwrap();

        for chunk_size in [1usize, 2, 3, 5, 7, 13] {
            let mut parser = AssistantParser::new();
            let mut events = Vec::new();
            let bytes: Vec<char> = text.chars().collect();
            let mut i = 0;
            while i < bytes.len() {
                // Chunk by chars (chunk_size chars at a time).
                let mut s = String::new();
                for _ in 0..chunk_size {
                    if i < bytes.len() {
                        s.push(bytes[i]);
                        i += 1;
                    }
                }
                events.extend(parser.push_str(&s).unwrap());
            }
            let parsed = parser.finish().unwrap();
            assert_eq!(parsed, expected, "chunk_size={chunk_size}");
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut starts = Vec::new();
            let mut args = std::collections::BTreeMap::<usize, String>::new();
            let mut ended = Vec::new();
            for ev in &events {
                match ev {
                    AssistantEvent::ReasoningDelta(s) => reasoning.push_str(s),
                    AssistantEvent::ContentDelta(s) => content.push_str(s),
                    AssistantEvent::ToolCallStart { index, name } => {
                        starts.push((*index, name.clone()))
                    }
                    AssistantEvent::ToolCallArgsDelta { index, delta } => {
                        args.entry(*index).or_default().push_str(delta)
                    }
                    AssistantEvent::ToolCallEnd { index } => ended.push(*index),
                }
            }
            assert_eq!(reasoning, expected.reasoning_content);
            assert_eq!(content, expected.content);
            assert_eq!(
                starts,
                vec![(0, "fn1".to_string()), (1, "fn2".to_string())]
            );
            assert_eq!(ended, vec![0, 1]);
            assert_eq!(args.get(&0).unwrap(), r#"{"b":2,"a":"é"}"#);
            assert_eq!(args.get(&1).unwrap(), r#"{"x":[1,2,3]}"#);
        }
    }

    #[test]
    fn malformed_tool_call_errors() {
        assert!(matches!(
            parse_assistant("A[TOOL_CALLS]f[ARGS]{\"a\":1"),
            Err(AssistantParseError::InvalidJson(_))
        ));
        assert!(matches!(
            parse_assistant("A[TOOL_CALLS]f"),
            Err(AssistantParseError::MissingArgs(_))
        ));
        assert!(parse_assistant("A[TOOL_CALLS]f[ARGS][/s]").is_err());
    }
}
