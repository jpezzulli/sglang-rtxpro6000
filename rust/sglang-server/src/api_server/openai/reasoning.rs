//! Reasoning-content splitting for Chat Completions (`--reasoning-parser`).
//!
//! Mirrors the Python frontend (`sglang.srt.parser.reasoning_parser` +
//! `serving_chat._process_reasoning_stream`): when the
//! server was launched with `--reasoning-parser <name>` (and the request keeps
//! the default `separate_reasoning=true`, which the Dynamo request type cannot
//! express), the model's `<think>`-style markers are stripped out of `content`
//! into `reasoning_content` — for unary responses and streaming deltas alike.
//!
//! The parser lifecycle (lazy build, per-frame incremental split, terminal
//! flush of *both* buffered columns) lives here so the endpoint cannot drop
//! the tail half.

use dynamo_parsers::reasoning::{
    ReasoningParser as _, ReasoningParserType, ReasoningParserWrapper,
};

/// Build the parser the Python `--reasoning-parser` name selects.
///
/// The names come from Python's `ReasoningParser.DetectorMap`, which differs
/// from the dynamo-parsers registry keys in a few spellings (deepseek-r1 vs
/// deepseek_r1, kimi_k2 vs kimi_k25, …) and has a few entries that Python maps
/// onto a forced-reasoning `<think>` parser (qwen3-thinking, minimax). Names
/// dynamo does not know (hunyuan, inkling, apertus2509, mimo, poolside_v1,
/// cohere_command4 — all tokenizer-driven parsers) fall through to the
/// registry, which warns and falls back to the non-forced Basic parser.
pub(super) fn build_reasoning_parser(server_name: &str) -> ReasoningParserWrapper {
    let name = match server_name {
        // Python DetectorMap spellings that differ from the dynamo registry keys.
        "deepseek-r1" | "step3p5" => "deepseek_r1",
        "kimi_k2" => "kimi_k25",
        "gpt-oss" => "gpt_oss",
        "nemotron_3" => "nemotron3",
        "interns1" => "qwen3",
        // Python forces reasoning for these; the R1 parser is the same
        // `<think>` / `</think>` configuration with `force_reasoning=true`.
        "qwen3-thinking" | "minimax" => "deepseek_r1",
        _ => server_name,
    };
    ReasoningParserType::get_reasoning_parser_from_name(name)
}

/// Split a completed generation's text into `(reasoning_text, normal_text)`
/// when `--reasoning-parser` selects a parser; otherwise the text passes
/// through untouched as normal text. Chat splits before tool-call parsing.
pub(super) fn split_reasoning_unary(
    name: Option<&str>,
    text: &str,
    token_ids: &[i32],
) -> (String, String) {
    let Some(name) = name else {
        return (String::new(), text.to_owned());
    };
    if name == QWEN3_PROMPT_OPENED {
        // Same incremental state machine as streaming, fed in one frame.
        let mut opened = Qwen3PromptOpened::new();
        let (mut reasoning, mut normal) = opened.push(text);
        let (tail_reasoning, tail_normal) = opened.finish();
        reasoning.push_str(&tail_reasoning);
        normal.push_str(&tail_normal);
        return (reasoning, normal);
    }
    let mut parser = build_reasoning_parser(name);
    let token_ids = token_ids
        .iter()
        .filter_map(|&id| u32::try_from(id).ok())
        .collect::<Vec<_>>();
    let split = parser.detect_and_parse_reasoning(text, &token_ids);
    (split.reasoning_text, split.normal_text)
}

/// Stateful reasoning split for one streaming response. Mirrors Python's
/// `reasoning_parser_dict` entries: the parser is built lazily on the first
/// content delta, each frame is split into `(reasoning, normal)` deltas, and
/// [`finish`](Self::finish) flushes the parser-buffered tail — *both* columns,
/// since the buffered text can sit in either one (e.g. MiniMax M3's
/// implicit-tool-start recovery holds the leading answer text until the think
/// opener or a tool marker establishes the mode, and releases it as normal
/// text at EOF).
#[derive(Default)]
pub(super) struct ReasoningStreamSplitter {
    name: Option<String>,
    parser: Option<ReasoningParserWrapper>,
    opened: Option<Qwen3PromptOpened>,
}

impl ReasoningStreamSplitter {
    pub(super) fn new(name: Option<&str>) -> Self {
        Self {
            name: name.map(str::to_owned),
            parser: None,
            opened: if name == Some(QWEN3_PROMPT_OPENED) {
                Some(Qwen3PromptOpened::new())
            } else {
                None
            },
        }
    }

    /// Split one frame's text into `(reasoning_text, normal_text)` deltas.
    pub(super) fn split(&mut self, text: &str, token_ids: &[i32]) -> (String, String) {
        if let Some(opened) = self.opened.as_mut() {
            return opened.push(text);
        }
        let Some(name) = self.name.as_deref() else {
            return (String::new(), text.to_owned());
        };
        let parser = self
            .parser
            .get_or_insert_with(|| build_reasoning_parser(name));
        let token_ids = token_ids
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect::<Vec<_>>();
        let split = parser.parse_reasoning_streaming_incremental(text, &token_ids);
        (split.reasoning_text, split.normal_text)
    }

    /// Flush the parser-buffered tail at stream end, releasing both columns.
    pub(super) fn finish(&mut self) -> (String, String) {
        if let Some(opened) = self.opened.take() {
            return opened.finish();
        }
        let Some(parser) = self.parser.as_mut() else {
            return (String::new(), String::new());
        };
        let tail = parser.finish_reasoning_stream();
        (tail.reasoning_text, tail.normal_text)
    }
}

/// Internal selector for the prompt-prefilled Qwen3 path: the generation
/// suffix already emitted the reasoning opener, so reasoning starts ON, and
/// a genuine tool envelope may interrupt it without an explicit reasoning
/// close. Chosen by the chat route's `reasoning_parser_for_prompt`; the
/// existing named parsers and this module's public behavior are unchanged.
pub(super) const QWEN3_PROMPT_OPENED: &str = "qwen3-prompt-opened";

const THINK_OPEN: &str = "\x3cthink\x3e";
const THINK_CLOSE: &str = "\x3c/think\x3e";
const TOOL_CALL_OPEN: &str = "\x3ctool_call\x3e";
const FUNCTION_HEADER: &str = "\x3cfunction=";

/// Narrow port of the Python detector family's prompt-prefilled mode: a
/// streaming split of (reasoning, normal) that starts inside reasoning and
/// leaves reasoning on either an explicit close or a CONFIRMED tool-call
/// envelope (implicit close), never on a bare tag. A delimiter or function
/// header split across frames is held, and an envelope that never confirms —
/// bare tag, incomplete header, unterminated quoted example — stays reasoning
/// through `finish`. Markdown code spans and fences are tracked so a quoted
/// example tag cannot close the real block. The confirmed envelope (from the
/// tool opener onward) is emitted whole on the normal channel.
#[derive(Default)]
pub(super) struct Qwen3PromptOpened {
    buffer: String,
    in_reasoning: bool,
    quotes: QuoteTracker,
    /// Until decided, the buffer may still be a strict prefix of the opening
    /// delimiter (e.g. an empty or split first frame), and the swallow must
    /// wait — emitting early would leak a re-emitted opener.
    opener_swallowed: bool,
}

impl Qwen3PromptOpened {
    pub(super) fn new() -> Self {
        Self {
            buffer: String::new(),
            in_reasoning: true,
            quotes: QuoteTracker::default(),
            opener_swallowed: false,
        }
    }

    pub(super) fn push(&mut self, chunk: &str) -> (String, String) {
        let (mut reasoning, mut normal) = (String::new(), String::new());
        self.buffer.push_str(chunk);
        if self.in_reasoning && !self.opener_swallowed {
            if let Some(decision) = opener_swallow_decision(&self.buffer) {
                self.opener_swallowed = true;
                if decision {
                    // A model that re-emits the opener the prompt already wrote.
                    self.buffer = self.buffer[THINK_OPEN.len()..].to_owned();
                }
            }
        }
        loop {
            if !self.in_reasoning {
                normal.push_str(&std::mem::take(&mut self.buffer));
                break;
            }
            let quoted = self.quoted_flags();
            let buf = std::mem::take(&mut self.buffer);
            // Only tool starts are quote-masked. The explicit reasoning close
            // is real even right after a lone backtick, but never a payload's
            // own text; and it wins over an implicit tool transition (Python
            // `_find_think_end` + `_detect_and_parse_impl` order).
            let (tool_idx, confirmed) = scan_tool_start(&buf, &quoted);
            if let Some(end) = find_close_outside_payloads(&buf, tool_idx) {
                let prefix = buf[..end].to_owned();
                self.quotes.consume(&prefix);
                reasoning.push_str(&prefix);
                self.buffer.push_str(&buf[end + THINK_CLOSE.len()..]);
                self.in_reasoning = false;
                continue;
            }
            match (tool_idx, confirmed) {
                // Confirmed envelope with no close: implicit close at the
                // opening tag, which belongs to the normal channel.
                (Some(idx), Some(true)) => {
                    let prefix = buf[..idx].to_owned();
                    self.quotes.consume(&prefix);
                    reasoning.push_str(&prefix);
                    self.buffer.push_str(&buf[idx..]);
                    self.in_reasoning = false;
                    continue;
                }
                // Payload undecided (split or incomplete header): hold from
                // the opening tag; it flushes as reasoning at EOF.
                (Some(idx), None) => {
                    let prefix = buf[..idx].to_owned();
                    self.quotes.consume(&prefix);
                    reasoning.push_str(&prefix);
                    self.buffer.push_str(&buf[idx..]);
                    break;
                }
                // Rejected tags are plain reasoning content; fall through and
                // emit them (minus a partial sentinel tail).
                _ => {
                    let hold = tail_marker_hold(&buf);
                    let cut = buf.len() - hold;
                    let prefix = buf[..cut].to_owned();
                    self.quotes.consume(&prefix);
                    reasoning.push_str(&prefix);
                    self.buffer.push_str(&buf[cut..]);
                    break;
                }
            }
        }
        (reasoning, normal)
    }

    pub(super) fn finish(self) -> (String, String) {
        if self.in_reasoning {
            (self.buffer, String::new())
        } else {
            (String::new(), self.buffer)
        }
    }

    /// Byte-indexed quote flags for the current buffer, computed from a
    /// snapshot: buffered-but-unevaluated text must not commit quote state
    /// until it is emitted.
    fn quoted_flags(&self) -> Vec<bool> {
        let mut tracker = self.quotes.clone();
        let mut flags = vec![false; self.buffer.len()];
        for (index, ch) in self.buffer.char_indices() {
            if tracker.advance(ch) {
                for slot in &mut flags[index..index + ch.len_utf8()] {
                    *slot = true;
                }
            }
        }
        flags
    }
}

/// Tri-state payload check after the tool opener (Python
/// `Qwen3Detector._tool_start_confirmed`): Some(true) genuine envelope,
/// Some(false) reject (keep reasoning), None undecided (hold). A JSON payload
/// is decided on the FIRST value in the remainder — `raw_decode` semantics —
/// so a completed example object followed by the closing tool tag rejects
/// instead of being held; only an unfinished value (`is_eof`) may buffer.
fn confirm_payload(after: &str) -> Option<bool> {
    let after = after.trim_start_matches([' ', '\t', '\r', '\n']);
    if after.is_empty() {
        return None;
    }
    if after.starts_with('{') {
        let mut values = serde_json::Deserializer::from_str(after).into_iter::<serde_json::Value>();
        return match values.next() {
            Some(Ok(serde_json::Value::Object(map))) => Some(
                map.get("name")
                    .and_then(|value| value.as_str())
                    .is_some_and(|name| !name.is_empty()),
            ),
            Some(Ok(_)) => Some(false),
            Some(Err(error)) if error.is_eof() => None,
            Some(Err(_)) => Some(false),
            None => None,
        };
    }
    function_header_confirmed(after)
}

fn function_header_confirmed(after: &str) -> Option<bool> {
    // Byte-prefix compare in both directions: a UTF-8 multi-byte character
    // may straddle the header's length, and slicing `after` there would
    // panic on a character boundary.
    let header = FUNCTION_HEADER.as_bytes();
    let bytes = after.as_bytes();
    let common = bytes.len().min(header.len());
    if bytes[..common] != header[..common] {
        return Some(false);
    }
    if bytes.len() < header.len() {
        return None;
    }
    let rest = &after[header.len()..];
    let name_end = rest.find('\x3e');
    let partial = &rest[..name_end.unwrap_or(rest.len())];
    if partial.is_empty() {
        return if name_end.is_none() {
            None
        } else {
            Some(false)
        };
    }
    if partial
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '\x3c' | '\x3e' | '='))
    {
        return Some(false);
    }
    name_end.map(|_| true)
}

/// A confirmed envelope's payload extent (Python `_tool_payload_spans`): a
/// complete function body up to and including its closing marker, or a
/// complete JSON value. `None` end means the payload is still growing (or was
/// undecided), so everything from `start` on is still payload.
fn tool_payload_end(remainder: &str) -> Option<usize> {
    let bytes = remainder.as_bytes();
    let mut start = TOOL_CALL_OPEN.len();
    while start < bytes.len() && matches!(bytes[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let after = &remainder[start..];
    if after.starts_with('{') {
        let mut values = serde_json::Deserializer::from_str(after).into_iter::<serde_json::Value>();
        return match values.next() {
            Some(Ok(_)) => Some(start + values.byte_offset()),
            // Unfinished (or undecided) payload: the span runs to the end.
            _ => None,
        };
    }
    let function_end = after.find("\x3c/function\x3e")?;
    Some(start + function_end + "\x3c/function\x3e".len())
}

/// First tool opening whose payload is not rejected (Python
/// `_find_tool_start`): returns the index with its tri-state confirmation.
fn scan_tool_start(text: &str, quoted: &[bool]) -> (Option<usize>, Option<bool>) {
    let mut search = 0usize;
    while let Some(idx) = find_unquoted(text, quoted, TOOL_CALL_OPEN, search) {
        let confirmed = confirm_payload(&text[idx + TOOL_CALL_OPEN.len()..]);
        if confirmed == Some(false) {
            search = idx + TOOL_CALL_OPEN.len();
            continue;
        }
        return (Some(idx), confirmed);
    }
    (None, None)
}

/// Payload spans from the first viable tool opening onward (Python
/// `_tool_payload_spans`). Markdown masking applies to that first opening
/// only (the caller's quote-masked scan found it); later tool tags are
/// located plainly, so backticks inside a real parameter value cannot hide a
/// following call.
fn payload_spans(text: &str, search_from: usize) -> Vec<(usize, Option<usize>)> {
    let mut spans = Vec::new();
    let mut search = search_from;
    while let Some(start) = find_plain(text, TOOL_CALL_OPEN, search) {
        let remainder = &text[start..];
        match confirm_payload(&remainder[TOOL_CALL_OPEN.len()..]) {
            Some(false) => {
                search = start + TOOL_CALL_OPEN.len();
                continue;
            }
            confirmed => {
                let end = confirmed
                    .filter(|confirmed| *confirmed)
                    .and_then(|_| tool_payload_end(remainder))
                    .map(|relative| start + relative);
                spans.push((start, end));
                let Some(absolute) = end else {
                    return spans;
                };
                search = absolute;
            }
        }
    }
    spans
}

fn find_close_outside_payloads(text: &str, first_tool: Option<usize>) -> Option<usize> {
    let Some(tool_idx) = first_tool else {
        return find_plain(text, THINK_CLOSE, 0);
    };
    let spans = payload_spans(text, tool_idx);
    let mut search = 0usize;
    while let Some(idx) = find_plain(text, THINK_CLOSE, search) {
        // Both span bounds must hold: a close BEFORE any completed payload is
        // authoritative (no `start <= idx` alone with a dangling open span).
        let inside = spans
            .iter()
            .any(|(start, end)| *start <= idx && end.is_none_or(|limit| idx < limit));
        if !inside {
            return Some(idx);
        }
        search = idx + THINK_CLOSE.len();
    }
    None
}

/// Whether a reasoning frame starts with a re-emitted opening delimiter.
/// `None` while the buffer is still a strict prefix of it (or empty): the
/// swallow waits rather than risking a leak.
fn opener_swallow_decision(buffer: &str) -> Option<bool> {
    let bytes = buffer.as_bytes();
    let open = THINK_OPEN.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() < open.len() {
        // Still a strict prefix of the delimiter: the decision must wait.
        return if open.starts_with(bytes) {
            None
        } else {
            Some(false)
        };
    }
    Some(bytes[..open.len()] == *open)
}

/// Longest buffer tail that is a strict prefix of one of the sentinels; held
/// back so a delimiter split across frames cannot leak into either channel.
fn tail_marker_hold(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut best = 0usize;
    for marker in [THINK_CLOSE, TOOL_CALL_OPEN, THINK_OPEN, FUNCTION_HEADER] {
        let m = marker.as_bytes();
        for n in 1..=bytes.len().min(m.len() - 1) {
            if bytes[bytes.len() - n..] == m[..n] {
                best = best.max(n);
            }
        }
    }
    best
}

fn find_unquoted(text: &str, quoted: &[bool], needle: &str, from: usize) -> Option<usize> {
    let mut search = from;
    while let Some(offset) = text.get(search..)?.find(needle) {
        let start = search + offset;
        let end = start + needle.len();
        if quoted[start..end].iter().any(|&is_quoted| is_quoted) {
            search = start + needle.len();
            continue;
        }
        return Some(start);
    }
    None
}

fn find_plain(text: &str, needle: &str, from: usize) -> Option<usize> {
    text.get(from..)
        .and_then(|rest| rest.find(needle).map(|at| from + at))
}

#[derive(Clone, Default)]
struct QuoteTracker {
    inline_ticks: usize,
    fence: Option<char>,
    fence_length: usize,
    closing_fence: bool,
    line_indent: usize,
    escaped: bool,
    run_marker: Option<char>,
    run_length: usize,
    run_at_line_start: bool,
}

impl QuoteTracker {
    fn advance(&mut self, c: char) -> bool {
        if let Some(marker) = self.run_marker {
            if c != marker {
                // An active fence only considers its matching closing run:
                // no nested inline spans, no fence replacement.
                if self.fence.is_some() {
                    if marker == self.fence.unwrap()
                        && self.run_at_line_start
                        && self.run_length >= self.fence_length
                    {
                        self.closing_fence = true;
                    }
                } else if self.inline_ticks != 0 {
                    if marker == '`' && self.run_length == self.inline_ticks {
                        self.inline_ticks = 0;
                    }
                } else if self.run_at_line_start && self.run_length >= 3 {
                    self.fence = Some(marker);
                    self.fence_length = self.run_length;
                } else if marker == '`' {
                    self.inline_ticks = self.run_length;
                }
                self.run_marker = None;
                self.run_length = 0;
            }
        }
        if self.closing_fence && !(c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            self.closing_fence = false;
        }
        let mut quoted = self.inline_ticks != 0 || self.fence.is_some();
        if (c == '`' || c == '~') && !(self.escaped && !quoted) {
            // Python's run-start rule verbatim: extend the active run, else
            // start one on a backtick (always) or a tilde (only outside an
            // inline span and, for a fence-less line-indented context, per
            // the indent rule); a tilde fence must be able to start a fresh
            // run so it can still close. Nested-state suppression lives in
            // the run-RESOLUTION chain above, which inside an active fence
            // only considers the matching closing marker.
            if self.run_marker == Some(c) {
                self.run_length += 1;
            } else if c == '`'
                || (self.inline_ticks == 0 && (self.fence == Some('~') || self.line_indent <= 3))
            {
                self.run_marker = Some(c);
                self.run_length = 1;
                self.run_at_line_start = self.line_indent <= 3;
            }
            quoted = quoted || self.run_marker.is_some();
        }
        // Backslashes escape an opener only outside code.
        self.escaped = c == '\\' && !self.escaped && !quoted;
        if c == '\n' {
            if self.closing_fence {
                self.fence = None;
                self.closing_fence = false;
            }
            self.line_indent = 0;
        } else if c == ' ' && self.line_indent <= 3 {
            self.line_indent += 1;
        } else {
            self.line_indent = 4;
        }
        quoted
    }

    fn consume(&mut self, text: &str) {
        for c in text.chars() {
            self.advance(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        QWEN3_PROMPT_OPENED, Qwen3PromptOpened, ReasoningStreamSplitter, build_reasoning_parser,
        split_reasoning_unary,
    };
    use dynamo_parsers::reasoning::ReasoningParser;

    #[test]
    fn python_deepseek_r1_name_splits_forced_reasoning() {
        let mut parser = build_reasoning_parser("deepseek-r1");
        // Forced: text before any marker is reasoning.
        let split = parser.detect_and_parse_reasoning("think hard</think>Paris", &[]);
        assert_eq!(split.reasoning_text, "think hard");
        assert_eq!(split.normal_text, "Paris");
        let split = parser.detect_and_parse_reasoning("<think>yes</think>answer", &[]);
        assert_eq!(split.reasoning_text, "yes");
        assert_eq!(split.normal_text, "answer");
    }

    #[test]
    fn python_kimi_k2_name_maps_to_kimi_k25() {
        let mut parser = build_reasoning_parser("kimi_k2");
        let split = parser.detect_and_parse_reasoning("<think>k</think>out", &[]);
        assert_eq!(split.reasoning_text, "k");
        assert_eq!(split.normal_text, "out");
        // Kimi-K2.5 interrupts reasoning at the tool-call section marker.
        let mut parser = build_reasoning_parser("kimi_k2");
        let split =
            parser.detect_and_parse_reasoning("reasons<|tool_calls_section_begin|>calls", &[]);
        assert_eq!(split.reasoning_text, "reasons");
        assert_eq!(split.normal_text, "<|tool_calls_section_begin|>calls");
    }

    #[test]
    fn qwen3_thinking_forces_reasoning_like_python() {
        let mut parser = build_reasoning_parser("qwen3-thinking");
        let split = parser.detect_and_parse_reasoning("plain text", &[]);
        assert_eq!(split.reasoning_text, "plain text");
        assert_eq!(split.normal_text, "");
    }

    #[test]
    fn streaming_split_keeps_markers_out_of_both_columns() {
        let mut parser = build_reasoning_parser("deepseek-r1");
        let mut reasoning = String::new();
        let mut normal = String::new();
        for chunk in ["<think>rea", "son</think>an", "swer"] {
            let split = parser.parse_reasoning_streaming_incremental(chunk, &[]);
            reasoning.push_str(&split.reasoning_text);
            normal.push_str(&split.normal_text);
        }
        let tail = parser.finish_reasoning_stream();
        reasoning.push_str(&tail.reasoning_text);
        normal.push_str(&tail.normal_text);
        assert_eq!(reasoning, "reason");
        assert_eq!(normal, "answer");
    }

    #[test]
    fn unary_split_passes_text_through_without_a_parser() {
        let (reasoning, normal) = split_reasoning_unary(None, "<think>kept as text</think>", &[1]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "<think>kept as text</think>");
    }

    /// REASONING_P1: MiniMax M3's implicit-tool-start recovery buffers the
    /// answer text until a boundary establishes the mode; with no opener the
    /// whole buffer is released as normal text only at `finish`. The chat
    /// terminal flush must emit the normal half of the tail.
    #[test]
    fn streaming_tail_releases_normal_text_only_at_finish() {
        let mut splitter = ReasoningStreamSplitter::new(Some("minimax_m3"));
        let (reasoning, normal) = splitter.split("The answer is", &[]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "", "M3 holds the ambiguous prefix until a boundary");
        let (reasoning, normal) = splitter.split(" 42", &[]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "");
        let (reasoning, normal) = splitter.finish();
        assert_eq!(reasoning, "");
        assert_eq!(normal, "The answer is 42");
    }

    #[test]
    fn streaming_tail_releases_reasoning_after_marker_boundary() {
        let mut splitter = ReasoningStreamSplitter::new(Some("minimax_m3"));
        let (reasoning, normal) = splitter.split("<mm:think>think", &[]);
        assert_eq!(reasoning, "think");
        assert_eq!(normal, "");
        let (reasoning, normal) = splitter.split(" hard</mm:think>", &[]);
        assert_eq!(reasoning, " hard");
        assert_eq!(normal, "");
        let (reasoning, normal) = splitter.finish();
        assert_eq!(reasoning, "");
        assert_eq!(normal, "");
    }

    /// Prompt-opened Qwen: an explicit close routes the remainder to normal
    /// across frames (the existing closed-answer behavior must survive).
    #[test]
    fn prompt_opened_closed_answer_routes_remainder() {
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(
            opened.push("plan it"),
            ("plan it".to_string(), String::new())
        );
        assert_eq!(
            opened.push("\x3c/think\x3eThe answer"),
            (String::new(), "The answer".to_string())
        );
        assert_eq!(opened.finish(), (String::new(), String::new()));
    }

    /// A genuine coder envelope confirms implicit close — opener and header
    /// split across three frames, with the whole tool opening emitted on the
    /// normal channel once confirmed.
    #[test]
    fn prompt_opened_implicit_close_across_chunks() {
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(
            opened.push("think this\x3ctool"),
            ("think this".to_string(), String::new())
        );
        assert_eq!(
            opened.push("_call>\n\x3cfunctio"),
            (String::new(), String::new()),
            "an incomplete header must not leak"
        );
        let (reasoning, normal) = opened.push("n=calc\x3e\n\x3cparameter=x\x3e42");
        assert_eq!(reasoning, "");
        assert_eq!(
            normal,
            "\x3ctool_call\x3e\n\x3cfunction=calc\x3e\n\x3cparameter=x\x3e42"
        );
        assert_eq!(opened.finish(), (String::new(), String::new()));
    }

    /// Bare or malformed tags are reasoning content, never an implicit close;
    /// an envelope that never confirms stays reasoning through the terminal
    /// flush (unary takes the same path).
    #[test]
    fn prompt_opened_bare_tag_and_incomplete_header_stay_reasoning() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "note \x3ctool_call\x3e here is plain prose",
            &[],
        );
        assert_eq!(reasoning, "note \x3ctool_call\x3e here is plain prose");
        assert_eq!(normal, "");
        let mut opened = Qwen3PromptOpened::new();
        // The text before an undecided candidate streams early; the held
        // candidate itself is released as reasoning at the terminal flush.
        let (mut reasoning, _) = opened.push("why\x3ctool_call>\n\x3cfunction=na");
        let (tail, normal) = opened.finish();
        reasoning.push_str(&tail);
        assert_eq!(reasoning, "why\x3ctool_call\x3e\n\x3cfunction=na");
        assert_eq!(normal, "");
    }

    /// A quoted example of an envelope inside reasoning must not close it;
    /// a re-emitted opener the prompt already wrote is swallowed.
    #[test]
    fn prompt_opened_quoted_examples_do_not_close() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "see `\x3ctool_call\x3e\n\x3cfunction=x\x3e\x3c/function\x3e` for the shape\x3c/think\x3eanswer",
            &[],
        );
        assert_eq!(
            reasoning,
            "see `\x3ctool_call\x3e\n\x3cfunction=x\x3e\x3c/function\x3e` for the shape"
        );
        assert_eq!(normal, "answer");
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(
            opened.push("\x3cthink\x3emore"),
            ("more".to_string(), String::new())
        );
    }

    /// R4#1: a multi-byte character straddling the function header's length
    /// must not panic the byte-slice compare.
    #[test]
    fn prompt_opened_header_compare_is_utf8_safe() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "note \x3ctool_call\x3eabcdefghi\u{e9} is not a header at all",
            &[],
        );
        assert_eq!(
            reasoning,
            "note \x3ctool_call\x3eabcdefghi\u{e9} is not a header at all"
        );
        assert_eq!(normal, "");
    }

    /// R4#2: an empty then split first frame must not leak a re-emitted
    /// opening delimiter into either channel.
    #[test]
    fn prompt_opened_swallows_opener_split_across_frames() {
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(opened.push(""), (String::new(), String::new()));
        assert_eq!(opened.push("\x3cthi"), (String::new(), String::new()));
        assert_eq!(opened.push("nk>more"), ("more".to_string(), String::new()));
        assert_eq!(opened.finish(), (String::new(), String::new()));
    }

    /// R4#3: quote masking applies to tool starts only, and an active fence
    /// takes no nested inline span; a lone backtick before the real close
    /// must not swallow the answer.
    #[test]
    fn prompt_opened_lone_backtick_before_close_keeps_answer() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "see this`\x3c/think\x3eAnswer",
            &[],
        );
        assert_eq!(reasoning, "see this`");
        assert_eq!(normal, "Answer");
    }

    /// R4#4: a completed JSON example is rejected by the FIRST-value decode,
    /// not by parsing the whole suffix, so reasoning continues past it and
    /// the real close still routes the answer.
    #[test]
    fn prompt_opened_completed_json_example_then_real_close() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "Example: \x3ctool_call\x3e{\"name\":\"ping\"}\x3c/tool_call\x3e but no call\x3c/think\x3eAnswer",
            &[],
        );
        assert_eq!(
            reasoning,
            "Example: \x3ctool_call\x3e{\"name\":\"ping\"}\x3c/tool_call\x3e but no call"
        );
        assert_eq!(normal, "Answer");
    }

    /// R4#5 (pinned): a completed function example before a real close stays
    /// reasoning; the close is authoritative and the example is not an
    /// implicit transition.
    #[test]
    fn prompt_opened_function_example_then_real_close_stays_reasoning() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "Example: \x3ctool_call\x3e\x3cfunction=ping\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e but do not call it.\x3c/think\x3eAnswer",
            &[],
        );
        assert_eq!(
            reasoning,
            "Example: \x3ctool_call\x3e\x3cfunction=ping\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e but do not call it."
        );
        assert_eq!(normal, "Answer");
    }

    /// R4#5 counterpart: a literal close inside a later payload is the
    /// payload's own text; with no outside close the first confirmed
    /// envelope still interrupts.
    #[test]
    fn prompt_opened_literal_close_in_payload_still_interrupts() {
        let calls = "\x3ctool_call\x3e\x3cfunction=ping\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e\n\x3ctool_call\x3e\x3cfunction=echo\x3e\n\x3cparameter=text\x3eliteral \x3c/think\x3e marker\x3c/parameter\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e";
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            &format!("use the tools\n{calls}"),
            &[],
        );
        assert_eq!(reasoning, "use the tools\n");
        assert_eq!(normal, calls);
    }

    #[test]
    fn finish_without_a_parser_is_empty() {
        let mut splitter = ReasoningStreamSplitter::new(None);
        let (reasoning, normal) = splitter.split("plain", &[]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "plain");
        let (reasoning, normal) = splitter.finish();
        assert_eq!(reasoning, "");
        assert_eq!(normal, "");
    }
}
