// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! LLM-summarized context compaction.
//!
//! Security and correctness invariants:
//! - Summaries are always inserted as a `ChatMessage::User` message framed as
//!   untrusted reference history, never `System` or `Developer`.
//! - Summarizer calls run with zero tools.
//! - Every transcript piece, prior summary, and optional `/compact <focus>` is
//!   redacted in full BEFORE any chunking or truncation so secrets straddling
//!   a boundary cannot leak prefixes.
//! - Returned summary text is redacted again before storage and bounded on a
//!   UTF-8 char boundary.
//! - Cut points never split an assistant `tool_calls` message from its `Tool`
//!   results.
//! - Chunk count, output length, and wall-clock timeout are hard-bounded, and
//!   failures or non-shrinking outputs leave the conversation untouched.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use openai_dive::v1::resources::chat::{
    ChatCompletionParametersBuilder, ChatMessage, ChatMessageContent, ChatMessageContentPart,
};
use serde::{Deserialize, Serialize};
use shai_llm::client::LlmClient;
use tokio_util::sync::CancellationToken;

use crate::advisor::redact::Redactor;
use crate::agent::agent::ToolCallInfo;
use crate::config::agent::CompactionConfig;
use crate::config::model_switch;

use super::summary_prompt::{
    build_summary_user_message, SUMMARY_MESSAGE_PREFIX, SUMMARY_SYSTEM_PROMPT,
};

/// Conservative characters-per-token estimate used when provider usage is
/// absent or when sizing tails and summaries.
pub const CHARS_PER_TOKEN_ESTIMATE: usize = 3;

/// Hard cap on the number of summarizer LLM calls per compaction.
pub const MAX_CHUNKS_PER_COMPACTION: usize = 8;

/// Default per-chunk character budget when `max_context_tokens` is unset.
pub const DEFAULT_CHUNK_CHARS: usize = 24_000;

/// Minimum and maximum per-chunk character budget derived from a context window.
const MIN_CHUNK_CHARS: usize = 4_000;
const MAX_CHUNK_CHARS: usize = 48_000;

/// Maximum bytes kept for optional `/compact <focus>` text (UTF-8 safe).
pub const MAX_FOCUS_CHARS: usize = 500;

/// Maximum bytes kept for a stored summary body (UTF-8 safe).
pub const MAX_SUMMARY_OUTPUT_CHARS: usize = 16_000;

/// Explicit `max_tokens` requested on every summarizer call.
pub const SUMMARY_MAX_TOKENS: u32 = 4_096;

/// Maximum bytes kept for any emitted failure reason (UTF-8 safe).
pub const MAX_REASON_CHARS: usize = 200;

/// Minimum backoff step in tokens after an automatic compaction failure.
const MIN_BACKOFF_TOKENS: usize = 1_000;

/// Why LLM summarization was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactionTrigger {
    Auto,
    Overflow,
    Manual,
}

impl fmt::Display for CompactionTrigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompactionTrigger::Auto => f.write_str("auto"),
            CompactionTrigger::Overflow => f.write_str("overflow"),
            CompactionTrigger::Manual => f.write_str("manual"),
        }
    }
}

/// Outcome of a successful summarization, ready to swap into `AgentCore`.
#[derive(Clone)]
pub struct SummarizeSuccess {
    pub new_trace: Vec<ChatMessage>,
    pub messages_before: usize,
    pub messages_after: usize,
    pub tokens_before: usize,
    pub tokens_after_estimate: usize,
    /// Already redacted `<provider>/<model>` (plus optional role) label.
    pub summarizer: String,
    pub chunks_used: usize,
}

impl fmt::Debug for SummarizeSuccess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never include trace contents or summary text in Debug output.
        f.debug_struct("SummarizeSuccess")
            .field("messages_before", &self.messages_before)
            .field("messages_after", &self.messages_after)
            .field("tokens_before", &self.tokens_before)
            .field("tokens_after_estimate", &self.tokens_after_estimate)
            .field("summarizer", &model_switch::redact(&self.summarizer))
            .field("chunks_used", &self.chunks_used)
            .finish()
    }
}

/// Failure modes for LLM summarization.
///
/// Raw provider error bodies are intentionally NOT stored here so they can
/// never leak into events, notices, logs, or `Debug` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummarizeFailure {
    NothingToCompact,
    NoModelClient,
    RoleConfig(String),
    Cancelled,
    TimedOut(u64),
    RequestFailed,
    EmptySummary,
    NotSmaller,
    WindowTooSmall,
}

impl SummarizeFailure {
    /// Short, single-line, redacted, length-bounded reason safe for events,
    /// notices, logs, and `Debug`.
    pub fn public_reason(&self, known_secrets: &[String]) -> String {
        let raw = match self {
            SummarizeFailure::NothingToCompact => {
                "nothing older than the recent window to compact".to_string()
            }
            SummarizeFailure::NoModelClient => {
                "no model client available for summarization".to_string()
            }
            SummarizeFailure::RoleConfig(msg) => msg.clone(),
            SummarizeFailure::Cancelled => "compaction cancelled".to_string(),
            SummarizeFailure::TimedOut(secs) => {
                format!("summarizer request timed out after {}s", secs)
            }
            SummarizeFailure::RequestFailed => "summarizer request failed".to_string(),
            SummarizeFailure::EmptySummary => "summarizer returned an empty summary".to_string(),
            SummarizeFailure::NotSmaller => {
                "summary was not smaller than the replaced messages".to_string()
            }
            SummarizeFailure::WindowTooSmall => {
                "context window too small for a summarizer request".to_string()
            }
        };
        bound_reason(&raw, known_secrets)
    }
}

/// Truncate `text` to at most `max_bytes` on a valid UTF-8 char boundary.
pub fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Redact, flatten to one line, and length-bound a reason or notice field.
pub fn bound_reason(text: &str, known_secrets: &[String]) -> String {
    let redacted = model_switch::redact_with(text, known_secrets);
    let single_line: String = redacted.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.len() <= MAX_REASON_CHARS {
        single_line
    } else {
        let cut = truncate_utf8(&single_line, MAX_REASON_CHARS.saturating_sub(3));
        format!("{}...", cut.trim_end())
    }
}

/// Return the summary body if `msg` is a prior LLM-generated summary message.
pub fn is_summary_message(msg: &ChatMessage) -> Option<&str> {
    match msg {
        ChatMessage::User {
            content: ChatMessageContent::Text(text),
            ..
        } => text.strip_prefix(SUMMARY_MESSAGE_PREFIX),
        _ => None,
    }
}

/// The text of a message content: plain text, or the text parts of a content
/// array joined by newlines. Non-text parts (images, audio) are represented by
/// a short placeholder so they are not silently dropped.
pub(crate) fn content_text(content: &ChatMessageContent) -> Option<String> {
    match content {
        ChatMessageContent::Text(text) => Some(text.clone()),
        ChatMessageContent::ContentPart(parts) => {
            let pieces: Vec<String> = parts
                .iter()
                .map(|part| match part {
                    ChatMessageContentPart::Text(t) => t.text.clone(),
                    ChatMessageContentPart::Image(_) => "[image]".to_string(),
                    ChatMessageContentPart::Audio(_) => "[audio]".to_string(),
                })
                .collect();
            if pieces.is_empty() {
                None
            } else {
                Some(pieces.join("\n"))
            }
        }
        ChatMessageContent::None => None,
    }
}

/// Estimate the character length of one message, including tool call names and
/// JSON arguments.
pub fn estimate_message_chars(msg: &ChatMessage) -> usize {
    match msg {
        ChatMessage::System { content, .. }
        | ChatMessage::User { content, .. }
        | ChatMessage::Tool { content, .. }
        | ChatMessage::Developer { content, .. } => {
            content_text(content).map(|s| s.len()).unwrap_or(0)
        }
        ChatMessage::Assistant {
            content,
            tool_calls,
            ..
        } => {
            let text_len = content
                .as_ref()
                .and_then(content_text)
                .map(|s| s.len())
                .unwrap_or(0);
            let calls_len: usize = tool_calls
                .as_ref()
                .map(|calls| {
                    calls
                        .iter()
                        .map(|c| c.function.name.len() + c.function.arguments.len() + 16)
                        .sum()
                })
                .unwrap_or(0);
            text_len + calls_len
        }
    }
}

/// Estimate total character length of a trace.
pub fn estimate_trace_chars(trace: &[ChatMessage]) -> usize {
    trace.iter().map(estimate_message_chars).sum()
}

/// Estimate token count of a trace from character length.
pub fn estimate_trace_tokens(trace: &[ChatMessage]) -> usize {
    estimate_trace_chars(trace).div_ceil(CHARS_PER_TOKEN_ESTIMATE)
}

/// Whether automatic threshold compaction should run right now.
///
/// Requires BOTH `config.auto_summarize` AND `config.max_context_tokens`,
/// and respects any active failure/non-shrinking backoff floor.
pub fn should_auto_summarize(
    config: &CompactionConfig,
    current_tokens: usize,
    backoff_until_tokens: Option<usize>,
) -> bool {
    if !config.auto_summarize {
        return false;
    }
    let Some(max_ctx) = config.max_context_tokens else {
        return false;
    };
    if max_ctx == 0 {
        return false;
    }
    let pct = (config.summarize_threshold_percent as usize).clamp(50, 95);
    let threshold = max_ctx.saturating_mul(pct) / 100;
    if current_tokens < threshold {
        return false;
    }
    if let Some(floor) = backoff_until_tokens {
        if current_tokens < floor {
            return false;
        }
    }
    true
}

/// Compute the next backoff floor after an automatic compaction failure or
/// non-shrinking summary: require at least +5% of the context window (min 1000
/// tokens) before retrying automatically.
pub fn next_backoff_floor(current_tokens: usize, max_context_tokens: Option<usize>) -> usize {
    let step = max_context_tokens
        .map(|m| m.saturating_mul(5) / 100)
        .unwrap_or(MIN_BACKOFF_TOKENS)
        .max(MIN_BACKOFF_TOKENS);
    current_tokens.saturating_add(step)
}

/// Effective tail budget in tokens, capped at 40% of `max_context_tokens` when
/// a context window is configured.
pub fn effective_keep_recent_tokens(
    keep_recent_tokens: usize,
    max_context_tokens: Option<usize>,
) -> usize {
    match max_context_tokens {
        Some(max_ctx) if max_ctx > 0 => keep_recent_tokens.min(max_ctx.saturating_mul(40) / 100),
        _ => keep_recent_tokens,
    }
}

/// Output tokens requested for one summarizer call.
///
/// At most SUMMARY_MAX_TOKENS, and for a configured window at most a quarter
/// of it, so that a small window always leaves room for the prompt and the
/// request never fails only because max_tokens is not below the window.
pub fn summary_max_tokens(max_context_tokens: Option<usize>) -> u32 {
    match max_context_tokens {
        Some(max_ctx) if max_ctx > 0 => {
            let quarter = (max_ctx / 4).max(1);
            quarter.min(SUMMARY_MAX_TOKENS as usize) as u32
        }
        _ => SUMMARY_MAX_TOKENS,
    }
}

/// Upper bound on how much delimiter escaping can expand text: each '<' or
/// '>' becomes a four-character entity, so escaped text is at most four
/// times as long as the original.
const ESCAPE_EXPANSION_BOUND: usize = 4;

/// Smallest transcript chunk worth sending: more than the truncation marker,
/// so a request always carries real transcript content.
const MIN_USEFUL_CHUNK_CHARS: usize = TRUNCATION_MARKER.len() + 64;

/// Characters reserved for everything in a summarizer request other than the
/// transcript chunk and the prior summary: the system prompt, the message
/// framing, and the focus text (bounded by MAX_FOCUS_CHARS, allowing for
/// delimiter escaping).
fn fixed_overhead_chars() -> usize {
    const FRAMING_CHARS: usize = 512;
    SUMMARY_SYSTEM_PROMPT.len() + ESCAPE_EXPANSION_BOUND * MAX_FOCUS_CHARS + FRAMING_CHARS
}

/// Characters available for the transcript chunk and the prior summary in
/// one summarizer request: the window minus the requested output and the
/// fixed overhead.
fn request_room_chars(max_context_tokens: usize) -> usize {
    let window_chars = max_context_tokens.saturating_mul(CHARS_PER_TOKEN_ESTIMATE);
    let output_chars = (summary_max_tokens(Some(max_context_tokens)) as usize)
        .saturating_mul(CHARS_PER_TOKEN_ESTIMATE);
    window_chars
        .saturating_sub(output_chars)
        .saturating_sub(fixed_overhead_chars())
}

/// Upper bound on the escaped length of a prior summary of len bytes.
fn escaped_bound(len: usize) -> usize {
    len.saturating_mul(ESCAPE_EXPANSION_BOUND)
}

/// Escaped characters reserved for the summary carried into a request: the
/// prior summary, or the rolling summary produced by earlier chunks.
///
/// At least the escaped length of the actual prior summary, and always at
/// least half of the request room (capped at the escaped stored-summary
/// bound), so that later chunks always have substantial room for the rolling
/// summary even when there was no prior summary.
fn summary_reserve_chars(max_context_tokens: usize, prior_summary: Option<&str>) -> usize {
    let room = request_room_chars(max_context_tokens);
    let guaranteed = (room / 2).min(escaped_bound(MAX_SUMMARY_OUTPUT_CHARS));
    let prior = prior_summary.map_or(0, |p| escaped_bound(p.len()));
    guaranteed.max(prior)
}

/// Characters available for the transcript chunk in one summarizer request
/// once the rolling summary reserve is set aside.
pub fn available_input_chars(max_context_tokens: usize, prior_summary: Option<&str>) -> usize {
    request_room_chars(max_context_tokens)
        .saturating_sub(summary_reserve_chars(max_context_tokens, prior_summary))
        / ESCAPE_EXPANSION_BOUND
}

/// Fit a prior summary into the rolling summary reserve of a configured
/// window.
///
/// Returns the prior summary unchanged when it fits the reserve, otherwise a
/// prefix of it (cut on a character boundary) that fits. Returns None when
/// the window leaves no room for a useful chunk beside the reserve.
fn fit_prior_summary(
    max_context_tokens: usize,
    prior_summary: Option<String>,
) -> Option<Option<String>> {
    if available_input_chars(max_context_tokens, None) < MIN_USEFUL_CHUNK_CHARS {
        return None;
    }
    let reserve = summary_reserve_chars(max_context_tokens, None);
    Some(match prior_summary {
        Some(prev) if escaped_bound(prev.len()) > reserve => {
            let cut = truncate_utf8(&prev, reserve / ESCAPE_EXPANSION_BOUND)
                .trim_end()
                .to_string();
            if cut.is_empty() {
                None
            } else {
                Some(cut)
            }
        }
        other => other,
    })
}

/// Per-chunk character budget for the summarizer.
///
/// With a configured window, the budget is about half the window, kept within
/// MIN_CHUNK_CHARS..=MAX_CHUNK_CHARS only while the window has room, and never
/// above the input room left after reserving the requested output, the fixed
/// prompt overhead, and the rolling summary reserve (at least half of the
/// request room, or the actual prior summary when larger, allowing for
/// delimiter escaping). The reserve guarantees that every later chunk can
/// carry a substantial rolling summary. Returns None when a configured
/// window leaves no room for a useful chunk, so compaction fails instead of
/// sending fragments.
pub fn chunk_char_budget(
    max_context_tokens: Option<usize>,
    prior_summary: Option<&str>,
) -> Option<usize> {
    match max_context_tokens {
        Some(max_ctx) if max_ctx > 0 => {
            let available = available_input_chars(max_ctx, prior_summary);
            if available < MIN_USEFUL_CHUNK_CHARS {
                return None;
            }
            // Roughly half the context window in characters, clamped to safe bounds.
            let half_window_chars = max_ctx.saturating_mul(CHARS_PER_TOKEN_ESTIMATE) / 2;
            let desired = half_window_chars.clamp(MIN_CHUNK_CHARS, MAX_CHUNK_CHARS);
            Some(desired.min(available))
        }
        _ => Some(DEFAULT_CHUNK_CHARS),
    }
}

/// Result of splitting a trace at a tool-call-safe boundary.
#[derive(Debug, Clone)]
pub struct TraceSplit {
    pub leading_system: Vec<ChatMessage>,
    pub prior_summary: Option<String>,
    pub middle: Vec<ChatMessage>,
    pub tail: Vec<ChatMessage>,
}

/// Group messages into indivisible units so an assistant message with
/// `tool_calls` is NEVER separated from its following `Tool` results.
fn group_atomic_turns(messages: &[ChatMessage]) -> Vec<Vec<ChatMessage>> {
    let mut groups: Vec<Vec<ChatMessage>> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        match &messages[i] {
            ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } if !calls.is_empty() => {
                let mut group = vec![messages[i].clone()];
                i += 1;
                while i < messages.len() && matches!(messages[i], ChatMessage::Tool { .. }) {
                    group.push(messages[i].clone());
                    i += 1;
                }
                groups.push(group);
            }
            ChatMessage::Tool { .. } => {
                // Defensively attach any stray Tool message to the previous
                // group so a tail can never begin with an orphan Tool message.
                if let Some(prev) = groups.last_mut() {
                    prev.push(messages[i].clone());
                } else {
                    groups.push(vec![messages[i].clone()]);
                }
                i += 1;
            }
            _ => {
                groups.push(vec![messages[i].clone()]);
                i += 1;
            }
        }
    }
    groups
}

/// Split `trace` into (leading system messages, optional prior summary, middle
/// messages to summarize, recent tail to keep verbatim).
///
/// Guarantees:
/// - Leading `System` messages (if any) are preserved verbatim.
/// - An existing summary message immediately following them is extracted as
///   `prior_summary` so re-compaction rolls knowledge forward.
/// - The cut point falls strictly between atomic turn groups, so `tail` never
///   starts with an orphan `ChatMessage::Tool` and never separates an
///   assistant `tool_calls` message from its `Tool` results.
/// - Returns `None` when there are no middle messages to summarize.
pub fn split_trace_safely(
    trace: &[ChatMessage],
    keep_recent_tokens: usize,
    max_context_tokens: Option<usize>,
) -> Option<TraceSplit> {
    let mut idx = 0;
    let mut leading_system = Vec::new();
    while idx < trace.len() && matches!(trace[idx], ChatMessage::System { .. }) {
        leading_system.push(trace[idx].clone());
        idx += 1;
    }

    let mut prior_summary = None;
    if idx < trace.len() {
        if let Some(body) = is_summary_message(&trace[idx]) {
            prior_summary = Some(body.to_string());
            idx += 1;
        }
    }

    let groups = group_atomic_turns(&trace[idx..]);
    if groups.len() < 2 {
        return None;
    }

    let keep_budget = effective_keep_recent_tokens(keep_recent_tokens, max_context_tokens);

    // Always keep at least the final atomic group so the most recent turn or
    // tool round stays verbatim; accumulate earlier groups while within budget.
    let mut kept_groups = 1usize;
    let mut tail_tokens = estimate_trace_tokens(&groups[groups.len() - 1]);
    for group in groups[..groups.len() - 1].iter().rev() {
        // Leave at least 1 group for the middle.
        if kept_groups + 1 >= groups.len() {
            break;
        }
        let g_tokens = estimate_trace_tokens(group);
        if tail_tokens.saturating_add(g_tokens) > keep_budget {
            break;
        }
        tail_tokens = tail_tokens.saturating_add(g_tokens);
        kept_groups += 1;
    }

    let split_at = groups.len() - kept_groups;
    if split_at == 0 {
        return None;
    }

    let middle: Vec<ChatMessage> = groups[..split_at].iter().flatten().cloned().collect();
    let tail: Vec<ChatMessage> = groups[split_at..].iter().flatten().cloned().collect();

    if middle.is_empty() {
        return None;
    }

    // Defensive check: tail must never begin with a Tool message.
    debug_assert!(!matches!(tail.first(), Some(ChatMessage::Tool { .. })));

    Some(TraceSplit {
        leading_system,
        prior_summary,
        middle,
        tail,
    })
}

/// Build a `Redactor` covering `redaction_secrets`, `display_secrets`,
/// recognizable credential patterns, and secret-looking values of the
/// process environment (same rule as the advisor redactor).
pub(crate) fn build_compaction_redactor(
    redaction_secrets: &[(String, String)],
    display_secrets: &[String],
) -> Redactor {
    let settings = redaction_secrets
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .chain(
            display_secrets
                .iter()
                .map(|v| ("CONFIG_SECRET", v.as_str())),
        );
    // Defense in depth, as the advisor does: also treat secret-looking values
    // of the process environment as known, so that a secret that only lives in
    // the environment (and has no recognizable prefix) cannot be sent to a
    // summarizer on another provider.
    let environment = std::env::vars_os().map(|(name, value)| {
        (
            name.to_string_lossy().into_owned(),
            value.to_string_lossy().into_owned(),
        )
    });
    let cwd = std::env::current_dir().unwrap_or_default();
    let public = [cwd.to_string_lossy().into_owned()];
    let public: Vec<&str> = public.iter().map(String::as_str).collect();
    Redactor::new(settings, environment, &public)
}

/// Redact `text` using both the advisor `Redactor` (private keys, URL
/// credentials, JSON-escaped secrets, base64/hex forms, secret shapes,
/// assignments) and `model_switch::redact_with` (exact configured values,
/// including short whole-name values).
/// Prefixed keys glued to the end of a word (no word boundary before the
/// prefix), which the word-boundary patterns of the advisor and display
/// redactors do not match.
static EMBEDDED_PREFIXED_KEY: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
    regex::Regex::new(
        r"(?i)[A-Za-z0-9](?:sk|pk|rk)[-_](?:live[-_]|test[-_])?[A-Za-z0-9_\-]{8,}|[A-Za-z0-9](?:gh[pousr]_|github_pat_|glpat-|xox[abprs]-)[A-Za-z0-9_\-]{8,}",
    )
    .expect("embedded key regex compiles")
});

pub(crate) fn redact_text(text: &str, redactor: &Redactor, display_secrets: &[String]) -> String {
    let pass1 = redactor.redact(text);
    let pass2 = model_switch::redact_with(&pass1, display_secrets);
    EMBEDDED_PREFIXED_KEY
        .replace_all(&pass2, |caps: &regex::Captures<'_>| {
            let m = &caps[0];
            let first = m.chars().next().map(char::len_utf8).unwrap_or(1);
            format!("{}[redacted]", &m[..first])
        })
        .into_owned()
}

/// Sanitize optional `/compact <focus>`: redact in full BEFORE truncating to
/// `MAX_FOCUS_CHARS` on a UTF-8 char boundary.
pub(crate) fn sanitize_focus(
    focus: Option<&str>,
    redactor: &Redactor,
    display_secrets: &[String],
) -> Option<String> {
    let raw = focus?.trim();
    if raw.is_empty() {
        return None;
    }
    let redacted = redact_text(raw, redactor, display_secrets);
    let bounded = truncate_utf8(redacted.trim(), MAX_FOCUS_CHARS).trim();
    if bounded.is_empty() {
        None
    } else {
        Some(bounded.to_string())
    }
}

/// Serialize `middle` messages into per-message text entries, redacting EVERY
/// piece in full BEFORE any truncation or chunking.
pub(crate) fn render_redacted_entries(
    middle: &[ChatMessage],
    tool_metadata: &HashMap<String, ToolCallInfo>,
    redactor: &Redactor,
    display_secrets: &[String],
) -> Vec<String> {
    let mut entries = Vec::with_capacity(middle.len());
    for (idx, msg) in middle.iter().enumerate() {
        let turn = idx + 1;
        match msg {
            ChatMessage::User { content, .. } => {
                if let Some(text) = content_text(content) {
                    let text = text.as_str();
                    let clean = redact_text(text, redactor, display_secrets);
                    entries.push(format!(
                        "[item {} | user]
{}",
                        turn, clean
                    ));
                }
            }
            ChatMessage::Assistant {
                content,
                tool_calls,
                ..
            } => {
                let mut parts = Vec::new();
                if let Some(text) = content.as_ref().and_then(content_text) {
                    let text = text.as_str();
                    if !text.trim().is_empty() {
                        let clean = redact_text(text, redactor, display_secrets);
                        parts.push(format!(
                            "[item {} | assistant]
{}",
                            turn, clean
                        ));
                    }
                }
                if let Some(calls) = tool_calls {
                    for call in calls {
                        let name = redact_text(&call.function.name, redactor, display_secrets);
                        let args = redact_text(&call.function.arguments, redactor, display_secrets);
                        parts.push(format!(
                            "[item {} | assistant_tool_call] {}({})",
                            turn, name, args
                        ));
                    }
                }
                if !parts.is_empty() {
                    entries.push(parts.join(
                        "
",
                    ));
                }
            }
            ChatMessage::Tool {
                tool_call_id,
                content,
            } => {
                let tool_name = tool_metadata
                    .get(tool_call_id)
                    .map(|info| redact_text(&info.tool_name, redactor, display_secrets))
                    .unwrap_or_else(|| "tool".to_string());
                if let Some(text) = content_text(content) {
                    let text = text.as_str();
                    let clean = redact_text(text, redactor, display_secrets);
                    entries.push(format!(
                        "[item {} | tool_result name={}]
{}",
                        turn, tool_name, clean
                    ));
                }
            }
            ChatMessage::System { content, .. } | ChatMessage::Developer { content, .. } => {
                if let Some(text) = content_text(content) {
                    let text = text.as_str();
                    let clean = redact_text(text, redactor, display_secrets);
                    entries.push(format!(
                        "[item {} | note]
{}",
                        turn, clean
                    ));
                }
            }
        }
    }
    entries
}

/// Pack already-redacted entries into at most `max_chunks` chunks, each at most
/// `chunk_budget` bytes (UTF-8 char-boundary safe).
///
/// Because `entries` are ALREADY redacted before entering this function, any
/// trimming, splitting or joining here can never expose a partial secret.
///
/// No entry is ever dropped silently:
///
/// * when everything fits, entries are kept as they are;
/// * otherwise each entry is shortened toward its fair share of the total
///   budget, but never below its header line (which carries the entry's item
///   number and kind), so every entry stays represented;
/// * if even the headers cannot all fit (very many entries), the OLDEST
///   entries are left out and replaced by one explicit
///   `[omitted N earlier entries]` marker; the most recent entries are kept.
///
/// The kept entries are joined and then split into chunks that fill the
/// budget exactly, so packing never wastes room at the end of a chunk and
/// never needs more chunks than the budget allows. If splitting multi-byte
/// text at character boundaries would still exceed `max_chunks`, the joined
/// text is shortened from its end and marked as truncated until it fits.
pub fn chunk_redacted_entries(
    entries: &[String],
    chunk_budget: usize,
    max_chunks: usize,
) -> Vec<String> {
    if entries.is_empty() || chunk_budget == 0 || max_chunks == 0 {
        return Vec::new();
    }
    let max_total = chunk_budget.saturating_mul(max_chunks);
    // The joined text holds one separator before every entry but the first.
    let separators = SEPARATOR
        .len()
        .saturating_mul(entries.len().saturating_sub(1));
    let content_budget = max_total.saturating_sub(separators);

    let raw_total: usize = entries.iter().map(String::len).sum();
    if raw_total <= content_budget {
        return split_joined_capped(&entries.join(SEPARATOR), chunk_budget, max_chunks);
    }

    // Shorten entries toward a fair share, keeping each header.
    let fair_share = content_budget / entries.len();
    let shortened: Vec<String> = entries
        .iter()
        .map(|entry| shorten_entry(entry, fair_share.max(header_len(entry))))
        .collect();
    let total: usize = shortened.iter().map(String::len).sum();
    if total <= content_budget {
        return split_joined_capped(&shortened.join(SEPARATOR), chunk_budget, max_chunks);
    }

    // Shorten every entry to its header line.
    let headers: Vec<String> = entries
        .iter()
        .map(|entry| shorten_entry(entry, header_len(entry)))
        .collect();
    let total: usize = headers.iter().map(String::len).sum();
    if total <= content_budget {
        return split_joined_capped(&headers.join(SEPARATOR), chunk_budget, max_chunks);
    }

    // Even the headers do not fit: leave out the oldest entries behind an
    // explicit omission marker and keep the most recent ones.
    let marker_reserve = OMISSION_MARKER_MAX_LEN + SEPARATOR.len();
    let room = max_total.saturating_sub(marker_reserve);
    let mut kept_start = headers.len();
    let mut used = 0usize;
    while kept_start > 0 {
        let candidate = &headers[kept_start - 1];
        let cost = candidate.len() + SEPARATOR.len();
        if used + cost > room {
            break;
        }
        used += cost;
        kept_start -= 1;
    }
    let mut joined = format!("[omitted {kept_start} earlier entries]");
    for entry in &headers[kept_start..] {
        joined.push_str(SEPARATOR);
        joined.push_str(entry);
    }
    split_joined_capped(&joined, chunk_budget, max_chunks)
}

/// Split joined text into at most the chunk limit. Splitting at UTF-8
/// boundaries can leave up to 3 bytes unused at the end of a chunk, so
/// multi-byte text can need more chunks than the byte budget suggests. When
/// that happens, the joined text is shortened from its end (the oldest
/// content comes first, so the most recent content is what gets cut) and
/// marked as truncated, until it fits within the limit. Nothing is dropped
/// without that marker.
fn split_joined_capped(joined: &str, chunk_budget: usize, max_chunks: usize) -> Vec<String> {
    let chunks = split_joined(joined, chunk_budget, max_chunks);
    if chunks.len() <= max_chunks {
        return chunks;
    }
    let marker = "\n...[truncated]";
    let mut keep = joined.len();
    loop {
        keep = keep.saturating_sub(3.max(chunk_budget / 64));
        let prefix = truncate_utf8(joined, keep);
        let mut candidate = prefix.to_string();
        candidate.push_str(marker);
        let chunks = split_joined(&candidate, chunk_budget, max_chunks);
        if chunks.len() <= max_chunks || keep == 0 {
            return chunks.into_iter().take(max_chunks).collect();
        }
    }
}

const SEPARATOR: &str = "\n\n";

/// Longest omission marker: `[omitted ` + digits + ` earlier entries]`.
const OMISSION_MARKER_MAX_LEN: usize = 48;

const TRUNCATION_MARKER: &str = "\n...[truncated]";

/// Longest header line kept whole when entries must be shortened.
const HEADER_FLOOR_MAX: usize = 64;

/// Length of the header line of a rendered entry (the `[item N | kind]` line),
/// capped so that a pathological header cannot defeat the budget.
fn header_len(entry: &str) -> usize {
    let len = entry.find('\n').unwrap_or(entry.len());
    len.min(HEADER_FLOOR_MAX)
}

/// `entry` shortened to at most `cap` bytes, with a truncation marker when it
/// fits, or cut plainly when the cap is too small for the marker.
fn shorten_entry(entry: &str, cap: usize) -> String {
    if entry.len() <= cap {
        return entry.to_string();
    }
    // Only add the marker when the prefix kept in front of it still holds the
    // whole header line; otherwise cut plainly, so a header is never clipped
    // to a stub.
    let keep = cap.saturating_sub(TRUNCATION_MARKER.len());
    if cap > TRUNCATION_MARKER.len() && keep >= header_len(entry) {
        format!("{}{}", truncate_utf8(entry, keep), TRUNCATION_MARKER)
    } else {
        truncate_utf8(entry, cap).to_string()
    }
}

/// Split joined text into consecutive chunks of at most `chunk_budget` bytes.
/// The callers size `joined` to at most `chunk_budget * max_chunks` bytes.
fn split_joined(joined: &str, chunk_budget: usize, _max_chunks: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut rest = joined;
    while !rest.is_empty() {
        if rest.len() <= chunk_budget {
            chunks.push(rest.to_string());
            break;
        }
        let head = truncate_utf8(rest, chunk_budget);
        // Never produce an empty piece (a multi-byte char wider than budget).
        let head = if head.is_empty() {
            let width = rest.chars().next().map(char::len_utf8).unwrap_or(1);
            &rest[..width]
        } else {
            head
        };
        chunks.push(head.to_string());
        rest = &rest[head.len()..];
    }
    // The chunk count is enforced by split_joined_capped.
    chunks
}

/// Parameters for running LLM summarization.
pub struct SummarizeParams<'a> {
    pub llm: Arc<LlmClient>,
    pub model: String,
    /// Already redacted `<provider>/<model>` (plus optional role) label.
    pub summarizer_label: String,
    pub trace: &'a [ChatMessage],
    pub tool_metadata: &'a HashMap<String, ToolCallInfo>,
    pub config: &'a CompactionConfig,
    pub tokens_before: usize,
    pub focus: Option<&'a str>,
    pub redaction_secrets: &'a [(String, String)],
    pub display_secrets: &'a [String],
    pub cancel_token: CancellationToken,
}

/// Run LLM summarization over the older portion of `params.trace`.
///
/// Pure with respect to `AgentCore`: never mutates the caller's trace. The
/// caller swaps `success.new_trace` atomically under a single write lock.
pub async fn summarize_trace(
    params: SummarizeParams<'_>,
) -> Result<SummarizeSuccess, SummarizeFailure> {
    let split = split_trace_safely(
        params.trace,
        params.config.keep_recent_tokens,
        params.config.max_context_tokens,
    )
    .ok_or(SummarizeFailure::NothingToCompact)?;

    let redactor = build_compaction_redactor(params.redaction_secrets, params.display_secrets);

    // Redact prior summary and focus BEFORE any truncation or chunking.
    let redacted_prior = split.prior_summary.as_deref().map(|prev| {
        let clean = redact_text(prev, &redactor, params.display_secrets);
        truncate_utf8(&clean, MAX_SUMMARY_OUTPUT_CHARS).to_string()
    });
    // Keep the prior summary within the room of a configured window, so a
    // summary restored from a larger window cannot push requests past it.
    let redacted_prior = match params.config.max_context_tokens {
        Some(max_ctx) if max_ctx > 0 => {
            fit_prior_summary(max_ctx, redacted_prior).ok_or(SummarizeFailure::WindowTooSmall)?
        }
        _ => redacted_prior,
    };
    let clean_focus = sanitize_focus(params.focus, &redactor, params.display_secrets);

    // Redact every middle message in full BEFORE chunking or cutting.
    let entries = render_redacted_entries(
        &split.middle,
        params.tool_metadata,
        &redactor,
        params.display_secrets,
    );
    if entries.is_empty() {
        return Err(SummarizeFailure::NothingToCompact);
    }

    let budget = chunk_char_budget(params.config.max_context_tokens, redacted_prior.as_deref())
        .ok_or(SummarizeFailure::WindowTooSmall)?;
    let chunks = chunk_redacted_entries(&entries, budget, MAX_CHUNKS_PER_COMPACTION);
    if chunks.is_empty() {
        return Err(SummarizeFailure::NothingToCompact);
    }

    let timeout_secs = params.config.summarize_timeout_secs.max(1);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    let total_chunks = chunks.len();
    let summary_reserve_prior = redacted_prior.clone();
    let mut running_summary = redacted_prior;

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        if params.cancel_token.is_cancelled() {
            return Err(SummarizeFailure::Cancelled);
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(SummarizeFailure::TimedOut(timeout_secs));
        }

        // Later chunks carry the summary produced so far. The chunk budget
        // reserved room for it, so it is kept whole up to the room left by
        // this chunk. A summary produced under a larger output allowance is
        // also bounded by the rolling summary reserve.
        let sent_summary = match params.config.max_context_tokens {
            Some(max_ctx) if max_ctx > 0 => {
                let room = request_room_chars(max_ctx).saturating_sub(escaped_bound(chunk.len()));
                let keep = room.min(
                    summary_reserve_chars(max_ctx, summary_reserve_prior.as_deref())
                        .max(escaped_bound(MAX_SUMMARY_OUTPUT_CHARS)),
                );
                running_summary.as_deref().map(|prev| {
                    truncate_utf8(prev, keep / ESCAPE_EXPANSION_BOUND)
                        .trim_end()
                        .to_string()
                })
            }
            _ => running_summary.clone(),
        };

        let user_content = build_summary_user_message(
            sent_summary.as_deref(),
            clean_focus.as_deref(),
            chunk,
            chunk_idx,
            total_chunks,
        );

        // Zero tools: request is built without tools and sent via llm.chat().
        let request = ChatCompletionParametersBuilder::default()
            .model(&params.model)
            .messages(vec![
                ChatMessage::System {
                    content: ChatMessageContent::Text(SUMMARY_SYSTEM_PROMPT.to_string()),
                    name: None,
                },
                ChatMessage::User {
                    content: ChatMessageContent::Text(user_content),
                    name: None,
                },
            ])
            .temperature(0.1_f32)
            .max_tokens(summary_max_tokens(params.config.max_context_tokens))
            .build()
            .map_err(|_| SummarizeFailure::RequestFailed)?;

        let response = tokio::select! {
            biased;
            _ = params.cancel_token.cancelled() => {
                return Err(SummarizeFailure::Cancelled);
            }
            res = tokio::time::timeout(remaining, params.llm.chat(request)) => {
                match res {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(_)) => return Err(SummarizeFailure::RequestFailed),
                    Err(_) => return Err(SummarizeFailure::TimedOut(timeout_secs)),
                }
            }
        };

        let raw_summary = response
            .choices
            .first()
            .and_then(|choice| match &choice.message {
                ChatMessage::Assistant {
                    content: Some(ChatMessageContent::Text(text)),
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(SummarizeFailure::EmptySummary)?;

        // Redact the returned summary before storing or feeding to next chunk.
        let clean_summary = redact_text(raw_summary, &redactor, params.display_secrets);
        let bounded_summary = truncate_utf8(clean_summary.trim(), MAX_SUMMARY_OUTPUT_CHARS).trim();
        if bounded_summary.is_empty() {
            return Err(SummarizeFailure::EmptySummary);
        }
        running_summary = Some(bounded_summary.to_string());
    }

    let final_summary = running_summary.ok_or(SummarizeFailure::EmptySummary)?;

    // Build the new trace: leading system messages (if any) + User summary + tail.
    // Summary is STRICTLY a User message, never System or Developer.
    let mut new_trace = Vec::with_capacity(split.leading_system.len() + 1 + split.tail.len());
    new_trace.extend(split.leading_system);
    new_trace.push(ChatMessage::User {
        content: ChatMessageContent::Text(format!("{}{}", SUMMARY_MESSAGE_PREFIX, final_summary)),
        name: None,
    });
    new_trace.extend(split.tail);

    let old_chars = estimate_trace_chars(params.trace);
    let new_chars = estimate_trace_chars(&new_trace);
    if new_chars >= old_chars {
        return Err(SummarizeFailure::NotSmaller);
    }

    let messages_before = params.trace.len();
    let messages_after = new_trace.len();
    let tokens_after_estimate = estimate_trace_tokens(&new_trace);

    Ok(SummarizeSuccess {
        new_trace,
        messages_before,
        messages_after,
        tokens_before: params.tokens_before,
        tokens_after_estimate,
        summarizer: model_switch::redact_with(&params.summarizer_label, params.display_secrets),
        chunks_used: total_chunks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::scripted_llm::{self, Reply, Script};
    use crate::runners::compacter::summary_prompt::escape_delimiters;

    fn user_msg(text: &str) -> ChatMessage {
        ChatMessage::User {
            content: ChatMessageContent::Text(text.to_string()),
            name: None,
        }
    }

    fn assistant_text(text: &str) -> ChatMessage {
        scripted_llm::text(text)
    }

    fn tool_msg(id: &str, text: &str) -> ChatMessage {
        ChatMessage::Tool {
            tool_call_id: id.to_string(),
            content: ChatMessageContent::Text(text.to_string()),
        }
    }

    #[test]
    fn should_auto_summarize_gates_and_backoff() {
        let mut cfg = CompactionConfig::default();
        // Default: max_context_tokens is None -> never auto-summarizes.
        assert!(!should_auto_summarize(&cfg, 100_000, None));

        cfg.max_context_tokens = Some(1_000);
        cfg.summarize_threshold_percent = 80;
        assert!(!should_auto_summarize(&cfg, 799, None));
        assert!(should_auto_summarize(&cfg, 800, None));

        // Backoff floor suppresses until reached.
        assert!(!should_auto_summarize(&cfg, 800, Some(850)));
        assert!(!should_auto_summarize(&cfg, 849, Some(850)));
        assert!(should_auto_summarize(&cfg, 850, Some(850)));

        // Hard off switch.
        cfg.auto_summarize = false;
        assert!(!should_auto_summarize(&cfg, 10_000, None));
    }

    #[test]
    fn split_trace_never_orphans_parallel_tool_results() {
        let call_a = scripted_llm::calls(&[
            ("read", serde_json::json!({"path": "a.rs"})),
            ("read", serde_json::json!({"path": "b.rs"})),
            ("read", serde_json::json!({"path": "c.rs"})),
        ]);
        let ids_a: Vec<String> = match &call_a {
            ChatMessage::Assistant {
                tool_calls: Some(c),
                ..
            } => c.iter().map(|tc| tc.id.clone()).collect(),
            _ => unreachable!(),
        };
        let call_b = scripted_llm::calls(&[
            ("bash", serde_json::json!({"command": "cargo test"})),
            ("read", serde_json::json!({"path": "d.rs"})),
        ]);
        let ids_b: Vec<String> = match &call_b {
            ChatMessage::Assistant {
                tool_calls: Some(c),
                ..
            } => c.iter().map(|tc| tc.id.clone()).collect(),
            _ => unreachable!(),
        };

        let trace = vec![
            user_msg("fix the bug"),
            call_a,
            tool_msg(&ids_a[0], &"a".repeat(300)),
            tool_msg(&ids_a[1], &"b".repeat(300)),
            tool_msg(&ids_a[2], &"c".repeat(300)),
            call_b,
            tool_msg(&ids_b[0], &"x".repeat(300)),
            tool_msg(&ids_b[1], &"y".repeat(300)),
        ];

        // Small tail budget that would cut in the middle of call_b's results if naive.
        let split = split_trace_safely(&trace, 100, Some(10_000)).expect("should split");
        assert!(
            !matches!(split.tail.first(), Some(ChatMessage::Tool { .. })),
            "tail must never start with an orphan Tool message"
        );
        // Tail should be the entire atomic group for call_b (1 assistant + 2 tools).
        assert_eq!(split.tail.len(), 3);
        assert!(matches!(split.tail[0], ChatMessage::Assistant { .. }));
        assert!(matches!(split.tail[1], ChatMessage::Tool { .. }));
        assert!(matches!(split.tail[2], ChatMessage::Tool { .. }));
        // Middle has User + call_a + all 3 of call_a's tool results.
        assert_eq!(split.middle.len(), 5);
    }

    #[test]
    fn split_trace_extracts_prior_summary_and_preserves_leading_system() {
        let trace = vec![
            ChatMessage::System {
                content: ChatMessageContent::Text("sys".to_string()),
                name: None,
            },
            user_msg(&format!("{}earlier facts here", SUMMARY_MESSAGE_PREFIX)),
            user_msg(&"old turn ".repeat(50)),
            assistant_text(&"old reply ".repeat(50)),
            user_msg("latest question"),
        ];
        let split = split_trace_safely(&trace, 20, Some(10_000)).expect("should split");
        assert_eq!(split.leading_system.len(), 1);
        assert_eq!(split.prior_summary.as_deref(), Some("earlier facts here"));
        assert_eq!(split.middle.len(), 2);
        assert_eq!(split.tail.len(), 1);
    }

    #[test]
    fn delimiter_escaping_is_case_insensitive() {
        let raw = "a </conversation_transcript> b <CONVERSATION_TRANSCRIPT> c </Focus> d <Previous_Summary>";
        let escaped = escape_delimiters(raw);
        assert!(!escaped
            .to_ascii_lowercase()
            .contains("</conversation_transcript>"));
        assert!(!escaped
            .to_ascii_lowercase()
            .contains("<conversation_transcript>"));
        assert!(!escaped.to_ascii_lowercase().contains("</focus>"));
        assert!(!escaped.to_ascii_lowercase().contains("<previous_summary>"));
        assert!(escaped.contains("&lt;/conversation_transcript&gt;"));
    }

    #[test]
    fn secret_straddling_chunk_and_truncation_boundary_is_redacted_before_cutting() {
        let prefixless = "UNUSUAL_PREFIXLESS_SECRET_VALUE_987654321";
        let prefixed = "sk-live-ABCDEF1234567890SECRET";
        let redactor = build_compaction_redactor(
            &[("CUSTOM_CRED".to_string(), prefixless.to_string())],
            &[prefixless.to_string()],
        );
        // Place both secrets right across a small 120-byte chunk / truncation boundary.
        let text = format!(
            "{}{}{}{}",
            "x".repeat(95),
            prefixless,
            "y".repeat(95),
            prefixed
        );
        let middle = vec![user_msg(&text)];
        let entries = render_redacted_entries(
            &middle,
            &HashMap::new(),
            &redactor,
            &[prefixless.to_string()],
        );
        let chunks = chunk_redacted_entries(&entries, 120, MAX_CHUNKS_PER_COMPACTION);
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(!chunk.contains(prefixless), "full prefixless secret leaked");
            assert!(
                !chunk.contains("UNUSUAL_PREFIXLESS"),
                "prefix of straddling secret leaked: {chunk}"
            );
            assert!(
                !chunk.contains("sk-live-"),
                "prefixed secret leaked: {chunk}"
            );
        }
    }

    #[test]
    fn chunk_cap_hard_bounds_calls() {
        let entries: Vec<String> = (0..40)
            .map(|i| {
                format!(
                    "[item {} | user]
{}",
                    i,
                    "a".repeat(20_000)
                )
            })
            .collect();
        let chunks = chunk_redacted_entries(&entries, 4_000, MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION);
        assert!(!chunks.is_empty());
        for c in &chunks {
            assert!(c.len() <= 4_000);
        }
    }

    #[tokio::test]
    async fn summarize_trace_security_invariants_user_role_zero_tools_focus_and_output_redaction() {
        let secret = "PREFIXLESS_SECRET_VALUE_424242";
        let script = Script::with_replies(vec![Reply::Message(assistant_text(&format!(
            "Goal: fix bug. Found key {} in config.",
            secret
        )))]);
        let llm = script.client("mock");

        let trace = vec![
            user_msg(&format!(
                "Please debug auth with {} and {}",
                secret,
                "context ".repeat(120)
            )),
            assistant_text(&"Investigated files ".repeat(120)),
            user_msg("now finish up"),
        ];

        let cfg = CompactionConfig {
            max_context_tokens: Some(10_000),
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let long_focus = format!("focus on {} {}", secret, "details ".repeat(100));

        let res = summarize_trace(SummarizeParams {
            llm,
            model: "mock-model".to_string(),
            summarizer_label: format!("mock/{}", secret),
            trace: &trace,
            tool_metadata: &HashMap::new(),
            config: &cfg,
            tokens_before: 1_200,
            focus: Some(&long_focus),
            redaction_secrets: &[("API_KEY".to_string(), secret.to_string())],
            display_secrets: &[secret.to_string()],
            cancel_token: CancellationToken::new(),
        })
        .await
        .expect("summarization should succeed");

        // 1. Zero tools offered to summarizer. The middle spans two chunks
        // because the chunk budget also reserves room for the rolling summary.
        let served = script.served();
        assert_eq!(served.len(), 2);
        for req in &served {
            assert!(req.tools.is_empty(), "summarizer must receive zero tools");
        }

        // 2. Focus is NEVER in System prompt; only in User message, redacted & bounded.
        let sys_text = match &served[0].messages[0] {
            ChatMessage::System {
                content: ChatMessageContent::Text(t),
                ..
            } => t,
            other => panic!("expected System message first, got {:?}", other),
        };
        assert_eq!(sys_text, SUMMARY_SYSTEM_PROMPT);
        assert!(!sys_text.contains("focus on"));
        assert!(!sys_text.contains(secret));

        let user_req_text = match &served[0].messages[1] {
            ChatMessage::User {
                content: ChatMessageContent::Text(t),
                ..
            } => t,
            other => panic!("expected User message second, got {:?}", other),
        };
        assert!(user_req_text.contains("<focus>"));
        assert!(user_req_text.contains("<conversation_transcript>"));
        assert!(
            !user_req_text.contains(secret),
            "input secret leaked to summarizer"
        );

        // 3. Stored summary is strictly a User message (never System/Developer) and output is redacted.
        assert!(
            res.new_trace.iter().all(|m| !matches!(
                m,
                ChatMessage::System { .. } | ChatMessage::Developer { .. }
            )),
            "summary must never be inserted as System or Developer"
        );
        let summary_body = is_summary_message(&res.new_trace[0])
            .expect("first message must be User summary message");
        assert!(
            !summary_body.contains(secret),
            "secret returned by summarizer must be redacted before storage"
        );
        assert!(
            !res.summarizer.contains(secret),
            "summarizer label must be redacted"
        );
    }

    #[tokio::test]
    async fn non_shrinking_summary_fails_without_producing_trace() {
        let script = Script::with_replies(vec![Reply::Message(assistant_text(
            &"very verbose summary ".repeat(50),
        ))]);
        let llm = script.client("mock");
        let trace = vec![user_msg("short old"), assistant_text("ok"), user_msg("now")];
        let cfg = CompactionConfig {
            keep_recent_tokens: 10,
            ..CompactionConfig::default()
        };
        let err = summarize_trace(SummarizeParams {
            llm,
            model: "mock-model".to_string(),
            summarizer_label: "mock/mock-model".to_string(),
            trace: &trace,
            tool_metadata: &HashMap::new(),
            config: &cfg,
            tokens_before: 50,
            focus: None,
            redaction_secrets: &[],
            display_secrets: &[],
            cancel_token: CancellationToken::new(),
        })
        .await
        .expect_err("non-shrinking summary must fail");
        assert_eq!(err, SummarizeFailure::NotSmaller);
    }

    #[test]
    fn events_debug_and_notices_redact_secrets_and_omit_raw_errors() {
        use crate::agent::{notice_text, AgentEvent, CompactStartOutcome};

        let secret = "sk-live-SUPERSECRETVALUE999";
        let ev_ok = AgentEvent::ContextSummarized {
            trigger: CompactionTrigger::Auto,
            messages_before: 20,
            messages_after: 4,
            tokens_before: 8000,
            tokens_after_estimate: 1200,
            summarizer: format!("openai/{}", secret),
        };
        let dbg_ok = format!("{:?}", ev_ok);
        let notice_ok = notice_text(&ev_ok).expect("notice");
        assert!(!dbg_ok.contains(secret));
        assert!(!notice_ok.contains(secret));
        assert!(notice_ok.contains("20 -> 4 messages"));

        let ev_fail = AgentEvent::ContextSummarizeFailed {
            trigger: CompactionTrigger::Overflow,
            reason: format!("role error with {} and {}", secret, "z".repeat(400)),
        };
        let dbg_fail = format!("{:?}", ev_fail);
        let notice_fail = notice_text(&ev_fail).expect("notice");
        assert!(!dbg_fail.contains(secret));
        assert!(!notice_fail.contains(secret));
        assert!(notice_fail.len() < 320);

        let rejected = CompactStartOutcome::Rejected {
            reason: format!("bad {}", secret),
        };
        assert!(!format!("{:?}", rejected).contains(secret));
    }

    #[test]
    fn chunking_keeps_every_entry_for_6000_small_entries() {
        let n = 6000usize;
        let entries: Vec<String> = (0..n)
            .map(|i| format!("[item {} | user]\n{}", i, "a".repeat(5)))
            .collect();
        let chunks =
            chunk_redacted_entries(&entries, DEFAULT_CHUNK_CHARS, MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.iter().all(|c| c.len() <= DEFAULT_CHUNK_CHARS));
        let joined = chunks.concat();
        let missing: Vec<usize> = (0..n)
            .filter(|i| !joined.contains(&format!("[item {} | user]", i)))
            .collect();
        assert!(missing.is_empty(), "silently dropped entries: {missing:?}");
        assert!(!joined.contains("[omitted "));
    }

    #[test]
    fn chunking_keeps_every_entry_for_1500_medium_entries() {
        let n = 1500usize;
        let entries: Vec<String> = (0..n)
            .map(|i| format!("[item {} | tool_result name=read]\n{}", i, "b".repeat(200)))
            .collect();
        let chunks =
            chunk_redacted_entries(&entries, DEFAULT_CHUNK_CHARS, MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.iter().all(|c| c.len() <= DEFAULT_CHUNK_CHARS));
        let joined = chunks.concat();
        let missing: Vec<usize> = (0..n)
            .filter(|i| !joined.contains(&format!("[item {} | tool_result", i)))
            .collect();
        assert!(missing.is_empty(), "silently dropped entries: {missing:?}");
        assert!(!joined.contains("[omitted "));
    }

    #[test]
    fn chunking_keeps_full_headers_for_about_9000_small_entries() {
        for n in [8_200usize, 8_600, 9_000, 9_400, 9_700] {
            let entries: Vec<String> = (0..n)
                .map(|i| format!("[item {} | user]\n{}", i, "d".repeat(4)))
                .collect();
            assert!(entries.iter().all(|e| e.len() <= 24));
            let chunks =
                chunk_redacted_entries(&entries, DEFAULT_CHUNK_CHARS, MAX_CHUNKS_PER_COMPACTION);
            assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION, "n={n}");
            assert!(chunks.iter().all(|c| c.len() <= DEFAULT_CHUNK_CHARS));
            let joined = chunks.concat();
            let omitted = joined.starts_with("[omitted ");
            let first_kept = (0..n)
                .find(|i| joined.contains(&format!("[item {} | user]", i)))
                .unwrap_or(n);
            if omitted {
                assert!(joined.starts_with(&format!("[omitted {first_kept} earlier entries]")));
            } else {
                assert_eq!(first_kept, 0, "n={n}: entries dropped without a marker");
            }
            // Every kept entry keeps its whole header line, never a stub.
            for i in first_kept..n {
                assert!(
                    joined.contains(&format!("[item {} | user]", i)),
                    "n={n}: entry {i} lost its full header"
                );
            }
            for piece in joined.split(SEPARATOR) {
                let piece = piece.trim();
                if piece.is_empty() || piece.starts_with("[omitted ") || piece == "...[truncated]" {
                    continue;
                }
                assert!(
                    piece.starts_with("[item ")
                        || piece.chars().all(|c| c == 'd')
                        || piece == "...[truncated]",
                    "n={n}: unexpected fragment {piece:?}"
                );
            }
        }
    }

    #[test]
    fn chunking_marks_omission_and_keeps_most_recent_when_headers_cannot_fit() {
        let n = 100_000usize;
        let entries: Vec<String> = (0..n)
            .map(|i| format!("[item {} | user]\n{}", i, "c".repeat(3)))
            .collect();
        let chunks =
            chunk_redacted_entries(&entries, DEFAULT_CHUNK_CHARS, MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.iter().all(|c| c.len() <= DEFAULT_CHUNK_CHARS));
        let joined = chunks.concat();
        assert!(joined.starts_with("[omitted "));
        // The newest entry is kept, and every missing entry is an older one
        // covered by the explicit omission marker.
        assert!(joined.contains(&format!("[item {} | user]", n - 1)));
        let first_kept = (0..n)
            .find(|i| joined.contains(&format!("[item {} | user]", i)))
            .expect("some entries kept");
        assert!(joined.starts_with(&format!("[omitted {first_kept} earlier entries]")));
        for i in first_kept..n {
            assert!(
                joined.contains(&format!("[item {} | user]", i)),
                "gap at {i}"
            );
        }
    }

    #[test]
    fn env_only_secret_is_redacted_from_summarizer_input_and_output() {
        // An unprefixed secret that lives only in the process environment.
        let name = "SHAI_COMPACT_ENV_ONLY_TEST_CREDENTIAL";
        let secret = "EnvOnlyUnprefixedValue7731Zq";
        let prev = std::env::var(name).ok();
        std::env::set_var(name, secret);

        let redactor = build_compaction_redactor(&[], &[]);
        let input = redact_text(
            &format!("tool printed credential {secret} earlier"),
            &redactor,
            &[],
        );
        let output = redact_text(&format!("Summary mentions {secret}."), &redactor, &[]);

        match prev {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
        assert!(
            !input.contains(secret),
            "env-only secret leaked in input: {input}"
        );
        assert!(
            !output.contains(secret),
            "env-only secret leaked in output: {output}"
        );
        assert!(input.contains("[redacted]"));
    }
    #[test]
    fn chunk_cap_holds_for_multibyte_utf8_at_exact_boundaries() {
        // CodeRabbit/Entelligence example: header + 63,994 euro signs + "bb"
        // is exactly 192,000 bytes = 8 * 24,000.
        let header = "[item 1 | user]\n";
        let entry = format!("{}{}bb", header, "\u{20ac}".repeat(63_994));
        assert_eq!(entry.len(), 8 * DEFAULT_CHUNK_CHARS);
        let chunks = chunk_redacted_entries(
            std::slice::from_ref(&entry),
            DEFAULT_CHUNK_CHARS,
            MAX_CHUNKS_PER_COMPACTION,
        );
        assert!(
            chunks.len() <= MAX_CHUNKS_PER_COMPACTION,
            "3-byte chars produced {} chunks",
            chunks.len()
        );
        let joined = chunks.concat();
        assert!(entry.starts_with(joined.trim_end_matches("\n...[truncated]")));

        // 6,001-byte budget with 48,007 bytes of 3-byte characters.
        let budget = 6_001usize;
        let mut body = "\u{20ac}".repeat(48_007 / 3);
        let mut body = body[..48_007 - header.len()].to_string();
        body = truncate_utf8(&body, 48_007 - header.len()).to_string();
        while body.len() + header.len() < 48_007 {
            body.push('b');
        }
        let entry = format!("{}{}", header, body);
        assert_eq!(entry.len(), 48_007);
        let chunks = chunk_redacted_entries(
            std::slice::from_ref(&entry),
            budget,
            MAX_CHUNKS_PER_COMPACTION,
        );
        assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION);
        let joined_small = chunks.concat();
        assert!(entry.starts_with(joined_small.trim_end_matches("\n...[truncated]")));

        // 4-byte characters across many entries.
        let entries: Vec<String> = (0..3_000)
            .map(|i| format!("[item {} | user]\n{}", i, "\u{1F600}".repeat(15)))
            .collect();
        let chunks =
            chunk_redacted_entries(&entries, DEFAULT_CHUNK_CHARS, MAX_CHUNKS_PER_COMPACTION);
        assert!(chunks.len() <= MAX_CHUNKS_PER_COMPACTION);
        let joined = chunks.concat();
        for i in 0..3_000 {
            assert!(
                joined.contains(&format!("[item {} | user]", i)),
                "entry {} lost",
                i
            );
        }
        for c in &chunks {
            assert!(std::str::from_utf8(c.as_bytes()).is_ok());
        }
    }

    #[test]
    fn content_part_text_is_rendered_and_counted() {
        use openai_dive::v1::resources::chat::ChatMessageTextContentPart;
        let parts = |texts: &[&str]| {
            ChatMessageContent::ContentPart(
                texts
                    .iter()
                    .map(|t| {
                        ChatMessageContentPart::Text(ChatMessageTextContentPart {
                            r#type: "text".to_string(),
                            text: t.to_string(),
                        })
                    })
                    .collect(),
            )
        };
        let mut assistant = assistant_text("placeholder");
        match &mut assistant {
            ChatMessage::Assistant { content, .. } => {
                *content = Some(parts(&["assistant part one", "assistant part two"]));
            }
            other => panic!("expected assistant, got {:?}", other),
        }
        let user = ChatMessage::User {
            content: parts(&["user part text"]),
            name: None,
        };
        let redactor = build_compaction_redactor(&[], &[]);
        let entries = render_redacted_entries(
            &[user.clone(), assistant.clone()],
            &HashMap::new(),
            &redactor,
            &[],
        );
        let rendered = entries.join("\n");
        assert!(rendered.contains("assistant part one"));
        assert!(rendered.contains("assistant part two"));
        assert!(rendered.contains("user part text"));

        assert_eq!(
            estimate_message_chars(&assistant),
            "assistant part one".len() + 1 + "assistant part two".len()
        );
        assert_eq!(estimate_message_chars(&user), "user part text".len());
    }
    #[test]
    fn summary_output_limit_leaves_room_in_small_windows() {
        assert_eq!(summary_max_tokens(None), SUMMARY_MAX_TOKENS);
        for window in [512usize, 1_000, 2_048, 4_096] {
            let out = summary_max_tokens(Some(window)) as usize;
            assert!(out >= 1);
            assert!(out <= SUMMARY_MAX_TOKENS as usize);
            assert!(
                out < window,
                "window {window}: max_tokens {out} must be below the window"
            );
            // Room for the prompt remains.
            assert!(window - out >= window / 2);
        }
        assert_eq!(summary_max_tokens(Some(128_000)), SUMMARY_MAX_TOKENS);
    }

    /// Worst-case escaped length of a request's user content for a chunk and
    /// a prior summary, plus the system prompt, focus, framing, and output.
    fn worst_case_request_chars(
        window: usize,
        chunk_budget: usize,
        prior_summary: Option<&str>,
    ) -> usize {
        let prior = prior_summary.map_or(0, |p| escaped_bound(p.len()));
        fixed_overhead_chars()
            + prior
            + escaped_bound(chunk_budget)
            + summary_max_tokens(Some(window)) as usize * CHARS_PER_TOKEN_ESTIMATE
    }

    #[test]
    fn chunk_budget_fits_small_windows_with_overhead() {
        for window in [2_048usize, 4_096, 8_000, 16_384] {
            let budget = chunk_char_budget(Some(window), None)
                .unwrap_or_else(|| panic!("window {window} has room for a chunk"));
            assert!(budget >= MIN_USEFUL_CHUNK_CHARS, "window {window}");
            assert!(
                budget <= available_input_chars(window, None),
                "window {window}"
            );
            let total = worst_case_request_chars(window, budget, None);
            assert!(
                total <= window * CHARS_PER_TOKEN_ESTIMATE,
                "window {window}: chunk {budget} + overhead does not fit ({total})"
            );
        }
        // Large windows keep the previous bounds.
        assert_eq!(
            chunk_char_budget(Some(128_000), None),
            Some(MAX_CHUNK_CHARS)
        );
        assert_eq!(chunk_char_budget(None, None), Some(DEFAULT_CHUNK_CHARS));
    }

    #[test]
    fn zero_input_room_windows_are_rejected() {
        for window in [1usize, 256, 512, 1_000] {
            assert_eq!(
                chunk_char_budget(Some(window), None),
                None,
                "window {window} leaves no room for a useful chunk"
            );
            assert_eq!(fit_prior_summary(window, None), None, "window {window}");
        }
    }

    #[test]
    fn large_restored_prior_summary_fits_smaller_window() {
        let prior = "p".repeat(MAX_SUMMARY_OUTPUT_CHARS);
        for window in [4_096usize, 8_000, 16_384, 32_000] {
            let fitted = fit_prior_summary(window, Some(prior.clone()))
                .unwrap_or_else(|| panic!("window {window} has room"));
            let budget = chunk_char_budget(Some(window), fitted.as_deref())
                .unwrap_or_else(|| panic!("window {window} has room for a chunk"));
            assert!(budget >= MIN_USEFUL_CHUNK_CHARS, "window {window}");
            let total = worst_case_request_chars(window, budget, fitted.as_deref());
            assert!(
                total <= window * CHARS_PER_TOKEN_ESTIMATE,
                "window {window}: chunk {budget} + prior summary does not fit ({total})"
            );
        }
        // A window with room keeps a 16000-character prior summary whole.
        let fitted = fit_prior_summary(128_000, Some(prior.clone())).unwrap();
        assert_eq!(fitted.as_deref(), Some(prior.as_str()));
        // Escaped prior summaries are reserved at their worst-case length.
        let tags = "<focus>".repeat(100);
        assert!(
            available_input_chars(32_000, Some(&tags))
                <= available_input_chars(32_000, Some(&"x".repeat(tags.len())))
        );
    }
    fn user_text_of(req: &crate::agent::scripted_llm::Served) -> String {
        req.messages
            .iter()
            .filter_map(|m| match m {
                ChatMessage::User {
                    content: ChatMessageContent::Text(t),
                    ..
                } => Some(t.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Multi-chunk compaction carries the rolling summary from chunk 1 into
    /// every later chunk instead of truncating it away.
    #[tokio::test]
    async fn multi_chunk_compaction_carries_rolling_summary_forward() {
        for window in [4_096usize, 32_000] {
            let rolling = format!("ROLLING-{} ", window).repeat(40);
            let replies: Vec<Reply> = (0..MAX_CHUNKS_PER_COMPACTION)
                .map(|_| Reply::Message(assistant_text(rolling.trim())))
                .collect();
            let script = Script::with_replies(replies);
            let llm = script.client("mock");
            let trace = vec![
                user_msg(&"older request with many details ".repeat(3_000)),
                assistant_text(&"older analysis with many details ".repeat(3_000)),
                user_msg(&"middle request with many details ".repeat(3_000)),
                assistant_text(&"middle analysis with many details ".repeat(3_000)),
                user_msg("recent question"),
                assistant_text("recent answer"),
            ];
            let cfg = CompactionConfig {
                max_context_tokens: Some(window),
                keep_recent_tokens: 20,
                ..CompactionConfig::default()
            };
            summarize_trace(SummarizeParams {
                llm,
                model: "mock-model".to_string(),
                summarizer_label: "mock/mock-model".to_string(),
                trace: &trace,
                tool_metadata: &HashMap::new(),
                config: &cfg,
                tokens_before: 100_000,
                focus: None,
                redaction_secrets: &[],
                display_secrets: &[],
                cancel_token: CancellationToken::new(),
            })
            .await
            .unwrap_or_else(|e| panic!("window {window}: {e:?}"));

            let served = script.served();
            assert!(
                served.len() >= 2,
                "window {window}: expected multiple chunks, got {}",
                served.len()
            );
            let marker = format!("ROLLING-{} ", window);
            for (i, req) in served.iter().enumerate().skip(1) {
                let text = user_text_of(req);
                let carried = text.matches(&marker).count();
                assert!(
                    text.contains("<previous_summary>") && carried >= 30,
                    "window {window}: chunk {} carried only {carried} rolling summary parts",
                    i + 1
                );
                let total = served_request_chars(req);
                assert!(
                    total
                        <= window * CHARS_PER_TOKEN_ESTIMATE
                            + summary_max_tokens(Some(window)) as usize * CHARS_PER_TOKEN_ESTIMATE,
                    "window {window}: request {i} too large ({total})"
                );
            }
        }
    }

    fn served_request_chars(req: &crate::agent::scripted_llm::Served) -> usize {
        req.messages.iter().map(estimate_message_chars).sum()
    }
}
