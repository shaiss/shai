// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Secrets kept out of what is sent to a model provider.
//!
//! Ported from oh-my-pi's secret obfuscation (`packages/coding-agent/src/secrets`).
//! Before a chat request leaves the process, every message in it (system,
//! user, assistant text and tool-call arguments, tool results) goes through a
//! [`SecretScrubber`], which replaces each secret with a placeholder such as
//! `__SHAI_SECRET_1__`. When the answer comes back, placeholders the model
//! repeats are put back to the real value, in the text and in the arguments
//! of the tool calls, so a tool the model asks to run still gets the value it
//! needs. The conversation kept in memory therefore always holds the real
//! values; only the copy that is sent is scrubbed.
//!
//! What counts as a secret:
//!
//! * **Known values.** The value of every environment variable whose name
//!   says it holds a credential (see [`is_secret_env_name`]), the password of
//!   a `scheme://user:password@host` value in any variable, and the values
//!   handed to [`SecretScrubber::remember`] (provider API keys from the
//!   config, for example). A value shorter than [`MIN_SECRET_LEN`] is not
//!   treated as known: it cannot be told apart from ordinary text.
//! * **Shapes.** Text that is a credential by its form: vendor-prefixed API
//!   keys and tokens (OpenAI, Anthropic, GitHub, GitLab, AWS, Google, Slack,
//!   npm, Stripe, Hugging Face, SendGrid), JSON Web Tokens, `Bearer` values
//!   and PEM private key blocks. There is no generic entropy rule, so that
//!   ordinary identifiers stay readable.
//!
//! A placeholder stands for the same secret for the life of the process, so
//! the model sees a stable name across turns. It carries no information about
//! the secret: it is a counter, not a hash.
//!
//! Scrubbing is on by default. It is turned off with
//! [`SecretScrubber::set_enabled`], or for the whole process by setting
//! `SHAI_SECRET_SCRUB` to `0`, `false`, `off` or `no`.

use openai_dive::v1::resources::chat::{
    ChatCompletionParameters, ChatCompletionResponse, ChatMessage, ChatMessageContent,
    ChatMessageContentPart,
};
use regex::{Regex, RegexBuilder};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

/// Environment variable that turns scrubbing off for the whole process.
pub const DISABLE_ENV: &str = "SHAI_SECRET_SCRUB";

/// Shortest value treated as a known secret.
pub const MIN_SECRET_LEN: usize = 8;

/// Start of every placeholder.
const PLACEHOLDER_PREFIX: &str = "__SHAI_SECRET_";

static PLACEHOLDER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"__SHAI_SECRET_[0-9]+__").expect("valid placeholder regex"));

/// Words that, at the end of a part of a variable name, say the value is a
/// credential: `OPENAI_API_KEY`, `GITHUB_TOKEN`, `DB_PASSWORD`, `APIKEY`.
const SECRET_NAME_WORDS: &[&str] = &[
    "KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PASS",
    "PAT",
    "AUTH",
    "CREDENTIAL",
    "CREDENTIALS",
    "PRIVATE",
    "OAUTH",
];

/// Names that match [`SECRET_NAME_WORDS`] but hold no secret.
const PLAIN_NAMES: &[&str] = &["SSH_AUTH_SOCK", "GPG_AGENT_INFO", "PWD", "OLDPWD"];

/// True if a variable with this name is taken to hold a credential.
pub fn is_secret_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if PLAIN_NAMES.contains(&upper.as_str()) {
        return false;
    }
    upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|part| SECRET_NAME_WORDS.iter().any(|word| part.ends_with(word)))
}

/// The password of a `scheme://user:password@host` value, if it has one.
fn url_password(value: &str) -> Option<&str> {
    static URL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^[A-Za-z][A-Za-z0-9+.\-]*://[^/:@?#\s]*:([^/?#\s]+)@")
            .expect("valid url password regex")
    });
    URL.captures(value)
        .and_then(|found| found.get(1))
        .map(|m| m.as_str())
}

/// `%XX` sequences decoded; the text as it is when that does not make UTF-8.
fn percent_decoded(text: &str) -> String {
    fn hex(byte: u8) -> Option<u8> {
        (byte as char).to_digit(16).map(|digit| digit as u8)
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(high * 16 + low);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// True if `value` can stand as a known secret: long enough, and not a path
/// (a variable such as `GOOGLE_APPLICATION_CREDENTIALS` names a file, and
/// hiding the path would only hide where the file is).
fn can_be_known(value: &str) -> bool {
    value.len() >= MIN_SECRET_LEN
        && !value.starts_with('/')
        && !value.starts_with("~/")
        && !value.contains(PLACEHOLDER_PREFIX)
        && !PLACEHOLDER_PREFIX.contains(value)
}

/// A credential recognized by its form.
struct Shape {
    regex: Regex,
    /// Capture group holding the secret (0 for the whole match).
    group: usize,
    /// The secret has to mix kinds of characters, so that a run of one
    /// letter after a prefix (`sk-aaaa…`) is not taken for a key.
    mixed: bool,
    /// Letters, digits, `_` or `-` may not stand right before or after it.
    bounded: bool,
}

static SHAPES: LazyLock<Vec<Shape>> = LazyLock::new(|| {
    let shape = |pattern: &str, group: usize, mixed: bool, bounded: bool| Shape {
        regex: Regex::new(pattern).expect("valid secret shape"),
        group,
        mixed,
        bounded,
    };
    vec![
        // GitHub, GitLab, OpenAI and Anthropic keys.
        shape(
            r"(?i)gh[opusr]_[a-z0-9_]{36,}|github_pat_[a-z0-9_]{36,}|glpat-[a-z0-9_-]{20,}|sk-proj-[a-z0-9_-]{36,}|sk-ant-[a-z0-9_-]{36,}|sk-[a-z0-9_-]{48,}",
            0,
            true,
            true,
        ),
        // AWS access key ids.
        shape(r"(?:AKIA|ASIA)[A-Z0-9]{16}", 0, false, true),
        // Google API keys.
        shape(r"AIza[A-Za-z0-9_-]{30,}", 0, false, true),
        // Slack tokens.
        shape(r"xox[abprs]-[A-Za-z0-9-]{10,}", 0, false, true),
        // npm tokens.
        shape(r"npm_[A-Za-z0-9]{30,}", 0, false, true),
        // Stripe keys and webhook secrets.
        shape(r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{20,}", 0, false, true),
        shape(r"whsec_[A-Za-z0-9]{20,}", 0, false, true),
        // Hugging Face tokens.
        shape(r"hf_[A-Za-z0-9]{30,}", 0, false, true),
        // SendGrid keys.
        shape(r"SG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}", 0, false, true),
        // JSON Web Tokens.
        shape(
            r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
            0,
            false,
            true,
        ),
        // The value of a bearer authorization.
        shape(r"(?i)\bBearer ([A-Za-z0-9._~+/=-]{20,})", 1, false, true),
        // PEM private key blocks.
        shape(
            r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            0,
            false,
            false,
        ),
    ]
});

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// True if what follows the prefix of a key mixes at least two kinds of
/// characters (lower case, upper case, digits, `_` or `-`).
fn has_mixed_characters(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    let prefix = ["github_pat_", "glpat-", "sk-proj-", "sk-ant-"]
        .iter()
        .find(|p| lower.starts_with(*p))
        .map(|p| p.len())
        .unwrap_or(if lower.starts_with("gh") { 4 } else { 3 });
    let rest = &token[prefix.min(token.len())..];
    [
        rest.chars().any(|c| c.is_ascii_lowercase()),
        rest.chars().any(|c| c.is_ascii_uppercase()),
        rest.chars().any(|c| c.is_ascii_digit()),
        rest.chars().any(|c| c == '_' || c == '-'),
    ]
    .iter()
    .filter(|kind| **kind)
    .count()
        >= 2
}

/// Where the known values were last matched from.
struct Matcher {
    secrets: Vec<String>,
    /// Text to look for, and the secret it stands for: each secret as it is
    /// and, when that differs, as it is written inside a JSON string.
    needles: HashMap<String, usize>,
    regex: Option<Regex>,
}

impl Matcher {
    fn new(secrets: Vec<String>) -> Self {
        let mut needles: HashMap<String, usize> = HashMap::new();
        for (index, secret) in secrets.iter().enumerate() {
            needles.entry(secret.clone()).or_insert(index);
            let escaped = json_escaped(secret);
            if escaped != *secret {
                needles.entry(escaped).or_insert(index);
            }
        }
        let mut ordered: Vec<&String> = needles.keys().collect();
        // Longest first, so that a secret that holds another is replaced
        // whole.
        ordered.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        let regex = (!ordered.is_empty())
            .then(|| {
                let pattern = ordered
                    .iter()
                    .map(|needle| regex::escape(needle))
                    .collect::<Vec<_>>()
                    .join("|");
                RegexBuilder::new(&pattern)
                    .size_limit(64 * 1024 * 1024)
                    .build()
                    .ok()
            })
            .flatten();
        Self {
            secrets,
            needles,
            regex,
        }
    }
}

/// `text` as it is written between the quotes of a JSON string.
fn json_escaped(text: &str) -> String {
    let quoted = serde_json::to_string(text).unwrap_or_default();
    quoted
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(text)
        .to_string()
}

#[derive(Default)]
struct State {
    remembered: Vec<String>,
    by_secret: HashMap<String, String>,
    by_placeholder: HashMap<String, String>,
    matcher: Option<Matcher>,
}

impl State {
    fn placeholder(&mut self, secret: &str) -> String {
        if let Some(existing) = self.by_secret.get(secret) {
            return existing.clone();
        }
        let placeholder = format!("{PLACEHOLDER_PREFIX}{}__", self.by_secret.len() + 1);
        self.by_secret
            .insert(secret.to_string(), placeholder.clone());
        self.by_placeholder
            .insert(placeholder.clone(), secret.to_string());
        placeholder
    }

    /// Bring the matcher up to date with `secrets`.
    fn prepare(&mut self, secrets: Vec<String>) {
        if self.matcher.as_ref().map(|m| &m.secrets) != Some(&secrets) {
            self.matcher = Some(Matcher::new(secrets));
        }
    }

    fn scrub(&mut self, text: &str) -> String {
        let known = self.scrub_known(text);
        self.scrub_shapes(known)
    }

    fn scrub_known(&mut self, text: &str) -> String {
        let Some(matcher) = self.matcher.take() else {
            return text.to_string();
        };
        let mut out = String::with_capacity(text.len());
        match &matcher.regex {
            Some(regex) => {
                let mut last = 0;
                for found in regex.find_iter(text) {
                    let secret = &matcher.secrets[matcher.needles[found.as_str()]];
                    out.push_str(&text[last..found.start()]);
                    out.push_str(&self.placeholder(secret));
                    last = found.end();
                }
                out.push_str(&text[last..]);
            }
            // Too many or too large values for one pattern: one at a time.
            None => {
                out.push_str(text);
                let mut needles: Vec<(&String, &usize)> = matcher.needles.iter().collect();
                needles.sort_by_key(|needle| std::cmp::Reverse(needle.0.len()));
                for (needle, index) in needles {
                    if out.contains(needle.as_str()) {
                        let placeholder = self.placeholder(&matcher.secrets[*index]);
                        out = out.replace(needle.as_str(), &placeholder);
                    }
                }
            }
        }
        self.matcher = Some(matcher);
        out
    }

    fn scrub_shapes(&mut self, mut text: String) -> String {
        for shape in SHAPES.iter() {
            if !shape.regex.is_match(&text) {
                continue;
            }
            let mut out = String::with_capacity(text.len());
            let mut last = 0;
            for found in shape.regex.captures_iter(&text) {
                let Some(secret) = found.get(shape.group) else {
                    continue;
                };
                if shape.bounded {
                    let before = text[..secret.start()].chars().next_back();
                    let after = text[secret.end()..].chars().next();
                    if before.is_some_and(is_token_char) || after.is_some_and(is_token_char) {
                        continue;
                    }
                }
                if shape.mixed && !has_mixed_characters(secret.as_str()) {
                    continue;
                }
                out.push_str(&text[last..secret.start()]);
                out.push_str(&self.placeholder(secret.as_str()));
                last = secret.end();
            }
            out.push_str(&text[last..]);
            text = out;
        }
        text
    }

    fn restore(&self, text: &str, escape: bool) -> String {
        if self.by_placeholder.is_empty() || !text.contains(PLACEHOLDER_PREFIX) {
            return text.to_string();
        }
        PLACEHOLDER
            .replace_all(text, |found: &regex::Captures<'_>| {
                match self.by_placeholder.get(&found[0]) {
                    Some(secret) if escape => json_escaped(secret),
                    Some(secret) => secret.clone(),
                    None => found[0].to_string(),
                }
            })
            .into_owned()
    }
}

/// Replaces secrets with placeholders on the way to a provider, and the
/// placeholders with the secrets on the way back.
pub struct SecretScrubber {
    enabled: AtomicBool,
    /// Turned off by [`DISABLE_ENV`], whatever [`Self::set_enabled`] says.
    disabled_by_env: bool,
    /// The environment the known values are read from; `None` for the
    /// process environment, read again for every request.
    environment: Option<Vec<(String, String)>>,
    state: Mutex<State>,
}

impl std::fmt::Debug for SecretScrubber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecretScrubber")
            .field("enabled", &self.is_enabled())
            .finish_non_exhaustive()
    }
}

impl Default for SecretScrubber {
    fn default() -> Self {
        Self::new()
    }
}

fn disabled_by(value: Option<String>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

impl SecretScrubber {
    /// A scrubber that knows the secrets of the process environment.
    pub fn new() -> Self {
        Self {
            enabled: AtomicBool::new(true),
            disabled_by_env: disabled_by(std::env::var(DISABLE_ENV).ok()),
            environment: None,
            state: Mutex::new(State::default()),
        }
    }

    /// A scrubber that reads known values from `environment` instead of the
    /// process environment, and ignores [`DISABLE_ENV`].
    pub fn with_environment(environment: Vec<(String, String)>) -> Self {
        Self {
            enabled: AtomicBool::new(true),
            disabled_by_env: false,
            environment: Some(environment),
            state: Mutex::new(State::default()),
        }
    }

    /// Turn scrubbing on or off. [`DISABLE_ENV`] still turns it off.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        !self.disabled_by_env && self.enabled.load(Ordering::Relaxed)
    }

    /// Treat `value` as a secret from now on, wherever it is found.
    pub fn remember(&self, value: &str) {
        let value = value.trim();
        if !can_be_known(value) {
            return;
        }
        let mut state = self.lock();
        if !state.remembered.iter().any(|known| known == value) {
            state.remembered.push(value.to_string());
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Every known secret, longest first.
    fn known(&self, remembered: &[String]) -> Vec<String> {
        let environment: Vec<(String, String)> = match &self.environment {
            Some(environment) => environment.clone(),
            None => std::env::vars_os()
                .map(|(name, value)| {
                    (
                        name.to_string_lossy().into_owned(),
                        value.to_string_lossy().into_owned(),
                    )
                })
                .collect(),
        };
        let mut known: Vec<String> = Vec::new();
        for (name, value) in &environment {
            let trimmed = value.trim();
            if is_secret_env_name(name) && can_be_known(trimmed) {
                known.push(trimmed.to_string());
            }
            if let Some(password) = url_password(trimmed) {
                for form in [password.to_string(), percent_decoded(password)] {
                    if can_be_known(&form) {
                        known.push(form);
                    }
                }
            }
        }
        known.extend(remembered.iter().cloned());
        known.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        known.dedup();
        known
    }

    fn prepared(&self) -> std::sync::MutexGuard<'_, State> {
        let mut state = self.lock();
        let known = self.known(&state.remembered);
        state.prepare(known);
        state
    }

    /// `text` with every secret replaced by its placeholder.
    pub fn scrub_text(&self, text: &str) -> String {
        if !self.is_enabled() {
            return text.to_string();
        }
        self.prepared().scrub(text)
    }

    /// `text` with every placeholder this scrubber handed out replaced by
    /// its secret.
    pub fn restore_text(&self, text: &str) -> String {
        self.lock().restore(text, false)
    }

    /// Scrub every message of `request` before it is sent.
    pub fn scrub_request(&self, request: &mut ChatCompletionParameters) {
        if !self.is_enabled() {
            return;
        }
        let mut state = self.prepared();
        for message in &mut request.messages {
            scrub_message(&mut state, message);
        }
    }

    /// Put the secrets back into what the model answered: its text and the
    /// arguments of its tool calls.
    pub fn restore_response(&self, response: &mut ChatCompletionResponse) {
        let state = self.lock();
        if state.by_placeholder.is_empty() {
            return;
        }
        for choice in &mut response.choices {
            if let ChatMessage::Assistant {
                content,
                reasoning,
                reasoning_content,
                refusal,
                tool_calls,
                ..
            } = &mut choice.message
            {
                if let Some(content) = content {
                    map_content(content, &mut |text| state.restore(text, false));
                }
                for text in [reasoning, reasoning_content, refusal]
                    .into_iter()
                    .flatten()
                {
                    *text = state.restore(text, false);
                }
                for call in tool_calls.iter_mut().flatten() {
                    // The arguments are JSON: a secret goes back in the form
                    // it takes inside a JSON string.
                    call.function.arguments = state.restore(&call.function.arguments, true);
                }
            }
        }
    }
}

fn map_content(content: &mut ChatMessageContent, map: &mut dyn FnMut(&str) -> String) {
    match content {
        ChatMessageContent::Text(text) => *text = map(text),
        ChatMessageContent::ContentPart(parts) => {
            for part in parts {
                if let ChatMessageContentPart::Text(part) = part {
                    part.text = map(&part.text);
                }
            }
        }
        ChatMessageContent::None => {}
    }
}

fn scrub_message(state: &mut State, message: &mut ChatMessage) {
    let mut scrub = |text: &str| state.scrub(text);
    match message {
        ChatMessage::Developer { content, .. }
        | ChatMessage::System { content, .. }
        | ChatMessage::User { content, .. }
        | ChatMessage::Tool { content, .. } => map_content(content, &mut scrub),
        ChatMessage::Assistant {
            content,
            reasoning,
            reasoning_content,
            refusal,
            tool_calls,
            ..
        } => {
            if let Some(content) = content {
                map_content(content, &mut scrub);
            }
            for text in [reasoning, reasoning_content, refusal]
                .into_iter()
                .flatten()
            {
                *text = scrub(text);
            }
            for call in tool_calls.iter_mut().flatten() {
                call.function.arguments = scrub(&call.function.arguments);
            }
        }
    }
}

/// The scrubber every [`crate::LlmClient`] uses unless it was given its own.
pub fn global() -> &'static SecretScrubber {
    static GLOBAL: LazyLock<SecretScrubber> = LazyLock::new(SecretScrubber::new);
    &GLOBAL
}

#[cfg(test)]
#[path = "secrets_tests.rs"]
mod tests;
