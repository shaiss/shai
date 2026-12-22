// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! In-session model switching: what the TUI `/model` command asks for.
//!
//! `/model` takes at most one argument:
//!
//! * none: list the current model, the configured roles and the models the
//!   configured providers are set up for, or open a picker over them;
//! * a role name: the model that role names in the `roles` section;
//! * `<provider>/<model>`: that model on that configured provider;
//! * a bare model name: that model on the provider the session runs on now.
//!
//! Roles and `<provider>/<model>` references go through the same resolution
//! as other secondary models ([`ShaiConfig::resolve_model_target`]) and the
//! same isolated client builder ([`ResolvedModel::bind`]), so the new client
//! gets the headers, base URL and credentials of the provider entry it
//! resolved to, and never borrows the primary provider's exported
//! environment. A bare model name keeps the client the session already uses
//! and only changes the model name sent with each request.
//!
//! Nothing here performs network I/O. Everything shown to the user or put in
//! an error goes through [`redact`], which replaces anything that looks like
//! a credential with [`<redacted>`].

use std::fmt;
use std::sync::{Arc, LazyLock};

use regex::Regex;
use shai_llm::LlmClient;

use super::config::{ProviderConfig, ShaiConfig};
use super::roles::{BoundModel, ResolvedModel, RoleError};

/// Longest argument `/model` accepts, in bytes.
const MAX_SPEC_LEN: usize = 256;
/// Longest model name, as for `<provider>/<model>` references.
const MAX_MODEL_LEN: usize = 200;
/// Longest piece of user input quoted in a message.
const MAX_ECHO_LEN: usize = 80;

/// Usage line shown when `/model` gets too many arguments.
pub const MODEL_USAGE: &str = "Usage: /model [<role> | <provider>/<model> | <model>]";

/// What the user typed after `/model`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelCommand {
    /// `/model` with no argument: show or pick a model.
    Show,
    /// `/model <spec>`: switch to `spec`.
    Switch(String),
}

/// Why `/model` could not be understood or carried out.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelSwitchError {
    /// More than one argument.
    #[error("{MODEL_USAGE}")]
    TooManyArguments,
    /// The argument is too long, or not something a model can be named with.
    #[error("invalid model {spec:?}: {reason}")]
    InvalidSpec { spec: String, reason: &'static str },
    /// A bare model name, but the session has no model client to keep.
    #[error("{spec:?} names a model on the current provider, but this session has no model to switch from; use \"<provider>/<model>\"")]
    NoCurrentProvider { spec: String },
    /// A bare model name, while a step holds the session's model client.
    #[error("cannot switch model while the agent is busy; wait for the current turn to finish")]
    Busy,
    /// The role or reference could not be resolved or bound.
    #[error("{0}")]
    Role(String),
    /// The config a role or reference needs could not be loaded.
    #[error("{0}")]
    Config(String),
}

/// Parse a full `/model` command line, with or without the leading `/model`.
///
/// `line` is the text the user typed, for example `/model fast` or
/// `openai/gpt-4o`. Surrounding whitespace is ignored.
pub fn parse_model_command(line: &str) -> Result<ModelCommand, ModelSwitchError> {
    let mut parts = line.split_whitespace();
    let first = parts.next();
    let args: Vec<&str> = if first == Some("/model") {
        parts.collect()
    } else {
        first.into_iter().chain(parts).collect()
    };
    match args.as_slice() {
        [] => Ok(ModelCommand::Show),
        [spec] => Ok(ModelCommand::Switch((*spec).to_string())),
        _ => Err(ModelSwitchError::TooManyArguments),
    }
}

/// A model the session can be switched to, resolved and with its client built.
///
/// Holds a client, so `Debug` prints the label and role only.
#[derive(Clone)]
pub struct ModelSwitch {
    bound: BoundModel,
    role: Option<String>,
    /// Credential-like values of the provider entry, for the advisor redactor.
    secrets: Vec<(String, String)>,
    /// Configured provider values that must not be shown, for display only.
    display_secrets: Vec<String>,
}

impl ModelSwitch {
    /// A switch to `model` on `llm`, not through a role.
    pub fn new(llm: Arc<LlmClient>, model: impl Into<String>) -> Self {
        Self {
            bound: BoundModel::new(llm, model),
            role: None,
            secrets: Vec::new(),
            display_secrets: Vec::new(),
        }
    }

    /// Also keep `secrets` out of the label and other text shown for this
    /// switch. The bound model sent with requests is not changed.
    pub fn with_display_secrets(mut self, secrets: Vec<String>) -> Self {
        self.display_secrets = secrets;
        self
    }

    /// Configured provider values kept out of text shown for this switch.
    pub fn display_secrets(&self) -> &[String] {
        &self.display_secrets
    }

    /// `text`, with credential-shaped text and configured provider values
    /// replaced by `<redacted>`.
    pub fn redact_for_display(&self, text: &str) -> String {
        redact_with(text, &self.display_secrets)
    }

    /// This switch shown for display, with configured provider values
    /// replaced by `<redacted>` as well.
    pub fn redacted_for_display(&self) -> SessionModel {
        SessionModel {
            provider: self.redact_for_display(self.provider()),
            model: self.redact_for_display(self.model()),
        }
    }

    /// The role this switch was asked for through, redacted for display.
    pub fn display_role(&self) -> Option<String> {
        self.role
            .as_deref()
            .map(|role| self.redact_for_display(role))
    }

    /// The client to send later requests with.
    pub fn llm(&self) -> &Arc<LlmClient> {
        self.bound.llm()
    }

    /// The model to name in later requests.
    pub fn model(&self) -> &str {
        self.bound.model()
    }

    /// Name of the provider behind the client.
    pub fn provider(&self) -> &str {
        self.bound.provider()
    }

    /// `<provider>/<model>`, safe to show.
    pub fn label(&self) -> String {
        self.redact_for_display(&self.bound.label())
    }

    /// The role this switch was asked for through, if any.
    pub fn role(&self) -> Option<&str> {
        self.role.as_deref()
    }

    /// Credential-like values of the provider this switch resolved to.
    pub fn secrets(&self) -> &[(String, String)] {
        &self.secrets
    }

    /// The bound model.
    pub fn bound(&self) -> &BoundModel {
        &self.bound
    }
}

impl fmt::Debug for ModelSwitch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelSwitch")
            .field("target", &self.label())
            .field("role", &self.display_role())
            .finish()
    }
}

/// The model a session runs on, as reported by the agent.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionModel {
    /// Provider name.
    pub provider: String,
    /// Model name.
    pub model: String,
}

impl SessionModel {
    /// `<provider>/<model>`.
    pub fn label(&self) -> String {
        format!("{}/{}", self.provider, self.model)
    }
}

impl fmt::Debug for SessionModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SessionModel({})", redact(&self.label()))
    }
}

impl fmt::Display for SessionModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&redact(&self.label()))
    }
}

/// Outcome of applying a [`ModelSwitch`] to the running agent.
#[derive(Clone, PartialEq, Eq)]
pub enum ModelSwitchOutcome {
    /// The session now runs on this model. `prewalk_cancelled` is true when
    /// a prewalk handoff that had not happened yet was given up.
    Switched {
        current: SessionModel,
        role: Option<String>,
        prewalk_cancelled: bool,
    },
    /// Nothing changed; `reason` says why, safe to show.
    Rejected { reason: String },
}

impl fmt::Debug for ModelSwitchOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Switched {
                current,
                role,
                prewalk_cancelled,
            } => f
                .debug_struct("Switched")
                .field("current", current)
                .field("role", &role.as_deref().map(redact))
                .field("prewalk_cancelled", prewalk_cancelled)
                .finish(),
            Self::Rejected { reason } => f
                .debug_struct("Rejected")
                .field("reason", &redact(reason))
                .finish(),
        }
    }
}

/// One entry of the `/model` list or picker.
#[derive(Clone, PartialEq, Eq)]
pub struct ModelChoice {
    /// What to pass to `/model` to pick this entry: a role name or
    /// `<provider>/<model>`, exactly as configured.
    pub spec: String,
    /// `spec` as shown to the user, with credential-shaped text and
    /// configured provider values replaced by `<redacted>`.
    pub display: String,
    /// Short description shown next to `spec`.
    pub detail: String,
    /// True when the session runs on this entry now.
    pub current: bool,
}

impl fmt::Debug for ModelChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelChoice")
            .field("display", &self.display)
            .field("detail", &self.detail)
            .field("current", &self.current)
            .finish()
    }
}

/// Load the config that roles and provider references resolve against.
pub fn load_switch_config() -> Result<ShaiConfig, ModelSwitchError> {
    ShaiConfig::load_for_roles()
        .map_err(|error| ModelSwitchError::Config(redact(&error.to_string())))
}

/// Resolve `spec` for a session that currently runs on `current`.
///
/// * a configured role name resolves to the role's model;
/// * `<provider>/<model>` whose provider is configured resolves there;
/// * anything else is a bare model name on the current provider, sent with
///   the client the session already uses.
///
/// A role that is configured but cannot be resolved, or a reference to a
/// configured provider that cannot be used, is an error; it never falls back
/// to a bare model name.
pub fn resolve_model_switch(
    config: Option<&ShaiConfig>,
    spec: &str,
    current: Option<&(Arc<LlmClient>, String)>,
) -> Result<ModelSwitch, ModelSwitchError> {
    check_spec(spec)?;

    if let Some(config) = config {
        if !spec.contains('/') && is_role_like(spec) {
            match config.resolve_role(spec) {
                Ok(Some(resolved)) => {
                    return bind(resolved, Some(spec.to_string())).map(|switch| {
                        switch.with_display_secrets(provider_secret_values(Some(config)))
                    });
                }
                Ok(None) => {}
                Err(error) => return Err(role_error(error)),
            }
        } else if let Some((provider, _)) = spec.split_once('/') {
            if config.providers.iter().any(|p| p.provider == provider) {
                let resolved = config.resolve_model_ref(spec).map_err(role_error)?;
                return bind(resolved, None).map(|switch| {
                    switch.with_display_secrets(provider_secret_values(Some(config)))
                });
            }
        }
    } else if spec.contains('/') {
        // Without a config, a `<provider>/...` reference cannot be resolved,
        // and guessing it is a bare model name would send a wrong name.
        let provider = spec.split_once('/').map(|(p, _)| p).unwrap_or(spec);
        if is_known_provider_name(provider) {
            return Err(ModelSwitchError::Config(
                "no config file found: switching to another provider needs configured providers, run /auth first"
                    .to_string(),
            ));
        }
    }

    bare_model(spec, current)
        .map(|switch| switch.with_display_secrets(provider_secret_values(config)))
}

fn bind(resolved: ResolvedModel, role: Option<String>) -> Result<ModelSwitch, ModelSwitchError> {
    let secrets = resolved.credential_values();
    let bound = resolved.bind().map_err(role_error)?;
    Ok(ModelSwitch {
        bound,
        role,
        display_secrets: secrets.iter().map(|(_, value)| value.clone()).collect(),
        secrets,
    })
}

fn role_error(error: RoleError) -> ModelSwitchError {
    ModelSwitchError::Role(redact(&error.to_string()))
}

fn bare_model(
    spec: &str,
    current: Option<&(Arc<LlmClient>, String)>,
) -> Result<ModelSwitch, ModelSwitchError> {
    let Some((llm, _)) = current else {
        return Err(ModelSwitchError::NoCurrentProvider {
            spec: redact(&echo(spec)),
        });
    };
    if spec.len() > MAX_MODEL_LEN {
        return Err(ModelSwitchError::InvalidSpec {
            spec: redact(&echo(spec)),
            reason: "the model name is too long",
        });
    }
    Ok(ModelSwitch::new(llm.clone(), spec))
}

fn check_spec(spec: &str) -> Result<(), ModelSwitchError> {
    if spec.is_empty() {
        return Err(ModelSwitchError::InvalidSpec {
            spec: String::new(),
            reason: "the model name is empty",
        });
    }
    if spec.len() > MAX_SPEC_LEN {
        return Err(ModelSwitchError::InvalidSpec {
            spec: "<redacted>".to_string(),
            reason: "too long",
        });
    }
    if !spec.chars().all(|c| c.is_ascii_graphic()) {
        return Err(ModelSwitchError::InvalidSpec {
            spec: redact(&echo(spec)),
            reason: "use visible ASCII characters, without spaces",
        });
    }
    if spec.starts_with('/') || spec.split('/').any(|segment| segment == "..") {
        return Err(ModelSwitchError::InvalidSpec {
            spec: redact(&echo(spec)),
            reason: "must not start with '/' or contain a '..' segment",
        });
    }
    Ok(())
}

fn is_role_like(spec: &str) -> bool {
    spec.len() <= 64
        && spec
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

fn is_known_provider_name(provider: &str) -> bool {
    matches!(
        provider,
        "openai"
            | "anthropic"
            | "mistral"
            | "openrouter"
            | "orcarouter"
            | "ollama"
            | "ovhcloud"
            | "openai_compatible"
            | "openai-compatible"
    )
}

/// The entries `/model` offers: configured roles first, then each distinct
/// `<provider>/<model>` the configured providers are set up for.
///
/// `current` marks the entries the session runs on now. `config` may be
/// `None` when there is no readable config; the list is then empty.
pub fn model_choices(
    config: Option<&ShaiConfig>,
    current: Option<&SessionModel>,
) -> Vec<ModelChoice> {
    let Some(config) = config else {
        return Vec::new();
    };
    let secrets = provider_secret_values(Some(config));
    let mut choices = Vec::new();
    for role in config.roles.names() {
        let target = config.resolve_role(&role).ok().flatten();
        let (detail, current_here) = match &target {
            Some(resolved) => {
                let label = format!("{}/{}", resolved.provider_name(), resolved.model());
                let is_current = current.is_some_and(|c| {
                    c.provider == resolved.provider_name() && c.model == resolved.model()
                });
                (format!("role -> {label}"), is_current)
            }
            None => ("role (cannot be resolved)".to_string(), false),
        };
        choices.push(ModelChoice {
            display: redact_with(&role, &secrets),
            spec: role,
            detail: redact_with(&detail, &secrets),
            current: current_here,
        });
    }
    let mut seen: Vec<(String, String)> = Vec::new();
    for provider in &config.providers {
        let key = (provider.provider.clone(), provider.model.clone());
        if provider.model.is_empty() || seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let spec = format!("{}/{}", provider.provider, provider.model);
        // Two entries for the same provider and model with different
        // settings cannot be told apart by this reference: leave it out.
        if matches!(
            config.resolve_model_ref(&spec),
            Err(crate::config::roles::RoleError::AmbiguousProvider { .. })
        ) {
            continue;
        }
        let is_current =
            current.is_some_and(|c| c.provider == provider.provider && c.model == provider.model);
        choices.push(ModelChoice {
            display: redact_with(&spec, &secrets),
            spec,
            detail: "configured provider".to_string(),
            current: is_current,
        });
    }
    choices
}

/// Text shown by `/model` without an argument, when no picker is opened.
pub fn format_model_listing(
    current: Option<&SessionModel>,
    choices: &[ModelChoice],
    secrets: &[String],
) -> String {
    let mut lines = Vec::new();
    match current {
        Some(current) => {
            let role = choices
                .iter()
                .find(|choice| choice.current && !choice.spec.contains('/'))
                .map(|choice| format!(" (role {})", choice.display));
            lines.push(format!(
                "Current model: {}{}",
                redact_with(&current.label(), secrets),
                role.unwrap_or_default()
            ));
        }
        None => lines.push("Current model: unknown".to_string()),
    }
    if choices.is_empty() {
        lines.push("No configured roles or provider models to switch to.".to_string());
    } else {
        lines.push("Available:".to_string());
        for choice in choices {
            let marker = if choice.current { "*" } else { " " };
            lines.push(format!(
                "  {marker} {:<40} {}",
                choice.display, choice.detail
            ));
        }
    }
    lines.push(format!(
        "{MODEL_USAGE}. A bare model name stays on the current provider."
    ));
    lines.join("\n")
}

/// The configured provider entries, for finding credentials to redact.
pub fn provider_secret_values(config: Option<&ShaiConfig>) -> Vec<String> {
    let Some(config) = config else {
        return Vec::new();
    };
    config
        .providers
        .iter()
        .flat_map(credential_values)
        .map(|(_, value)| value)
        .collect()
}

/// Settings of a provider entry that must stay out of advisor requests.
///
/// Same rule as at startup: every non-empty value of the entry, whatever
/// the variable is named, plus the provider's standard API key when the
/// entry leaves it out and the client takes it from the user's environment.
pub(crate) fn credential_values(provider: &ProviderConfig) -> Vec<(String, String)> {
    let mut values: Vec<(String, String)> = provider
        .env_vars
        .iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if let Some((name, value)) =
        crate::config::roles::env_fallback_key(&provider.provider, &provider.env_vars)
    {
        if !values.iter().any(|(_, existing)| *existing == value) {
            values.push((name, value));
        }
    }
    values
}

static SECRET_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        // Well-known key prefixes.
        r"(?i)\b(?:sk|pk|rk|ghp|gho|ghu|ghs|ghr|glpat|xox[abprs])[-_][A-Za-z0-9_\-]{4,}",
        r"\b(?:AKIA|ASIA)[A-Z0-9]{12,}",
        // OpenRouter-style keys, which carry digits (not words like "or-tools").
        r"(?i)\bor[-_](?:[A-Za-z_-]*[0-9])[A-Za-z0-9_\-]{3,}",
        r"\bAIza[A-Za-z0-9_\-]{20,}",
        // Authorization headers and bearer tokens.
        r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=\-]{4,}",
        // key=value, token: value and similar.
        r#"(?i)\b[A-Za-z0-9_\-]*(?:api[_\-]?key|token|secret|password|passwd|authorization)[\"']?\s*[=:]\s*[\"']?[^\s\"',]+"#,
        // Credentials in a URL.
        r"://[^/\s:@]+:[^/\s@]+@",
        // JWTs.
        r"\beyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}",
    ]
    .iter()
    .map(|pattern| Regex::new(pattern).expect("secret pattern compiles"))
    .collect()
});

/// Replace anything that looks like a credential with `<redacted>`.
///
/// Model names and role names never look like this; a pasted key does.
pub fn redact(text: &str) -> String {
    redact_with(text, &[])
}

/// [`redact`], and also replace every occurrence of each value in `known`.
pub fn redact_with(text: &str, known: &[String]) -> String {
    let mut out = text.to_string();
    for value in known {
        if value.len() >= 6 && out.contains(value.as_str()) {
            out = out.replace(value.as_str(), "<redacted>");
        }
    }
    for pattern in SECRET_PATTERNS.iter() {
        out = pattern.replace_all(&out, "<redacted>").into_owned();
    }
    out
}

fn echo(text: &str) -> String {
    if text.chars().count() <= MAX_ECHO_LEN {
        text.to_string()
    } else {
        let cut: String = text.chars().take(MAX_ECHO_LEN).collect();
        format!("{cut}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::roles::RolesConfig;
    use shai_llm::ToolCallMethod;
    use std::collections::HashMap;

    const SECRET: &str = "sk-test-do-not-print-0123456789";

    fn provider(name: &str, model: &str, env: &[(&str, &str)]) -> ProviderConfig {
        ProviderConfig {
            provider: name.to_string(),
            env_vars: env
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            model: model.to_string(),
            tool_method: ToolCallMethod::FunctionCall,
        }
    }

    fn config(providers: Vec<ProviderConfig>, roles: &[(&str, &str)]) -> ShaiConfig {
        ShaiConfig {
            providers,
            selected_provider: 0,
            mcp_configs: HashMap::new(),
            roles: RolesConfig::from_pairs(roles.iter().copied()),
            prewalk: Default::default(),
            anonymous_fallback: None,
            advisor: Default::default(),
        }
    }

    fn sample() -> ShaiConfig {
        config(
            vec![
                provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)]),
                provider(
                    "ollama",
                    "qwen3:8b",
                    &[("OLLAMA_BASE_URL", "http://127.0.0.1:11434")],
                ),
            ],
            &[("fast", "openai/gpt-4o-mini"), ("local", "ollama/qwen3:8b")],
        )
    }

    fn current(provider: &'static str, model: &str) -> (Arc<LlmClient>, String) {
        let _ = provider;
        (
            crate::agent::scripted_llm::Script::default().client("openai"),
            model.to_string(),
        )
    }

    #[test]
    fn parses_no_argument_one_argument_and_rejects_more() {
        assert_eq!(parse_model_command("/model").unwrap(), ModelCommand::Show);
        assert_eq!(
            parse_model_command("  /model  ").unwrap(),
            ModelCommand::Show
        );
        assert_eq!(parse_model_command("").unwrap(), ModelCommand::Show);
        assert_eq!(
            parse_model_command("/model fast").unwrap(),
            ModelCommand::Switch("fast".to_string())
        );
        assert_eq!(
            parse_model_command("/model   openai/gpt-4o ").unwrap(),
            ModelCommand::Switch("openai/gpt-4o".to_string())
        );
        assert_eq!(
            parse_model_command("ollama/qwen3:8b").unwrap(),
            ModelCommand::Switch("ollama/qwen3:8b".to_string())
        );
        assert_eq!(
            parse_model_command("/model a b"),
            Err(ModelSwitchError::TooManyArguments)
        );
        assert_eq!(
            parse_model_command("/model openai/gpt-4o extra"),
            Err(ModelSwitchError::TooManyArguments)
        );
        assert_eq!(ModelSwitchError::TooManyArguments.to_string(), MODEL_USAGE);
    }

    #[test]
    fn resolves_a_configured_role() {
        let cfg = sample();
        let cur = current("openai", "gpt-4o");
        let switch = resolve_model_switch(Some(&cfg), "local", Some(&cur)).unwrap();
        assert_eq!(switch.provider(), "ollama");
        assert_eq!(switch.model(), "qwen3:8b");
        assert_eq!(switch.role(), Some("local"));
        assert_eq!(switch.label(), "ollama/qwen3:8b");

        let switch = resolve_model_switch(Some(&cfg), "fast", Some(&cur)).unwrap();
        assert_eq!(switch.label(), "openai/gpt-4o-mini");
        assert_eq!(switch.role(), Some("fast"));
    }

    #[test]
    fn resolves_provider_slash_model_on_a_configured_provider() {
        let cfg = sample();
        let cur = current("openai", "gpt-4o");
        let switch = resolve_model_switch(Some(&cfg), "ollama/llama3.2", Some(&cur)).unwrap();
        assert_eq!(switch.provider(), "ollama");
        assert_eq!(switch.model(), "llama3.2");
        assert_eq!(switch.role(), None);
        // Model ids with slashes keep everything after the provider.
        let switch = resolve_model_switch(Some(&cfg), "openai/gpt-4o-mini", Some(&cur)).unwrap();
        assert_eq!(switch.model(), "gpt-4o-mini");
    }

    #[test]
    fn a_bare_model_name_stays_on_the_current_provider_and_client() {
        let cfg = sample();
        let cur = current("openai", "gpt-4o");
        let switch = resolve_model_switch(Some(&cfg), "gpt-4.1", Some(&cur)).unwrap();
        assert_eq!(switch.provider(), "openai");
        assert_eq!(switch.model(), "gpt-4.1");
        assert!(Arc::ptr_eq(switch.llm(), &cur.0));

        // A model id whose first segment is not a configured provider is a
        // bare model name on the current provider.
        let switch =
            resolve_model_switch(Some(&cfg), "anthropic/claude-sonnet-4", Some(&cur)).unwrap();
        assert_eq!(switch.provider(), "openai");
        assert_eq!(switch.model(), "anthropic/claude-sonnet-4");
        assert!(Arc::ptr_eq(switch.llm(), &cur.0));

        // Uppercase names are never roles.
        let switch = resolve_model_switch(Some(&cfg), "Meta-Llama", Some(&cur)).unwrap();
        assert_eq!(switch.model(), "Meta-Llama");
    }

    #[test]
    fn a_bare_model_without_a_current_client_is_an_error() {
        let cfg = sample();
        let err = resolve_model_switch(Some(&cfg), "gpt-4.1", None).unwrap_err();
        assert!(matches!(err, ModelSwitchError::NoCurrentProvider { .. }));
    }

    #[test]
    fn unknown_providers_roles_and_missing_credentials_fail_without_fallback() {
        // A key exported by the user would otherwise fill the missing
        // credential from the user-environment snapshot.
        let _lock = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _env = crate::config::test_env::UserEnvGuard::enter(&[]);
        let cfg = sample();
        let cur = current("openai", "gpt-4o");

        // Configured provider that cannot be used: no credentials.
        let keyless = config(
            vec![
                provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)]),
                provider("anthropic", "claude", &[]),
            ],
            &[],
        );
        let err = resolve_model_switch(Some(&keyless), "anthropic/claude", Some(&cur)).unwrap_err();
        assert!(matches!(err, ModelSwitchError::Role(_)), "{err:?}");
        assert!(!err.to_string().contains(SECRET));

        // Role configured to an unknown provider.
        let bad_role = config(
            vec![provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)])],
            &[("broken", "nosuch/model")],
        );
        let err = resolve_model_switch(Some(&bad_role), "broken", Some(&cur)).unwrap_err();
        assert!(matches!(err, ModelSwitchError::Role(_)), "{err:?}");

        // Malformed reference to a configured provider.
        let err = resolve_model_switch(Some(&cfg), "openai/", Some(&cur)).unwrap_err();
        assert!(matches!(err, ModelSwitchError::Role(_)), "{err:?}");

        // Invalid characters.
        assert!(matches!(
            resolve_model_switch(Some(&cfg), "bad\u{0}name", Some(&cur)),
            Err(ModelSwitchError::InvalidSpec { .. })
        ));
        assert!(matches!(
            resolve_model_switch(Some(&cfg), "", Some(&cur)),
            Err(ModelSwitchError::InvalidSpec { .. })
        ));
    }

    #[test]
    fn choices_list_roles_then_provider_models_and_mark_the_current_one() {
        let cfg = sample();
        let now = SessionModel {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
        };
        let choices = model_choices(Some(&cfg), Some(&now));
        let specs: Vec<&str> = choices.iter().map(|c| c.spec.as_str()).collect();
        assert_eq!(
            specs,
            vec!["fast", "local", "openai/gpt-4o", "ollama/qwen3:8b"]
        );
        assert!(choices[0].current, "role fast is openai/gpt-4o-mini");
        assert!(!choices[2].current);

        let text = format_model_listing(Some(&now), &choices, &[]);
        assert!(
            text.contains("Current model: openai/gpt-4o-mini (role fast)"),
            "{text}"
        );
        assert!(text.contains("/model"), "{text}");
        assert!(text.is_ascii());

        let now = SessionModel {
            provider: "ollama".to_string(),
            model: "qwen3:8b".to_string(),
        };
        let choices = model_choices(Some(&cfg), Some(&now));
        let text = format_model_listing(Some(&now), &choices, &[]);
        assert!(
            text.contains("Current model: ollama/qwen3:8b (role local)"),
            "{text}"
        );

        assert!(model_choices(None, None).is_empty());
        let text = format_model_listing(None, &[], &[]);
        assert!(text.contains("Current model: unknown"), "{text}");
    }

    #[test]
    fn secret_like_text_is_redacted() {
        for secret in [
            "sk-proj-abcdefghijklmnop",
            "sk-or-v1-0123456789abcdef",
            "or-0123456789abcdef",
            "ghp_abcdefghijklmnop",
            "Bearer abcdef123456",
            "OPENAI_API_KEY=abcdef123456",
            "https://user:hunter2pass@example.com/v1",
        ] {
            let redacted = redact(&format!("bad {secret} here"));
            assert!(!redacted.contains(secret), "{secret} leaked in {redacted}");
            assert!(redacted.contains("<redacted>"), "{redacted}");
        }
        for plain in [
            "gpt-4o",
            "openai/gpt-4o-mini",
            "ollama/qwen3:8b",
            "fast",
            "or-tools",
            "openrouter/x",
        ] {
            assert_eq!(redact(plain), plain);
        }
        assert_eq!(
            redact_with(
                "value my-configured-secret",
                &["my-configured-secret".to_string()]
            ),
            "value <redacted>"
        );
    }

    #[test]
    fn errors_and_debug_never_show_secrets() {
        let cfg = sample();
        let cur = current("openai", "gpt-4o");
        // A pasted key as the argument.
        for spec in [SECRET, "openai/sk-abcdef123456", "sk-abcdef123456/x"] {
            if let Err(err) = resolve_model_switch(Some(&cfg), spec, Some(&cur)) {
                let shown = format!("{err} {err:?}");
                assert!(!shown.contains("0123456789"), "{shown}");
                assert!(!shown.contains("abcdef123456"), "{shown}");
            }
        }
        let long = "sk-".to_string() + &"a".repeat(400);
        let err = resolve_model_switch(Some(&cfg), &long, Some(&cur)).unwrap_err();
        assert!(!err.to_string().contains("aaaa"), "{err}");

        let switch = resolve_model_switch(Some(&cfg), "fast", Some(&cur)).unwrap();
        let debug = format!("{switch:?}");
        assert!(!debug.contains(SECRET), "{debug}");
        assert!(debug.contains("openai/gpt-4o-mini"), "{debug}");
        assert_eq!(switch.secrets().len(), 1, "openai key kept for redaction");
        let bare = resolve_model_switch(Some(&cfg), "gpt-4.1", Some(&cur)).unwrap();
        let debug = format!("{bare:?}");
        assert!(!debug.contains(SECRET), "{debug}");

        let values = provider_secret_values(Some(&cfg));
        assert!(values.contains(&SECRET.to_string()), "{values:?}");
        // Every non-empty provider setting is kept, whatever its name.
        assert!(
            values.contains(&"http://127.0.0.1:11434".to_string()),
            "{values:?}"
        );
    }

    #[test]
    fn choices_keep_the_real_target_apart_from_the_redacted_label() {
        let cfg = config(
            vec![provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)])],
            &[
                ("sk-prod", "openai/gpt-4o-mini"),
                ("ghp_fast", "openai/gpt-4.1"),
            ],
        );
        let choices = model_choices(Some(&cfg), None);
        let specs: Vec<&str> = choices.iter().map(|c| c.spec.as_str()).collect();
        assert_eq!(specs, vec!["ghp_fast", "sk-prod", "openai/gpt-4o"]);
        for choice in &choices[..2] {
            assert_eq!(choice.display, "<redacted>", "{choice:?}");
            let debug = format!("{choice:?}");
            assert!(!debug.contains(&choice.spec), "{debug}");
        }
        let text = format_model_listing(None, &choices, &[]);
        assert!(!text.contains("sk-prod"), "{text}");
        assert!(!text.contains("ghp_fast"), "{text}");

        // The real target still resolves to the role.
        let cur = current("openai", "gpt-4o");
        let switch = resolve_model_switch(Some(&cfg), &choices[1].spec, Some(&cur)).unwrap();
        assert_eq!(switch.role(), Some("sk-prod"));
        assert_eq!(switch.model(), "gpt-4o-mini");
    }

    #[test]
    fn ambiguous_provider_models_are_left_out_of_the_choices() {
        let cfg = config(
            vec![
                provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)]),
                provider(
                    "openai",
                    "gpt-4o",
                    &[("OPENAI_API_KEY", "sk-other-key-0123456789")],
                ),
                provider("ollama", "qwen3:8b", &[]),
            ],
            &[],
        );
        let specs: Vec<String> = model_choices(Some(&cfg), None)
            .into_iter()
            .map(|c| c.spec)
            .collect();
        assert!(!specs.contains(&"openai/gpt-4o".to_string()), "{specs:?}");
        assert!(specs.contains(&"ollama/qwen3:8b".to_string()), "{specs:?}");

        // Two entries that agree are still offered.
        let same = config(
            vec![
                provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)]),
                provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)]),
            ],
            &[],
        );
        let specs: Vec<String> = model_choices(Some(&same), None)
            .into_iter()
            .map(|c| c.spec)
            .collect();
        assert_eq!(specs, vec!["openai/gpt-4o"]);
    }
}
