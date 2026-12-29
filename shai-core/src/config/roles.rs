// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Named secondary models ("roles").
//!
//! A session runs on one primary model, chosen by `selected_provider`. The
//! optional `roles` section of the auth config names *additional* models that
//! opt-in features can use next to it:
//!
//! ```jsonc
//! {
//!   "providers": [ /* ... */ ],
//!   "selected_provider": 0,
//!   "roles": {
//!     "planner": "anthropic/claude-sonnet-4-5",
//!     "cheap": "ollama/qwen3:8b"
//!   }
//! }
//! ```
//!
//! Each value is a `<provider>/<model>` reference. The provider part must name
//! an entry of `providers`; the role inherits that entry's credentials and
//! base URL, and only swaps the model. A role never carries credentials of its
//! own. For `openai`, `anthropic`, `mistral`, `openrouter` and `orcarouter`, a missing API
//! key may be taken from the user's environment as it was before
//! [`super::config::ShaiConfig::set_env_vars`] exported a provider's values,
//! and only that provider's own standard variable is used. An entry that
//! overrides the endpoint, or a provider that accepts a custom URL (`ollama`,
//! `openai_compatible`, `ovhcloud`), stays config-only.
//!
//! Resolution is deliberately strict:
//!
//! * it is synchronous and offline: nothing here talks to a provider;
//! * a role that is not configured resolves to `Ok(None)`, which callers treat
//!   as "feature off";
//! * anything else that cannot be resolved is an error. There is no fallback to
//!   the primary model, to another provider, or to the built-in default
//!   config.
//!
//! What resolution cannot know is whether the provider actually serves the
//! model: that would take a network call. A well-formed but wrong model name
//! is reported by the provider on first use, and nothing here substitutes
//! another model for it.

use super::anonymous_fallback::{
    deny_message, env_anonymous_fallback, evaluate_anonymous_fallback_gate,
    resolve_anonymous_fallback, AnonymousFallbackMode, FallbackGate, FallbackInteraction,
    FallbackSituation,
};
use super::config::{ProviderConfig, ShaiConfig};
use super::section::{RawSection, Repeated};
use super::user_env;
use serde::de::{MapAccess, Visitor};
use serde::Deserializer;
use shai_llm::client::IsolatedSettings;
use shai_llm::LlmClient;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

/// Longest accepted role name.
const MAX_ROLE_NAME_LEN: usize = 64;
/// Longest accepted provider name in a reference.
const MAX_PROVIDER_LEN: usize = 32;
/// Longest accepted model identifier.
const MAX_MODEL_LEN: usize = 200;
/// Longest piece of user input quoted back in an error message.
const MAX_ECHO_LEN: usize = 80;
/// Most names listed in an error message.
const MAX_LISTED: usize = 16;

/// Providers with a fixed official endpoint, and the one standard API-key
/// variable that may fill a missing entry from the pre-export user-env
/// snapshot. `openai_compatible`, `ollama` and `ovhcloud` are deliberately
/// absent: they accept a custom base URL, and a keyless OVHcloud entry is
/// anonymous access, which cannot back a role.
const FIXED_OFFICIAL_ENDPOINTS: &[(&str, &str)] = &[
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("mistral", "MISTRAL_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("orcarouter", "ORCAROUTER_API_KEY"),
];

fn standard_api_key_var(provider: &str) -> Option<&'static str> {
    FIXED_OFFICIAL_ENDPOINTS
        .iter()
        .find(|(name, _)| *name == provider)
        .map(|(_, key)| *key)
}

/// If the entry holds a non-blank value for `key` under any ASCII case,
/// make sure the canonical name is present and return that value.
///
/// `LlmClient::isolated_settings` looks up the canonical name exactly, so a
/// differently cased configured key would otherwise be treated as present
/// here and then missed at lookup, blocking env fallback without being used.
/// A non-blank canonical key keeps precedence. If several case variants
/// carry non-blank values, the one whose name sorts first is copied under
/// the canonical name.
fn canonicalize_configured_key(
    env_vars: &mut HashMap<String, String>,
    key: &str,
) -> Option<String> {
    if let Some(value) = env_vars.get(key).filter(|value| !value.trim().is_empty()) {
        return Some(value.clone());
    }
    let mut variants: Vec<(String, String)> = env_vars
        .iter()
        .filter(|(name, value)| name.eq_ignore_ascii_case(key) && !value.trim().is_empty())
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if variants.is_empty() {
        return None;
    }
    variants.sort_by(|a, b| a.0.cmp(&b.0));
    let value = variants[0].1.clone();
    env_vars.insert(key.to_string(), value.clone());
    Some(value)
}

/// True when the entry names a base URL, host, or endpoint of its own.
///
/// Official-endpoint providers do not currently honour these keys, but any
/// present name that looks like a URL or host still counts as an override,
/// including a blank or whitespace-only value: the key must not be taken
/// from the environment and sent at an endpoint the entry appears to name.
/// The match is fail-closed, so unrecognized forms such as `URL`, `HOST`,
/// `BASEURL`, `OPENROUTER_URL`, and `OPENROUTER_HOST` also refuse fallback.
fn entry_overrides_endpoint(env_vars: &HashMap<String, String>) -> bool {
    env_vars.keys().any(|name| is_endpoint_override_key(name))
}

fn is_endpoint_override_key(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    matches!(
        name.as_str(),
        "URL"
            | "HOST"
            | "BASEURL"
            | "BASE_URL"
            | "API_BASE"
            | "API_BASE_URL"
            | "API_URL"
            | "ENDPOINT"
            | "API_ENDPOINT"
    ) || name.ends_with("_URL")
        || name.ends_with("_HOST")
        || name.ends_with("_BASEURL")
        || name.ends_with("_BASE_URL")
        || name.ends_with("_API_BASE")
        || name.ends_with("_API_BASE_URL")
        || name.ends_with("_API_URL")
        || name.ends_with("_ENDPOINT")
        || name.ends_with("_API_ENDPOINT")
}

/// Official-endpoint provider, and the entry does not override the URL.
/// This is the only case in which a missing key may come from the snapshot,
/// and the only case in which the error text mentions the environment.
fn env_fallback_applies(provider: &str, env_vars: &HashMap<String, String>) -> bool {
    standard_api_key_var(provider).is_some() && !entry_overrides_endpoint(env_vars)
}

/// Copy of `env_vars`, with the provider's standard API key filled from the
/// pre-export snapshot when the rules allow it. A non-blank value in the
/// entry always wins, including a differently cased key name, which is
/// copied under the canonical name so the settings lookup can see it. The
/// second value is the key source for logging (`"config"` or `"env"`), or
/// `None` when this path did not supply a key.
fn complete_role_env(
    provider: &str,
    env_vars: &HashMap<String, String>,
) -> (HashMap<String, String>, Option<&'static str>) {
    let mut completed = env_vars.clone();
    let Some(key) = standard_api_key_var(provider) else {
        return (completed, None);
    };
    if canonicalize_configured_key(&mut completed, key).is_some() {
        tracing::debug!(provider, source = "config", "role provider key source");
        return (completed, Some("config"));
    }
    if !env_fallback_applies(provider, &completed) {
        return (completed, None);
    }
    if let Some(value) = user_env::user_env_var(key) {
        completed.insert(key.to_string(), value);
        tracing::debug!(provider, source = "env", "role provider key source");
        return (completed, Some("env"));
    }
    (completed, None)
}

fn describe_unusable_provider(
    provider: &str,
    env_vars: &HashMap<String, String>,
    error: impl std::fmt::Display,
) -> String {
    let text = error.to_string();
    let Some(key) = standard_api_key_var(provider) else {
        return text;
    };
    if env_fallback_applies(provider, env_vars)
        && text.contains("not found in the provider's config entry")
    {
        return format!(
            "{key} not found in the provider's config entry or the {key} environment variable"
        );
    }
    text
}

fn role_isolated_settings(
    provider: &str,
    env_vars: &HashMap<String, String>,
) -> Result<IsolatedSettings, String> {
    let (completed, _) = complete_role_env(provider, env_vars);
    LlmClient::isolated_settings(provider, &completed)
        .map_err(|error| describe_unusable_provider(provider, env_vars, error))
}

/// The provider's standard API key and its value, when the entry leaves it
/// out and the client built for this entry takes it from the user's
/// environment snapshot. `None` otherwise.
pub(crate) fn env_fallback_key(
    provider: &str,
    env_vars: &std::collections::HashMap<String, String>,
) -> Option<(String, String)> {
    let (_, source) = complete_role_env(provider, env_vars);
    if source != Some("env") {
        return None;
    }
    let key = standard_api_key_var(provider)?;
    let value = super::user_env::user_env_var(key)?;
    if value.is_empty() {
        return None;
    }
    Some((key.to_string(), value))
}

fn bind_role_client(
    provider: &str,
    env_vars: &HashMap<String, String>,
) -> Result<LlmClient, String> {
    let (completed, _) = complete_role_env(provider, env_vars);
    LlmClient::create_provider_isolated(provider, &completed)
        .map_err(|error| describe_unusable_provider(provider, env_vars, error))
}

/// Why a role or model reference could not be resolved.
///
/// Messages are bounded and name roles and providers. They never include a
/// value from a provider's `env_vars`, and never the value of a role read from
/// the config file: a malformed value may be something the user meant as a
/// credential.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RoleError {
    /// There is no config file. The built-in default config is never used to
    /// resolve a secondary model.
    #[error(
        "no config file found: secondary models need configured providers, run `shai auth` first"
    )]
    ConfigMissing,

    /// The config file exists but could not be read or parsed. `reason` says
    /// where, without quoting the file.
    #[error(
        "the config file {path} could not be loaded ({reason}); fix it before using a secondary model"
    )]
    ConfigInvalid { path: String, reason: String },

    /// The config file has more than one `roles` section. Neither is used.
    #[error("the config has more than one \"roles\" section; keep a single one")]
    RepeatedRoles,

    /// The `roles` section exists but is not a JSON object that can be read.
    #[error(
        "the \"roles\" section of the config must be an object mapping a role name to \"<provider>/<model>\""
    )]
    MalformedRoles,

    /// The `roles` section defines the same role more than once.
    #[error("the \"roles\" section of the config defines role {role:?} more than once")]
    DuplicateRole { role: String },

    /// The `roles` section has a key that is not a valid role name.
    #[error(
        "the \"roles\" section of the config has an invalid role name {key:?}: use 1 to {} lowercase letters, digits, '-' or '_'",
        MAX_ROLE_NAME_LEN
    )]
    InvalidRoleKey { key: String },

    /// A role name that is empty, too long, or uses other characters than
    /// lowercase letters, digits, `-` and `_`.
    #[error(
        "invalid role name {role:?}: use 1 to {} lowercase letters, digits, '-' or '_'",
        MAX_ROLE_NAME_LEN
    )]
    InvalidRoleName { role: String },

    /// A role whose value is not a plain string, for example an object that
    /// tries to carry its own credentials.
    #[error(
        "role {role:?} must be a string of the form \"<provider>/<model>\"; a role takes its credentials from the provider it names and cannot define its own"
    )]
    InvalidRoleEntry { role: String },

    /// A role whose value is not a well-formed `<provider>/<model>`. The value
    /// itself is deliberately left out.
    #[error("role {role:?} is not a valid \"<provider>/<model>\" reference: {reason}")]
    InvalidRoleReference { role: String, reason: &'static str },

    /// A reference given directly (not read from `roles`) that is not a
    /// well-formed `<provider>/<model>`.
    #[error("invalid model reference {reference:?}: {reason}")]
    InvalidModelRef {
        reference: String,
        reason: &'static str,
    },

    /// A target that is neither a usable role name nor a reference.
    #[error("{target:?} is neither a role name nor a \"<provider>/<model>\" reference")]
    InvalidTarget { target: String },

    /// A setting of the config file, such as `prewalk.into`, that should name
    /// a model and does not. The value itself is deliberately left out.
    #[error(
        "{setting:?} is neither a role name nor a valid \"<provider>/<model>\" reference: {reason}"
    )]
    InvalidSetting {
        setting: &'static str,
        reason: &'static str,
    },

    /// A setting of the config file that names a role which is not
    /// configured. The value itself is deliberately left out.
    #[error("{setting:?} names a role that is not configured (configured roles: {})", listed(.known))]
    UnknownRoleInSetting {
        setting: &'static str,
        known: Vec<String>,
    },

    /// A role that was asked for by name but is not configured.
    #[error("role {role:?} is not configured (configured roles: {}); to name a model directly, use \"<provider>/<model>\"", listed(.known))]
    UnknownRole { role: String, known: Vec<String> },

    /// A reference to a provider that has no entry in `providers`.
    #[error("{origin} names a provider that is not configured (configured providers: {})", listed(.configured))]
    UnknownProvider {
        origin: String,
        configured: Vec<String>,
    },

    /// The provider entry the reference points at cannot back a secondary
    /// model, for example because it has no API key of its own.
    #[error("{origin} cannot use provider {provider:?}: {reason}")]
    UnusableProvider {
        origin: String,
        provider: String,
        reason: String,
    },

    /// Several entries share the provider name and the reference does not
    /// single one out.
    #[error("{origin} is ambiguous: {count} {provider:?} providers are configured {}; name a model exactly one of them is configured for, or remove the entries you do not use", ambiguity(*.exact_model))]
    AmbiguousProvider {
        origin: String,
        provider: String,
        count: usize,
        /// True when all of them are configured for the requested model.
        exact_model: bool,
    },
}

/// Names for an error message: quoted, and cut to a bounded list.
fn listed(names: &[String]) -> String {
    if names.is_empty() {
        return "none".to_string();
    }
    let mut shown: Vec<String> = names
        .iter()
        .take(MAX_LISTED)
        .map(|name| format!("{:?}", echo(name)))
        .collect();
    if names.len() > MAX_LISTED {
        shown.push(format!("and {} more", names.len() - MAX_LISTED));
    }
    shown.join(", ")
}

fn ambiguity(exact_model: bool) -> &'static str {
    if exact_model {
        "for that model with different settings"
    } else {
        "that are not interchangeable, and none of them is configured for that model"
    }
}

/// `text` cut to a length that is reasonable to quote in an error message.
fn echo(text: &str) -> String {
    if text.chars().count() <= MAX_ECHO_LEN {
        text.to_string()
    } else {
        let cut: String = text.chars().take(MAX_ECHO_LEN).collect();
        format!("{cut}…")
    }
}

/// The `roles` section of the config file, kept as the JSON text it was
/// written as.
///
/// The section is not deserialized into a typed map on purpose. A typed map
/// would turn a wrong value inside `roles` into a failure to load the *whole*
/// config, and a config that fails to load makes the primary model fall back
/// to the built-in default. Keeping the text confines such a mistake to roles:
/// the rest of the config loads as it did when the key was unknown, the
/// section is written back unchanged on save, and resolving a role fails
/// closed. One difference from an unknown key remains: the bytes of the
/// section have to be valid UTF-8, or the file does not load.
///
/// A `roles` key that appears twice is confined in the same way: the file
/// loads, both copies are kept, and no role resolves until one is removed.
/// Only a JSON syntax error still stops the whole file from loading, as it
/// does anywhere else in it.
#[derive(Clone, Default, PartialEq)]
pub struct RolesConfig(RawSection);

impl RolesConfig {
    /// True when the config has no `roles` section.
    pub fn is_unset(&self) -> bool {
        self.0.is_unset()
    }

    /// The section as found in the file.
    pub(crate) fn section(&self) -> &RawSection {
        &self.0
    }

    pub(crate) fn section_mut(&mut self) -> &mut RawSection {
        &mut self.0
    }

    /// Build a roles section from `(role, "<provider>/<model>")` pairs.
    /// No pairs means no section.
    pub fn from_pairs<I, K, V>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let entries: Vec<String> = pairs
            .into_iter()
            .map(|(role, reference)| {
                format!(
                    "{}:{}",
                    serde_json::Value::String(role.into()),
                    serde_json::Value::String(reference.into())
                )
            })
            .collect();
        if entries.is_empty() {
            return Self::default();
        }
        Self(RawSection::from_text(format!("{{{}}}", entries.join(","))).unwrap_or_default())
    }

    /// Names of the roles that are configured, sorted: the entries with a
    /// string value. Empty when the section is missing or cannot be used.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .checked_entries(&[])
            .unwrap_or_default()
            .into_iter()
            .filter(|(_, value)| value.is_string())
            .map(|(name, _)| name)
            .collect();
        names.sort();
        names
    }

    /// The entries of the section, once the section as a whole is known to be
    /// sound: an object whose keys are valid, distinct role names.
    ///
    /// One bad key condemns the whole section. A key that differs from a valid
    /// name by case or a stray space would otherwise never match, and the
    /// feature behind it would be off while its owner believes it is on.
    fn checked_entries(
        &self,
        known: &[String],
    ) -> Result<Vec<(String, serde_json::Value)>, RoleError> {
        let text = match self.0.text() {
            Ok(None) => return Ok(Vec::new()),
            Ok(Some(text)) => text,
            Err(Repeated) => return Err(RoleError::RepeatedRoles),
        };
        let entries = parse_entries(text)?;
        for (index, (name, _)) in entries.iter().enumerate() {
            if !is_role_name(name) {
                // Redact the whole key before cutting it, so a cut never
                // leaves the start of a configured value.
                return Err(RoleError::InvalidRoleKey {
                    key: echo(&crate::config::model_switch::redact_with(name, known)),
                });
            }
            if entries[..index].iter().any(|(earlier, _)| earlier == name) {
                return Err(RoleError::DuplicateRole { role: name.clone() });
            }
        }
        Ok(entries)
    }

    /// The reference configured for `role`, if any.
    fn reference(&self, role: &str, known: &[String]) -> Result<Option<String>, RoleError> {
        validate_role_name(role, known)?;
        let entries = self.checked_entries(known)?;
        match entries.into_iter().find(|(name, _)| name == role) {
            None => Ok(None),
            Some((_, serde_json::Value::String(reference))) => Ok(Some(reference)),
            // `null` included: a value was written, and it is not a
            // reference. Only a role that is not listed is turned off.
            Some(_) => Err(RoleError::InvalidRoleEntry {
                role: role.to_string(),
            }),
        }
    }
}

/// Read the section's text as a JSON object, keeping every entry in order,
/// duplicates included, so that they can be reported.
fn parse_entries(text: &str) -> Result<Vec<(String, serde_json::Value)>, RoleError> {
    struct Entries;

    impl<'de> Visitor<'de> for Entries {
        type Value = Vec<(String, serde_json::Value)>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut entries = Vec::new();
            while let Some(entry) = map.next_entry::<String, serde_json::Value>()? {
                entries.push(entry);
            }
            Ok(entries)
        }
    }

    let mut deserializer = serde_json::Deserializer::from_str(text);
    let entries = deserializer
        .deserialize_map(Entries)
        .map_err(|_| RoleError::MalformedRoles)?;
    deserializer.end().map_err(|_| RoleError::MalformedRoles)?;
    Ok(entries)
}

// Nothing of the section is printed: it has not been validated at this point.
impl fmt::Debug for RolesConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.is_unset() {
            "RolesConfig(unset)"
        } else {
            "RolesConfig(set)"
        })
    }
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_'
}

fn is_role_name(role: &str) -> bool {
    !role.is_empty() && role.len() <= MAX_ROLE_NAME_LEN && role.chars().all(is_name_char)
}

/// Checks that the role is a usable role name.
///
/// An invalid name is quoted in the error only after it is redacted with
/// the known values (configured provider values and credential patterns), so
/// that a secret placed where a role name belongs is removed whole, before
/// the quoted text is cut to its maximum length.
fn validate_role_name(role: &str, known: &[String]) -> Result<(), RoleError> {
    if is_role_name(role) {
        Ok(())
    } else {
        let redacted = crate::config::model_switch::redact_with(role, known);
        Err(RoleError::InvalidRoleName {
            role: echo(&redacted),
        })
    }
}

/// A parsed `<provider>/<model>` reference.
struct ModelRef<'a> {
    provider: &'a str,
    model: &'a str,
}

impl<'a> ModelRef<'a> {
    /// Parse `<provider>/<model>`, returning why it is malformed otherwise.
    ///
    /// The provider is everything before the first `/`, so model identifiers
    /// that contain slashes (`openrouter/anthropic/claude-sonnet-4`) work.
    /// Both parts are bounded, and the model is limited to visible ASCII: no
    /// whitespace, control or invisible characters, so that what is shown is
    /// what is sent.
    fn parse(reference: &'a str) -> Result<Self, &'static str> {
        let (provider, model) = reference
            .split_once('/')
            .ok_or("expected \"<provider>/<model>\"")?;
        if provider.is_empty() {
            return Err("the provider name is empty");
        }
        if provider.len() > MAX_PROVIDER_LEN || !provider.chars().all(is_name_char) {
            return Err(
                "the provider name must be at most 32 lowercase letters, digits, '-' or '_'",
            );
        }
        if model.is_empty() {
            return Err("the model name is empty");
        }
        if model.len() > MAX_MODEL_LEN {
            return Err("the model name is too long");
        }
        if !model.chars().all(|c| c.is_ascii_graphic()) {
            return Err("the model name may only contain visible ASCII characters, without spaces");
        }
        if model.starts_with('/') || model.split('/').any(|segment| segment == "..") {
            return Err("the model name must not start with '/' or contain a '..' segment");
        }
        Ok(Self { provider, model })
    }
}

/// A secondary model resolved against the configured providers.
///
/// Holds the provider entry it resolved to, including that entry's
/// credentials, so `Debug` is implemented by hand and prints the label only.
#[derive(Clone)]
pub struct ResolvedModel {
    provider: ProviderConfig,
    model: String,
}

impl ResolvedModel {
    /// Name of the provider entry this model resolved to.
    pub fn provider_name(&self) -> &str {
        &self.provider.provider
    }

    /// Model identifier to send to the provider.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// `<provider>/<model>`, safe to show to the user.
    pub fn label(&self) -> String {
        format!("{}/{}", self.provider.provider, self.model)
    }

    /// Build the client for this model and bind the model to it.
    ///
    /// The resolved provider entry is read first. For a provider with a
    /// fixed official endpoint (`openai`, `anthropic`, `mistral`,
    /// `openrouter`, `orcarouter`) and no base-URL override on the entry, a missing API
    /// key may be taken from the pre-export user-env snapshot, using only
    /// that provider's standard variable. The live process environment is
    /// never read: the primary provider exports its own key and base URL
    /// there, and they must not leak into a client for another endpoint.
    ///
    /// No network I/O is performed.
    pub fn bind(&self) -> Result<BoundModel, RoleError> {
        let client = bind_role_client(&self.provider.provider, &self.provider.env_vars).map_err(
            |reason| RoleError::UnusableProvider {
                origin: format!("{:?}", self.label()),
                provider: self.provider.provider.clone(),
                reason,
            },
        )?;
        Ok(BoundModel::new(Arc::new(client), self.model.clone()))
    }
}

impl fmt::Debug for ResolvedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedModel")
            .field("provider", &self.provider.provider)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

/// A client together with the one model it is to be used with.
///
/// Secondary models are handed around in this form rather than as a bare
/// client because a bare client does not know its model: asking it for a
/// default (`LlmClient::default_model`) answers with the *primary* model, or
/// with whatever the provider lists first. Code that uses a secondary model
/// must send [`BoundModel::model`] and nothing else.
#[derive(Clone)]
pub struct BoundModel {
    llm: Arc<LlmClient>,
    model: String,
}

impl BoundModel {
    /// Bind `model` to `llm`.
    pub fn new(llm: Arc<LlmClient>, model: impl Into<String>) -> Self {
        Self {
            llm,
            model: model.into(),
        }
    }

    /// The client to send requests with.
    pub fn llm(&self) -> &Arc<LlmClient> {
        &self.llm
    }

    /// The model to name in every request.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Name of the provider behind the client.
    pub fn provider(&self) -> &str {
        self.llm.provider_name()
    }

    /// `<provider>/<model>`, safe to show to the user.
    pub fn label(&self) -> String {
        format!("{}/{}", self.provider(), self.model)
    }
}

impl fmt::Debug for BoundModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BoundModel({})", self.label())
    }
}

impl ResolvedModel {
    /// Credential-like values of the provider entry this model resolved to.
    /// Never shown; used so an advisor keeps them out of what it is sent.
    pub(crate) fn credential_values(&self) -> Vec<(String, String)> {
        crate::config::model_switch::credential_values(&self.provider)
    }
}

/// Where a reference came from, which decides how errors describe it.
enum Origin<'a> {
    /// The value of a role in the config file: named, never quoted.
    Role(&'a str),
    /// Given directly, by the user or by a caller: quoted, cut to size.
    Direct,
    /// The value of another setting of the config file: the setting is
    /// named, its value never quoted.
    Setting(&'static str),
}

/// Say why a config file failed to load without repeating what it contains.
///
/// The parser's own message can quote the offending value, and a config file
/// holds credentials; the position is enough to find the mistake.
pub(crate) fn describe_load_error(error: &(dyn std::error::Error + 'static)) -> String {
    if let Some(json) = error.downcast_ref::<serde_json::Error>() {
        let kind = match json.classify() {
            serde_json::error::Category::Syntax | serde_json::error::Category::Eof => {
                "JSON syntax error"
            }
            serde_json::error::Category::Data => "unexpected value",
            serde_json::error::Category::Io => "read error",
        };
        format!("{} at line {} column {}", kind, json.line(), json.column())
    } else if let Some(io) = error.downcast_ref::<std::io::Error>() {
        format!("read error: {}", io.kind())
    } else {
        "unreadable".to_string()
    }
}

/// Why [`ShaiConfig::primary`] could not load or allow a config for the session.
///
/// Every variant is a refused start: front-ends map this to process exit code 2.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrimaryConfigError {
    /// There is no config file and `anonymous_fallback` is `deny`.
    #[error("No config found (no 3rd-party API configured). Anonymous fallback is disabled. Run `shai auth` to configure a provider.")]
    Missing,

    /// The config file exists but could not be read or parsed.
    #[error("the config file {path} could not be loaded ({reason})")]
    Invalid { path: String, reason: String },

    /// The `anonymous_fallback` setting (file or environment) is not a value
    /// that is recognised. It refuses every provider, keyed or not, wherever
    /// the recorded result is passed on.
    #[error("{0}")]
    InvalidPolicy(String),

    /// The file selects anonymous OVH while `anonymous_fallback` is `deny`.
    /// Kept apart from [`Self::Other`] so a recorded result still carries the
    /// `deny` decision for a keyless agent, as [`Self::Missing`] does.
    #[error("{0}")]
    AnonymousDenied(String, Option<Box<crate::config::hooks::LenientHooks>>),

    /// The file or setting refused startup (for example a broken `roles`
    /// section).
    #[error("{0}")]
    Other(String),
}

impl PrimaryConfigError {
    /// Convert a [`RoleError`] from loading the auth config into a typed
    /// [`PrimaryConfigError`], preserving missing vs. unreadable distinctions.
    pub fn from_role_error(error: RoleError) -> Self {
        match error {
            RoleError::ConfigMissing => Self::Missing,
            RoleError::ConfigInvalid { path, reason } => Self::Invalid { path, reason },
            other => Self::Other(other.to_string()),
        }
    }

    /// A raw auth-config load for checking an explicit provider's own
    /// credentials. Unlike [`Self::from_role_error`], a missing file is not
    /// turned into [`Self::Missing`], which stands for a `deny` decision: no
    /// file says nothing about the policy, so an empty config with no
    /// `anonymous_fallback` key stands in for it. Only use the result for
    /// [`ShaiConfig::enforce_provider_anonymous_fallback`].
    pub fn policy_source(
        raw: Result<ShaiConfig, RoleError>,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        match raw {
            Ok(config) => Ok(config),
            Err(RoleError::ConfigMissing) => Ok(ShaiConfig {
                providers: Vec::new(),
                ..ShaiConfig::default()
            }),
            Err(error) => Err(Self::from_role_error(error)),
        }
    }

    /// A missing/refused or unusable auth config is a refused start (exit 2).
    pub fn is_refused_start(&self) -> bool {
        true
    }
}

/// Where a fresh config load read its config from.
///
/// `read_ok` is true only when a file was actually read and loaded.
/// `path_read` is that file. A synthesized default, a missing file, or a
/// failed read has `read_ok == false`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LoadProvenance {
    pub(crate) path_read: Option<PathBuf>,
    pub(crate) read_ok: bool,
}

impl ShaiConfig {
    /// Why the user's config file cannot be loaded, if it is there and does
    /// not load: its path and what is wrong with it, without repeating
    /// anything the file holds. `None` when the file loads or does not exist.
    pub fn load_problem() -> Option<(String, String)> {
        match Self::load_for_roles() {
            Err(RoleError::ConfigInvalid { path, reason }) => Some((path, reason)),
            _ => None,
        }
    }

    /// The config the primary model runs on, loaded once.
    ///
    /// When there is no config file, behavior follows `anonymous_fallback`:
    /// `prompt` uses the built-in default, while `deny` (or an invalid setting)
    /// refuses to start. A file that is there and cannot be read is always an
    /// error, never a silent fallback to that default.
    ///
    /// A config that is there but selects no provider (an empty `providers`
    /// list) is refused too, whatever `anonymous_fallback` says: there is no
    /// model to start a session with.
    pub fn primary() -> Result<ShaiConfig, PrimaryConfigError> {
        Self::primary_with_provenance().0
    }

    /// [`ShaiConfig::primary`] for a fresh load, with where that load read
    /// its config from.
    pub(crate) fn primary_with_provenance(
    ) -> (Result<ShaiConfig, PrimaryConfigError>, LoadProvenance) {
        let (raw, provenance) = Self::load_for_roles_with_provenance();
        let result = Self::require_selected_provider(
            Self::primary_from_live_load(raw),
            Self::auth_config_path_for_error,
        );
        (result, provenance)
    }

    /// The caller's already-loaded config, or a fresh [`ShaiConfig::primary`]
    /// load if they have not passed one. Serve uses this so HTTP sessions
    /// keep the startup snapshot instead of reading the file again.
    pub fn from_snapshot_or_primary(
        primary: Option<&ShaiConfig>,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        match primary {
            Some(config) => {
                Self::require_selected_provider(Self::primary_from(Ok(config.clone())), || {
                    Self::auth_config_path_for_error()
                })
            }
            None => Self::primary(),
        }
    }

    /// Enforce `anonymous_fallback` for a named agent's own-file situation.
    ///
    /// Invalid policies always refuse. Under `deny`, only a configured
    /// (keyed) agent proceeds; a keyless or inherited agent is refused as
    /// missing config, and anonymous OVH is refused as anonymous OVH. Prompt
    /// mode is unchanged. A broken auth config still refuses anonymous OVH
    /// instead of failing open.
    pub fn enforce_fallback_situation(
        situation: FallbackSituation,
        primary: Result<&ShaiConfig, &PrimaryConfigError>,
    ) -> Result<(), PrimaryConfigError> {
        let env_setting = env_anonymous_fallback();
        let config_setting = primary
            .as_ref()
            .ok()
            .and_then(|config| config.anonymous_fallback.as_deref());
        let mut resolution = resolve_anonymous_fallback(config_setting, env_setting.as_deref());
        if let Some(message) = resolution.invalid {
            return Err(PrimaryConfigError::InvalidPolicy(message));
        }
        // A recorded invalid setting stays a refusal whichever provider the
        // agent uses, even when nothing in the environment is invalid now.
        if let Err(err @ PrimaryConfigError::InvalidPolicy(_)) = primary {
            return Err(err.clone());
        }
        // `Missing` and `AnonymousDenied` are only ever produced by a `deny`
        // decision (see `primary_from_with_env`). Keep that decision even if
        // the environment no longer says `deny` when this check runs. A
        // keyed agent still passes it: that is the own-key exception.
        if matches!(
            primary,
            Err(PrimaryConfigError::Missing | PrimaryConfigError::AnonymousDenied(..))
        ) {
            resolution.mode = AnonymousFallbackMode::Deny;
        }
        if situation == FallbackSituation::AnonymousOvh {
            if let Err(err) = primary {
                if !matches!(err, PrimaryConfigError::Missing) {
                    return Err(err.clone());
                }
            }
        }
        match evaluate_anonymous_fallback_gate(
            resolution,
            situation,
            FallbackInteraction::NonInteractive,
        ) {
            FallbackGate::Refuse { message, .. } => Err(PrimaryConfigError::Other(message)),
            _ => Ok(()),
        }
    }

    /// Enforce `anonymous_fallback` policy for an explicit provider (e.g. from
    /// a named agent config). Classification uses only the agent's own
    /// `env_vars`, never process-environment keys, matching
    /// [`crate::config::agent::AgentConfig::own_resolved_auth`].
    pub fn enforce_provider_anonymous_fallback(
        provider: &str,
        env_vars: &std::collections::HashMap<String, String>,
        primary: Result<&ShaiConfig, &PrimaryConfigError>,
    ) -> Result<(), PrimaryConfigError> {
        let situation = if crate::config::config::provider_env_has_own_api_key(provider, env_vars) {
            FallbackSituation::Configured
        } else if provider == "ovhcloud" {
            FallbackSituation::AnonymousOvh
        } else {
            FallbackSituation::MissingConfig
        };
        Self::enforce_fallback_situation(situation, primary)
    }

    /// [`ShaiConfig::primary`] from an already-attempted load, reading the
    /// environment override for `anonymous_fallback`.
    pub fn primary_from(
        config: Result<ShaiConfig, RoleError>,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        let env_setting = env_anonymous_fallback();
        Self::primary_from_with_env(config, env_setting.as_deref())
    }

    /// [`ShaiConfig::primary`] for a config just loaded from the live
    /// environment by the caller, which a provider export may have
    /// redirected. A recorded `AnonymousDenied` keeps the hooks of the
    /// trusted user config location, not those of the loaded file.
    pub(crate) fn primary_from_live_load(
        config: Result<ShaiConfig, RoleError>,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        let env_setting = env_anonymous_fallback();
        Self::primary_from_with_env_source(config, env_setting.as_deref(), true)
    }

    /// [`ShaiConfig::primary_from`] with an explicit environment override value.
    ///
    /// The config is treated as an explicitly supplied snapshot: a recorded
    /// `AnonymousDenied` keeps that config's own hooks.
    pub fn primary_from_with_env(
        config: Result<ShaiConfig, RoleError>,
        env_setting: Option<&str>,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        Self::primary_from_with_env_source(config, env_setting, false)
    }

    fn primary_from_with_env_source(
        config: Result<ShaiConfig, RoleError>,
        env_setting: Option<&str>,
        live_load: bool,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        match config {
            Ok(config) => {
                let resolution =
                    resolve_anonymous_fallback(config.anonymous_fallback.as_deref(), env_setting);
                if let Some(message) = resolution.invalid {
                    return Err(PrimaryConfigError::InvalidPolicy(message));
                }
                if resolution.mode == AnonymousFallbackMode::Deny
                    && config.selected_is_anonymous_ovh()
                {
                    // A fresh load through the live environment may come
                    // from a directory a provider export selected: keep the
                    // hooks of the trusted user config location instead
                    // (`None`: unknown, deny). An explicitly supplied
                    // snapshot keeps its own hooks.
                    let hooks = if live_load {
                        crate::hooks::trusted_user_hooks_section()
                    } else {
                        Some(config.hooks.clone())
                    };
                    return Err(PrimaryConfigError::AnonymousDenied(
                        deny_message(FallbackSituation::AnonymousOvh),
                        hooks.map(Box::new),
                    ));
                }
                Ok(config)
            }
            Err(RoleError::ConfigMissing) => {
                let resolution = resolve_anonymous_fallback(None, env_setting);
                if let Some(message) = resolution.invalid {
                    return Err(PrimaryConfigError::InvalidPolicy(message));
                }
                match resolution.mode {
                    AnonymousFallbackMode::Deny => Err(PrimaryConfigError::Missing),
                    AnonymousFallbackMode::Prompt => Ok(ShaiConfig::default()),
                }
            }
            Err(RoleError::ConfigInvalid { path, reason }) => {
                Err(PrimaryConfigError::Invalid { path, reason })
            }
            Err(error) => Err(PrimaryConfigError::Other(error.to_string())),
        }
    }

    /// [`ShaiConfig::primary`] from the two paths a config file may occupy.
    pub fn primary_from_paths(
        config_path: &std::path::Path,
        legacy_path: &std::path::Path,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        Self::require_selected_provider(
            Self::primary_from(Self::load_for_roles_from(config_path, legacy_path)),
            || {
                if config_path.exists() {
                    config_path.display().to_string()
                } else {
                    legacy_path.display().to_string()
                }
            },
        )
    }

    /// Refuse a config that selects no provider. The `anonymous_fallback`
    /// policy has already been applied to `result`, so this adds nothing to
    /// what a missing or anonymous config does under `prompt` or `deny`.
    fn require_selected_provider(
        result: Result<ShaiConfig, PrimaryConfigError>,
        path: impl FnOnce() -> String,
    ) -> Result<ShaiConfig, PrimaryConfigError> {
        match result {
            Ok(config) if config.get_selected_provider().is_none() => {
                Err(PrimaryConfigError::Invalid {
                    path: path(),
                    reason: "no provider is selected".to_string(),
                })
            }
            other => other,
        }
    }

    fn auth_config_path_for_error() -> String {
        [Self::config_path().ok(), Self::legacy_config_path().ok()]
            .into_iter()
            .flatten()
            .find(|path| path.exists())
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "auth.config.json".to_string())
    }

    /// Load the user's config for resolving secondary models.
    ///
    /// Unlike [`ShaiConfig::get_llm`] and [`ShaiConfig::load_or_default`], this
    /// never substitutes the built-in default config: without a readable
    /// config file there is nothing a role could legitimately refer to.
    pub fn load_for_roles() -> Result<ShaiConfig, RoleError> {
        Self::load_for_roles_with_provenance().0
    }

    /// [`ShaiConfig::load_for_roles`], with where the config came from.
    ///
    /// The paths are resolved once, and the same resolved paths are used
    /// both to read the file and to report which file was read.
    pub(crate) fn load_for_roles_with_provenance() -> (Result<ShaiConfig, RoleError>, LoadProvenance)
    {
        // Where the config would be is unknown when there is no home
        // directory, or when the config directory does not exist and cannot
        // be created. Either way there is no config file: that is a missing
        // config, not one that is there and cannot be read.
        let Some((config_path, legacy_path)) = Self::live_config_paths_resolved() else {
            return (Err(RoleError::ConfigMissing), LoadProvenance::default());
        };
        let (loaded, path_read) = Self::load_for_roles_from_with_path(&config_path, &legacy_path);
        let provenance = LoadProvenance {
            read_ok: loaded.is_ok() && path_read.is_some(),
            path_read,
        };
        (loaded, provenance)
    }

    /// The live auth config paths (`auth.config.json`, legacy
    /// `auth.config`), resolved from one reading of the environment. Creates
    /// the config directory, as [`ShaiConfig::config_path`] does.
    fn live_config_paths_resolved() -> Option<(PathBuf, PathBuf)> {
        let config_dir = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")))?;
        let shai_dir = config_dir.join("shai");
        std::fs::create_dir_all(&shai_dir).ok()?;
        Some((
            shai_dir.join("auth.config.json"),
            shai_dir.join("auth.config"),
        ))
    }

    /// [`ShaiConfig::load_for_roles`] for the file [`ShaiConfig::save`]
    /// writes only: the legacy `auth.config` is never read in its place. For
    /// a caller that has just saved and wants that file back; a missing one
    /// is [`RoleError::ConfigMissing`].
    pub fn load_saved_for_roles() -> Result<ShaiConfig, RoleError> {
        match Self::config_path() {
            Ok(config_path) => Self::load_for_roles_from(&config_path, &config_path),
            Err(_) => Err(RoleError::ConfigMissing),
        }
    }

    pub(crate) fn load_for_roles_from(
        config_path: &Path,
        legacy_path: &Path,
    ) -> Result<ShaiConfig, RoleError> {
        Self::load_for_roles_from_with_path(config_path, legacy_path).0
    }

    /// [`ShaiConfig::load_for_roles_from`], and the path of the file that
    /// was read and loaded (`None` when no file was read successfully).
    fn load_for_roles_from_with_path(
        config_path: &Path,
        legacy_path: &Path,
    ) -> (Result<ShaiConfig, RoleError>, Option<PathBuf>) {
        // The file that counts is the first of the two that is there. One
        // that is there but cannot be reached (a link to nothing, a directory
        // that cannot be searched) is not a missing file: what it asks for is
        // unknown, which is for the caller to refuse.
        for path in [config_path, legacy_path] {
            let invalid = |reason: String| RoleError::ConfigInvalid {
                path: path.display().to_string(),
                reason,
            };
            match std::fs::symlink_metadata(path) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    return (Err(invalid(format!("read error: {}", error.kind()))), None);
                }
                Ok(_) => {
                    return match Self::load_from_paths(path, path) {
                        Ok(config) => (Ok(config), Some(path.to_path_buf())),
                        Err(e) => (Err(invalid(describe_load_error(e.as_ref()))), None),
                    };
                }
            }
        }
        (Err(RoleError::ConfigMissing), None)
    }

    /// Resolve a named role.
    ///
    /// Returns `Ok(None)` when the role is not configured, which callers must
    /// treat as "the feature is off". A role that is configured but cannot be
    /// resolved is an error, never a fallback.
    pub fn resolve_role(&self, role: &str) -> Result<Option<ResolvedModel>, RoleError> {
        self.resolve_role_with_known(role, &[])
    }

    /// Same as the role lookup above, but also redacts with extra known
    /// values supplied by the caller (for example every configured secret an
    /// agent knows, not only provider values) before any invalid role name or
    /// key is cut to the maximum quoted length.
    pub fn resolve_role_with_known(
        &self,
        role: &str,
        extra_known: &[String],
    ) -> Result<Option<ResolvedModel>, RoleError> {
        let mut known = crate::config::model_switch::provider_secret_values(Some(self));
        for value in extra_known {
            if !known.contains(value) {
                known.push(value.clone());
            }
        }
        match self.roles.reference(role, &known)? {
            Some(reference) => self.resolve(&reference, Origin::Role(role)).map(Some),
            None => Ok(None),
        }
    }

    /// Resolve a `<provider>/<model>` reference against `providers`.
    ///
    /// The reference must single out one way to reach the model:
    ///
    /// * if entries of that provider are configured for exactly that model,
    ///   it is one of those, and they must be usable and agree with each
    ///   other; an entry that cannot back a secondary model (no API key of
    ///   its own, for example) is skipped only when another entry for the
    ///   same model can;
    /// * otherwise every entry of that provider must be usable and hold the
    ///   same settings, so that the choice cannot change where the
    ///   conversation and the credentials are sent.
    ///
    /// Anything else is an error rather than a guess.
    pub fn resolve_model_ref(&self, reference: &str) -> Result<ResolvedModel, RoleError> {
        self.resolve(reference, Origin::Direct)
    }

    /// Resolve a target given by the user: either a role name or a
    /// `<provider>/<model>` reference.
    ///
    /// The user asked for this model explicitly, so a role that is not
    /// configured is an error here rather than "off".
    pub fn resolve_model_target(&self, target: &str) -> Result<ResolvedModel, RoleError> {
        if target.contains('/') {
            return self.resolve_model_ref(target);
        }
        if !is_role_name(target) {
            return Err(RoleError::InvalidTarget {
                target: echo(target),
            });
        }
        self.resolve_role(target)?
            .ok_or_else(|| RoleError::UnknownRole {
                role: target.to_string(),
                known: self.roles.names(),
            })
    }

    /// Resolve a target read from a setting of the config file, such as
    /// `prewalk.into`: either a role name or a `<provider>/<model>` reference.
    ///
    /// Works like [`ShaiConfig::resolve_model_target`], except that errors
    /// name the setting instead of quoting its value. Like the value of a
    /// role, it comes from the file and may be something the user meant as a
    /// credential.
    pub fn resolve_configured_target(
        &self,
        setting: &'static str,
        target: &str,
    ) -> Result<ResolvedModel, RoleError> {
        if target.contains('/') {
            return self.resolve(target, Origin::Setting(setting));
        }
        if !is_role_name(target) {
            return Err(RoleError::InvalidSetting {
                setting,
                reason: "a role name uses lowercase letters, digits, '-' and '_'",
            });
        }
        self.resolve_role(target)?
            .ok_or_else(|| RoleError::UnknownRoleInSetting {
                setting,
                known: self.roles.names(),
            })
    }

    fn resolve(&self, reference: &str, origin: Origin<'_>) -> Result<ResolvedModel, RoleError> {
        let parsed = ModelRef::parse(reference).map_err(|reason| match origin {
            Origin::Role(role) => RoleError::InvalidRoleReference {
                role: role.to_string(),
                reason,
            },
            Origin::Direct => RoleError::InvalidModelRef {
                reference: echo(reference),
                reason,
            },
            Origin::Setting(setting) => RoleError::InvalidSetting { setting, reason },
        })?;
        let origin = match origin {
            Origin::Role(role) => format!("role {role:?}"),
            Origin::Direct => format!("{:?}", echo(reference)),
            Origin::Setting(setting) => format!("{setting:?}"),
        };

        let named: Vec<&ProviderConfig> = self
            .providers
            .iter()
            .filter(|p| p.provider == parsed.provider)
            .collect();
        if named.is_empty() {
            let mut configured: Vec<String> =
                self.providers.iter().map(|p| p.provider.clone()).collect();
            configured.sort();
            configured.dedup();
            return Err(RoleError::UnknownProvider { origin, configured });
        }
        // From here on the provider part is known to be a configured name.
        let provider = parsed.provider.to_string();

        // What an isolated client would be built from, per entry, or why it
        // cannot be built. Official-endpoint keys may be filled from the
        // pre-export snapshot; create_provider_isolated itself stays config-only.
        let settings =
            |entry: &ProviderConfig| role_isolated_settings(&entry.provider, &entry.env_vars);

        let exact: Vec<&ProviderConfig> = named
            .iter()
            .copied()
            .filter(|entry| entry.model == parsed.model)
            .collect();
        let exact_model = !exact.is_empty();

        let chosen = if exact_model {
            // Entries configured for this very model. One that cannot be
            // used is passed over only in favour of another one of them,
            // never in favour of an entry for a different model.
            let mut usable = Vec::new();
            let mut first_reason = None;
            for entry in &exact {
                match settings(entry) {
                    Ok(entry_settings) => usable.push((*entry, entry_settings)),
                    Err(reason) => {
                        first_reason.get_or_insert(reason);
                    }
                }
            }
            let Some((first, first_settings)) = usable.first() else {
                return Err(RoleError::UnusableProvider {
                    origin,
                    provider,
                    reason: first_reason.unwrap_or_default(),
                });
            };
            if usable
                .iter()
                .any(|(_, entry_settings)| entry_settings != first_settings)
            {
                return Err(RoleError::AmbiguousProvider {
                    origin,
                    provider,
                    count: usable.len(),
                    exact_model,
                });
            }
            *first
        } else {
            // No entry is configured for this model: any entry of the
            // provider would have to do, so they must all be the same.
            let first = named[0];
            let first_settings = match settings(first) {
                Ok(first_settings) => first_settings,
                Err(reason) if named.len() == 1 => {
                    return Err(RoleError::UnusableProvider {
                        origin,
                        provider,
                        reason,
                    });
                }
                Err(_) => {
                    return Err(RoleError::AmbiguousProvider {
                        origin,
                        provider,
                        count: named.len(),
                        exact_model,
                    });
                }
            };
            if named[1..]
                .iter()
                .any(|entry| settings(entry).as_ref() != Ok(&first_settings))
            {
                return Err(RoleError::AmbiguousProvider {
                    origin,
                    provider,
                    count: named.len(),
                    exact_model,
                });
            }
            first
        };

        Ok(ResolvedModel {
            provider: chosen.clone(),
            model: parsed.model.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            secrets: Default::default(),
            hooks: Default::default(),
        }
    }

    fn openai() -> ProviderConfig {
        provider("openai", "gpt-4o", &[("OPENAI_API_KEY", SECRET)])
    }

    /// The text of a config file with one keyed `openai` provider and the
    /// given `roles` section.
    fn file_with_roles(roles: &str) -> String {
        format!(
            r#"{{
                "providers": [
                    {{"provider": "openai", "env_vars": {{"OPENAI_API_KEY": "k"}}, "model": "gpt-4o", "tool_method": "FunctionCall"}}
                ],
                "selected_provider": 0,
                "roles": {roles}
            }}"#
        )
    }

    fn parse_with_roles(roles: &str) -> ShaiConfig {
        serde_json::from_str(&file_with_roles(roles))
            .expect("the config must load whatever the roles section holds")
    }

    fn label(result: Result<ResolvedModel, RoleError>) -> String {
        result.expect("should resolve").label()
    }

    // ---- parsing -----------------------------------------------------------

    #[test]
    fn model_ref_splits_on_the_first_slash() {
        let parsed = ModelRef::parse("anthropic/claude-sonnet-4-5").unwrap();
        assert_eq!(
            (parsed.provider, parsed.model),
            ("anthropic", "claude-sonnet-4-5")
        );

        // Model identifiers may contain slashes, colons, dots and capitals.
        let parsed = ModelRef::parse("openrouter/anthropic/claude-sonnet-4").unwrap();
        assert_eq!(
            (parsed.provider, parsed.model),
            ("openrouter", "anthropic/claude-sonnet-4")
        );
        assert_eq!(
            ModelRef::parse("ollama/qwen3:8b").unwrap().model,
            "qwen3:8b"
        );
        assert_eq!(
            ModelRef::parse("ovhcloud/Meta-Llama-3_3-70B-Instruct")
                .unwrap()
                .model,
            "Meta-Llama-3_3-70B-Instruct"
        );
    }

    #[test]
    fn ovhcloud_dynamic_model_selectors_are_plain_model_names() {
        // AI Endpoints virtual models: `@latest`, `@biggest?...`. They are
        // sent as the model name unchanged; nothing here interprets them.
        for model in [
            "code_chat@latest",
            "qwen@biggest?context_size>100000",
            "llama@biggest?input_cost<0.5",
        ] {
            let reference = format!("ovhcloud/{model}");
            let parsed = ModelRef::parse(&reference).unwrap();
            assert_eq!((parsed.provider, parsed.model), ("ovhcloud", model));
        }
        // Still visible ASCII only, whatever the selector says.
        assert!(ModelRef::parse("ovhcloud/qwen@biggest?context_size > 1").is_err());
        assert!(ModelRef::parse("ovhcloud/qwen@biggest\u{200b}").is_err());
    }

    #[test]
    fn a_role_can_name_an_ovhcloud_dynamic_model() {
        let cfg = config(
            vec![provider(
                "ovhcloud",
                "Qwen3-32B",
                &[("OVH_API_KEY", "ovh-key")],
            )],
            &[
                ("latest", "ovhcloud/code_chat@latest"),
                ("big", "ovhcloud/qwen@biggest?context_size>100000"),
            ],
        );
        let latest = cfg.resolve_role("latest").unwrap().unwrap();
        assert_eq!(latest.label(), "ovhcloud/code_chat@latest");
        let bound = latest.bind().expect("client");
        assert_eq!(bound.model(), "code_chat@latest");
        let big = cfg.resolve_model_target("big").unwrap();
        assert_eq!(
            big.bind().unwrap().model(),
            "qwen@biggest?context_size>100000"
        );
        // Directly, too.
        assert_eq!(
            label(cfg.resolve_model_ref("ovhcloud/code_chat@latest")),
            "ovhcloud/code_chat@latest"
        );
    }

    #[test]
    fn model_ref_rejects_malformed_references() {
        let long_model = format!("openai/{}", "m".repeat(MAX_MODEL_LEN + 1));
        let long_provider = format!("{}/gpt-4o", "p".repeat(MAX_PROVIDER_LEN + 1));
        for bad in [
            "",
            "gpt-4o",
            "/gpt-4o",
            "openai/",
            "/",
            " openai/gpt-4o",
            "openai/gpt-4o ",
            "openai/gpt 4o",
            "openai/gpt-4o\n",
            "openai/gpt\u{0}4o",
            // Invisible and direction-changing characters.
            "openai/gpt-4o\u{200b}",
            "openai/gpt-4o\u{202e}inim",
            "openai/gpt-4\u{f6}",
            // Provider names are short, plain lowercase identifiers.
            "open ai/gpt-4o",
            "open.ai/gpt-4o",
            "OpenAI/gpt-4o",
            "openai:key@host/gpt-4o",
            long_provider.as_str(),
            // Nothing path-like in the model.
            "openai//gpt-4o",
            "openai/../gpt-4o",
            "openai/a/../b",
            long_model.as_str(),
        ] {
            assert!(ModelRef::parse(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn roles_section_is_optional_and_round_trips() {
        // A config written before roles existed still loads, with no roles,
        // and saving it does not add the key.
        let json = r#"{"providers":[],"selected_provider":0,"mcp_configs":{}}"#;
        let without: ShaiConfig = serde_json::from_str(json).unwrap();
        assert!(without.roles.is_unset());
        assert!(without.roles.names().is_empty());
        assert_eq!(serde_json::to_string(&without).unwrap(), json);

        let with = parse_with_roles(
            r#"{"planner": "anthropic/claude-sonnet-4-5", "cheap": "ollama/qwen3:8b"}"#,
        );
        assert_eq!(with.roles.names(), ["cheap", "planner"]);

        // Roles survive a save and reload, as `shai auth` does, as written.
        let saved = serde_json::to_string(&with).unwrap();
        assert!(
            saved.ends_with(
                r#""roles":{"planner": "anthropic/claude-sonnet-4-5", "cheap": "ollama/qwen3:8b"}}"#
            ),
            "{saved}"
        );
        let reloaded: ShaiConfig = serde_json::from_str(&saved).unwrap();
        assert_eq!(reloaded.roles, with.roles);
        let pretty = serde_json::to_string_pretty(&with).unwrap();
        let reloaded: ShaiConfig = serde_json::from_str(&pretty).unwrap();
        assert_eq!(reloaded.roles.names(), ["cheap", "planner"]);

        assert!(parse_with_roles("null").roles.is_unset());
        assert!(RolesConfig::from_pairs(Vec::<(String, String)>::new()).is_unset());
    }

    #[test]
    fn roles_are_read_from_the_config_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        std::fs::write(
            &path,
            r#"{
                // comments are allowed in the config file
                "providers": [
                    {"provider": "ollama", "env_vars": {"OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1"}, "model": "llama3", "tool_method": "FunctionCall"}
                ],
                "selected_provider": 0,
                "roles": {"cheap": "ollama/qwen3:8b"}
            }"#,
        )
        .unwrap();

        let loaded =
            ShaiConfig::load_for_roles_from(&path, &dir.path().join("auth.config")).unwrap();
        assert_eq!(
            loaded.resolve_role("cheap").unwrap().unwrap().label(),
            "ollama/qwen3:8b"
        );
    }

    #[test]
    fn the_legacy_config_file_is_only_a_fallback() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let legacy = dir.path().join("auth.config");
        let file = |role: &str| {
            format!(
                r#"{{"providers": [], "selected_provider": 0, "roles": {{"{role}": "openai/gpt-4o"}}}}"#
            )
        };

        std::fs::write(&legacy, file("legacy")).unwrap();
        let loaded = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap();
        assert_eq!(loaded.roles.names(), ["legacy"]);

        std::fs::write(&path, file("current")).unwrap();
        let loaded = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap();
        assert_eq!(loaded.roles.names(), ["current"]);
        let loaded = ShaiConfig::load_from_paths(&path, &legacy).unwrap();
        assert_eq!(loaded.roles.names(), ["current"]);
    }

    #[test]
    fn missing_or_broken_config_file_is_an_error_not_a_default() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let legacy = dir.path().join("auth.config");

        // No file: never the built-in default config.
        assert_eq!(
            ShaiConfig::load_for_roles_from(&path, &legacy).unwrap_err(),
            RoleError::ConfigMissing
        );

        // A file that does not parse: an error that names the file and does
        // not send the user to a wizard that would overwrite it.
        std::fs::write(
            &path,
            r#"{"providers": [], "selected_provider": 0, "roles": {"a": "b/c",}}"#,
        )
        .unwrap();
        let error = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap_err();
        assert!(
            matches!(error, RoleError::ConfigInvalid { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("auth.config.json"), "{message}");
        assert!(message.contains("JSON syntax error at line 1"), "{message}");
        assert!(!message.contains("shai auth"), "{message}");
    }

    #[test]
    fn the_primary_config_respects_anonymous_fallback_setting() {
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        // An inherited override would change the snapshot check below.
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let legacy = dir.path().join("auth.config");

        // Missing file under default prompt mode falls back to default.
        let primary = ShaiConfig::primary_from_with_env(
            ShaiConfig::load_for_roles_from(&path, &legacy),
            None,
        )
        .unwrap();
        assert_eq!(
            primary.providers[0].provider,
            ShaiConfig::default().providers[0].provider
        );

        // Missing file under deny or invalid setting refuses with PrimaryConfigError.
        let err = ShaiConfig::primary_from_with_env(
            ShaiConfig::load_for_roles_from(&path, &legacy),
            Some("deny"),
        )
        .unwrap_err();
        assert!(matches!(err, PrimaryConfigError::Missing), "{err:?}");
        assert!(err.is_refused_start());

        let err = ShaiConfig::primary_from_with_env(
            ShaiConfig::load_for_roles_from(&path, &legacy),
            Some("allow"),
        )
        .unwrap_err();
        assert!(
            matches!(err, PrimaryConfigError::InvalidPolicy(_)),
            "{err:?}"
        );
        assert!(err.to_string().contains(r#"expected "prompt" or "deny""#));

        std::fs::write(
            &path,
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        let primary = ShaiConfig::primary_from_with_env(
            ShaiConfig::load_for_roles_from(&path, &legacy),
            Some("deny"),
        )
        .unwrap();
        assert_eq!(primary.providers[0].provider, "openai");
        assert_eq!(primary.providers[0].model, "gpt-4o");

        std::fs::write(&path, "{ this is not json").unwrap();
        let error = ShaiConfig::primary_from_paths(&path, &legacy).unwrap_err();
        assert!(
            matches!(error, PrimaryConfigError::Invalid { .. }),
            "{error:?}"
        );
        assert!(error.is_refused_start());
        let msg = error.to_string();
        assert!(msg.contains("auth.config.json"), "{msg}");
        assert!(msg.contains("could not be loaded"), "{msg}");
        assert!(!msg.to_lowercase().contains("ovh"), "{msg}");

        // A caller that already holds a good snapshot must not reread the
        // now-broken file.
        let snapshot: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"snapshot-model","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        let loaded = ShaiConfig::from_snapshot_or_primary(Some(&snapshot)).unwrap();
        assert_eq!(loaded.providers[0].model, "snapshot-model");
    }

    #[test]
    fn the_primary_config_refuses_an_empty_provider_list() {
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        // An inherited or concurrent override would turn the expected error
        // into InvalidPolicy.
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let legacy = dir.path().join("auth.config");
        std::fs::write(&path, r#"{"providers": [], "selected_provider": 0}"#).unwrap();
        let error = ShaiConfig::primary_from_paths(&path, &legacy).unwrap_err();
        assert!(
            matches!(error, PrimaryConfigError::Invalid { .. }),
            "{error:?}"
        );
        assert!(error.is_refused_start());
        let message = error.to_string();
        assert!(message.contains("auth.config.json"), "{message}");
        assert!(message.contains("no provider is selected"), "{message}");
    }

    #[test]
    fn a_config_load_error_does_not_quote_the_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let legacy = dir.path().join("auth.config");
        // The parser's own message would quote each of these values.
        for body in [
            format!(
                r#"{{"providers": [{{"provider": "openai", "env_vars": "{SECRET}", "model": "m", "tool_method": "FunctionCall"}}], "selected_provider": 0}}"#
            ),
            format!(
                r#"{{"providers": [{{"provider": "openai", "env_vars": {{}}, "model": "m", "tool_method": "{SECRET}"}}], "selected_provider": 0}}"#
            ),
            format!(r#"{{"providers": [], "selected_provider": "{SECRET}"}}"#),
        ] {
            std::fs::write(&path, body).unwrap();
            let error = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap_err();
            let shown = format!("{error} {error:?}");
            assert!(shown.contains("unexpected value at line 1"), "{shown}");
            assert!(!shown.contains(SECRET), "{shown}");
        }
    }

    // ---- resolution --------------------------------------------------------

    #[test]
    fn unset_role_means_the_feature_is_off() {
        let cfg = config(vec![openai()], &[("planner", "openai/gpt-4o-mini")]);
        assert!(cfg.resolve_role("cheap").unwrap().is_none());

        // No roles section at all, including in the built-in default config.
        let cfg = config(vec![openai()], &[]);
        assert!(cfg.resolve_role("planner").unwrap().is_none());
        assert!(ShaiConfig::default()
            .resolve_role("planner")
            .unwrap()
            .is_none());

        // A null entry is not the same as no entry: something was written,
        // and it is not a reference.
        let cfg = parse_with_roles(r#"{"planner": null}"#);
        assert!(matches!(
            cfg.resolve_role("planner"),
            Err(RoleError::InvalidRoleEntry { .. })
        ));
        assert!(matches!(
            cfg.resolve_model_target("planner"),
            Err(RoleError::InvalidRoleEntry { .. })
        ));
    }

    #[test]
    fn role_takes_credentials_from_the_provider_it_names() {
        let cfg = config(
            vec![
                provider("ovhcloud", "Qwen3-32B", &[("OVH_API_KEY", "ovh-key")]),
                openai(),
            ],
            &[("planner", "openai/gpt-4o-mini")],
        );

        let planner = cfg.resolve_role("planner").unwrap().expect("configured");
        assert_eq!(planner.provider_name(), "openai");
        // The role swaps the model; the entry's own model is not used.
        assert_eq!(planner.model(), "gpt-4o-mini");
        assert_eq!(planner.label(), "openai/gpt-4o-mini");
        assert_eq!(planner.provider.env_vars, cfg.providers[1].env_vars);

        let bound = planner.bind().expect("client");
        assert_eq!(bound.provider(), "openai");
        assert_eq!(bound.model(), "gpt-4o-mini");
        assert_eq!(bound.label(), "openai/gpt-4o-mini");
    }

    #[test]
    fn unknown_provider_fails_closed() {
        let cfg = config(
            vec![
                provider("ovhcloud", "Qwen3-32B", &[("OVH_API_KEY", "ovh-key")]),
                openai(),
            ],
            &[("planner", "anthropic/claude-sonnet-4-5")],
        );

        // Not the selected provider, not any other provider: an error.
        let error = cfg.resolve_role("planner").unwrap_err();
        assert_eq!(
            error,
            RoleError::UnknownProvider {
                origin: "role \"planner\"".to_string(),
                configured: vec!["openai".to_string(), "ovhcloud".to_string()],
            }
        );
        let message = error.to_string();
        assert!(message.contains("role \"planner\""), "{message}");
        assert!(message.contains("\"openai\", \"ovhcloud\""), "{message}");
        assert!(!message.contains(SECRET), "{message}");

        let error = cfg
            .resolve_model_ref("mistral/mistral-small-latest")
            .unwrap_err();
        assert!(
            matches!(error, RoleError::UnknownProvider { .. }),
            "{error:?}"
        );
        // What the user typed is quoted back to them.
        assert!(
            error.to_string().contains("mistral/mistral-small-latest"),
            "{error}"
        );
    }

    #[test]
    fn built_in_default_provider_never_backs_a_role() {
        // The default config ships one anonymous OVHcloud entry. Naming
        // another provider must not end up there...
        let default = ShaiConfig::default();
        assert!(matches!(
            default.resolve_model_ref("openai/gpt-4o"),
            Err(RoleError::UnknownProvider { .. })
        ));
        // ...and naming it explicitly is refused too, for its own model or
        // any other: secondary models never use anonymous access.
        let model = default.providers[0].model.clone();
        for reference in [format!("ovhcloud/{model}"), "ovhcloud/Other".to_string()] {
            let error = default.resolve_model_ref(&reference).unwrap_err();
            assert!(
                matches!(error, RoleError::UnusableProvider { .. }),
                "{reference}: {error:?}"
            );
            assert!(error.to_string().contains("OVH_API_KEY"), "{error}");
        }
    }

    #[test]
    fn an_entry_that_cannot_back_a_role_is_never_replaced_by_another_endpoint() {
        // A keyless local server next to a keyed remote one.
        let local = ("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8080/v1");
        let remote = ("OPENAI_COMPATIBLE_BASE_URL", "https://b.example.com/v1");
        let cfg = config(
            vec![
                provider("openai_compatible", "local-llm", &[local]),
                provider(
                    "openai_compatible",
                    "big-model",
                    &[remote, ("OPENAI_COMPATIBLE_API_KEY", "key-b")],
                ),
            ],
            &[
                ("private", "openai_compatible/local-llm"),
                ("other", "openai_compatible/third-model"),
                ("big", "openai_compatible/big-model"),
            ],
        );

        // The role names the local entry's model. That entry cannot be used,
        // and the conversation must not go to the remote host instead.
        let error = cfg.resolve_role("private").unwrap_err();
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );
        assert!(
            error.to_string().contains("OPENAI_COMPATIBLE_API_KEY"),
            "{error}"
        );

        // A model neither entry is configured for: the two are not
        // interchangeable, so there is nothing to pick.
        let error = cfg.resolve_role("other").unwrap_err();
        assert!(
            matches!(
                error,
                RoleError::AmbiguousProvider {
                    count: 2,
                    exact_model: false,
                    ..
                }
            ),
            "{error:?}"
        );

        // The entry that is configured for its model and usable still works.
        let big = cfg.resolve_role("big").unwrap().unwrap();
        assert_eq!(big.provider.env_vars, cfg.providers[1].env_vars);
    }

    #[test]
    fn a_keyless_starter_entry_next_to_a_keyed_one() {
        // What a first run followed by `shai auth` leaves behind: the
        // built-in anonymous entry next to a keyed one.
        let mut cfg = ShaiConfig::default();
        let starter_model = cfg.providers[0].model.clone();
        cfg.providers.push(provider(
            "ovhcloud",
            "Mistral-Nemo",
            &[("OVH_API_KEY", "ovh-key")],
        ));

        // The model the keyed entry is configured for resolves to it.
        let resolved = cfg.resolve_model_ref("ovhcloud/Mistral-Nemo").unwrap();
        assert_eq!(resolved.provider.env_vars, cfg.providers[1].env_vars);
        resolved.bind().expect("client");

        // The starter entry's own model is refused: it has no key, and its
        // endpoint is not the keyed entry's.
        let error = cfg
            .resolve_model_ref(&format!("ovhcloud/{starter_model}"))
            .unwrap_err();
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );

        // Any other model is ambiguous until the unused entry is removed.
        let error = cfg.resolve_model_ref("ovhcloud/Another-Model").unwrap_err();
        assert!(
            matches!(error, RoleError::AmbiguousProvider { count: 2, .. }),
            "{error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("remove the entries you do not use"),
            "{error}"
        );
        cfg.providers.remove(0);
        assert_eq!(
            label(cfg.resolve_model_ref("ovhcloud/Another-Model")),
            "ovhcloud/Another-Model"
        );

        // A keyed entry for the very model of the starter entry is used.
        let mut cfg = ShaiConfig::default();
        cfg.providers.push(provider(
            "ovhcloud",
            &starter_model,
            &[("OVH_API_KEY", "ovh-key")],
        ));
        let resolved = cfg
            .resolve_model_ref(&format!("ovhcloud/{starter_model}"))
            .unwrap();
        assert_eq!(resolved.provider.env_vars, cfg.providers[1].env_vars);
    }

    #[test]
    fn malformed_reference_in_a_role_fails_closed_without_echoing_it() {
        let leaky = format!("openai:{SECRET}@api.example.com/gpt-4o");
        let url = format!("https://user:{SECRET}@host/v1/gpt-4o");
        // A pasted key can look like a provider name.
        let as_provider = format!("{SECRET}/gpt-4o");
        let long_provider = format!("{}/gpt-4o", "a".repeat(10_000));
        let cfg = config(
            vec![openai()],
            &[
                ("empty", "openai/"),
                ("bare", "gpt-4o"),
                ("spaced", "openai/gpt 4o"),
                ("leaky", &leaky),
                ("url", &url),
                ("pasted", SECRET),
                ("as-provider", &as_provider),
                ("long", &long_provider),
            ],
        );
        for role in [
            "empty",
            "bare",
            "spaced",
            "leaky",
            "url",
            "pasted",
            "as-provider",
            "long",
        ] {
            let error = cfg.resolve_role(role).unwrap_err();
            assert!(
                matches!(
                    error,
                    RoleError::InvalidRoleReference { .. } | RoleError::UnknownProvider { .. }
                ),
                "{role}: {error:?}"
            );
            // The role is named; its value is not repeated.
            let shown = format!("{error} {error:?}");
            assert!(shown.contains(role), "{shown}");
            assert!(!shown.contains(SECRET), "{shown}");
            assert!(!shown.contains("gpt 4o"), "{shown}");
            assert!(shown.len() < 600, "{role}: {}", shown.len());
        }
    }

    #[test]
    fn direct_reference_errors_quote_a_bounded_amount() {
        let cfg = config(vec![openai()], &[]);
        let long_model = format!("openai/{}", "x".repeat(10_000));
        let long_provider = format!("{}/m", "a".repeat(10_000));
        // Well-formed, as long as allowed, and naming an unknown provider.
        let long_valid = format!("{}/{}", "p".repeat(32), "m".repeat(200));
        for reference in [long_model, long_provider, long_valid] {
            let message = cfg.resolve_model_ref(&reference).unwrap_err().to_string();
            assert!(message.len() < 400, "{}", message.len());
        }

        let message = cfg
            .resolve_model_target(&"y".repeat(10_000))
            .unwrap_err()
            .to_string();
        assert!(message.len() < 400, "{}", message.len());

        // Lists of names are bounded too.
        let many: Vec<ProviderConfig> = (0..100)
            .map(|i| provider(&format!("provider-{i}"), "m", &[]))
            .collect();
        let message = config(many, &[])
            .resolve_model_ref("openai/gpt-4o")
            .unwrap_err()
            .to_string();
        assert!(message.contains("and 84 more"), "{message}");
        assert!(message.len() < 600, "{}", message.len());
    }

    #[test]
    fn invalid_role_names_are_rejected() {
        let cfg = config(vec![openai()], &[("planner", "openai/gpt-4o-mini")]);
        let too_long = "r".repeat(MAX_ROLE_NAME_LEN + 1);
        for bad in [
            "",
            "plan ner",
            "planner ",
            "Planner",
            "../x",
            "r\u{f4}le",
            "planner\u{200b}",
            too_long.as_str(),
        ] {
            assert!(
                matches!(
                    cfg.resolve_role(bad),
                    Err(RoleError::InvalidRoleName { .. })
                ),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn a_bad_key_condemns_the_whole_roles_section() {
        // A key that is almost right would otherwise never match, leaving the
        // feature off while the config looks like it is on.
        for (roles, key) in [
            (
                r#"{"Planner": "openai/gpt-4o-mini", "cheap": "openai/gpt-4o-mini"}"#,
                "Planner",
            ),
            (
                r#"{"planner ": "openai/gpt-4o-mini", "cheap": "openai/gpt-4o-mini"}"#,
                "planner ",
            ),
            (
                r#"{"": "openai/gpt-4o-mini", "cheap": "openai/gpt-4o-mini"}"#,
                "",
            ),
        ] {
            let cfg = parse_with_roles(roles);
            let expected = RoleError::InvalidRoleKey {
                key: key.to_string(),
            };
            for role in ["planner", "cheap", "unset"] {
                assert_eq!(cfg.resolve_role(role).unwrap_err(), expected, "{roles}");
            }
            // The message points at the config, not at the name asked for.
            let error = cfg.resolve_model_target("cheap").unwrap_err();
            assert!(error.to_string().contains("\"roles\" section"), "{error}");
            assert!(cfg.roles.names().is_empty());
        }
    }

    #[test]
    fn a_role_defined_twice_is_refused_rather_than_guessed() {
        let cfg = parse_with_roles(
            r#"{"reviewer": "openai/gpt-4o-mini", "cheap": "openai/gpt-4o", "reviewer": "openai/o4-mini"}"#,
        );
        let expected = RoleError::DuplicateRole {
            role: "reviewer".to_string(),
        };
        assert_eq!(cfg.resolve_role("reviewer").unwrap_err(), expected);
        // The section as a whole is unreliable, not just that role.
        assert_eq!(cfg.resolve_role("cheap").unwrap_err(), expected);
        assert_eq!(cfg.resolve_role("unset").unwrap_err(), expected);

        // Saving keeps what the user wrote, so it can be fixed by hand.
        let saved = serde_json::to_string(&cfg).unwrap();
        assert_eq!(saved.matches(r#""reviewer""#).count(), 2, "{saved}");
    }

    #[test]
    fn inline_credentials_are_never_accepted() {
        let cfg = parse_with_roles(&format!(
            r#"{{
                "planner": {{"provider": "openai", "model": "gpt-4o-mini", "api_key": "{SECRET}"}},
                "cheap": "openai/gpt-4o-mini"
            }}"#
        ));
        // The rest of the config loaded: a bad role must not take the primary
        // provider down with it.
        assert_eq!(cfg.providers.len(), 1);

        let error = cfg.resolve_role("planner").unwrap_err();
        assert_eq!(
            error,
            RoleError::InvalidRoleEntry {
                role: "planner".to_string()
            }
        );
        assert!(!error.to_string().contains(SECRET));
        assert_eq!(format!("{:?}", cfg.roles), "RolesConfig(set)");
        // Asked for by name: still an error, never "off".
        assert_eq!(cfg.resolve_model_target("planner").unwrap_err(), error);

        // It is not listed as configured, and a well-formed neighbour works.
        assert_eq!(cfg.roles.names(), ["cheap"]);
        assert!(cfg.resolve_role("cheap").unwrap().is_some());
    }

    #[test]
    fn no_value_in_roles_can_stop_the_config_from_loading() {
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        let deep_object = format!(r#"{{"planner": {deep}}}"#);
        for roles in [
            // The wrong shape altogether.
            r#"5"#,
            r#"-1.5"#,
            r#""openai/gpt-4o""#,
            r#"["openai/gpt-4o", 2]"#,
            r#"true"#,
            // Valid JSON that a typed section would reject outright.
            r#"{"planner": 1e999}"#,
            r#"{"planner": "\ud800"}"#,
            deep.as_str(),
            deep_object.as_str(),
        ] {
            let cfg = parse_with_roles(roles);
            // The primary provider is intact...
            assert_eq!(cfg.get_selected_provider().unwrap().provider, "openai");
            // ...and every role fails closed.
            assert_eq!(
                cfg.resolve_role("planner").unwrap_err(),
                RoleError::MalformedRoles,
                "{}",
                &roles[..roles.len().min(40)]
            );
            assert!(cfg.resolve_model_target("planner").is_err());
            assert!(cfg.roles.names().is_empty());
            assert!(!cfg.roles.is_unset());

            // Saving writes the section back as it was.
            let saved = serde_json::to_string(&cfg).unwrap();
            assert!(saved.ends_with(&format!(r#""roles":{roles}}}"#)));

            // The same holds when the file is read from disk, comments and all.
            let dir = tempfile::TempDir::new().unwrap();
            let path = dir.path().join("auth.config.json");
            std::fs::write(&path, format!("// mine\n{}", file_with_roles(roles))).unwrap();
            let loaded = ShaiConfig::load_from_paths(&path, &dir.path().join("none")).unwrap();
            assert_eq!(loaded.roles, cfg.roles);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_config_file_that_is_there_but_cannot_be_reached_is_not_a_missing_one() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let legacy = dir.path().join("auth.config");
        // A legacy file that would load fine must not stand in for it.
        std::fs::write(
            &legacy,
            r#"{"providers": [], "selected_provider": 0, "roles": {"legacy": "openai/gpt-4o"}}"#,
        )
        .unwrap();

        // A link to nothing: there is a config file, and it cannot be read.
        std::os::unix::fs::symlink(dir.path().join("gone.json"), &path).unwrap();
        let error = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap_err();
        assert!(
            matches!(&error, RoleError::ConfigInvalid { path, .. } if path.ends_with("auth.config.json")),
            "{error:?}"
        );

        // The same for a file that is not JSON text at all.
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"{\"providers\": [], \"selected_provider\": 0, \"roles\": {\"a\": \"openai/qq\xE8qq\"}}").unwrap();
        let error = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap_err();
        assert!(
            matches!(error, RoleError::ConfigInvalid { .. }),
            "{error:?}"
        );
        assert!(!error.to_string().contains("qq"), "{error}");

        // With the file gone, the legacy one counts again.
        std::fs::remove_file(&path).unwrap();
        let loaded = ShaiConfig::load_for_roles_from(&path, &legacy).unwrap();
        assert_eq!(loaded.roles.names(), ["legacy"]);
    }

    #[test]
    fn a_repeated_roles_section_loads_and_fails_closed() {
        // Before roles existed the key was unknown, and ignored however many
        // times it was written. Writing it twice must still not stop the file
        // from loading.
        let file = r#"{
            // pasted twice
            "roles": {"planner": "openai/gpt-4o-mini"},
            "providers": [
                {"provider": "openai", "env_vars": {"OPENAI_API_KEY": "k"}, "model": "gpt-4o", "tool_method": "FunctionCall"}
            ],
            "selected_provider": 0,
            "roles": {"planner": "openai/o4-mini"}
        }"#;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("auth.config.json");
        let none = dir.path().join("none");
        std::fs::write(&path, file).unwrap();

        let cfg = ShaiConfig::load_from_paths(&path, &none).unwrap();
        assert_eq!(cfg.get_selected_provider().unwrap().provider, "openai");

        // Neither copy is used: taking one of them would be a guess.
        assert!(!cfg.roles.is_unset());
        assert!(cfg.roles.names().is_empty());
        for result in [
            cfg.resolve_role("planner").map(|_| ()),
            cfg.resolve_role("other").map(|_| ()),
            cfg.resolve_model_target("planner").map(|_| ()),
        ] {
            assert_eq!(result.unwrap_err(), RoleError::RepeatedRoles);
        }
        // A reference that does not go through `roles` is not affected.
        assert_eq!(
            label(cfg.resolve_model_ref("openai/gpt-4o")),
            "openai/gpt-4o"
        );

        // The same through the loader the features use.
        let loaded = ShaiConfig::load_for_roles_from(&path, &none).unwrap();
        assert_eq!(
            loaded.resolve_role("planner").unwrap_err(),
            RoleError::RepeatedRoles
        );

        // Saving keeps both copies: the mistake stays visible in the file and
        // the section stays unusable until one of them is removed.
        let saved = serde_json::to_string(&cfg).unwrap();
        assert_eq!(saved.matches(r#""roles":"#).count(), 2, "{saved}");
        let reloaded: ShaiConfig = serde_json::from_str(&saved).unwrap();
        assert_eq!(reloaded.roles, cfg.roles);
        assert_eq!(
            reloaded.resolve_role("planner").unwrap_err(),
            RoleError::RepeatedRoles
        );

        // A copy that is `null` does not make the other one usable.
        for roles in [
            r#""roles": null, "roles": {"a": "openai/x"}"#,
            r#""roles": {"a": "openai/x"}, "roles": null"#,
        ] {
            let cfg: ShaiConfig = serde_json::from_str(&format!(
                r#"{{"providers": [], "selected_provider": 0, {roles}}}"#
            ))
            .unwrap();
            assert_eq!(cfg.resolve_role("a").unwrap_err(), RoleError::RepeatedRoles);
        }
    }

    #[test]
    fn same_provider_twice_resolves_only_when_unambiguous() {
        let host_a = ("OPENAI_COMPATIBLE_BASE_URL", "https://a.example.com/v1");
        let host_b = ("OPENAI_COMPATIBLE_BASE_URL", "https://b.example.com/v1");
        let key_a = ("OPENAI_COMPATIBLE_API_KEY", "key-a");
        let key_b = ("OPENAI_COMPATIBLE_API_KEY", "key-b");
        let cfg = config(
            vec![
                provider("openai_compatible", "model-a", &[host_a, key_a]),
                provider("openai_compatible", "model-b", &[host_b, key_b]),
            ],
            &[],
        );

        // A model one entry is configured for picks that entry's endpoint.
        let b = cfg.resolve_model_ref("openai_compatible/model-b").unwrap();
        assert_eq!(b.provider.env_vars, cfg.providers[1].env_vars);

        // Any other model could belong to either host: refuse to guess.
        let error = cfg
            .resolve_model_ref("openai_compatible/model-c")
            .unwrap_err();
        assert_eq!(
            error,
            RoleError::AmbiguousProvider {
                origin: "\"openai_compatible/model-c\"".to_string(),
                provider: "openai_compatible".to_string(),
                count: 2,
                exact_model: false,
            }
        );
        assert!(
            error.to_string().contains(
                "that are not interchangeable, and none of them is configured for that model"
            ),
            "{error}"
        );

        // Same provider and model on two different endpoints: ambiguous too,
        // and the message says what is actually the case.
        let cfg = config(
            vec![
                provider("openai_compatible", "model-a", &[host_a, key_a]),
                provider("openai_compatible", "model-a", &[host_b, key_b]),
            ],
            &[("planner", "openai_compatible/model-a")],
        );
        let error = cfg.resolve_role("planner").unwrap_err();
        assert!(
            matches!(
                error,
                RoleError::AmbiguousProvider {
                    count: 2,
                    exact_model: true,
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("are configured for that model with different settings"),
            "{error}"
        );
    }

    #[test]
    fn entries_that_build_the_same_client_are_not_ambiguous() {
        let host_a = ("OPENAI_COMPATIBLE_BASE_URL", "https://a.example.com/v1");
        let host_b = ("OPENAI_COMPATIBLE_BASE_URL", "https://b.example.com/v1");
        let key = ("OPENAI_COMPATIBLE_API_KEY", "key-a");
        // They differ by model, by a setting the provider does not read, and
        // by a blank value: none of that changes the client.
        let cfg = config(
            vec![
                provider("openai_compatible", "model-a", &[host_a, key]),
                provider(
                    "openai_compatible",
                    "model-b",
                    &[host_a, key, ("UNRELATED", "x"), ("OPENAI_API_KEY", "")],
                ),
            ],
            &[],
        );
        let c = cfg.resolve_model_ref("openai_compatible/model-c").unwrap();
        assert_eq!(c.model(), "model-c");

        // Two identical entries for the model, next to a different third:
        // the model singles the pair out, and the pair agrees.
        let cfg = config(
            vec![
                provider("openai_compatible", "other", &[host_b, key]),
                provider("openai_compatible", "model-a", &[host_a, key]),
                provider("openai_compatible", "model-a", &[host_a, key]),
            ],
            &[],
        );
        let a = cfg.resolve_model_ref("openai_compatible/model-a").unwrap();
        assert_eq!(a.provider.env_vars, cfg.providers[1].env_vars);
        // Without the model to single them out, the third makes it ambiguous.
        assert!(matches!(
            cfg.resolve_model_ref("openai_compatible/model-c"),
            Err(RoleError::AmbiguousProvider { count: 3, .. })
        ));
    }

    #[test]
    fn explicit_target_is_a_role_name_or_a_reference() {
        let cfg = config(vec![openai()], &[("cheap", "openai/gpt-4o-mini")]);

        assert_eq!(
            label(cfg.resolve_model_target("cheap")),
            "openai/gpt-4o-mini"
        );
        assert_eq!(
            label(cfg.resolve_model_target("openai/o4-mini")),
            "openai/o4-mini"
        );

        // Asked for by name, so "not configured" is an error rather than "off".
        let error = cfg.resolve_model_target("planner").unwrap_err();
        assert_eq!(
            error,
            RoleError::UnknownRole {
                role: "planner".to_string(),
                known: vec!["cheap".to_string()],
            }
        );
        assert!(cfg.resolve_model_target("mistral/small").is_err());

        // A model typed without its provider gets pointed at the right form,
        // whether or not it could have been a role name.
        for target in ["gpt-4o", "gpt-4.1"] {
            let error = cfg.resolve_model_target(target).unwrap_err();
            assert!(
                matches!(
                    error,
                    RoleError::UnknownRole { .. } | RoleError::InvalidTarget { .. }
                ),
                "{target}: {error:?}"
            );
            assert!(
                error.to_string().contains("<provider>/<model>"),
                "{target}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn incomplete_provider_entry_cannot_back_a_role() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard = crate::config::test_env::UserEnvGuard::enter(&[]);
        let cfg = config(
            vec![provider("anthropic", "claude-sonnet-4-5", &[])],
            &[("planner", "anthropic/claude-haiku-4-5")],
        );
        let error = cfg.resolve_role("planner").unwrap_err();
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("role \"planner\""), "{message}");
        assert!(message.contains("ANTHROPIC_API_KEY"), "{message}");
        assert!(
            message.contains("or the ANTHROPIC_API_KEY environment variable"),
            "{message}"
        );

        // An ollama entry has to say where it points, and must not offer
        // an environment fallback it will not take.
        let cfg = config(vec![provider("ollama", "llama3", &[])], &[]);
        let error = cfg.resolve_model_ref("ollama/qwen3:8b").unwrap_err();
        assert!(error.to_string().contains("OLLAMA_BASE_URL"), "{error}");
        assert!(
            !error.to_string().contains("environment variable"),
            "{error}"
        );
    }

    #[test]
    fn debug_output_never_contains_credentials() {
        let cfg = config(vec![openai()], &[("planner", "openai/gpt-4o-mini")]);
        let planner = cfg.resolve_role("planner").unwrap().unwrap();
        let bound = planner.bind().unwrap();
        for debug in [format!("{planner:?}"), format!("{bound:?}")] {
            assert!(debug.contains("gpt-4o-mini"), "{debug}");
            assert!(!debug.contains(SECRET), "{debug}");
        }
    }

    // ---- no network during resolution ---------------------------------------

    /// Resolving a role and binding its client must not contact the provider:
    /// no model listing, no probe. Every entry points at a local mock server
    /// that fails the test if it receives anything at all.
    #[tokio::test]
    async fn resolution_makes_no_network_call() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let mut server = mockito::Server::new_async().await;
        let mut guards = Vec::new();
        for method in ["GET", "POST", "HEAD", "OPTIONS", "PUT", "DELETE", "PATCH"] {
            guards.push(
                server
                    .mock(method, mockito::Matcher::Any)
                    .expect(0)
                    .create_async()
                    .await,
            );
        }

        let base_url = format!("{}/v1", server.url());
        let cfg = config(
            vec![
                provider(
                    "openai_compatible",
                    "model-a",
                    &[
                        ("OPENAI_COMPATIBLE_API_KEY", "k"),
                        ("OPENAI_COMPATIBLE_BASE_URL", &base_url),
                    ],
                ),
                provider("ollama", "llama3", &[("OLLAMA_BASE_URL", &base_url)]),
                provider(
                    "ovhcloud",
                    "Qwen3-32B",
                    &[("OVH_API_KEY", "k"), ("OVH_BASE_URL", &base_url)],
                ),
            ],
            &[
                ("planner", "openai_compatible/model-b"),
                ("cheap", "ollama/qwen3:8b"),
                ("third", "ovhcloud/some-model"),
                ("broken", "anthropic/claude-sonnet-4-5"),
            ],
        );

        let mut bound = Vec::new();
        for role in ["planner", "cheap", "third"] {
            let resolved = cfg.resolve_role(role).unwrap().expect("configured");
            bound.push(resolved.bind().expect("client"));
            bound.push(cfg.resolve_model_target(role).unwrap().bind().unwrap());
        }
        assert!(cfg.resolve_role("broken").is_err());
        assert!(cfg.resolve_role("unset").unwrap().is_none());
        bound.push(
            cfg.resolve_model_target("ollama/another")
                .unwrap()
                .bind()
                .unwrap(),
        );

        // Give anything started in the background a chance to reach the
        // server before the guards are checked.
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        for guard in guards {
            guard.assert_async().await;
        }
        drop(bound);
    }

    /// The guard above is only meaningful if a request would trip it.
    #[tokio::test]
    async fn the_network_guard_detects_a_request() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let mut server = mockito::Server::new_async().await;
        let hit = server
            .mock("GET", mockito::Matcher::Any)
            .with_status(200)
            .with_body(r#"{"object":"list","data":[]}"#)
            .expect(1)
            .create_async()
            .await;

        let base_url = format!("{}/v1", server.url());
        let cfg = config(
            vec![provider(
                "ollama",
                "llama3",
                &[("OLLAMA_BASE_URL", &base_url)],
            )],
            &[("cheap", "ollama/qwen3:8b")],
        );
        let bound = cfg.resolve_role("cheap").unwrap().unwrap().bind().unwrap();
        // An explicit request does reach the server the entry points at.
        let _ = bound.llm().models().await;
        hit.assert_async().await;
    }

    // ---- official-endpoint env fallback from the pre-export snapshot --------

    const USER_KEY: &str = "user-env-key-for-role-fallback";
    const CONFIG_KEY: &str = "config-key-for-role-fallback";
    const EXPORTED_KEY: &str = "post-export-key-must-not-be-used";

    #[tokio::test]
    async fn env_fallback_works_on_an_official_endpoint() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let cfg = config(
            vec![provider("openrouter", "openai/gpt-4o-mini", &[])],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        let resolved = cfg.resolve_role("cheap").unwrap().expect("configured");
        let bound = resolved.bind().expect("official-endpoint env fallback");
        assert_eq!(bound.provider(), "openrouter");
        assert_eq!(bound.model(), "openai/gpt-4o-mini");

        let from_role = role_isolated_settings("openrouter", &resolved.provider.env_vars).unwrap();
        let from_env = LlmClient::isolated_settings(
            "openrouter",
            &HashMap::from([("OPENROUTER_API_KEY".into(), USER_KEY.into())]),
        )
        .unwrap();
        assert_eq!(from_role, from_env);
    }

    #[tokio::test]
    async fn orcarouter_key_comes_from_the_env_like_the_main_agent() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("ORCAROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        // A subagent that pins `orcarouter/<model>` while the key is only in
        // the environment, which is enough for the main agent.
        let cfg = config(
            vec![provider("orcarouter", "openai/gpt-4.1-mini", &[])],
            &[],
        );
        let models = crate::tools::task::ConfigModels::from_config(cfg.clone());
        use crate::tools::task::SubagentModels;
        let (llm, model) = models
            .resolve("orcarouter/openai/gpt-4o-mini")
            .expect("key from the environment");
        assert_eq!(llm.provider_name(), "orcarouter");
        assert_eq!(model, "openai/gpt-4o-mini");
        assert!(!format!("{llm:?}").contains(USER_KEY));

        let resolved = cfg
            .resolve_model_target("orcarouter/openai/gpt-4o-mini")
            .unwrap();
        let from_role = role_isolated_settings("orcarouter", &resolved.provider.env_vars).unwrap();
        let from_env = LlmClient::isolated_settings(
            "orcarouter",
            &HashMap::from([("ORCAROUTER_API_KEY".into(), USER_KEY.into())]),
        )
        .unwrap();
        assert_eq!(from_role, from_env);

        // A key in the entry still wins over the environment.
        let cfg = config(
            vec![provider(
                "orcarouter",
                "openai/gpt-4.1-mini",
                &[("ORCAROUTER_API_KEY", CONFIG_KEY)],
            )],
            &[],
        );
        let resolved = cfg
            .resolve_model_target("orcarouter/openai/gpt-4o-mini")
            .unwrap();
        let from_role = role_isolated_settings("orcarouter", &resolved.provider.env_vars).unwrap();
        let from_config = LlmClient::isolated_settings(
            "orcarouter",
            &HashMap::from([("ORCAROUTER_API_KEY".into(), CONFIG_KEY.into())]),
        )
        .unwrap();
        assert_eq!(from_role, from_config);
    }

    #[tokio::test]
    async fn orcarouter_without_any_key_names_both_places_and_no_value() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard = crate::config::test_env::UserEnvGuard::enter(&[]);
        user_env::capture_user_env();
        let cfg = config(
            vec![provider("orcarouter", "openai/gpt-4.1-mini", &[])],
            &[],
        );
        let error = cfg
            .resolve_model_target("orcarouter/openai/gpt-4o-mini")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("or the ORCAROUTER_API_KEY environment variable"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn env_fallback_is_refused_when_base_url_is_overridden() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let cfg = config(
            vec![provider(
                "openrouter",
                "openai/gpt-4o-mini",
                &[("OPENROUTER_BASE_URL", "http://127.0.0.1:9/v1")],
            )],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        let error = cfg.resolve_role("cheap").unwrap_err();
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("OPENROUTER_API_KEY"), "{message}");
        assert!(
            message.contains("not found in the provider's config entry"),
            "{message}"
        );
        assert!(
            !message.contains("environment variable"),
            "URL override must stay ConfigOnly: {message}"
        );
        assert!(!message.contains(USER_KEY), "{message}");
    }

    #[tokio::test]
    async fn a_cross_provider_env_var_is_not_used() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENAI_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let cfg = config(
            vec![provider("openrouter", "openai/gpt-4o-mini", &[])],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        let error = cfg.resolve_role("cheap").unwrap_err();
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("OPENROUTER_API_KEY"), "{message}");
        assert!(
            message.contains("or the OPENROUTER_API_KEY environment variable"),
            "{message}"
        );
        assert!(!message.contains("OPENAI_API_KEY"), "{message}");
        assert!(!message.contains(USER_KEY), "{message}");
    }

    #[tokio::test]
    async fn a_var_that_only_exists_post_export_is_not_used() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard = crate::config::test_env::UserEnvGuard::enter(&[]);

        // Selected provider will export OPENROUTER_API_KEY; the role names
        // a second entry of the same provider that has no key of its own.
        let cfg = config(
            vec![
                provider(
                    "openrouter",
                    "openai/gpt-4o",
                    &[("OPENROUTER_API_KEY", EXPORTED_KEY)],
                ),
                provider("openrouter", "openai/gpt-4o-mini", &[]),
            ],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        struct AppliedEnvGuard(super::super::config::AppliedEnvSnapshot);
        impl Drop for AppliedEnvGuard {
            fn drop(&mut self) {
                ShaiConfig::restore_applied_env(&self.0);
            }
        }
        let _applied = AppliedEnvGuard(ShaiConfig::snapshot_applied_env());
        cfg.set_env_vars();
        assert_eq!(
            std::env::var("OPENROUTER_API_KEY").as_deref(),
            Ok(EXPORTED_KEY),
            "precondition: the key exists in the process only after export"
        );

        let error = cfg.resolve_role("cheap").unwrap_err();
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains("or the OPENROUTER_API_KEY environment variable"),
            "{message}"
        );
        assert!(!message.contains(EXPORTED_KEY), "{message}");
    }

    #[tokio::test]
    async fn config_beats_env_for_a_role_key() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let cfg = config(
            vec![provider(
                "openrouter",
                "openai/gpt-4o-mini",
                &[("OPENROUTER_API_KEY", CONFIG_KEY)],
            )],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        let resolved = cfg.resolve_role("cheap").unwrap().expect("configured");
        resolved.bind().expect("config key is enough");

        let from_role = role_isolated_settings("openrouter", &resolved.provider.env_vars).unwrap();
        let from_config = LlmClient::isolated_settings(
            "openrouter",
            &HashMap::from([("OPENROUTER_API_KEY".into(), CONFIG_KEY.into())]),
        )
        .unwrap();
        let from_env = LlmClient::isolated_settings(
            "openrouter",
            &HashMap::from([("OPENROUTER_API_KEY".into(), USER_KEY.into())]),
        )
        .unwrap();
        assert_eq!(from_role, from_config);
        assert_ne!(from_role, from_env);
    }

    #[tokio::test]
    async fn a_cased_config_key_is_used_under_the_canonical_name() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let cfg = config(
            vec![provider(
                "openrouter",
                "openai/gpt-4o-mini",
                &[("openrouter_api_key", CONFIG_KEY)],
            )],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        let resolved = cfg.resolve_role("cheap").unwrap().expect("configured");
        resolved
            .bind()
            .expect("a differently cased config key must be used");

        let from_role = role_isolated_settings("openrouter", &resolved.provider.env_vars).unwrap();
        let from_config = LlmClient::isolated_settings(
            "openrouter",
            &HashMap::from([("OPENROUTER_API_KEY".into(), CONFIG_KEY.into())]),
        )
        .unwrap();
        let from_env = LlmClient::isolated_settings(
            "openrouter",
            &HashMap::from([("OPENROUTER_API_KEY".into(), USER_KEY.into())]),
        )
        .unwrap();
        assert_eq!(from_role, from_config);
        assert_ne!(from_role, from_env);
    }

    fn assert_override_stays_config_only(error: RoleError) {
        assert!(
            matches!(error, RoleError::UnusableProvider { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("OPENROUTER_API_KEY"), "{message}");
        assert!(
            message.contains("not found in the provider's config entry"),
            "{message}"
        );
        assert!(
            !message.contains("environment variable"),
            "URL or host override must stay ConfigOnly: {message}"
        );
        assert!(!message.contains(USER_KEY), "{message}");
    }

    #[tokio::test]
    async fn unrecognized_url_or_host_keys_refuse_env_fallback() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        for (name, value) in [
            ("OPENROUTER_URL", "https://example.invalid/v1"),
            ("URL", "https://example.invalid/v1"),
            ("BASEURL", "https://example.invalid/v1"),
            ("HOST", "example.invalid"),
            ("OPENROUTER_HOST", "example.invalid"),
        ] {
            let cfg = config(
                vec![provider(
                    "openrouter",
                    "openai/gpt-4o-mini",
                    &[(name, value)],
                )],
                &[("cheap", "openrouter/openai/gpt-4o-mini")],
            );
            assert_override_stays_config_only(cfg.resolve_role("cheap").unwrap_err());
        }
    }

    #[tokio::test]
    async fn a_whitespace_only_base_url_refuses_env_fallback() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENROUTER_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let cfg = config(
            vec![provider(
                "openrouter",
                "openai/gpt-4o-mini",
                &[("OPENROUTER_BASE_URL", "   ")],
            )],
            &[("cheap", "openrouter/openai/gpt-4o-mini")],
        );
        assert_override_stays_config_only(cfg.resolve_role("cheap").unwrap_err());
    }

    #[tokio::test]
    async fn each_official_provider_uses_only_its_own_env_var() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        const OFFICIAL: &[(&str, &str, &str)] = &[
            ("openai", "gpt-4o-mini", "OPENAI_API_KEY"),
            ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
            ("mistral", "mistral-small-latest", "MISTRAL_API_KEY"),
            ("openrouter", "openai/gpt-4o-mini", "OPENROUTER_API_KEY"),
            ("orcarouter", "openai/gpt-4o-mini", "ORCAROUTER_API_KEY"),
        ];
        for &(provider_name, model, own_key) in OFFICIAL {
            for &(_, _, other_key) in OFFICIAL {
                if other_key == own_key {
                    continue;
                }
                let _guard =
                    crate::config::test_env::UserEnvGuard::enter(&[(other_key, Some(USER_KEY))]);
                user_env::capture_user_env();
                let cfg = config(
                    vec![provider(provider_name, model, &[])],
                    &[("cheap", &format!("{provider_name}/{model}"))],
                );
                let error = cfg.resolve_role("cheap").unwrap_err();
                assert!(
                    matches!(error, RoleError::UnusableProvider { .. }),
                    "{provider_name} vs {other_key}: {error:?}"
                );
                let message = error.to_string();
                assert!(
                    message.contains(own_key),
                    "{provider_name} vs {other_key}: {message}"
                );
                assert!(
                    message.contains(&format!("or the {own_key} environment variable")),
                    "{provider_name} vs {other_key}: {message}"
                );
                assert!(
                    !message.contains(other_key),
                    "{provider_name} vs {other_key}: {message}"
                );
                assert!(!message.contains(USER_KEY), "{message}");
            }
        }
    }

    #[tokio::test]
    async fn openai_compatible_never_uses_env_fallback() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.lock().await;

        // Key and URL in the process environment, empty entry.
        struct RestoreCompat(Option<std::ffi::OsString>, Option<std::ffi::OsString>);
        impl Drop for RestoreCompat {
            fn drop(&mut self) {
                match self.0.take() {
                    Some(value) => std::env::set_var("OPENAI_COMPATIBLE_API_KEY", value),
                    None => std::env::remove_var("OPENAI_COMPATIBLE_API_KEY"),
                }
                match self.1.take() {
                    Some(value) => std::env::set_var("OPENAI_COMPATIBLE_BASE_URL", value),
                    None => std::env::remove_var("OPENAI_COMPATIBLE_BASE_URL"),
                }
            }
        }
        let _restore_compat = RestoreCompat(
            std::env::var_os("OPENAI_COMPATIBLE_API_KEY"),
            std::env::var_os("OPENAI_COMPATIBLE_BASE_URL"),
        );
        std::env::set_var("OPENAI_COMPATIBLE_API_KEY", USER_KEY);
        std::env::set_var("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:9/v1");
        let _guard =
            crate::config::test_env::UserEnvGuard::enter(&[("OPENAI_API_KEY", Some(USER_KEY))]);
        user_env::capture_user_env();

        let empty = config(
            vec![provider("openai_compatible", "local-llm", &[])],
            &[("cheap", "openai_compatible/local-llm")],
        );
        let error = empty.resolve_role("cheap").unwrap_err();
        let message = error.to_string();
        assert!(
            !message.contains("environment variable"),
            "openai_compatible must stay ConfigOnly: {message}"
        );
        assert!(!message.contains(USER_KEY), "{message}");

        // URL in the entry, compatible key only in the environment.
        let url_only = config(
            vec![provider(
                "openai_compatible",
                "local-llm",
                &[("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:9/v1")],
            )],
            &[("cheap", "openai_compatible/local-llm")],
        );
        let error = url_only.resolve_role("cheap").unwrap_err();
        let message = error.to_string();
        assert!(
            !message.contains("environment variable"),
            "openai_compatible must stay ConfigOnly: {message}"
        );
        assert!(!message.contains(USER_KEY), "{message}");
    }

    #[test]
    fn a_missing_primary_keeps_deny_for_named_agents_when_the_env_is_unset() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let missing =
            ShaiConfig::primary_from_with_env(Err(RoleError::ConfigMissing), Some("deny"))
                .unwrap_err();
        assert_eq!(missing, PrimaryConfigError::Missing);

        let keyless = std::collections::HashMap::from([(
            "OLLAMA_BASE_URL".to_string(),
            "http://127.0.0.1:9/v1".to_string(),
        )]);
        let keyless_result =
            ShaiConfig::enforce_provider_anonymous_fallback("ollama", &keyless, Err(&missing));
        let inherits =
            ShaiConfig::enforce_fallback_situation(FallbackSituation::MissingConfig, Err(&missing));
        let keyed = std::collections::HashMap::from([(
            "OPENAI_API_KEY".to_string(),
            "sk-test-FAKE-0000".to_string(),
        )]);
        let keyed_result =
            ShaiConfig::enforce_provider_anonymous_fallback("openai", &keyed, Err(&missing));

        match previous {
            Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
        assert!(
            keyless_result.is_err(),
            "a keyless named agent must be refused when the primary was refused as missing"
        );
        assert!(inherits.is_err(), "an inheriting agent must be refused too");
        assert!(
            keyed_result.is_ok(),
            "an agent with its own key still loads: {keyed_result:?}"
        );
    }

    #[test]
    fn a_recorded_file_deny_with_anonymous_ovh_keeps_deny_for_named_agents() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();

        // The file itself selects anonymous OVH and sets `deny`; the
        // environment override is unset.
        let config: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"ovhcloud","env_vars":{"OVH_BASE_URL":"https://example.invalid/v1"},"model":"Qwen3-32B","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();
        let recorded = ShaiConfig::primary_from_with_env(Ok(config), None).unwrap_err();
        assert!(
            matches!(recorded, PrimaryConfigError::AnonymousDenied(..)),
            "{recorded:?}"
        );
        assert!(recorded.is_refused_start());

        let keyless = std::collections::HashMap::from([(
            "OLLAMA_BASE_URL".to_string(),
            "http://127.0.0.1:9/v1".to_string(),
        )]);
        let keyed = std::collections::HashMap::from([(
            "OPENAI_API_KEY".to_string(),
            "sk-test-FAKE-0000".to_string(),
        )]);
        let keyless_result =
            ShaiConfig::enforce_provider_anonymous_fallback("ollama", &keyless, Err(&recorded));
        let inherits = ShaiConfig::enforce_fallback_situation(
            FallbackSituation::MissingConfig,
            Err(&recorded),
        );
        let keyed_result =
            ShaiConfig::enforce_provider_anonymous_fallback("openai", &keyed, Err(&recorded));
        let anonymous = ShaiConfig::enforce_provider_anonymous_fallback(
            "ovhcloud",
            &std::collections::HashMap::new(),
            Err(&recorded),
        );

        assert!(
            keyless_result.is_err(),
            "a keyless named agent must keep the file's deny decision"
        );
        assert!(inherits.is_err(), "an inheriting agent must be refused too");
        assert!(
            keyed_result.is_ok(),
            "an agent with its own key still loads: {keyed_result:?}"
        );
        assert!(anonymous.is_err(), "anonymous OVH stays refused");
    }

    #[test]
    fn a_recorded_invalid_policy_refuses_every_provider_with_the_env_unset() {
        let _lock = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let config = ShaiConfig {
            anonymous_fallback: Some("bogus".to_string()),
            ..ShaiConfig::default()
        };
        let recorded = ShaiConfig::primary_from_with_env(Ok(config), None).unwrap_err();
        assert!(
            matches!(recorded, PrimaryConfigError::InvalidPolicy(_)),
            "{recorded:?}"
        );

        let keyed = std::collections::HashMap::from([(
            "OPENAI_API_KEY".to_string(),
            "sk-test-FAKE-0000".to_string(),
        )]);
        let keyless = std::collections::HashMap::from([(
            "OLLAMA_BASE_URL".to_string(),
            "http://127.0.0.1:9/v1".to_string(),
        )]);
        let keyed_result =
            ShaiConfig::enforce_provider_anonymous_fallback("openai", &keyed, Err(&recorded));
        let keyless_result =
            ShaiConfig::enforce_provider_anonymous_fallback("ollama", &keyless, Err(&recorded));
        let inherits =
            ShaiConfig::enforce_fallback_situation(FallbackSituation::Configured, Err(&recorded));

        match previous {
            Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
        assert_eq!(keyed_result.as_ref(), Err(&recorded), "keyed agent");
        assert_eq!(keyless_result.as_ref(), Err(&recorded), "keyless agent");
        assert_eq!(inherits.as_ref(), Err(&recorded), "configured situation");
    }
}
