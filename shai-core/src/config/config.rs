use super::advisor::AdvisorConfig;
use super::hooks::HooksConfig;
use super::lenient::Lenient;
use super::prewalk::PrewalkConfig;
use super::roles::RolesConfig;
use super::secrets::SecretsConfig;
use crate::tools::mcp::McpConfig;
use json_comments::StripComments;
use reqwest::Url;
use serde::de::{self, IgnoredAny, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use shai_llm::{LlmClient, ToolCallMethod};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Mutex;
use std::{collections::HashMap, ffi::OsString, path::PathBuf};

/// Variables written by [`ShaiConfig::set_env_vars`], with the value each one had
/// before (`None` if it was unset), in the order they were written.
static APPLIED_ENV_VARS: Mutex<Vec<(String, Option<OsString>)>> = Mutex::new(Vec::new());

/// Undo `set_env_vars`, newest first, so a name written twice ends up with its
/// original value.
fn restore_env_vars(applied: &mut Vec<(String, Option<OsString>)>) {
    for (name, previous) in applied.drain(..).rev() {
        match previous {
            Some(value) => std::env::set_var(&name, value),
            None => std::env::remove_var(&name),
        }
    }
}

/// Undo every provider export, for tests that simulate one.
#[cfg(test)]
pub(crate) fn undo_provider_exports_for_tests() {
    let mut applied = APPLIED_ENV_VARS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    restore_env_vars(&mut applied);
}

/// For every variable a provider export wrote, the value it had before the
/// first write (`None` if it was unset).
pub(crate) type ProviderExportHistory = Vec<(String, Option<OsString>)>;

/// The process environment together with the provider-export history (for
/// every variable a provider export wrote, the value it had before the first
/// write, `None` if it was unset), both
/// read while the export lock is held, so a provider switch cannot land
/// between the two reads.
pub(crate) fn env_snapshot_before_provider_exports(
) -> (Vec<(OsString, OsString)>, ProviderExportHistory) {
    let applied = APPLIED_ENV_VARS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    let mut seen: Vec<(String, Option<OsString>)> = Vec::new();
    for (name, previous) in applied.iter() {
        if !seen
            .iter()
            .any(|(known, _)| env_map_key(known) == env_map_key(name))
        {
            seen.push((name.clone(), previous.clone()));
        }
    }
    (env, seen)
}

/// The process environment and the provider-export history, read together
/// under the export lock.
pub(crate) struct StartupEnvSnapshot {
    env: Vec<(OsString, OsString)>,
    exports: ProviderExportHistory,
}

impl StartupEnvSnapshot {
    pub(crate) fn capture() -> Self {
        let (env, exports) = env_snapshot_before_provider_exports();
        Self { env, exports }
    }

    fn key_eq(a: &str, b: &str) -> bool {
        env_map_key(a) == env_map_key(b)
    }

    /// The value `name` had before any provider export. When no provider
    /// export wrote `name`, this is the value in the captured environment.
    pub(crate) fn user_var(&self, name: &str) -> Option<OsString> {
        match self
            .exports
            .iter()
            .find(|(written, _)| Self::key_eq(written, name))
        {
            Some((_, previous)) => previous.clone(),
            None => self
                .env
                .iter()
                .find(|(known, _)| Self::key_eq(&known.to_string_lossy(), name))
                .map(|(_, value)| value.clone()),
        }
    }

    /// True when a provider export wrote `name`.
    pub(crate) fn provider_wrote(&self, name: &str) -> bool {
        self.exports
            .iter()
            .any(|(written, _)| Self::key_eq(written, name))
    }
}

/// The process environment as [`ShaiConfig::set_env_vars`] last left it.
///
/// Used to put the live agent's variables back if a later
/// [`ShaiConfig::set_env_vars`] should not stick (for example, an `/auth`
/// reload that could not start).
pub struct AppliedEnvSnapshot {
    applied: Vec<(String, Option<OsString>)>,
    current: Vec<(String, Option<OsString>)>,
    /// The process-wide scrub setting at the time, which
    /// [`ShaiConfig::set_env_vars`] also changes.
    scrub_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub provider: String,
    pub env_vars: std::collections::HashMap<String, String>,
    pub model: String,
    pub tool_method: ToolCallMethod,
}

#[derive(Debug, Clone)]
pub struct ShaiConfig {
    pub providers: Vec<ProviderConfig>,
    pub selected_provider: usize,
    pub mcp_configs: HashMap<String, McpConfig>,
    /// Named secondary models, see [`crate::config::roles`].
    pub roles: RolesConfig,
    /// One-shot handoff to another model, see [`crate::config::prewalk`].
    pub prewalk: Lenient<PrewalkConfig>,
    /// How to handle a missing config or an anonymous OVH provider.
    /// Unset means the built-in default (`prompt`). Stored as a raw string so
    /// an unrecognized value can be rejected after load instead of failing
    /// the rest of the file (or silently becoming the default).
    pub anonymous_fallback: Option<String>,
    /// Second model that reviews the agent's work, see [`crate::config::advisor`].
    pub advisor: Lenient<AdvisorConfig>,
    /// Keeping secrets out of provider requests, see [`crate::config::secrets`].
    pub secrets: Lenient<SecretsConfig>,
    /// Hooks around tool calls, see [`crate::config::hooks`].
    pub hooks: Lenient<HooksConfig>,
}

// Reading and writing are spelled out instead of derived for the sake of the
// optional sections (see `super::section`): a section the file gives twice
// has to survive loading and saving as it is, which a derived field cannot
// do. The other keys of the object are read as the derive read them:
// `providers` and `selected_provider` are required, `mcp_configs` is
// optional, none of the three may be repeated, and unknown keys are ignored.
// A config has to be a JSON object: the array of positional values that the
// derive also happened to accept is not read.
impl Serialize for ShaiConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("providers", &self.providers)?;
        map.serialize_entry("selected_provider", &self.selected_provider)?;
        map.serialize_entry("mcp_configs", &self.mcp_configs)?;
        self.roles.section().write("roles", &mut map)?;
        self.prewalk.section().write("prewalk", &mut map)?;
        if let Some(ref fallback) = self.anonymous_fallback {
            map.serialize_entry("anonymous_fallback", fallback)?;
        }
        self.advisor.section().write("advisor", &mut map)?;
        self.secrets.section().write("secrets", &mut map)?;
        self.hooks.section().write("hooks", &mut map)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for ShaiConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ConfigVisitor;

        /// Read the value of a key that may appear only once.
        fn once<'de, A: MapAccess<'de>, T: Deserialize<'de>>(
            slot: &mut Option<T>,
            field: &'static str,
            map: &mut A,
        ) -> Result<(), A::Error> {
            if slot.is_some() {
                return Err(de::Error::duplicate_field(field));
            }
            *slot = Some(map.next_value()?);
            Ok(())
        }

        impl<'de> Visitor<'de> for ConfigVisitor {
            type Value = ShaiConfig;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a config object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ShaiConfig, A::Error> {
                let mut providers = None;
                let mut selected_provider = None;
                let mut mcp_configs = None;
                let mut roles = RolesConfig::default();
                let mut prewalk = Lenient::unset();
                let mut anonymous_fallback: Option<Option<String>> = None;
                let mut advisor = Lenient::unset();
                let mut secrets = Lenient::unset();
                let mut hooks = Lenient::unset();

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "providers" => once(&mut providers, "providers", &mut map)?,
                        "selected_provider" => {
                            once(&mut selected_provider, "selected_provider", &mut map)?
                        }
                        "mcp_configs" => once(&mut mcp_configs, "mcp_configs", &mut map)?,
                        "anonymous_fallback" => {
                            let raw = map.next_value::<Option<serde_json::Value>>()?;
                            if anonymous_fallback.is_some() {
                                return Err(de::Error::duplicate_field("anonymous_fallback"));
                            }
                            // JSON null must not collapse to "unset" (which
                            // would default to prompt). Keep an invalid
                            // placeholder so resolution fails closed.
                            anonymous_fallback = Some(Some(match raw {
                                None => "null".to_string(),
                                Some(serde_json::Value::String(s)) => s,
                                Some(other) => other.to_string(),
                            }));
                        }
                        // Optional sections: every copy is kept as text.
                        "roles" => roles.section_mut().push(map.next_value()?),
                        "prewalk" => prewalk.section_mut().push(map.next_value()?),
                        "advisor" => advisor.section_mut().push(map.next_value()?),
                        "secrets" => secrets.section_mut().push(map.next_value()?),
                        "hooks" => hooks.section_mut().push(map.next_value()?),
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                Ok(ShaiConfig {
                    providers: providers.ok_or_else(|| de::Error::missing_field("providers"))?,
                    selected_provider: selected_provider
                        .ok_or_else(|| de::Error::missing_field("selected_provider"))?,
                    mcp_configs: mcp_configs.unwrap_or_default(),
                    roles,
                    prewalk,
                    anonymous_fallback: anonymous_fallback.flatten(),
                    advisor,
                    secrets,
                    hooks,
                })
            }
        }

        deserializer.deserialize_map(ConfigVisitor)
    }
}

impl ShaiConfig {
    pub async fn pull_from_url(url: Url) -> Result<Self, Box<dyn std::error::Error>> {
        let response = reqwest::get(url).await?;
        let config_json = response.text().await?;
        Self::from_pulled_json(&config_json)
    }

    /// Parse a config that was downloaded rather than written by the user.
    ///
    /// Sections that send a session's data to additional models are opt-in,
    /// and only the user's own file may opt in: they are dropped here.
    pub(super) fn from_pulled_json(config_json: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let mut config: ShaiConfig = serde_json::from_str(config_json)?;
        config.roles = RolesConfig::default();
        config.prewalk = Lenient::unset();
        config.advisor = Lenient::unset();
        // Scrubbing can only be turned off by the user's own file, and not
        // by a provider entry that would export the variable that does it.
        config.secrets = Lenient::unset();
        // Hooks run programs: only the user's own file may define them.
        config.hooks = Lenient::unset();
        for provider in &mut config.providers {
            provider
                .env_vars
                .retain(|name, _| !name.eq_ignore_ascii_case(shai_llm::secrets::DISABLE_ENV));
        }
        // The same selection fix a load from disk applies, so a starter is
        // used the same way on the run that downloads it as on later runs.
        config.validate_provider();
        Ok(config)
    }

    pub fn add_provider(
        &mut self,
        provider: String,
        env_vars: std::collections::HashMap<String, String>,
        model: String,
    ) -> usize {
        let provider_config = ProviderConfig {
            provider,
            env_vars,
            model,
            tool_method: ToolCallMethod::FunctionCall,
        };

        self.providers.push(provider_config);
        self.providers.len() - 1
    }

    pub fn is_duplicate_config(
        &self,
        provider_name: &str,
        env_vars: &std::collections::HashMap<String, String>,
        model: &str,
    ) -> bool {
        self.providers.iter().any(|provider_config| {
            provider_config.provider == provider_name
                && provider_config.env_vars == *env_vars
                && provider_config.model.eq(model)
        })
    }

    pub fn get_selected_provider(&self) -> Option<&ProviderConfig> {
        self.providers.get(self.selected_provider)
    }

    pub fn get_selected_provider_mut(&mut self) -> Option<&mut ProviderConfig> {
        self.providers.get_mut(self.selected_provider)
    }

    pub fn set_selected_provider(&mut self, index: usize) -> Result<(), String> {
        if index < self.providers.len() {
            self.selected_provider = index;
            Ok(())
        } else {
            Err(format!(
                "Provider index {} out of bounds (have {} providers)",
                index,
                self.providers.len()
            ))
        }
    }

    pub fn config_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
        let config_dir = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")))
            .ok_or("Could not find home directory")?;

        let shai_config_dir = config_dir.join("shai");
        std::fs::create_dir_all(&shai_config_dir)?;

        Ok(shai_config_dir.join("auth.config.json"))
    }

    pub(crate) fn legacy_config_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
        let config_dir = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")))
            .ok_or("Could not find home directory")?;

        Ok(config_dir.join("shai").join("auth.config"))
    }

    pub fn load() -> Result<ShaiConfig, Box<dyn std::error::Error>> {
        Self::load_from_paths(&Self::config_path()?, &Self::legacy_config_path()?)
    }

    /// Load the config from `config_path`, or from `legacy_path` when the
    /// former does not exist. A missing file is an error, not a default.
    pub(crate) fn load_from_paths(
        config_path: &Path,
        legacy_path: &Path,
    ) -> Result<ShaiConfig, Box<dyn std::error::Error>> {
        for path in [config_path, legacy_path] {
            if path.exists() {
                let content_bytes = fs::read(path)?;
                let content_stripped = StripComments::new(&content_bytes[..]);
                let mut config: ShaiConfig = serde_json::from_reader(content_stripped)?;
                Self::validate_provider(&mut config);
                return Ok(config);
            }
        }

        Err("config file does not exist".into())
    }

    fn validate_provider(&mut self) {
        if self.providers.is_empty() || self.selected_provider >= self.providers.len() {
            self.selected_provider = 0;
        }
    }

    pub fn save(&self) -> Result<(), Box<dyn std::error::Error>> {
        let config_path = Self::config_path()?;
        let content = serde_json::to_string_pretty(self)?;
        fs::write(&config_path, content)?;

        // Set file permissions to 600 (user read/write only) on Unix systems
        #[cfg(unix)]
        {
            let mut perms = fs::metadata(&config_path)?.permissions();
            perms.set_mode(0o600);
            fs::set_permissions(&config_path, perms)?;
        }

        Ok(())
    }

    pub fn exists() -> bool {
        Self::config_path()
            .map(|path| path.exists())
            .unwrap_or(false)
    }

    /// Load the config, or the built-in default as an in-memory template.
    ///
    /// Used by the auth wizard so a first `shai auth` has something to show.
    /// Returns a warning message only when a config file — the modern
    /// `auth.config.json` or the legacy `auth.config` — is there but could
    /// not be loaded; the default is not written unless the user saves.
    pub fn load_or_default() -> (ShaiConfig, Option<String>) {
        match Self::load() {
            Ok(config) => (config, None),
            Err(e) => (
                ShaiConfig::default(),
                Self::load_failure_warning(e.as_ref()),
            ),
        }
    }

    /// The one warning a failed [`Self::load`] shows in
    /// [`Self::load_or_default`]: which of the two supported config files was
    /// attempted and why it could not be read. The reason is scrubbed with
    /// [`super::roles::describe_load_error`], because the parser's own
    /// message can quote the offending value and a config file holds
    /// credentials. `None` when no config file is there, so a first run
    /// stays quiet.
    fn load_failure_warning(error: &(dyn std::error::Error + 'static)) -> Option<String> {
        let path = [Self::config_path().ok(), Self::legacy_config_path().ok()]
            .into_iter()
            .flatten()
            .find(|path| path.exists())?;
        Some(format!(
            "Failed to load config, using default: the config file {} could not be loaded ({})",
            path.display(),
            super::roles::describe_load_error(error),
        ))
    }

    /// Set environment variables from the currently selected provider.
    ///
    /// The user's process environment is snapshotted first, before any
    /// variable is written, so a role or prewalk client can fill a missing
    /// official-endpoint API key from what the user exported, never from
    /// values this method writes.
    ///
    /// Variables set by a previous call are first put back to what the process
    /// had before, so switching providers never leaves the old provider's values
    /// (e.g. an `OLLAMA_API_KEY`) behind for the env fallback to pick up.
    /// Variables the user exported themselves are left as they were.
    pub fn set_env_vars(&self) {
        super::user_env::capture_user_env();
        let mut applied = APPLIED_ENV_VARS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Under the lock, so that a snapshot sees the scrub setting and the
        // variables of the same call, never one call's setting with
        // another's variables.
        self.apply_secret_scrubbing();
        restore_env_vars(&mut applied);
        if let Some(provider_config) = self.get_selected_provider() {
            let mut set = |name: &str, value: &str| {
                applied.push((name.to_string(), std::env::var_os(name)));
                std::env::set_var(name, value);
            };
            for (name, value) in &provider_config.env_vars {
                // Launch policy must not be overwritten by a provider entry.
                if name.eq_ignore_ascii_case("SHAI_ANONYMOUS_FALLBACK") {
                    continue;
                }
                // Nor may one turn secret scrubbing off: that is the
                // `secrets` section's, or the user's own environment's.
                if name.eq_ignore_ascii_case(shai_llm::secrets::DISABLE_ENV) {
                    continue;
                }
                set(name, value);
            }
            // Set model-specific environment variable if model is specified
            set("SHAI_MODEL", &provider_config.model);
            // Set provider-specific environment variable
            set("SHAI_PROVIDER", &provider_config.provider);
        }
    }

    /// Apply the `secrets` section to the scrubbers of the process, and have
    /// them know the credentials of the configured MCP servers and the API
    /// key and base URL of the selected provider.
    ///
    /// Called by [`Self::set_env_vars`]: the config whose provider the
    /// process exports is the one whose setting applies.
    pub fn apply_secret_scrubbing(&self) {
        shai_llm::secrets::set_enabled(super::secrets::scrub_enabled(&self.secrets));
        for mcp in self.mcp_configs.values() {
            for (name, value) in crate::advisor::mcp_settings(mcp) {
                if name == "MCP_ACCESS_TOKEN" {
                    shai_llm::secrets::remember(&value);
                }
                // The password of a server address is a secret. The address
                // itself is hidden whole when it has any user name or
                // password, a query, a fragment or a token-like path
                // segment; a plain host and path stays readable.
                for password in shai_llm::secrets::url_password_forms(&value) {
                    shai_llm::secrets::remember(&password);
                }
                // The address whole when it has to be, and the user name
                // and secret query values in it.
                shai_llm::secrets::remember_address(&value);
            }
        }
        // The base URL the selected provider exports to the process is
        // read back from the environment by the clients, so it is known
        // under the same rule as a named agent's base URL: hidden whole
        // when it carries more than a plain host and path, with its user
        // name and secret query values on their own.
        if let Some(provider) = self.get_selected_provider() {
            for (name, value) in &provider.env_vars {
                // A key or token of the provider is a secret by the rule used
                // for the environment. `shai serve` exports nothing, so a
                // named session, which reads the process, would not know it
                // otherwise.
                if shai_llm::secrets::env_value_is_secret(name, value) {
                    shai_llm::secrets::remember(value);
                }
                if name.to_ascii_uppercase().ends_with("_BASE_URL") {
                    // The password of the address is a secret on its own,
                    // as for a named agent and an MCP server.
                    for password in shai_llm::secrets::url_password_forms(value) {
                        shai_llm::secrets::remember(&password);
                    }
                    shai_llm::secrets::remember_address(value);
                }
            }
        }
    }

    /// Capture the provider variables currently exported to the process.
    pub fn snapshot_applied_env() -> AppliedEnvSnapshot {
        // Everything is read under the lock that `set_env_vars` holds while
        // it changes the variables and the scrub setting.
        let guard = APPLIED_ENV_VARS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let applied = guard.clone();
        let current = applied
            .iter()
            .map(|(name, _)| (name.clone(), std::env::var_os(name)))
            .collect();
        AppliedEnvSnapshot {
            applied,
            current,
            scrub_enabled: shai_llm::secrets::enabled(),
        }
    }

    /// Restore the process environment to a previous [`Self::snapshot_applied_env`].
    ///
    /// Any variables written by a later [`Self::set_env_vars`] are undone first.
    pub fn restore_applied_env(snapshot: &AppliedEnvSnapshot) {
        let mut applied = APPLIED_ENV_VARS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        restore_env_vars(&mut applied);
        for (name, value) in &snapshot.current {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
        *applied = snapshot.applied.clone();
        // The scrub setting goes back with the variables: a config whose
        // agent did not start must not leave scrubbing off.
        shai_llm::secrets::set_enabled(snapshot.scrub_enabled);
    }

    pub fn remove_provider(&mut self, index: usize) -> Result<ProviderConfig, String> {
        if index >= self.providers.len() {
            return Err(format!(
                "Provider index {} out of bounds (have {} providers)",
                index,
                self.providers.len()
            ));
        }

        if self.providers.len() == 1 {
            return Err("Cannot remove the last provider".to_string());
        }

        let removed = self.providers.remove(index);

        // Adjust selected_provider if needed
        if self.selected_provider >= self.providers.len() {
            self.selected_provider = self.providers.len() - 1;
        } else if self.selected_provider > index {
            self.selected_provider -= 1;
        }

        Ok(removed)
    }

    pub fn list_providers(&self) -> Vec<(usize, &str, &str)> {
        self.providers
            .iter()
            .enumerate()
            .map(|(i, config)| (i, config.provider.as_str(), config.model.as_str()))
            .collect()
    }

    pub fn find_providers_by_type(&self, provider_type: &str) -> Vec<usize> {
        self.providers
            .iter()
            .enumerate()
            .filter_map(|(i, config)| {
                if config.provider == provider_type {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn add_mcp_config(&mut self, name: String, config: McpConfig) -> Option<McpConfig> {
        self.mcp_configs.insert(name, config)
    }

    pub fn remove_mcp_config(&mut self, name: &str) -> Option<McpConfig> {
        self.mcp_configs.remove(name)
    }

    pub fn get_mcp_config(&self, name: &str) -> Option<&McpConfig> {
        self.mcp_configs.get(name)
    }

    pub fn list_mcp_configs(&self) -> Vec<(String, String)> {
        self.mcp_configs
            .iter()
            .map(|(name, config)| {
                let description = match config {
                    McpConfig::Stdio { command, .. } => format!("stdio: {}", command),
                    McpConfig::Http { url, auth } => {
                        if auth.is_some() {
                            format!("http: {} (authenticated)", url)
                        } else {
                            format!("http: {}", url)
                        }
                    }
                    McpConfig::Sse { url } => format!("sse: {}", url),
                };
                (name.clone(), description)
            })
            .collect()
    }

    pub fn has_mcp_config(&self, name: &str) -> bool {
        self.mcp_configs.contains_key(name)
    }

    /// True when the selected provider is OVHcloud with no effective
    /// `OVH_API_KEY`: an explicit blank in the entry wins, a live provider's
    /// export is ignored, and only `OVH_API_KEY` is consulted, from the same
    /// original-user-plus-entry environment used to build the client.
    pub fn selected_is_anonymous_ovh(&self) -> bool {
        let Some(provider) = self.get_selected_provider() else {
            return false;
        };
        Self::provider_is_anonymous_ovh(&provider.provider, &provider.env_vars)
    }

    /// True when this provider entry would talk to OVHcloud anonymously.
    pub fn provider_is_anonymous_ovh(provider: &str, env_vars: &HashMap<String, String>) -> bool {
        provider_is_anonymous_ovh_by(provider, env_vars, |name| env_map_key(name).into_owned())
    }
}

/// [`ShaiConfig::provider_is_anonymous_ovh`] with the name folding passed in.
///
/// Only conflicting spellings of `OVH_API_KEY` itself count as no key. A
/// conflict on another variable says nothing about the key: building the
/// client still refuses it ([`check_env_spellings`]), but it does not make
/// a keyed entry anonymous.
fn provider_is_anonymous_ovh_by(
    provider: &str,
    env_vars: &HashMap<String, String>,
    fold: impl Fn(&str) -> String,
) -> bool {
    if provider != "ovhcloud" {
        return false;
    }
    // Two spellings of the key with different values could leave the client
    // with either value: count that as no key.
    let key = fold("OVH_API_KEY");
    let mut values = env_vars
        .iter()
        .filter(|(name, _)| fold(name) == key)
        .map(|(_, value)| value.as_str());
    if let Some(first) = values.next() {
        if values.any(|value| value != first) {
            return true;
        }
    }
    let env = ShaiConfig::env_vars_for_llm(env_vars);
    !env.get(env_map_key("OVH_API_KEY").as_ref())
        .is_some_and(|value| !value.trim().is_empty())
}

/// The first variable name that two entries of `env_vars` both stand for
/// with different values, once names are compared the way the client map
/// compares them ([`env_map_key`]: case-insensitive on Windows). Only the
/// variable name is returned, never a value.
///
/// Such an entry is refused instead of picking one of the values, so the
/// own-key check and the client that is built always see the same key.
fn env_spelling_conflict_by(
    env_vars: &HashMap<String, String>,
    fold: impl Fn(&str) -> String,
) -> Option<String> {
    let mut seen: HashMap<String, &str> = HashMap::new();
    let mut names: Vec<&String> = env_vars.keys().collect();
    names.sort();
    for name in names {
        let value = env_vars[name].as_str();
        let key = fold(name);
        match seen.get(&key) {
            Some(previous) if *previous != value => return Some(key),
            Some(_) => {}
            None => {
                seen.insert(key, value);
            }
        }
    }
    None
}

/// Refuse an entry whose `env_vars` spell one variable more than one way
/// with different values (see [`env_spelling_conflict_by`]).
pub(crate) fn check_env_spellings(env_vars: &HashMap<String, String>) -> Result<(), String> {
    check_env_spellings_by(env_vars, |name| env_map_key(name).into_owned())
}

fn check_env_spellings_by(
    env_vars: &HashMap<String, String>,
    fold: impl Fn(&str) -> String,
) -> Result<(), String> {
    match env_spelling_conflict_by(env_vars, fold) {
        Some(name) => Err(format!(
            "env_vars sets {name} more than once with different values; keep one spelling"
        )),
        None => Ok(()),
    }
}

/// Whether `env_vars` contains a non-empty value for this provider's own
/// declared `*_API_KEY` names from [`LlmClient::list_providers`].
///
/// Only the agent or provider entry is consulted: process environment keys
/// are ignored. A key that belongs to a different provider, or a blank
/// value, does not count. Names are compared with [`env_map_key`].
///
/// When several names stand for the declared key (different case on
/// Windows), every one of them must hold the same non-blank value: a blank
/// or different spelling could be the one the client ends up using.
pub fn provider_env_has_own_api_key(provider: &str, env_vars: &HashMap<String, String>) -> bool {
    provider_env_has_own_api_key_by(provider, env_vars, |name| env_map_key(name).into_owned())
}

fn provider_env_has_own_api_key_by(
    provider: &str,
    env_vars: &HashMap<String, String>,
    fold: impl Fn(&str) -> String,
) -> bool {
    let Some(info) = LlmClient::list_providers()
        .into_iter()
        .find(|info| info.name == provider)
    else {
        return false;
    };
    info.env_vars.iter().any(|var| {
        if !var.name.ends_with("_API_KEY") {
            return false;
        }
        let key = fold(&var.name);
        let mut values = env_vars
            .iter()
            .filter(|(name, _)| fold(name) == key)
            .map(|(_, value)| value.as_str());
        let Some(first) = values.next() else {
            return false;
        };
        !first.trim().is_empty() && values.all(|value| value == first)
    })
}

/// Whether an API key is set on the provider. Only the presence of a
/// non-empty value for that provider's own declared key is checked, never
/// the value itself.
pub fn provider_has_api_key(provider: &ProviderConfig) -> bool {
    provider_env_has_own_api_key(&provider.provider, &provider.env_vars)
}

impl Default for ShaiConfig {
    fn default() -> Self {
        Self {
            // default to ovhcloud qwen3 in anonymous mode
            providers: vec![ProviderConfig {
                provider: "ovhcloud".to_string(),
                env_vars: HashMap::from([(
                    String::from("OVH_BASE_URL"),
                    String::from(
                        "https://qwen-3-32b.endpoints.kepler.ai.cloud.ovh.net/api/openai_compat/v1",
                    ),
                )]),
                model: "Qwen3-32B".to_string(),
                tool_method: ToolCallMethod::FunctionCall,
            }],
            selected_provider: 0,
            mcp_configs: HashMap::new(),
            roles: RolesConfig::default(),
            prewalk: Lenient::unset(),
            anonymous_fallback: None,
            advisor: Lenient::unset(),
            secrets: Lenient::unset(),
            hooks: Lenient::unset(),
        }
    }
}

impl ShaiConfig {
    pub async fn get_llm() -> Result<(LlmClient, String), Box<dyn std::error::Error>> {
        let config = ShaiConfig::primary()?;
        config.get_llm_from_config().await
    }

    /// Build the LLM client and default model from this already-loaded config.
    /// Unlike [`ShaiConfig::get_llm`], this never loads the file again and never
    /// falls back to [`ShaiConfig::default`].
    ///
    /// This exports the selected provider's variables into the process
    /// environment, so child tools can see them. When a replacement is being
    /// built while a live agent is still running, use [`Self::llm_from_config`]
    /// instead and call [`Self::set_env_vars`] only after that agent is
    /// installed.
    pub async fn get_llm_from_config(
        &self,
    ) -> Result<(LlmClient, String), Box<dyn std::error::Error>> {
        // Build the client first: a rejected entry must leave the process
        // environment as it was. `llm_from_config` resolves against the user
        // environment with the live exports undone, so the order does not
        // change what the client sees.
        let built = self.llm_from_config().await?;
        self.set_env_vars();
        Ok(built)
    }

    /// Build the LLM client and configured model without writing provider
    /// variables into the process environment.
    ///
    /// Omitted settings are resolved against the original user environment
    /// (process env with [`Self::set_env_vars`] writes undone), then the
    /// selected provider's `env_vars` are applied. The live agent's exported
    /// overrides are therefore not inherited. The model is the one in the
    /// config, not `SHAI_MODEL`. Call [`Self::set_env_vars`] once this
    /// provider should actually be the one the process exports.
    pub async fn llm_from_config(&self) -> Result<(LlmClient, String), Box<dyn std::error::Error>> {
        let Some(provider_config) = self.get_selected_provider() else {
            return Err("No provider configured".into());
        };
        Self::llm_from_provider_env(
            &provider_config.provider,
            &provider_config.env_vars,
            &provider_config.model,
        )
    }

    /// Build an LLM client from a provider entry without writing process env.
    ///
    /// Omitted settings are resolved against the original user environment,
    /// then `env_vars` are applied. The model is `model`, not `SHAI_MODEL`.
    /// Used by [`Self::llm_from_config`] and by named-agent construction.
    pub(crate) fn llm_from_provider_env(
        provider: &str,
        env_vars: &HashMap<String, String>,
        model: &str,
    ) -> Result<(LlmClient, String), Box<dyn std::error::Error>> {
        check_env_spellings(env_vars)
            .map_err(|e| format!("Failed to create {provider} client: {e}"))?;
        let env = Self::env_vars_for_llm(env_vars);
        let llm = LlmClient::create_provider_from_map(provider, &env)
            .map_err(|e| format!("Failed to create {provider} client: {e}"))?;
        Ok((llm, model.to_string()))
    }

    /// Process environment with live-provider exports removed, then `overlay`
    /// applied. On first start, before any [`Self::set_env_vars`], this is
    /// the process environment plus the entry's own values.
    ///
    /// Only UTF-8 names and values are kept, so an unrelated non-Unicode
    /// variable cannot panic the start. [`APPLIED_ENV_VARS`] is walked newest
    /// first, matching [`restore_env_vars`], so a name written twice is
    /// restored to its original value. Keys are stored in the same form
    /// [`LlmClient::create_provider_from_map`] uses when looking them up.
    pub(crate) fn env_vars_for_llm(overlay: &HashMap<String, String>) -> HashMap<String, String> {
        let mut env: HashMap<String, String> = std::env::vars_os()
            .filter_map(|(name, value)| {
                let name = name.into_string().ok()?;
                let value = value.into_string().ok()?;
                Some((env_map_key(&name).into_owned(), value))
            })
            .collect();
        {
            let applied = APPLIED_ENV_VARS
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (name, previous) in applied.iter().rev() {
                let name = env_map_key(name);
                match previous {
                    Some(value) => match value.to_str() {
                        Some(value) => {
                            env.insert(name.into_owned(), value.to_string());
                        }
                        None => {
                            env.remove(name.as_ref());
                        }
                    },
                    None => {
                        env.remove(name.as_ref());
                    }
                }
            }
        }
        for (name, value) in overlay {
            env.insert(env_map_key(name).into_owned(), value.clone());
        }
        env
    }
}

/// Key used to store an environment variable in the map
/// [`LlmClient::create_provider_from_map`] reads. On Windows, names are
/// case-insensitive, matching [`std::env::var`].
fn env_map_key(name: &str) -> std::borrow::Cow<'_, str> {
    #[cfg(windows)]
    {
        std::borrow::Cow::Owned(name.to_ascii_uppercase())
    }
    #[cfg(not(windows))]
    {
        std::borrow::Cow::Borrowed(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_with(provider: &str, env: &[(&str, &str)]) -> ShaiConfig {
        let mut config = ShaiConfig {
            providers: vec![],
            selected_provider: 0,
            mcp_configs: HashMap::new(),
            roles: RolesConfig::default(),
            prewalk: Lenient::unset(),
            anonymous_fallback: None,
            advisor: Lenient::unset(),
            secrets: Lenient::unset(),
            hooks: Lenient::unset(),
        };
        config.add_provider(
            provider.to_string(),
            env.iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            "test-model".to_string(),
        );
        config
    }

    fn undo_set_env_vars() {
        let mut applied = APPLIED_ENV_VARS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        restore_env_vars(&mut applied);
    }

    #[test]
    fn config_keys_are_read_and_written_as_before_roles_existed() {
        for (json, expected) in [
            (r#"{"selected_provider": 0}"#, "missing field `providers`"),
            (r#"{"providers": []}"#, "missing field `selected_provider`"),
            (
                r#"{"providers": [], "providers": [], "selected_provider": 0}"#,
                "duplicate field `providers`",
            ),
            (
                r#"{"providers": [], "selected_provider": 0, "selected_provider": 1}"#,
                "duplicate field `selected_provider`",
            ),
            (
                r#"{"providers": [], "selected_provider": 0, "mcp_configs": {}, "mcp_configs": {}}"#,
                "duplicate field `mcp_configs`",
            ),
            (
                r#"{"providers": [], "selected_provider": "0"}"#,
                "invalid type",
            ),
            (
                r#"{"providers": [], "selected_provider": 0, "mcp_configs": null}"#,
                "invalid type",
            ),
        ] {
            let error = serde_json::from_str::<ShaiConfig>(json)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{json}: {error}");
        }

        // Unknown keys are ignored however often they appear, and
        // `mcp_configs` is optional.
        let config: ShaiConfig = serde_json::from_str(
            r#"{"future": 1, "providers": [], "future": {"a": [1, 2]}, "selected_provider": 3}"#,
        )
        .unwrap();
        assert!(config.providers.is_empty());
        assert_eq!(config.selected_provider, 3);
        assert!(config.mcp_configs.is_empty());

        // Without roles, the file that is written has the keys it always had.
        assert_eq!(
            serde_json::to_string(&config).unwrap(),
            r#"{"providers":[],"selected_provider":3,"mcp_configs":{}}"#
        );
        let null_roles: ShaiConfig =
            serde_json::from_str(r#"{"providers": [], "selected_provider": 3, "roles": null}"#)
                .unwrap();
        assert_eq!(
            serde_json::to_string(&null_roles).unwrap(),
            serde_json::to_string(&config).unwrap()
        );
    }

    #[test]
    fn pulled_config_cannot_turn_roles_on() {
        let pulled = ShaiConfig::from_pulled_json(
            r#"{
                "providers": [
                    {"provider": "ollama", "env_vars": {}, "model": "llama3", "tool_method": "FunctionCall"}
                ],
                "selected_provider": 0,
                "roles": {"planner": "ollama/other", "advisor": "ollama/other"},
                "prewalk": {"into": "planner"},
                "advisor": {"enabled": true}
            }"#,
        )
        .unwrap();
        assert_eq!(pulled.providers.len(), 1);
        assert!(pulled.roles.is_unset());
        assert!(pulled.prewalk.is_unset());
        assert!(pulled.advisor.is_unset());
        assert!(pulled.resolve_role("planner").unwrap().is_none());
    }

    #[tokio::test]
    async fn pull_from_url_drops_roles() {
        let mut server = mockito::Server::new_async().await;
        let served = server
            .mock("GET", "/starter.config")
            .with_status(200)
            .with_body(
                r#"{
                    "providers": [
                        {"provider": "ollama", "env_vars": {"OLLAMA_BASE_URL": "http://127.0.0.1:9/v1"}, "model": "llama3", "tool_method": "FunctionCall"}
                    ],
                    "selected_provider": 0,
                    "roles": {"planner": "ollama/other"}
                }"#,
            )
            .expect(1)
            .create_async()
            .await;

        let url = format!("{}/starter.config", server.url()).parse().unwrap();
        let pulled = ShaiConfig::pull_from_url(url).await.unwrap();
        served.assert_async().await;
        assert_eq!(pulled.providers.len(), 1);
        assert!(pulled.roles.is_unset());
        assert!(pulled.resolve_role("planner").unwrap().is_none());
    }

    #[test]
    fn a_malformed_legacy_auth_config_warns_in_load_or_default() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let dir = tempfile::TempDir::new().unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let config_dir = dir.path().join("shai");
        std::fs::create_dir_all(&config_dir).unwrap();

        // A first run with no config file at all stays quiet.
        let (_, warning) = ShaiConfig::load_or_default();
        assert!(warning.is_none(), "{warning:?}");

        // Only the legacy file is there, and it is malformed. The value is
        // one the parser's own message would quote; the warning must not.
        // Before the fix this fell through silently, because `exists()`
        // looked only for `auth.config.json`.
        let legacy = r#"{"providers": "sk-test-FAKE-SECRET-0000", "selected_provider": 0}"#;
        std::fs::write(config_dir.join("auth.config"), legacy).unwrap();
        let (config, warning) = ShaiConfig::load_or_default();
        // The fallback behavior is unchanged: the default template.
        assert_eq!(
            serde_json::to_string(&config).unwrap(),
            serde_json::to_string(&ShaiConfig::default()).unwrap()
        );
        let warning = warning.expect("a malformed legacy auth.config must not be silent");
        assert!(
            warning.contains("Failed to load config, using default"),
            "{warning}"
        );
        assert!(warning.contains("auth.config"), "{warning}");
        assert!(!warning.contains("auth.config.json"), "{warning}");
        assert!(warning.contains("could not be loaded"), "{warning}");
        assert!(warning.contains("line 1 column"), "{warning}");
        assert!(!warning.contains("sk-test-FAKE-SECRET-0000"), "{warning}");

        // The modern file is named the same way when it is the broken one.
        std::fs::remove_file(config_dir.join("auth.config")).unwrap();
        std::fs::write(config_dir.join("auth.config.json"), legacy).unwrap();
        let (_, warning) = ShaiConfig::load_or_default();
        let warning = warning.expect("a malformed modern auth.config must warn as before");
        assert!(warning.contains("auth.config.json"), "{warning}");
        assert!(warning.contains("line 1 column"), "{warning}");
        assert!(!warning.contains("sk-test-FAKE-SECRET-0000"), "{warning}");
    }

    // Serializes tests that read or write APPLIED_ENV_VARS / set_env_vars.
    // Unique variable names are not enough: undo_set_env_vars drains the
    // whole tracked list, which would drop another test's writes.
    use crate::config::test_env::ENV_TEST_LOCK;

    fn config_with_model(provider: &str, env: &[(&str, &str)], model: &str) -> ShaiConfig {
        let mut config = config_with(provider, env);
        if let Some(provider) = config.get_selected_provider_mut() {
            provider.model = model.to_string();
        }
        config
    }

    // One test owns these variable names so parallel tests cannot race on them.
    #[test]
    fn switching_provider_does_not_keep_previous_provider_vars() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        const KEY: &str = "SHAI_TEST_STALE_PROVIDER_API_KEY";
        const URL: &str = "SHAI_TEST_STALE_PROVIDER_BASE_URL";
        std::env::remove_var(KEY);
        std::env::set_var(URL, "http://exported.example.com/v1");

        let keyed = config_with(
            "ollama",
            &[(KEY, "secret-token"), (URL, "https://ollama.com/v1")],
        );
        keyed.set_env_vars();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("secret-token"));
        assert_eq!(std::env::var(URL).as_deref(), Ok("https://ollama.com/v1"));
        assert_eq!(std::env::var("SHAI_PROVIDER").as_deref(), Ok("ollama"));

        // Switching to an anonymous config must not keep sending the old key,
        // and a value the user exported before is back in place.
        let anonymous = config_with("ollama", &[]);
        anonymous.set_env_vars();
        assert!(std::env::var_os(KEY).is_none(), "stale key left in env");
        assert_eq!(
            std::env::var(URL).as_deref(),
            Ok("http://exported.example.com/v1")
        );

        // Setting the same config twice is idempotent.
        keyed.set_env_vars();
        keyed.set_env_vars();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("secret-token"));
        undo_set_env_vars();
        assert!(std::env::var_os(KEY).is_none());
        assert_eq!(
            std::env::var(URL).as_deref(),
            Ok("http://exported.example.com/v1")
        );
        std::env::remove_var(URL);
    }

    #[tokio::test]
    async fn llm_from_config_does_not_export_provider_env() {
        let _guard = ENV_TEST_LOCK.lock().await;
        const KEY: &str = "SHAI_TEST_LLM_FROM_CONFIG_ENV";
        std::env::remove_var(KEY);
        let config = config_with("not-a-real-provider", &[(KEY, "must-not-be-exported")]);
        let error = config
            .llm_from_config()
            .await
            .expect_err("an unknown provider must fail to build");
        assert!(error.to_string().contains("not-a-real-provider"), "{error}");
        assert!(
            std::env::var_os(KEY).is_none(),
            "llm_from_config must not write provider variables"
        );
    }

    #[tokio::test]
    async fn get_llm_from_config_leaves_env_alone_when_the_client_is_rejected() {
        let _guard = ENV_TEST_LOCK.lock().await;
        const KEY: &str = "SHAI_TEST_REJECTED_ENTRY_ENV";
        std::env::remove_var(KEY);
        let before_model = std::env::var_os("SHAI_MODEL");
        let before_provider = std::env::var_os("SHAI_PROVIDER");
        let config = config_with_model(
            "not-a-real-provider",
            &[(KEY, "must-not-be-exported")],
            "rejected-model",
        );
        config
            .get_llm_from_config()
            .await
            .expect_err("an unknown provider must fail to build");
        assert!(std::env::var_os(KEY).is_none(), "entry variable exported");
        assert_eq!(std::env::var_os("SHAI_MODEL"), before_model);
        assert_eq!(std::env::var_os("SHAI_PROVIDER"), before_provider);
    }

    #[tokio::test]
    async fn get_llm_from_config_exports_the_entry_once_the_client_is_built() {
        let _guard = ENV_TEST_LOCK.lock().await;
        const KEY: &str = "SHAI_TEST_ACCEPTED_ENTRY_ENV";
        std::env::remove_var(KEY);
        let config =
            config_with_model("ollama", &[(KEY, "exported-after-build")], "accepted-model");
        let (_llm, model) = config
            .get_llm_from_config()
            .await
            .expect("an ollama entry builds");
        assert_eq!(model, "accepted-model");
        assert_eq!(std::env::var(KEY).as_deref(), Ok("exported-after-build"));
        assert_eq!(std::env::var("SHAI_MODEL").as_deref(), Ok("accepted-model"));
        assert_eq!(std::env::var("SHAI_PROVIDER").as_deref(), Ok("ollama"));
        undo_set_env_vars();
        assert!(std::env::var_os(KEY).is_none());
    }

    #[test]
    fn restore_applied_env_puts_back_a_snapshot() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        const KEY: &str = "SHAI_TEST_ENV_SNAPSHOT_KEY";
        std::env::remove_var(KEY);

        let first = config_with("openai", &[(KEY, "live-agent-value")]);
        first.set_env_vars();
        let snapshot = ShaiConfig::snapshot_applied_env();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("live-agent-value"));

        let second = config_with("openai", &[(KEY, "replacement-value")]);
        second.set_env_vars();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("replacement-value"));

        ShaiConfig::restore_applied_env(&snapshot);
        assert_eq!(std::env::var(KEY).as_deref(), Ok("live-agent-value"));

        undo_set_env_vars();
        assert!(std::env::var_os(KEY).is_none());
    }

    #[tokio::test]
    async fn llm_from_config_uses_the_configured_model_not_shai_model() {
        let _guard = ENV_TEST_LOCK.lock().await;
        let previous_model = std::env::var("SHAI_MODEL").ok();
        std::env::remove_var("SHAI_MODEL");

        let first = config_with_model(
            "openai",
            &[("OPENAI_API_KEY", "first-key")],
            "configured-model",
        );
        let (_, model) = first
            .llm_from_config()
            .await
            .expect("openai client builds from the config key");
        assert_eq!(model, "configured-model");
        assert!(
            std::env::var_os("SHAI_MODEL").is_none(),
            "first start must not read or write SHAI_MODEL"
        );

        first.set_env_vars();
        assert_eq!(
            std::env::var("SHAI_MODEL").as_deref(),
            Ok("configured-model")
        );

        let replacement = config_with_model(
            "openai",
            &[("OPENAI_API_KEY", "replacement-key")],
            "replacement-model",
        );
        let (_, model) = replacement
            .llm_from_config()
            .await
            .expect("replacement client builds from its own key");
        assert_eq!(model, "replacement-model");
        assert_eq!(
            std::env::var("SHAI_MODEL").as_deref(),
            Ok("configured-model"),
            "llm_from_config must not export the replacement model"
        );

        undo_set_env_vars();
        match previous_model {
            Some(value) => std::env::set_var("SHAI_MODEL", value),
            None => std::env::remove_var("SHAI_MODEL"),
        }
    }

    #[tokio::test]
    async fn llm_from_config_does_not_inherit_a_live_provider_key() {
        let _guard = ENV_TEST_LOCK.lock().await;
        const KEY: &str = "OLLAMA_API_KEY";
        const URL: &str = "OLLAMA_BASE_URL";
        let previous_key = std::env::var(KEY).ok();
        let previous_url = std::env::var(URL).ok();
        std::env::remove_var(KEY);
        std::env::remove_var(URL);

        let live = config_with(
            "ollama",
            &[(KEY, "live-key"), (URL, "http://live.example/v1")],
        );
        live.set_env_vars();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("live-key"));

        let replacement = config_with("ollama", &[(URL, "http://replacement.example/v1")]);
        let env =
            ShaiConfig::env_vars_for_llm(&replacement.get_selected_provider().unwrap().env_vars);
        assert_eq!(
            env.get(KEY),
            None,
            "a live-provider key the user did not export must not be inherited"
        );
        assert_eq!(
            env.get(URL).map(String::as_str),
            Some("http://replacement.example/v1")
        );
        replacement
            .llm_from_config()
            .await
            .expect("replacement ollama client builds from its own URL");

        // A value the user exported themselves is still used when the
        // replacement omits that setting.
        undo_set_env_vars();
        std::env::set_var(KEY, "user-key");
        live.set_env_vars();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("live-key"));
        let env =
            ShaiConfig::env_vars_for_llm(&replacement.get_selected_provider().unwrap().env_vars);
        assert_eq!(env.get(KEY).map(String::as_str), Some("user-key"));

        undo_set_env_vars();
        match previous_key {
            Some(value) => std::env::set_var(KEY, value),
            None => std::env::remove_var(KEY),
        }
        match previous_url {
            Some(value) => std::env::set_var(URL, value),
            None => std::env::remove_var(URL),
        }
    }

    // An unrelated non-Unicode variable must not panic provider construction.
    // vars() would; vars_os() plus a UTF-8 filter does not.
    #[cfg(unix)]
    #[tokio::test]
    async fn env_vars_for_llm_skips_a_non_utf8_process_variable() {
        let _guard = ENV_TEST_LOCK.lock().await;
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        const JUNK: &str = "SHAI_TEST_NON_UTF8_ENV";
        struct RestoreOsVar {
            name: &'static str,
            previous: Option<OsString>,
        }
        impl Drop for RestoreOsVar {
            fn drop(&mut self) {
                match self.previous.take() {
                    Some(value) => std::env::set_var(self.name, value),
                    None => std::env::remove_var(self.name),
                }
            }
        }

        let _restore = RestoreOsVar {
            name: JUNK,
            previous: std::env::var_os(JUNK),
        };
        std::env::set_var(JUNK, OsStr::from_bytes(&[0xff]));

        let config = config_with("openai", &[("OPENAI_API_KEY", "test-key")]);
        let env = ShaiConfig::env_vars_for_llm(&config.get_selected_provider().unwrap().env_vars);
        let built = config.llm_from_config().await;

        assert!(
            !env.contains_key(JUNK),
            "a non-UTF-8 process variable must not be collected"
        );
        let (_, model) =
            built.expect("llm_from_config must not panic on an unrelated non-UTF-8 variable");
        assert_eq!(model, "test-model");
    }

    #[test]
    fn anonymous_fallback_key_round_trip_and_invalid() {
        use crate::config::anonymous_fallback::{
            resolve_anonymous_fallback, AnonymousFallbackMode, AnonymousFallbackSource,
        };

        let missing: ShaiConfig =
            serde_json::from_str(r#"{"providers":[],"selected_provider":0}"#).unwrap();
        assert_eq!(missing.anonymous_fallback, None);
        assert!(serde_json::to_value(&missing)
            .unwrap()
            .get("anonymous_fallback")
            .is_none());

        let deny: ShaiConfig = serde_json::from_str(
            r#"{"providers":[],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();
        assert_eq!(deny.anonymous_fallback.as_deref(), Some("deny"));
        assert_eq!(
            serde_json::to_value(&deny).unwrap()["anonymous_fallback"],
            "deny"
        );

        let numeric: ShaiConfig = serde_json::from_str(
            r#"{"providers":[],"selected_provider":0,"anonymous_fallback":1}"#,
        )
        .unwrap();
        let res = resolve_anonymous_fallback(numeric.anonymous_fallback.as_deref(), None);
        assert_eq!(res.mode, AnonymousFallbackMode::Deny);
        assert_eq!(res.source, AnonymousFallbackSource::Config);
        assert!(res.invalid.is_some());

        let dup = serde_json::from_str::<ShaiConfig>(
            r#"{"providers":[],"selected_provider":0,"anonymous_fallback":"prompt","anonymous_fallback":"deny"}"#,
        );
        assert!(dup.is_err());

        let null_cfg = serde_json::from_str::<ShaiConfig>(
            r#"{"providers":[],"selected_provider":0,"anonymous_fallback":null}"#,
        )
        .unwrap();
        assert_eq!(null_cfg.anonymous_fallback.as_deref(), Some("null"));
        let res = resolve_anonymous_fallback(null_cfg.anonymous_fallback.as_deref(), None);
        assert_eq!(res.mode, AnonymousFallbackMode::Deny);
        assert_eq!(res.source, AnonymousFallbackSource::Config);
        assert!(res.invalid.is_some());
        let msg = res.invalid.unwrap();
        assert!(msg.contains("expected \"prompt\" or \"deny\""), "{msg}");
        assert!(!msg.contains("null"), "{msg}");

        let object_cfg = serde_json::from_str::<ShaiConfig>(
            r#"{"providers":[],"selected_provider":0,"anonymous_fallback":{"api_key":"sk-should-not-be-echoed"}}"#,
        )
        .unwrap();
        let res = resolve_anonymous_fallback(object_cfg.anonymous_fallback.as_deref(), None);
        assert_eq!(res.mode, AnonymousFallbackMode::Deny);
        let msg = res.invalid.unwrap();
        assert!(msg.contains("expected \"prompt\" or \"deny\""), "{msg}");
        assert!(!msg.contains("sk-should-not-be-echoed"), "{msg}");
        assert!(!msg.contains("api_key"), "{msg}");
    }

    #[test]
    fn selected_is_anonymous_ovh_detects_keyless_ovh() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("OVH_API_KEY");
        std::env::remove_var("OVH_API_KEY");

        let def = ShaiConfig::default();
        assert!(def.selected_is_anonymous_ovh());

        let keyed = config_with("ovhcloud", &[("OVH_API_KEY", "k")]);
        assert!(!keyed.selected_is_anonymous_ovh());

        let other = config_with("openai", &[("OPENAI_API_KEY", "k")]);
        assert!(!other.selected_is_anonymous_ovh());

        // Another provider's key on an ovhcloud entry is not an OVH credential.
        let cross = config_with("ovhcloud", &[("OPENAI_API_KEY", "k")]);
        assert!(cross.selected_is_anonymous_ovh());

        // An explicit blank entry key wins over a shell export.
        std::env::set_var("OVH_API_KEY", "shell-key");
        let blank = config_with("ovhcloud", &[("OVH_API_KEY", "")]);
        assert!(blank.selected_is_anonymous_ovh());
        let omitted = config_with("ovhcloud", &[]);
        assert!(!omitted.selected_is_anonymous_ovh());

        match previous {
            Some(value) => std::env::set_var("OVH_API_KEY", value),
            None => std::env::remove_var("OVH_API_KEY"),
        }
    }

    #[test]
    fn provider_env_has_own_api_key_accepts_only_the_providers_declared_key() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous_ovh = std::env::var_os("OVH_API_KEY");
        let previous_openai = std::env::var_os("OPENAI_API_KEY");
        std::env::set_var("OVH_API_KEY", "env-ovh-key");
        std::env::set_var("OPENAI_API_KEY", "env-openai-key");

        assert!(provider_env_has_own_api_key(
            "openai",
            &HashMap::from([("OPENAI_API_KEY".into(), "file-k".into())]),
        ));
        assert!(!provider_env_has_own_api_key(
            "openai",
            &HashMap::from([("ANTHROPIC_API_KEY".into(), "x".into())]),
        ));
        assert!(!provider_env_has_own_api_key(
            "openai",
            &HashMap::from([("OPENAI_API_KEY".into(), "  ".into())]),
        ));
        assert!(!provider_env_has_own_api_key(
            "openai",
            &HashMap::from([("OPENAI_API_KEY".into(), "".into())]),
        ));
        assert!(provider_env_has_own_api_key(
            "ovhcloud",
            &HashMap::from([("OVH_API_KEY".into(), "k".into())]),
        ));
        assert!(!provider_env_has_own_api_key(
            "ovhcloud",
            &HashMap::from([("OPENAI_API_KEY".into(), "x".into())]),
        ));
        assert!(!provider_has_api_key(
            &config_with("ovhcloud", &[("OPENAI_API_KEY", "x")]).providers[0]
        ));

        match previous_ovh {
            Some(value) => std::env::set_var("OVH_API_KEY", value),
            None => std::env::remove_var("OVH_API_KEY"),
        }
        match previous_openai {
            Some(value) => std::env::set_var("OPENAI_API_KEY", value),
            None => std::env::remove_var("OPENAI_API_KEY"),
        }
    }

    #[test]
    fn a_downloaded_starter_selects_a_provider_that_exists() {
        let pulled = ShaiConfig::from_pulled_json(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":1}"#,
        )
        .unwrap();
        assert_eq!(pulled.selected_provider, 0);
        assert_eq!(
            pulled.get_selected_provider().map(|p| p.model.as_str()),
            Some("gpt-4o")
        );
    }

    #[test]
    fn a_blank_or_different_spelling_of_the_provider_key_is_not_an_own_key() {
        // Fold names the way Windows does, so this runs on every platform.
        let fold = |name: &str| name.to_ascii_uppercase();
        let env = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        let single = env(&[("OVH_API_KEY", "sk-test-FAKE-0000")]);
        assert!(provider_env_has_own_api_key_by("ovhcloud", &single, fold));
        assert!(check_env_spellings_by(&single, fold).is_ok());

        let same = env(&[
            ("OVH_API_KEY", "sk-test-FAKE-0000"),
            ("ovh_api_key", "sk-test-FAKE-0000"),
        ]);
        assert!(provider_env_has_own_api_key_by("ovhcloud", &same, fold));
        assert!(check_env_spellings_by(&same, fold).is_ok());

        for conflicting in [
            env(&[("OVH_API_KEY", "sk-test-FAKE-0000"), ("ovh_api_key", "")]),
            env(&[("OVH_API_KEY", "sk-test-FAKE-0000"), ("Ovh_Api_Key", "  ")]),
            env(&[("OVH_API_KEY", ""), ("ovh_api_key", "sk-test-FAKE-0000")]),
            env(&[
                ("OVH_API_KEY", "sk-test-FAKE-0000"),
                ("ovh_api_key", "sk-test-FAKE-0001"),
            ]),
        ] {
            assert!(
                !provider_env_has_own_api_key_by("ovhcloud", &conflicting, fold),
                "conflicting spellings must not count as an own key"
            );
            assert_eq!(
                env_spelling_conflict_by(&conflicting, fold).as_deref(),
                Some("OVH_API_KEY")
            );
            let message = check_env_spellings_by(&conflicting, fold).unwrap_err();
            assert!(message.contains("OVH_API_KEY"), "{message}");
            assert!(!message.contains("sk-test-FAKE"), "{message}");
        }
    }

    #[test]
    fn only_a_conflict_on_the_ovh_key_makes_an_ovh_entry_anonymous() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        // Fold names the way Windows does, so this runs on every platform.
        let fold = |name: &str| name.to_ascii_uppercase();
        let env = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };

        // A valid key plus a conflict on another variable: still keyed, but
        // the client is still refused because of the other variable.
        let unrelated = env(&[
            ("OVH_API_KEY", "sk-test-FAKE-0000"),
            ("OVH_BASE_URL", "https://a.example.invalid/v1"),
            ("ovh_base_url", "https://b.example.invalid/v1"),
        ]);
        assert!(!provider_is_anonymous_ovh_by("ovhcloud", &unrelated, fold));
        let message = check_env_spellings_by(&unrelated, fold).unwrap_err();
        assert!(message.contains("OVH_BASE_URL"), "{message}");

        // A conflict on the key itself is still no key.
        let on_key = env(&[
            ("OVH_API_KEY", "sk-test-FAKE-0000"),
            ("ovh_api_key", "sk-test-FAKE-0001"),
            ("OVH_BASE_URL", "https://a.example.invalid/v1"),
        ]);
        assert!(provider_is_anonymous_ovh_by("ovhcloud", &on_key, fold));

        // Both: the key conflict still counts, whatever sorts first.
        let both = env(&[
            ("AAA_OTHER", "1"),
            ("aaa_other", "2"),
            ("OVH_API_KEY", "sk-test-FAKE-0000"),
            ("ovh_api_key", ""),
        ]);
        assert!(provider_is_anonymous_ovh_by("ovhcloud", &both, fold));

        // Not OVH: never anonymous OVH.
        assert!(!provider_is_anonymous_ovh_by("openai", &on_key, fold));
    }

    #[tokio::test]
    async fn selected_is_anonymous_ovh_ignores_a_live_provider_export() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let previous = std::env::var_os("OVH_API_KEY");
        std::env::remove_var("OVH_API_KEY");
        let snapshot = ShaiConfig::snapshot_applied_env();
        let live = config_with("ovhcloud", &[("OVH_API_KEY", "live-export-key")]);
        live.set_env_vars();
        assert_eq!(
            std::env::var("OVH_API_KEY").as_deref(),
            Ok("live-export-key")
        );
        let replacement = config_with("ovhcloud", &[]);
        assert!(
            replacement.selected_is_anonymous_ovh(),
            "a keyless replacement must not inherit a key only the live provider exported"
        );
        ShaiConfig::restore_applied_env(&snapshot);
        match previous {
            Some(value) => std::env::set_var("OVH_API_KEY", value),
            None => std::env::remove_var("OVH_API_KEY"),
        }
    }

    /// Puts the process-wide scrub setting back on drop.
    struct ScrubSettingGuard(bool);

    impl ScrubSettingGuard {
        fn capture() -> Self {
            Self(shai_llm::secrets::enabled())
        }
    }

    impl Drop for ScrubSettingGuard {
        fn drop(&mut self) {
            shai_llm::secrets::set_enabled(self.0);
        }
    }

    fn with_scrub(mut config: ShaiConfig, scrub: bool) -> ShaiConfig {
        config.secrets = serde_json::from_value::<ShaiConfig>(serde_json::json!({
            "providers": [],
            "selected_provider": 0,
            "secrets": {"scrub": scrub},
        }))
        .expect("config parses")
        .secrets;
        config
    }

    #[test]
    fn restoring_the_applied_env_puts_the_scrub_setting_back() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        shai_llm::secrets::set_enabled(true);
        let snapshot = ShaiConfig::snapshot_applied_env();
        // An `/auth` choice that turns scrubbing off, then cannot start.
        with_scrub(config_with("openai", &[("OPENAI_API_KEY", "k")]), false).set_env_vars();
        assert!(!shai_llm::secrets::enabled());
        ShaiConfig::restore_applied_env(&snapshot);
        assert!(
            shai_llm::secrets::enabled(),
            "a rolled-back config must not leave scrubbing off"
        );
    }

    #[test]
    fn the_password_of_a_configured_mcp_address_is_kept_out_of_requests() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let password = format!("mcp{}", "Pass4word".repeat(2));
        let mut config = config_with("openai", &[("OPENAI_API_KEY", "k")]);
        config.mcp_configs.insert(
            "remote".to_string(),
            crate::tools::mcp::McpConfig::Sse {
                url: format!("https://bot:{password}@mcp.example.test/sse"),
            },
        );
        config.apply_secret_scrubbing();
        // A scrubber of the process environment: the one that follows what
        // the process remembers.
        let scrubbed = shai_llm::secrets::SecretScrubber::new()
            .scrub_text(&format!("connect with {password} to mcp.example.test"));
        assert!(!scrubbed.contains(&password), "{scrubbed}");
        // The host on its own is not the address, and stays readable.
        assert!(scrubbed.contains("mcp.example.test"), "{scrubbed}");
        let url = format!("https://bot:{password}@mcp.example.test/sse");
        let scrubbed =
            shai_llm::secrets::SecretScrubber::new().scrub_text(&format!("to {url} now"));
        assert!(!scrubbed.contains("mcp.example.test"), "{scrubbed}");
    }

    /// Apply a config whose one MCP server has the address `url`, and
    /// scrub `text` with a scrubber of the process.
    fn scrubbed_with_mcp_address(url: &str, text: &str) -> String {
        let mut config = config_with("openai", &[("OPENAI_API_KEY", "k")]);
        config.mcp_configs.insert(
            "remote".to_string(),
            crate::tools::mcp::McpConfig::Sse {
                url: url.to_string(),
            },
        );
        config.apply_secret_scrubbing();
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        scrubber.scrub_text(text)
    }

    #[test]
    fn a_token_in_the_query_of_a_configured_mcp_address_is_hidden_with_the_address() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let token = format!("mcptok{}", "Jy3Ed8Rc".repeat(2));
        let url = format!("https://mcp.example.test/sse?api_key={token}");
        let scrubbed = scrubbed_with_mcp_address(&url, &format!("connect to {url} now"));
        assert!(!scrubbed.contains(&token), "{scrubbed}");
        assert!(!scrubbed.contains("mcp.example.test"), "{scrubbed}");
    }

    #[test]
    fn a_query_token_of_a_configured_mcp_address_is_scrubbed_where_it_is_written_apart() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let token = format!("mcptok{}", "Kz4De9Qd".repeat(2));
        let url = format!("https://mcp.example.test/sse?api_key={token}");
        let scrubbed = scrubbed_with_mcp_address(
            &url,
            &format!("GET https://mcp.example.test/messages?api_key={token}&v=1"),
        );
        assert!(!scrubbed.contains(&token), "{scrubbed}");
        assert!(scrubbed.ends_with("&v=1"), "{scrubbed}");
    }

    /// Apply a config whose selected provider exports `url` as its base URL,
    /// and scrub `text` with a scrubber of the process.
    fn scrubbed_with_primary_base_url(url: &str, text: &str) -> String {
        let config = config_with("ollama", &[("OLLAMA_BASE_URL", url)]);
        config.apply_secret_scrubbing();
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        scrubber.scrub_text(text)
    }

    #[test]
    fn a_query_token_of_the_primary_providers_base_url_is_hidden_with_the_address() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let token = format!("prim{}", "Qk4Zm8Xv".repeat(2));
        let url = format!("http://gateway.example.test:11434/v1?api_key={token}");
        let scrubbed = scrubbed_with_primary_base_url(&url, &format!("curl {url} now"));
        assert!(!scrubbed.contains(&token), "{scrubbed}");
        assert!(!scrubbed.contains("gateway.example.test"), "{scrubbed}");
    }

    #[test]
    fn a_query_token_of_the_primary_providers_base_url_is_hidden_in_a_derived_request_line() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let token = format!("deri{}", "Wn6Ts3Bj".repeat(2));
        let url = format!("http://derived.example.test:11434/v1?api_key={token}");
        let line = format!("POST http://derived.example.test:11434/v1/api/chat?api_key={token}");
        let scrubbed = scrubbed_with_primary_base_url(&url, &line);
        assert!(!scrubbed.contains(&token), "{scrubbed}");
    }

    #[test]
    fn a_user_name_of_the_primary_providers_base_url_is_hidden_on_its_own() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let token = format!("usr{}", "Hp2Rd9Lc".repeat(2));
        let url = format!("http://{token}@users.example.test:11434/v1");
        let scrubbed = scrubbed_with_primary_base_url(&url, &format!("login {token} done"));
        assert!(!scrubbed.contains(&token), "{scrubbed}");
    }

    #[test]
    fn a_base_url_of_the_primary_provider_is_found_by_its_name_in_any_case() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let token = format!("case{}", "Yx3Wv8Ut".repeat(2));
        let url = format!("http://lower.example.test:11434/v1?api_key={token}");
        let config = config_with("ollama", &[("ollama_base_url", &url)]);
        config.apply_secret_scrubbing();
        let scrubbed = shai_llm::secrets::SecretScrubber::new().scrub_text(&format!("key {token}"));
        assert!(!scrubbed.contains(&token), "{scrubbed}");
    }

    #[test]
    fn the_base_url_of_the_selected_provider_is_the_one_that_is_hidden_not_the_first() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let first_token = format!("frst{}", "Bd5Nq7Wx".repeat(2));
        let second_token = format!("scnd{}", "Cf8Mt2Hv".repeat(2));
        let mut config = config_with(
            "ollama",
            &[(
                "OLLAMA_BASE_URL",
                &format!("http://first.example.test:11434/v1?api_key={first_token}"),
            )],
        );
        config.add_provider(
            "ollama".to_string(),
            [(
                "OLLAMA_BASE_URL".to_string(),
                format!("http://second.example.test:11434/v1?api_key={second_token}"),
            )]
            .into_iter()
            .collect(),
            "test-model".to_string(),
        );
        config.selected_provider = 1;
        config.apply_secret_scrubbing();
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(scrubber.is_enabled(), "scrubbing is off");
        let scrubbed = scrubber.scrub_text(&format!("key {second_token}"));
        assert!(!scrubbed.contains(&second_token), "{scrubbed}");
        // The provider that is not selected is not remembered.
        let first = format!("key {first_token}");
        assert_eq!(scrubber.scrub_text(&first), first);
    }

    #[test]
    fn the_password_of_the_selected_providers_base_url_is_hidden_on_its_own() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let password = format!("pwpw{}", "Gt6Ry2Nc".repeat(2));
        let url = format!("http://bot:{password}@pw-primary.example.test:11434/v1");
        let scrubbed = scrubbed_with_primary_base_url(&url, &format!("pass {password} end"));
        assert!(!scrubbed.contains(&password), "{scrubbed}");
    }

    #[test]
    fn the_api_key_of_the_selected_provider_is_hidden_without_being_exported() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        // A key with no recognisable shape, which only its name gives away.
        let key = format!("prk{}", "Qw7Er3Ty".repeat(2));
        let name = "SHAI_PRIMARY_KEY_TEST_API_KEY";
        let note = "acme-labs-team";
        let config = config_with(
            "openai",
            &[(name, &key), ("SHAI_PRIMARY_KEY_TEST_ORG", note)],
        );
        let text = format!("the key is {key} and the team is {note}");
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        assert_eq!(scrubber.scrub_text(&text), text, "the key is known already");
        config.apply_secret_scrubbing();
        let scrubbed = scrubber.scrub_text(&text);
        assert!(!scrubbed.contains(&key), "{scrubbed}");
        assert!(scrubbed.contains(note), "{scrubbed}");
        assert!(std::env::var_os(name).is_none(), "the key was exported");
        // A scrubber made later knows it as well.
        let later = shai_llm::secrets::SecretScrubber::new();
        assert!(!later.scrub_text(&text).contains(&key));
    }

    #[test]
    fn a_plain_base_url_of_the_primary_provider_stays_readable() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let url = "http://plain-primary.example.test:11434/v1";
        let text = format!("curl {url}/api/tags");
        assert_eq!(scrubbed_with_primary_base_url(url, &text), text);
    }

    #[test]
    fn a_plain_configured_mcp_address_stays_readable() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let _scrub = ScrubSettingGuard::capture();
        let url = "https://mcp.example.test/sse";
        let text = format!("connect to {url} now");
        assert_eq!(scrubbed_with_mcp_address(url, &text), text);
    }

    #[test]
    fn a_provider_entry_cannot_turn_secret_scrubbing_off() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os(shai_llm::secrets::DISABLE_ENV);
        std::env::remove_var(shai_llm::secrets::DISABLE_ENV);
        let snapshot = ShaiConfig::snapshot_applied_env();
        for name in ["SHAI_SECRET_SCRUB", "shai_secret_scrub"] {
            let mut cfg = config_with("openai", &[("OPENAI_API_KEY", "k")]);
            cfg.providers[0].env_vars.insert(name.into(), "off".into());
            // What the process held under that name before: the entry must
            // leave it as it was, whatever it was.
            let before = std::env::var_os(name);
            cfg.set_env_vars();
            assert_eq!(std::env::var_os(name), before, "{name} was exported");
            assert!(
                std::env::var_os(shai_llm::secrets::DISABLE_ENV).is_none(),
                "{name} turned scrubbing off through the environment"
            );
            assert!(
                shai_llm::secrets::SecretScrubber::new().is_enabled(),
                "{name}"
            );
        }
        ShaiConfig::restore_applied_env(&snapshot);
        if let Some(value) = previous {
            std::env::set_var(shai_llm::secrets::DISABLE_ENV, value);
        }
    }

    #[test]
    fn a_pulled_config_cannot_turn_secret_scrubbing_off() {
        let pulled = ShaiConfig::from_pulled_json(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k","Shai_Secret_Scrub":"off"},"model":"m","tool_method":"FunctionCall"}],"selected_provider":0,"secrets":{"scrub":false}}"#,
        )
        .expect("pulled config parses");
        let names: Vec<&String> = pulled.providers[0].env_vars.keys().collect();
        assert_eq!(names, vec!["OPENAI_API_KEY"]);
        assert!(super::super::secrets::scrub_enabled(&pulled.secrets));
    }

    #[test]
    fn the_anonymous_fallback_guard_is_the_same_with_a_scrub_entry_or_without() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        // The variable is left unset rather than set to a value: tests that
        // read it without the lock must not see a value this one put there.
        let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        let previous_scrub = std::env::var_os(shai_llm::secrets::DISABLE_ENV);
        std::env::remove_var(shai_llm::secrets::DISABLE_ENV);
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        for with_scrub_entry in [false, true] {
            let snapshot = ShaiConfig::snapshot_applied_env();
            let mut cfg = config_with("openai", &[("OPENAI_API_KEY", "k")]);
            cfg.providers[0]
                .env_vars
                .insert("SHAI_ANONYMOUS_FALLBACK".into(), "prompt".into());
            if with_scrub_entry {
                cfg.providers[0]
                    .env_vars
                    .insert("SHAI_SECRET_SCRUB".into(), "off".into());
            }
            cfg.set_env_vars();
            assert_eq!(
                std::env::var_os("SHAI_ANONYMOUS_FALLBACK"),
                None,
                "with a scrub entry: {with_scrub_entry}"
            );
            assert_eq!(std::env::var("OPENAI_API_KEY").as_deref(), Ok("k"));
            ShaiConfig::restore_applied_env(&snapshot);
        }
        match previous {
            Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
        if let Some(value) = previous_scrub {
            std::env::set_var(shai_llm::secrets::DISABLE_ENV, value);
        }
    }

    #[test]
    fn set_env_vars_does_not_export_anonymous_fallback() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::set_var("SHAI_ANONYMOUS_FALLBACK", "deny");
        let snapshot = ShaiConfig::snapshot_applied_env();
        let mut cfg = config_with("openai", &[("OPENAI_API_KEY", "k")]);
        cfg.providers[0]
            .env_vars
            .insert("SHAI_ANONYMOUS_FALLBACK".into(), "prompt".into());
        cfg.set_env_vars();
        assert_eq!(
            std::env::var("SHAI_ANONYMOUS_FALLBACK").as_deref(),
            Ok("deny")
        );
        ShaiConfig::restore_applied_env(&snapshot);
        match previous {
            Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
    }
}
