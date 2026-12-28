use super::anonymous_fallback::FallbackSituation;
use super::config::ShaiConfig;
use crate::tools::mcp::McpConfig;
use crate::tools::{BashToolConfig, TOOL_NAMES};
use json_comments::StripComments;
use serde::{Deserialize, Serialize};
use shai_llm::ToolCallMethod;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentProviderConfig {
    pub provider: String,
    pub env_vars: HashMap<String, String>,
    pub model: String,
    pub tool_method: ToolCallMethod,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolConfig {
    pub config: McpConfig,
    #[serde(default = "default_enabled_tools")]
    pub enabled_tools: Vec<String>,
    #[serde(default)]
    pub excluded_tools: Vec<String>,
    /// Whether this MCP server is required to start successfully (default: false)
    /// If false, connection errors will be logged as warnings and agent will continue
    #[serde(default)]
    pub required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTools {
    #[serde(default)]
    pub builtin: Vec<String>,
    #[serde(default)]
    pub builtin_excluded: Vec<String>,
    #[serde(default)]
    pub mcp: HashMap<String, McpToolConfig>,
    /// Limits for the built-in bash tool (default / max timeout).
    #[serde(default)]
    pub bash: BashToolConfig,
    /// Limits for subagents started with the `task` tool.
    #[serde(default)]
    pub task: TaskToolConfig,
}

/// Subagent limits. Nested under `AgentConfig.tools.task`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskToolConfig {
    /// Subagents (blocking and background) that may run at the same time
    /// in one session. Over this, a `task` call is refused. 1 to 16;
    /// default 4.
    #[serde(default = "default_max_running_subagents")]
    pub max_running: usize,
}

impl Default for TaskToolConfig {
    fn default() -> Self {
        Self {
            max_running: default_max_running_subagents(),
        }
    }
}

fn default_max_running_subagents() -> usize {
    crate::tools::task::DEFAULT_MAX_RUNNING
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub name: String,
    pub description: String,
    pub llm_provider: AgentProviderConfig,
    #[serde(default)]
    pub tools: AgentTools,
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub compaction: CompactionConfig,
    #[serde(default)]
    pub verification: VerificationConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_max_output_chars")]
    pub max_output_chars: usize,
    #[serde(default = "default_max_tool_calls_per_turn")]
    pub max_tool_calls_per_turn: Option<usize>,
    #[serde(default)]
    pub max_cached_commands: usize,
    #[serde(default = "default_max_trace_chars")]
    pub max_trace_chars: usize,
    /// Maximum number of cached read results (per file path + line range)
    #[serde(default = "default_max_cached_reads")]
    pub max_cached_reads: usize,
    /// Default exclusion patterns for the find tool (substrings matched against file paths)
    #[serde(default = "default_find_exclude_patterns")]
    pub find_exclude_patterns: Vec<String>,
    /// Enable automatic LLM summarization near the context limit and on
    /// provider context-overflow errors (hard off switch when false).
    #[serde(default = "default_true")]
    pub auto_summarize: bool,
    /// Model context window in tokens. Required for threshold-based automatic
    /// summarization; manual `/compact` still works when unset.
    #[serde(default)]
    pub max_context_tokens: Option<usize>,
    /// Trigger automatic summarization once estimated context reaches this
    /// percentage of `max_context_tokens` (50..=95, default 80).
    #[serde(default = "default_summarize_threshold_percent")]
    pub summarize_threshold_percent: u8,
    /// Token budget for the recent conversation tail kept verbatim when
    /// summarizing (capped at 40% of `max_context_tokens` when set).
    #[serde(default = "default_keep_recent_tokens")]
    pub keep_recent_tokens: usize,
    /// Optional role name from `roles` used to run summarization instead of
    /// the current session model. Fails closed if misconfigured.
    #[serde(default)]
    pub summarize_role: Option<String>,
    /// Wall-clock timeout in seconds for an LLM summarization run.
    #[serde(default = "default_summarize_timeout_secs")]
    pub summarize_timeout_secs: u64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_output_chars: 8000,
            max_tool_calls_per_turn: Some(100),
            max_cached_commands: 50,
            max_trace_chars: 85000,
            max_cached_reads: 100,
            find_exclude_patterns: default_find_exclude_patterns(),
            auto_summarize: true,
            max_context_tokens: None,
            summarize_threshold_percent: default_summarize_threshold_percent(),
            keep_recent_tokens: default_keep_recent_tokens(),
            summarize_role: None,
            summarize_timeout_secs: default_summarize_timeout_secs(),
        }
    }
}

fn default_summarize_threshold_percent() -> u8 {
    80
}

fn default_keep_recent_tokens() -> usize {
    20_000
}

fn default_summarize_timeout_secs() -> u64 {
    120
}

fn default_max_cached_reads() -> usize {
    100
}

fn default_find_exclude_patterns() -> Vec<String> {
    vec![
        ".git".to_string(),
        "target".to_string(),
        "node_modules".to_string(),
        ".next".to_string(),
        "dist".to_string(),
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationConfig {
    /// Whether post-edit verification is enabled (default: false)
    #[serde(default)]
    pub enabled: bool,
    /// Maximum time in seconds to wait for the verification command to complete
    #[serde(default = "default_verification_timeout_secs")]
    pub timeout_secs: u64,
    /// Mapping of language name to verification command.
    /// Defaults use stdlib-only tools. Users can override per-language.
    #[serde(default = "default_verification_commands")]
    pub commands: HashMap<String, Vec<String>>,
}

impl Default for VerificationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            timeout_secs: 30,
            commands: default_verification_commands(),
        }
    }
}

fn default_verification_timeout_secs() -> u64 {
    30
}

fn default_verification_commands() -> HashMap<String, Vec<String>> {
    let mut commands = HashMap::new();
    // Project-scoped verifiers: run once, no file arguments
    commands.insert("rust".to_string(), vec!["cargo".into(), "check".into()]);
    commands.insert(
        "go".to_string(),
        vec!["go".into(), "build".into(), "./...".into()],
    );
    // Per-file verifiers: `{files}` is replaced with each edited file and the
    // command runs once per file (several of these only check the first file
    // argument when given many)
    // Syntax-only check via `compile()`: unlike `python -m py_compile` it does
    // not write `__pycache__/*.pyc` artifacts next to the edited sources.
    commands.insert(
        "python".to_string(),
        vec![
            "python".into(),
            "-c".into(),
            "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')"
                .into(),
            "{files}".into(),
        ],
    );
    // Per-file check that understands TypeScript syntax (`node --check` only
    // parses JavaScript and rejects valid TS). Note: with file arguments tsc
    // ignores tsconfig.json; projects that want a project-scoped check can
    // override this with e.g. ["tsc", "-p", ".", "--noEmit"].
    commands.insert(
        "typescript".to_string(),
        vec!["tsc".into(), "--noEmit".into(), "{files}".into()],
    );
    commands.insert(
        "javascript".to_string(),
        vec!["node".into(), "--check".into(), "{files}".into()],
    );
    commands.insert(
        "perl".to_string(),
        vec!["perl".into(), "-c".into(), "{files}".into()],
    );
    commands.insert(
        "ruby".to_string(),
        vec!["ruby".into(), "-c".into(), "{files}".into()],
    );
    commands.insert(
        "bash".to_string(),
        vec!["bash".into(), "-n".into(), "{files}".into()],
    );
    commands.insert(
        "php".to_string(),
        vec!["php".into(), "-l".into(), "{files}".into()],
    );
    commands.insert(
        "lua".to_string(),
        vec!["luac".into(), "-p".into(), "{files}".into()],
    );
    commands
}

fn default_true() -> bool {
    true
}

fn default_max_output_chars() -> usize {
    8000
}

fn default_max_tool_calls_per_turn() -> Option<usize> {
    Some(100)
}

fn default_max_trace_chars() -> usize {
    85000
}

/// The selected provider of `shai_config` as an agent provider, or `None`
/// when the config selects no provider (an empty `providers` list).
fn llm_provider_from_config(shai_config: &ShaiConfig) -> Option<AgentProviderConfig> {
    let provider_config = shai_config.get_selected_provider()?;
    Some(AgentProviderConfig {
        provider: provider_config.provider.clone(),
        env_vars: provider_config.env_vars.clone(),
        model: provider_config.model.clone(),
        tool_method: provider_config.tool_method,
    })
}

/// Fill in `llm_provider` from the auth config when the agent file omits it,
/// and enforce `anonymous_fallback` against both omitted and explicit
/// providers. Under `deny`, this is the same own-key check
/// [`deny_situation_for_agent`] uses at session start.
pub(crate) fn agent_config_from_value(
    mut value: serde_json::Value,
    primary: Result<ShaiConfig, crate::config::roles::PrimaryConfigError>,
    path: Option<&Path>,
) -> Result<AgentConfig, Box<dyn std::error::Error>> {
    if !value.is_object() {
        return Err(unreadable_agent_config(path, json_kind(&value)).into());
    }
    let has_explicit_provider = value.get("llm_provider").is_some();
    if !has_explicit_provider {
        ShaiConfig::enforce_fallback_situation(
            NamedAgentOwnAuth::InheritsPrimary.fallback_situation(),
            primary.as_ref(),
        )?;
        let config = ShaiConfig::primary_from(Ok(primary?))?;
        // An auth config with no provider has nothing for this agent to
        // inherit: refuse it as a load error instead of panicking.
        let Some(inherited) = llm_provider_from_config(&config) else {
            return Err(crate::config::roles::PrimaryConfigError::Other(
                "the agent has no llm_provider of its own and the auth config selects no \
                 provider to inherit. Run `shai auth` to configure one, or give the agent \
                 its own llm_provider"
                    .to_string(),
            )
            .into());
        };
        value["llm_provider"] = serde_json::to_value(inherited)?;
        return deserialize_agent_shape(&value, path);
    }
    let agent = deserialize_agent_shape(&value, path)?;
    ShaiConfig::enforce_provider_anonymous_fallback(
        &agent.llm_provider.provider,
        &agent.llm_provider.env_vars,
        primary.as_ref(),
    )?;
    Ok(agent)
}

/// Deserialize an agent file, reporting a schema error as the file's load
/// error with the field path and the kind of problem, never a value from
/// the file (see [`describe_shape_error`]).
fn deserialize_agent_shape(
    value: &serde_json::Value,
    path: Option<&Path>,
) -> Result<AgentConfig, Box<dyn std::error::Error>> {
    let agent = serde_path_to_error::deserialize::<_, AgentConfig>(value)
        .map_err(|error| agent_config_load_error(path, describe_shape_error(value, &error)))?;
    validate_builtin_tool_names(&agent.tools)
        .map_err(|reason| agent_config_load_error(path, reason))?;
    validate_compaction_config(&agent.compaction)
        .map_err(|reason| agent_config_load_error(path, reason))?;
    Ok(agent)
}

fn agent_config_load_error(path: Option<&Path>, reason: String) -> Box<dyn std::error::Error> {
    match path {
        Some(path) => format!(
            "the config file {} could not be loaded ({reason})",
            path.display()
        ),
        None => format!("the agent config could not be loaded ({reason})"),
    }
    .into()
}

/// Reject unknown names in `tools.builtin` before agent construction.
fn validate_builtin_tool_names(tools: &AgentTools) -> Result<(), String> {
    let unknown_indices: Vec<usize> = tools
        .builtin
        .iter()
        .enumerate()
        .filter(|(_, name)| name.as_str() != "*" && !TOOL_NAMES.contains(&name.as_str()))
        .map(|(index, _)| index)
        .collect();
    if unknown_indices.is_empty() {
        return Ok(());
    }
    let known = TOOL_NAMES.join(", ");
    if unknown_indices.len() == 1 {
        Err(format!(
            "unknown built-in tool at tools.builtin[{}]; known built-in tools are: {known}",
            unknown_indices[0]
        ))
    } else {
        let positions = unknown_indices
            .iter()
            .map(|index| format!("tools.builtin[{index}]"))
            .collect::<Vec<_>>()
            .join(", ");
        Err(format!(
            "unknown built-in tools at {positions}; known built-in tools are: {known}"
        ))
    }
}

/// Check that an agent file deserializes as an [`AgentConfig`], without
/// filling an omitted `llm_provider` from the auth config (a placeholder
/// stands in for it, so no file is read).
fn validate_agent_shape(value: &serde_json::Value) -> Result<(), String> {
    let mut value = value.clone();
    if let Some(object) = value.as_object_mut() {
        if !object.contains_key("llm_provider") {
            let placeholder = serde_json::to_value(AgentProviderConfig {
                provider: String::new(),
                env_vars: HashMap::new(),
                model: String::new(),
                tool_method: ToolCallMethod::FunctionCall,
            })
            .map_err(|error| crate::config::roles::describe_load_error(&error))?;
            object.insert("llm_provider".to_string(), placeholder);
        }
    }
    let agent = serde_path_to_error::deserialize::<_, AgentConfig>(&value)
        .map_err(|error| describe_shape_error(&value, &error))?;
    validate_builtin_tool_names(&agent.tools)?;
    validate_compaction_config(&agent.compaction)
}

fn validate_compaction_config(compaction: &CompactionConfig) -> Result<(), String> {
    if compaction.max_context_tokens == Some(0) {
        return Err("compaction.max_context_tokens must be greater than 0".to_string());
    }
    if !(50..=95).contains(&compaction.summarize_threshold_percent) {
        return Err("compaction.summarize_threshold_percent must be between 50 and 95".to_string());
    }
    if compaction.summarize_timeout_secs == 0 || compaction.summarize_timeout_secs > 3600 {
        return Err("compaction.summarize_timeout_secs must be between 1 and 3600".to_string());
    }
    if let Some(role) = &compaction.summarize_role {
        if role.trim().is_empty() {
            return Err("compaction.summarize_role must not be empty".to_string());
        }
    }
    Ok(())
}

/// Field names of [`AgentConfig`] and of the structs and enums nested in it.
/// A path segment that is not one of these is a key from the file (an
/// `env_vars` name, an MCP server name), which is not repeated.
const AGENT_SCHEMA_FIELDS: &[&str] = &[
    "name",
    "description",
    "llm_provider",
    "tools",
    "system_prompt",
    "max_tokens",
    "temperature",
    "compaction",
    "verification",
    "provider",
    "env_vars",
    "model",
    "tool_method",
    "builtin",
    "builtin_excluded",
    "mcp",
    "bash",
    "enabled",
    "max_output_chars",
    "max_tool_calls_per_turn",
    "max_cached_commands",
    "max_trace_chars",
    "max_cached_reads",
    "find_exclude_patterns",
    "auto_summarize",
    "max_context_tokens",
    "summarize_threshold_percent",
    "keep_recent_tokens",
    "summarize_role",
    "summarize_timeout_secs",
    "timeout_secs",
    "commands",
    "default_timeout_secs",
    "max_timeout_secs",
    "task",
    "max_running",
    "config",
    "enabled_tools",
    "excluded_tools",
    "required",
    "type",
    "command",
    "args",
    "url",
    "access_token",
    "expires_at",
];

/// The path of a shape error, naming schema fields only.
fn describe_shape_path(path: &serde_path_to_error::Path) -> String {
    use serde_path_to_error::Segment;
    let mut out = String::new();
    for segment in path.iter() {
        match segment {
            Segment::Seq { index } => out.push_str(&format!("[{index}]")),
            Segment::Map { key } | Segment::Enum { variant: key } => {
                let name = if AGENT_SCHEMA_FIELDS.contains(&key.as_str()) {
                    key.as_str()
                } else {
                    "<entry>"
                };
                if !out.is_empty() {
                    out.push('.');
                }
                out.push_str(name);
            }
            Segment::Unknown => {}
        }
    }
    out
}

/// The JSON value at `path`, when it can be followed.
fn value_at_path<'a>(
    value: &'a serde_json::Value,
    path: &serde_path_to_error::Path,
) -> Option<&'a serde_json::Value> {
    use serde_path_to_error::Segment;
    let mut current = value;
    for segment in path.iter() {
        current = match segment {
            Segment::Seq { index } => current.get(index)?,
            Segment::Map { key } | Segment::Enum { variant: key } => current.get(key)?,
            Segment::Unknown => return None,
        };
    }
    Some(current)
}

/// How serde renders the offending value in an `invalid type` or `invalid
/// value` message, rebuilt from the value at the error path so it can be
/// removed without parsing the message.
fn unexpected_rendering(node: &serde_json::Value) -> Option<String> {
    Some(match node {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => format!("boolean `{b}`"),
        serde_json::Value::Number(n) => {
            if n.is_f64() && !n.is_i64() && !n.is_u64() {
                return None;
            }
            format!("integer `{n}`")
        }
        serde_json::Value::String(s) => format!("string {s:?}"),
        serde_json::Value::Array(_) => "sequence".to_string(),
        serde_json::Value::Object(_) => "map".to_string(),
    })
}

/// Say why an agent file does not match the agent schema: the field path
/// and the kind of problem, never a value or key from the file. serde's own
/// message quotes the offending value (`invalid type: string "..."`,
/// `unknown variant \`...\``), and an agent file can hold credentials.
fn describe_shape_error(
    value: &serde_json::Value,
    error: &serde_path_to_error::Error<serde_json::Error>,
) -> String {
    let inner = error.inner();
    if inner.classify() != serde_json::error::Category::Data {
        return crate::config::roles::describe_load_error(inner);
    }
    let message = inner.to_string();
    let node = value_at_path(value, error.path());
    // The text after the separator serde puts between the offending value
    // and what it expected. `None` when the offending text, rebuilt from the
    // file, is not exactly where serde would put it.
    let expected_after = |head: &str, offending: Option<String>| -> Option<&str> {
        let offending = offending?;
        // The offending text is rebuilt from the value at the error path, so
        // an exact prefix match removes it even when it contains the
        // separator.
        message
            .strip_prefix(&format!("{head}{offending}"))?
            .strip_prefix(", expected ")
    };
    let problem = if let Some(rest) = message.strip_prefix("missing field ") {
        // The missing field is a schema field name.
        format!("missing field {rest}")
    } else if message.starts_with("invalid type: ") || message.starts_with("invalid value: ") {
        let prefix = if message.starts_with("invalid type: ") {
            "invalid type"
        } else {
            "invalid value"
        };
        let offending = node.and_then(unexpected_rendering);
        match expected_after(&format!("{prefix}: "), offending) {
            Some(expected) => format!("{prefix}: expected {expected}"),
            None => prefix.to_string(),
        }
    } else if message.starts_with("unknown variant ") {
        let offending = node
            .and_then(|n| n.as_str())
            .map(|variant| format!("`{variant}`"));
        match expected_after("unknown variant ", offending) {
            Some(expected) => format!("unknown variant, expected {expected}"),
            None => "unknown variant".to_string(),
        }
    } else {
        "unexpected value".to_string()
    };
    let path = describe_shape_path(error.path());
    if path.is_empty() {
        problem
    } else {
        format!("{path}: {problem}")
    }
}

fn json_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

fn unreadable_agent_config(path: Option<&Path>, kind: &str) -> String {
    let reason = format!("expected an object, found {kind}");
    match path {
        Some(path) => format!(
            "the config file {} could not be loaded ({reason})",
            path.display()
        ),
        None => format!("the agent config could not be loaded ({reason})"),
    }
}

fn default_system_prompt() -> String {
    "{{CODER_BASE_PROMPT}}".to_string()
}

fn default_max_tokens() -> u32 {
    4096
}

fn default_temperature() -> f32 {
    0.0
}

fn default_enabled_tools() -> Vec<String> {
    vec!["*".to_string()]
}

impl Default for AgentTools {
    fn default() -> Self {
        Self {
            builtin: vec!["*".to_string()],
            builtin_excluded: Vec::new(),
            mcp: HashMap::new(),
            bash: BashToolConfig::default(),
            task: TaskToolConfig::default(),
        }
    }
}

/// How a named agent's own config file supplies credentials.
///
/// The allow decision under deny uses only this classification: never the
/// primary auth config's keys, and never keys that exist only in the
/// process environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamedAgentOwnAuth {
    /// The file omits `llm_provider` or cannot be read, so the agent would
    /// inherit the primary config.
    InheritsPrimary,
    /// The file names a provider and includes a non-empty `*_API_KEY` in
    /// its own `env_vars`.
    Keyed,
    /// The file names ovhcloud and has no own `OVH_API_KEY`.
    AnonymousOvh,
    /// The file names a non-OVH provider and has no own `*_API_KEY`.
    Keyless,
}

impl NamedAgentOwnAuth {
    /// Classify credentials from the agent file itself.
    ///
    /// `explicit` is `None` when the file omits `llm_provider`. Process
    /// environment keys and the primary auth config are not consulted.
    pub fn from_own_file(
        explicit: Option<(&str, &std::collections::HashMap<String, String>)>,
    ) -> Self {
        let Some((name, env_vars)) = explicit else {
            return Self::InheritsPrimary;
        };
        if crate::config::config::provider_env_has_own_api_key(name, env_vars) {
            Self::Keyed
        } else if name == "ovhcloud" {
            Self::AnonymousOvh
        } else {
            Self::Keyless
        }
    }

    /// The fallback situation `prepare_session` uses for this classification
    /// under deny.
    pub fn fallback_situation(self) -> FallbackSituation {
        match self {
            Self::Keyed => FallbackSituation::Configured,
            Self::AnonymousOvh => FallbackSituation::AnonymousOvh,
            Self::Keyless | Self::InheritsPrimary => FallbackSituation::MissingConfig,
        }
    }
}

/// Classify a named agent under deny using only that agent's own file.
/// Environment keys and the primary/starter config's keys are ignored.
/// Without a named agent this falls back to the primary snapshot.
///
/// An existing agent file that cannot be read or parsed is reported as an
/// error, not as [`NamedAgentOwnAuth::InheritsPrimary`].
pub fn deny_situation_for_agent(
    loaded: Option<&ShaiConfig>,
    agent_name: Option<&str>,
) -> Result<FallbackSituation, String> {
    if let Some(name) = agent_name {
        return Ok(AgentConfig::try_own_resolved_auth(name)?.fallback_situation());
    }
    Ok(match loaded {
        Some(config) if config.selected_is_anonymous_ovh() => FallbackSituation::AnonymousOvh,
        Some(_) => FallbackSituation::Configured,
        None => FallbackSituation::MissingConfig,
    })
}

impl AgentConfig {
    /// The agents directory, without creating it.
    fn agents_dir_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
        // An empty XDG_CONFIG_HOME counts as unset, as in the XDG Base
        // Directory Specification and in `ShaiConfig::config_path`.
        let config_dir = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")))
            .ok_or("Could not find home directory")?;
        Ok(config_dir.join("shai").join("agents"))
    }

    /// Get the agents directory path, creating it if needed for a write.
    pub fn agents_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
        let agents_dir = Self::agents_dir_path()?;
        std::fs::create_dir_all(&agents_dir)?;
        Ok(agents_dir)
    }

    /// Get the path for a specific agent config file
    pub fn agent_config_path(agent_name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        Ok(Self::agents_dir_path()?.join(format!("{}.config.json", agent_name)))
    }

    /// Get the legacy path for a specific agent config file
    fn legacy_agent_config_path(agent_name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        Ok(Self::agents_dir_path()?.join(format!("{}.config", agent_name)))
    }

    /// The agent file that counts for `agent_name`: the `.config.json` file
    /// when there is any entry at that path, and the legacy `.config` file
    /// only when there is none. An entry that is there but cannot be read
    /// (a link to nothing, say) still counts, so reading it reports the
    /// error instead of loading a different file. `None` when neither is
    /// there.
    fn agent_file_path(agent_name: &str) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
        for path in [
            Self::agent_config_path(agent_name)?,
            Self::legacy_agent_config_path(agent_name)?,
        ] {
            match std::fs::symlink_metadata(&path) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    return Err(format!(
                        "the config file {} could not be loaded (read error: {})",
                        path.display(),
                        error.kind()
                    )
                    .into())
                }
                Ok(_) => return Ok(Some(path)),
            }
        }
        Ok(None)
    }

    /// Load an agent config from file
    pub fn load(agent_name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_primary(agent_name, None)
    }

    /// [`AgentConfig::load`], filling an omitted provider from `primary`
    /// instead of reading the auth config again.
    pub fn load_with_primary(
        agent_name: &str,
        primary: Option<&ShaiConfig>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_primary_result(agent_name, primary.map(Ok))
    }

    /// [`AgentConfig::load_with_primary`], accepting a pre-resolved `Result`
    /// (so a startup snapshot or missing-config refusal is reused without
    /// re-reading disk).
    pub fn load_with_primary_result(
        agent_name: &str,
        primary: Option<Result<&ShaiConfig, &crate::config::roles::PrimaryConfigError>>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let Some(path) = Self::agent_file_path(agent_name)? else {
            return Err(format!("Agent config '{}' does not exist", agent_name).into());
        };
        let content_bytes = std::fs::read(&path).map_err(|error| {
            format!(
                "the config file {} could not be loaded ({})",
                path.display(),
                crate::config::roles::describe_load_error(&error)
            )
        })?;
        Self::from_bytes_with_primary_result(&content_bytes, &path, primary)
    }

    #[cfg(test)]
    fn from_bytes(
        content_bytes: &[u8],
        path: &Path,
        primary: Option<&ShaiConfig>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::from_bytes_with_primary_result(content_bytes, path, primary.map(Ok))
    }

    fn from_bytes_with_primary_result(
        content_bytes: &[u8],
        path: &Path,
        primary: Option<Result<&ShaiConfig, &crate::config::roles::PrimaryConfigError>>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let content_stripped = StripComments::new(content_bytes);
        let value: serde_json::Value = serde_json::from_reader(content_stripped)?;
        let has_explicit_provider = value.get("llm_provider").is_some();
        let primary = match primary {
            Some(Ok(config)) => {
                if has_explicit_provider {
                    Ok(config.clone())
                } else {
                    ShaiConfig::primary_from(Ok(config.clone()))
                }
            }
            Some(Err(err)) => Err(err.clone()),
            None => {
                let raw = ShaiConfig::load_for_roles();
                if has_explicit_provider {
                    crate::config::roles::PrimaryConfigError::policy_source(raw)
                } else {
                    ShaiConfig::primary_from(raw)
                }
            }
        };
        agent_config_from_value(value, primary, Some(path))
    }

    /// Save the agent config to file
    pub fn save(&self) -> Result<(), Box<dyn std::error::Error>> {
        let config_path = Self::agent_config_path(&self.name)?;
        if let Some(parent) = config_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(&config_path, content)?;
        Ok(())
    }

    /// List all available agents
    pub fn list_agents() -> Result<Vec<String>, Box<dyn std::error::Error>> {
        let agents_dir = Self::agents_dir_path()?;
        let mut agents = Vec::new();

        if agents_dir.exists() {
            for entry in std::fs::read_dir(agents_dir)? {
                let entry = entry?;
                let path = entry.path();

                if let Some(filename) = path.file_name().and_then(|n| n.to_str()) {
                    if let Some(agent_name) = filename
                        .strip_suffix(".config.json")
                        .or_else(|| filename.strip_suffix(".config"))
                    {
                        agents.push(agent_name.to_string());
                    }
                }
            }
        }

        agents.sort();
        agents.dedup();
        Ok(agents)
    }

    /// True when the named agent's config file includes an `llm_provider`
    /// field. An omitted field falls back to the global auth config.
    pub fn has_explicit_llm_provider(agent_name: &str) -> bool {
        Self::explicit_llm_provider(agent_name).is_some()
    }

    /// The explicit `llm_provider` object from the named agent's file, if any.
    /// Does not fill an omitted field from the global auth config.
    fn explicit_llm_provider(agent_name: &str) -> Option<serde_json::Value> {
        let path = Self::agent_file_path(agent_name).ok()??;
        let bytes = std::fs::read(&path).ok()?;
        let stripped = StripComments::new(&bytes[..]);
        let value = serde_json::from_reader::<_, serde_json::Value>(stripped).ok()?;
        value.get("llm_provider").cloned()
    }

    /// `Some(true)` when the agent's own provider would be anonymous OVH,
    /// `Some(false)` when it has a non-anonymous explicit provider, and
    /// `None` when the file omits `llm_provider` or cannot be read.
    pub fn explicit_provider_is_anonymous_ovh(agent_name: &str) -> Option<bool> {
        let provider = Self::explicit_llm_provider(agent_name)?;
        // Read the provider the way the loader does, so every form serde
        // accepts is classified by what it says.
        let provider = serde_json::from_value::<AgentProviderConfig>(provider).ok()?;
        Some(ShaiConfig::provider_is_anonymous_ovh(
            &provider.provider,
            &provider.env_vars,
        ))
    }

    /// How a named agent's own file supplies credentials.
    ///
    /// This looks only at the agent's `llm_provider.env_vars`. It does not
    /// consult the process environment or the primary auth config.
    ///
    /// An existing file that cannot be read or parsed is an error. A missing
    /// file, or a readable file that omits `llm_provider`, is
    /// [`NamedAgentOwnAuth::InheritsPrimary`].
    pub fn try_own_resolved_auth(agent_name: &str) -> Result<NamedAgentOwnAuth, String> {
        let path = match Self::agent_file_path(agent_name) {
            Ok(Some(path)) => path,
            Ok(None) => return Ok(NamedAgentOwnAuth::from_own_file(None)),
            Err(error) => {
                // No agents directory can be found (no home directory):
                // there is no file, as before. An entry that cannot be
                // inspected is reported.
                if Self::agents_dir_path().is_err() {
                    return Ok(NamedAgentOwnAuth::from_own_file(None));
                }
                return Err(error.to_string());
            }
        };
        let bytes = std::fs::read(&path).map_err(|error| {
            format!(
                "the config file {} could not be loaded ({})",
                path.display(),
                crate::config::roles::describe_load_error(&error)
            )
        })?;
        let stripped = StripComments::new(&bytes[..]);
        let value: serde_json::Value = serde_json::from_reader(stripped).map_err(|error| {
            format!(
                "the config file {} could not be loaded ({})",
                path.display(),
                crate::config::roles::describe_load_error(&error)
            )
        })?;
        if !value.is_object() {
            return Err(unreadable_agent_config(Some(&path), json_kind(&value)));
        }
        // Classify only a file that would load: a schema error (a missing
        // field, or an `llm_provider` that is not a provider object) is the
        // file's load error, not a keyless or inheriting agent.
        validate_agent_shape(&value).map_err(|reason| {
            format!(
                "the config file {} could not be loaded ({reason})",
                path.display()
            )
        })?;
        let Some(provider) = value.get("llm_provider") else {
            return Ok(NamedAgentOwnAuth::from_own_file(None));
        };
        // Classify the provider deserialization accepted (an object or any
        // other form serde takes for it), not raw object fields.
        let provider =
            serde_json::from_value::<AgentProviderConfig>(provider.clone()).map_err(|error| {
                format!(
                    "the config file {} could not be loaded ({})",
                    path.display(),
                    crate::config::roles::describe_load_error(&error)
                )
            })?;
        let name = provider.provider.as_str();
        let env_vars = &provider.env_vars;
        // File-only: a key in the process environment, or a *_API_KEY that
        // belongs to a different provider, must not classify this agent as
        // Keyed. `provider_is_anonymous_ovh` cannot be used for this branch
        // because it merges the process environment; the ovhcloud name check
        // is the same first clause that function uses.
        Ok(NamedAgentOwnAuth::from_own_file(Some((name, env_vars))))
    }

    /// How a named agent's own file supplies credentials when the file is
    /// readable or missing. Prefer [`Self::try_own_resolved_auth`] when an
    /// unreadable file must be reported instead of classified.
    pub fn own_resolved_auth(agent_name: &str) -> NamedAgentOwnAuth {
        Self::try_own_resolved_auth(agent_name).unwrap_or(NamedAgentOwnAuth::InheritsPrimary)
    }

    /// Check if an agent config exists
    pub fn exists(agent_name: &str) -> bool {
        Self::agent_config_path(agent_name)
            .map(|p| p.exists())
            .unwrap_or(false)
            || Self::legacy_agent_config_path(agent_name)
                .map(|p| p.exists())
                .unwrap_or(false)
    }

    /// Delete an agent config: the same file that loading selects, so an
    /// entry that cannot be read (a link to nothing, say) is the one removed
    /// and a valid legacy file beside it is left alone.
    pub fn delete(agent_name: &str) -> Result<(), Box<dyn std::error::Error>> {
        match Self::agent_file_path(agent_name)? {
            Some(path) => {
                std::fs::remove_file(path)?;
                Ok(())
            }
            None => Err(format!("Agent config '{}' does not exist", agent_name).into()),
        }
    }

    /// Whether this agent's own `llm_provider.env_vars` can build a client:
    /// the same spelling check [`crate::agent::builder::AgentBuilder`] runs
    /// when it starts the agent, so a front end can report the problem
    /// before it opens a port.
    pub fn check_provider_env(&self) -> Result<(), String> {
        crate::config::config::check_env_spellings(&self.llm_provider.env_vars).map_err(|e| {
            format!(
                "Failed to create {} client: {e}",
                self.llm_provider.provider
            )
        })
    }

    /// Check if a builtin tool is enabled
    pub fn is_builtin_tool_enabled(&self, tool_name: &str) -> bool {
        self.tools.builtin.contains(&tool_name.to_string())
    }

    /// Check if a specific MCP tool is enabled
    pub fn is_mcp_tool_enabled(&self, mcp_name: &str, tool_name: &str) -> bool {
        self.tools
            .mcp
            .get(mcp_name)
            .map(|mcp_tool| mcp_tool.enabled_tools.contains(&tool_name.to_string()))
            .unwrap_or(false)
    }

    /// Get all enabled MCP tool names across all MCP configs
    pub fn get_all_enabled_mcp_tools(&self) -> Vec<String> {
        self.tools
            .mcp
            .values()
            .flat_map(|mcp_tool| &mcp_tool.enabled_tools)
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod verification_default_tests {
    use super::default_verification_commands;

    #[test]
    fn python_default_does_not_emit_bytecode_artifacts() {
        let cmds = default_verification_commands();
        let python = cmds.get("python").expect("python default present");
        // py_compile writes __pycache__/*.pyc next to the edited sources; the
        // default must use the side-effect-free compile() syntax check instead.
        assert!(
            !python.iter().any(|a| a.contains("py_compile")),
            "python default must not use py_compile: {:?}",
            python
        );
        assert!(python.iter().any(|a| a == "{files}"));
    }

    #[test]
    fn typescript_default_understands_ts_syntax() {
        let cmds = default_verification_commands();
        let ts = cmds.get("typescript").expect("typescript default present");
        // `node --check` only parses JavaScript and rejects valid TypeScript;
        // the default must use a TS-aware checker.
        assert!(
            !(ts.first().map(|s| s == "node").unwrap_or(false)
                && ts.iter().any(|a| a == "--check")),
            "typescript default must not be `node --check`: {:?}",
            ts
        );
        assert_eq!(ts.first().map(|s| s.as_str()), Some("tsc"));
        assert!(ts.iter().any(|a| a == "--noEmit"));
        assert!(ts.iter().any(|a| a == "{files}"));
    }
}

#[cfg(test)]
mod broken_config_fallback_tests {
    use super::{agent_config_from_value, AgentConfig};
    use crate::config::config::ShaiConfig;
    use crate::config::roles::RoleError;
    use std::path::Path;

    fn agent_json(with_provider: bool) -> serde_json::Value {
        let provider = if with_provider {
            r#",
            "llm_provider": {
                "provider": "openai",
                "env_vars": {"OPENAI_API_KEY": "k"},
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }"#
        } else {
            ""
        };
        serde_json::from_str(&format!(
            r#"{{
                "name": "reviewer",
                "description": "a named agent"
                {provider}
            }}"#
        ))
        .unwrap()
    }

    /// Holds the env lock with `SHAI_ANONYMOUS_FALLBACK` unset, restoring
    /// it on drop (also on panic), so a test that expects `prompt` does not
    /// depend on the live environment or on a parallel test.
    struct PromptEnv {
        previous: Option<std::ffi::OsString>,
        _lock: tokio::sync::MutexGuard<'static, ()>,
    }

    impl Drop for PromptEnv {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
                None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
            }
        }
    }

    fn prompt_env() -> PromptEnv {
        let lock = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        PromptEnv {
            previous,
            _lock: lock,
        }
    }

    fn broken() -> Result<ShaiConfig, crate::config::roles::PrimaryConfigError> {
        ShaiConfig::primary_from_with_env(
            Err(RoleError::ConfigInvalid {
                path: "/home/me/.config/shai/auth.config.json".to_string(),
                reason: "JSON syntax error at line 3 column 7".to_string(),
            }),
            None,
        )
    }

    #[test]
    fn a_named_agent_without_its_own_provider_does_not_use_the_default_when_the_auth_config_is_broken(
    ) {
        let error = agent_config_from_value(agent_json(false), broken(), None)
            .map(|_| ())
            .expect_err("a broken auth config must not be replaced by the default");
        let message = error.to_string();
        assert!(message.contains("auth.config.json"), "{message}");
        assert!(message.contains("line 3 column 7"), "{message}");
    }

    #[test]
    fn a_named_agent_without_its_own_provider_uses_the_auth_config_or_the_default_if_it_is_missing()
    {
        let _env = prompt_env();
        let cfg: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        let loaded = agent_config_from_value(agent_json(false), Ok(cfg), None).unwrap();
        assert_eq!(loaded.llm_provider.provider, "openai");
        assert_eq!(loaded.llm_provider.model, "gpt-4o");

        let loaded = agent_config_from_value(
            agent_json(false),
            ShaiConfig::primary_from_with_env(Err(RoleError::ConfigMissing), None),
            None,
        )
        .unwrap();
        assert_eq!(
            loaded.llm_provider.provider,
            ShaiConfig::default().providers[0].provider
        );

        let err = agent_config_from_value(
            agent_json(false),
            ShaiConfig::primary_from_with_env(Err(RoleError::ConfigMissing), Some("deny")),
            None,
        )
        .unwrap_err();
        assert!(
            err.downcast_ref::<crate::config::roles::PrimaryConfigError>()
                .is_some_and(|e| e.is_refused_start()),
            "expected PrimaryConfigError, got: {err}"
        );
    }

    #[test]
    fn a_named_agent_that_names_its_own_provider_loads_even_if_the_auth_config_is_broken() {
        let _env = prompt_env();
        let loaded = agent_config_from_value(agent_json(true), broken(), None).unwrap();
        assert_eq!(loaded.llm_provider.provider, "openai");
        assert_eq!(loaded.llm_provider.model, "gpt-4o");
    }

    #[test]
    fn an_inheriting_agent_with_no_selected_provider_is_an_error_not_a_panic() {
        let _env = prompt_env();
        let empty: ShaiConfig =
            serde_json::from_str(r#"{"providers":[],"selected_provider":0}"#).unwrap();
        let error = agent_config_from_value(agent_json(false), Ok(empty.clone()), None)
            .map(|_| ())
            .expect_err("an auth config with no provider has nothing to inherit");
        assert!(
            error
                .downcast_ref::<crate::config::roles::PrimaryConfigError>()
                .is_some(),
            "a typed refusal, got {error}"
        );
        assert!(error.to_string().contains("selects no provider"), "{error}");

        // An agent with its own provider does not use the primary provider.
        let loaded = agent_config_from_value(agent_json(true), Ok(empty), None).unwrap();
        assert_eq!(loaded.llm_provider.provider, "openai");
    }

    fn agents_home() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::TempDir::new().unwrap();
        let agents = dir.path().join("shai").join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        (dir, agents)
    }

    #[test]
    fn a_provider_written_as_a_positional_array_is_classified_by_its_contents() {
        use super::NamedAgentOwnAuth;
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = prompt_env();
        let (dir, agents) = agents_home();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        std::fs::write(
            agents.join("arr.config.json"),
            r#"{"name":"arr","description":"x","llm_provider":["openai",{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"gpt-4o","FunctionCall"]}"#,
        )
        .unwrap();
        std::fs::write(
            agents.join("anonarr.config.json"),
            r#"{"name":"anonarr","description":"x","llm_provider":["ovhcloud",{},"qwen","FunctionCall"]}"#,
        )
        .unwrap();

        // The loader accepts this form, so the classification must agree.
        let loaded = AgentConfig::load_with_primary("arr", Some(&ShaiConfig::default())).unwrap();
        assert_eq!(loaded.llm_provider.provider, "openai");
        assert_eq!(
            AgentConfig::try_own_resolved_auth("arr"),
            Ok(NamedAgentOwnAuth::Keyed)
        );
        assert_eq!(
            AgentConfig::explicit_provider_is_anonymous_ovh("arr"),
            Some(false)
        );
        assert_eq!(
            AgentConfig::try_own_resolved_auth("anonarr"),
            Ok(NamedAgentOwnAuth::AnonymousOvh)
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_modern_agent_file_is_an_error_not_the_legacy_file() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = prompt_env();
        let (dir, agents) = agents_home();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        std::os::unix::fs::symlink(
            agents.join("nowhere.json"),
            agents.join("reviewer.config.json"),
        )
        .unwrap();
        std::fs::write(
            agents.join("reviewer.config"),
            r#"{"name":"reviewer","description":"legacy","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();

        let load = AgentConfig::load_with_primary("reviewer", Some(&ShaiConfig::default()));
        let message = load
            .map(|_| ())
            .expect_err("must not load the legacy file")
            .to_string();
        assert!(message.contains("reviewer.config.json"), "{message}");
        let classified = AgentConfig::try_own_resolved_auth("reviewer")
            .expect_err("must not classify the legacy file");
        assert!(classified.contains("reviewer.config.json"), "{classified}");
        assert_eq!(
            AgentConfig::explicit_provider_is_anonymous_ovh("reviewer"),
            None
        );

        // With no modern entry at all, the legacy file is used.
        std::fs::remove_file(agents.join("reviewer.config.json")).unwrap();
        assert!(AgentConfig::load_with_primary("reviewer", Some(&ShaiConfig::default())).is_ok());
    }

    #[test]
    fn check_provider_env_accepts_distinct_names_and_reports_the_provider() {
        let config: AgentConfig = serde_json::from_value(serde_json::json!({
            "name": "reviewer",
            "description": "x",
            "llm_provider": {
                "provider": "openai",
                "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000", "OTHER_NAME": "a"},
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }
        }))
        .unwrap();
        assert_eq!(config.check_provider_env(), Ok(()));

        // Names that differ only by case are one variable on Windows.
        #[cfg(windows)]
        {
            let mut conflicting = config.clone();
            conflicting
                .llm_provider
                .env_vars
                .insert("other_name".to_string(), "b".to_string());
            let message = conflicting.check_provider_env().unwrap_err();
            assert!(
                message.starts_with("Failed to create openai client"),
                "{message}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn delete_removes_the_file_that_loading_selects() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (dir, agents) = agents_home();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let legacy = agents.join("reviewer.config");
        let modern = agents.join("reviewer.config.json");
        std::fs::write(&legacy, "{}").unwrap();

        // A dangling modern entry is the one loading selects, so it is the
        // one deleted; the legacy file stays.
        std::os::unix::fs::symlink(agents.join("nowhere.json"), &modern).unwrap();
        AgentConfig::delete("reviewer").unwrap();
        assert!(std::fs::symlink_metadata(&modern).is_err());
        assert!(legacy.exists());

        // With no modern entry, the legacy file is deleted.
        AgentConfig::delete("reviewer").unwrap();
        assert!(!legacy.exists());

        // A readable modern file wins over a legacy one.
        std::fs::write(&legacy, "{}").unwrap();
        std::fs::write(&modern, "{}").unwrap();
        AgentConfig::delete("reviewer").unwrap();
        assert!(!modern.exists());
        assert!(legacy.exists());

        AgentConfig::delete("reviewer").unwrap();
        let error = AgentConfig::delete("reviewer").expect_err("nothing left to delete");
        assert!(error.to_string().contains("does not exist"), "{error}");
    }

    #[test]
    fn a_non_object_agent_config_is_an_error_not_a_panic() {
        let path = Path::new("/home/me/.config/shai/agents/reviewer.config.json");
        for (json, kind) in [
            ("[]", "array"),
            ("\"str\"", "string"),
            ("123", "number"),
            ("null", "null"),
            ("true", "boolean"),
        ] {
            let value: serde_json::Value = serde_json::from_str(json).unwrap();
            let error = agent_config_from_value(value, Ok(ShaiConfig::default()), Some(path))
                .map(|_| ())
                .expect_err("non-object agent JSON must not panic or load");
            let message = error.to_string();
            assert!(
                message.contains("reviewer.config.json"),
                "{json}: {message}"
            );
            assert!(message.contains("could not be loaded"), "{json}: {message}");
            assert!(message.contains(kind), "{json}: {message}");
            assert!(message.contains("expected an object"), "{json}: {message}");
        }
    }

    #[test]
    fn load_with_primary_uses_the_startup_snapshot_when_auth_is_broken() {
        let _guard = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = prompt_env();
        let dir = tempfile::TempDir::new().unwrap();
        let shai = dir.path().join("shai");
        std::fs::create_dir_all(shai.join("agents")).unwrap();
        std::fs::write(shai.join("auth.config.json"), "{ this is not json").unwrap();
        std::fs::write(
            shai.join("agents").join("reviewer.config.json"),
            r#"{"name": "reviewer", "description": "needs the auth config"}"#,
        )
        .unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        let load_error = AgentConfig::load("reviewer")
            .map(|_| ())
            .expect_err("a broken auth config must not load this agent");
        let message = load_error.to_string();
        assert!(message.contains("auth.config.json"), "{message}");

        let snapshot: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"snapshot-model","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        let loaded = AgentConfig::load_with_primary("reviewer", Some(&snapshot)).unwrap();
        assert_eq!(loaded.llm_provider.provider, "openai");
        assert_eq!(loaded.llm_provider.model, "snapshot-model");
    }

    #[test]
    fn explicit_provider_is_anonymous_ovh_uses_the_effective_key() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("OVH_API_KEY");
        std::env::remove_var("OVH_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        let agents = dir.path().join("shai").join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        std::fs::write(
            agents.join("none.config.json"),
            r#"{"name":"none","description":"x"}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::explicit_provider_is_anonymous_ovh("none"),
            None
        );
        assert!(!AgentConfig::has_explicit_llm_provider("none"));

        std::fs::write(
            agents.join("keyed.config.json"),
            r#"{"name":"keyed","description":"x","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::explicit_provider_is_anonymous_ovh("keyed"),
            Some(false)
        );
        assert!(AgentConfig::has_explicit_llm_provider("keyed"));

        std::fs::write(
            agents.join("anon.config.json"),
            r#"{"name":"anon","description":"x","llm_provider":{"provider":"ovhcloud","env_vars":{},"model":"qwen","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::explicit_provider_is_anonymous_ovh("anon"),
            Some(true)
        );

        match previous {
            Some(value) => std::env::set_var("OVH_API_KEY", value),
            None => std::env::remove_var("OVH_API_KEY"),
        }
    }

    #[test]
    fn own_resolved_auth_uses_only_the_agent_file_and_ignores_env_and_primary_keys() {
        use super::NamedAgentOwnAuth;
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let prev_ovh = std::env::var_os("OVH_API_KEY");
        let prev_openai = std::env::var_os("OPENAI_API_KEY");
        std::env::set_var("OVH_API_KEY", "env-ovh-key");
        std::env::set_var("OPENAI_API_KEY", "env-openai-key");

        let dir = tempfile::TempDir::new().unwrap();
        let agents = dir.path().join("shai").join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        // A keyed primary on disk must not change the classification.
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        std::fs::write(
            agents.join("inherits.config.json"),
            r#"{"name":"inherits","description":"x"}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("inherits"),
            NamedAgentOwnAuth::InheritsPrimary
        );

        std::fs::write(
            agents.join("keyed.config.json"),
            r#"{"name":"keyed","description":"x","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"file-k"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("keyed"),
            NamedAgentOwnAuth::Keyed
        );

        std::fs::write(
            agents.join("keyless.config.json"),
            r#"{"name":"keyless","description":"x","llm_provider":{"provider":"openai","env_vars":{},"model":"gpt-4o","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("keyless"),
            NamedAgentOwnAuth::Keyless,
            "an env-only OPENAI_API_KEY must not make the agent keyed"
        );

        std::fs::write(
            agents.join("anon.config.json"),
            r#"{"name":"anon","description":"x","llm_provider":{"provider":"ovhcloud","env_vars":{},"model":"qwen","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("anon"),
            NamedAgentOwnAuth::AnonymousOvh,
            "an env-only OVH_API_KEY must not make anonymous OVH keyed"
        );

        std::fs::write(
            agents.join("blank.config.json"),
            r#"{"name":"blank","description":"x","llm_provider":{"provider":"ovhcloud","env_vars":{"OVH_API_KEY":"  "},"model":"qwen","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("blank"),
            NamedAgentOwnAuth::AnonymousOvh
        );

        std::fs::write(
            agents.join("cross-ovh.config.json"),
            r#"{"name":"cross-ovh","description":"x","llm_provider":{"provider":"ovhcloud","env_vars":{"OPENAI_API_KEY":"x"},"model":"qwen","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("cross-ovh"),
            NamedAgentOwnAuth::AnonymousOvh,
            "an unrelated *_API_KEY must not make ovhcloud keyed"
        );

        std::fs::write(
            agents.join("wrong-openai.config.json"),
            r#"{"name":"wrong-openai","description":"x","llm_provider":{"provider":"openai","env_vars":{"ANTHROPIC_API_KEY":"x"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("wrong-openai"),
            NamedAgentOwnAuth::Keyless,
            "a wrong-name key must not make a non-OVH provider keyed"
        );

        std::fs::write(
            agents.join("empty-openai.config.json"),
            r#"{"name":"empty-openai","description":"x","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":""},"model":"gpt-4o","tool_method":"FunctionCall"}}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::own_resolved_auth("empty-openai"),
            NamedAgentOwnAuth::Keyless,
            "an empty own key must not make the agent keyed"
        );

        match prev_ovh {
            Some(value) => std::env::set_var("OVH_API_KEY", value),
            None => std::env::remove_var("OVH_API_KEY"),
        }
        match prev_openai {
            Some(value) => std::env::set_var("OPENAI_API_KEY", value),
            None => std::env::remove_var("OPENAI_API_KEY"),
        }
    }

    #[test]
    fn explicit_anonymous_ovh_agent_is_refused_under_deny_or_invalid_policy() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();

        let prev_ovh = std::env::var_os("OVH_API_KEY");
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("OVH_API_KEY");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        let agents_dir = shai_dir.join("agents");
        std::fs::create_dir_all(&agents_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        let anon_agent = r#"{"name":"anon","description":"x","llm_provider":{"provider":"ovhcloud","env_vars":{},"model":"qwen3-32b","tool_method":"FunctionCall"}}"#;
        let openai_agent = r#"{"name":"keyed","description":"x","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#;
        let anon_path = agents_dir.join("anon.config.json");
        let openai_path = agents_dir.join("keyed.config.json");
        std::fs::write(&anon_path, anon_agent).unwrap();
        std::fs::write(&openai_path, openai_agent).unwrap();

        // a) No auth file + SHAI_ANONYMOUS_FALLBACK=deny:
        // explicit keyless ovhcloud is refused (from_bytes & agent_config_from_value),
        // while explicit openai still loads.
        std::env::set_var("SHAI_ANONYMOUS_FALLBACK", "deny");
        let err = AgentConfig::from_bytes(anon_agent.as_bytes(), &anon_path, None)
            .map(|_| ())
            .expect_err("from_bytes must refuse explicit anonymous OVH under env deny");
        assert!(
            err.downcast_ref::<crate::config::roles::PrimaryConfigError>()
                .is_some_and(|e| e.is_refused_start()),
            "expected PrimaryConfigError, got: {err}"
        );
        let ok_openai = AgentConfig::from_bytes(openai_agent.as_bytes(), &openai_path, None)
            .expect("explicit openai must still load under missing auth + env deny");
        assert_eq!(ok_openai.llm_provider.provider, "openai");

        // b) Auth config has anonymous_fallback: deny (with env unset),
        // both when primary is openai and when primary is anonymous OVH.
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        for auth in [
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
            r#"{"providers":[{"provider":"ovhcloud","env_vars":{},"model":"qwen3-32b","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        ] {
            std::fs::write(shai_dir.join("auth.config.json"), auth).unwrap();
            let err = AgentConfig::from_bytes(anon_agent.as_bytes(), &anon_path, None)
                .map(|_| ())
                .expect_err("from_bytes must refuse explicit anonymous OVH under config deny");
            assert!(
                err.downcast_ref::<crate::config::roles::PrimaryConfigError>()
                    .is_some_and(|e| e.is_refused_start()),
                "expected PrimaryConfigError for auth={auth}, got: {err}"
            );
            AgentConfig::from_bytes(openai_agent.as_bytes(), &openai_path, None)
                .expect("explicit openai must still load when auth has anonymous_fallback=deny");
        }

        // c) Invalid anonymous_fallback policy in env refuses.
        std::fs::remove_file(shai_dir.join("auth.config.json")).unwrap();
        std::env::set_var("SHAI_ANONYMOUS_FALLBACK", "bogus");
        let err = AgentConfig::from_bytes(anon_agent.as_bytes(), &anon_path, None)
            .map(|_| ())
            .expect_err("invalid policy must refuse explicit anonymous OVH");
        assert!(
            err.downcast_ref::<crate::config::roles::PrimaryConfigError>()
                .is_some_and(|e| e.is_refused_start()),
            "expected PrimaryConfigError, got: {err}"
        );

        match prev_ovh {
            Some(v) => std::env::set_var("OVH_API_KEY", v),
            None => std::env::remove_var("OVH_API_KEY"),
        }
        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
    }

    #[test]
    fn from_bytes_refuses_a_keyless_ollama_agent_under_deny() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        let prev_key = std::env::var_os("OLLAMA_API_KEY");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        std::env::set_var("OLLAMA_API_KEY", "env-k");

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        let agents_dir = shai_dir.join("agents");
        std::fs::create_dir_all(&agents_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        std::fs::write(
            shai_dir.join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();

        let keyless = r#"{"name":"local","description":"x","llm_provider":{"provider":"ollama","env_vars":{"OLLAMA_BASE_URL":"http://127.0.0.1:9/v1"},"model":"llama3","tool_method":"FunctionCall"}}"#;
        let inherit = r#"{"name":"helper","description":"no provider"}"#;
        let keyed = r#"{"name":"keyed","description":"x","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#;
        let keyless_path = agents_dir.join("local.config.json");
        let inherit_path = agents_dir.join("helper.config.json");
        let keyed_path = agents_dir.join("keyed.config.json");
        std::fs::write(&keyless_path, keyless).unwrap();
        std::fs::write(&inherit_path, inherit).unwrap();
        std::fs::write(&keyed_path, keyed).unwrap();

        let err = AgentConfig::from_bytes(keyless.as_bytes(), &keyless_path, None)
            .map(|_| ())
            .expect_err("from_bytes must refuse keyless ollama under deny");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "got {err}"
        );
        let err = AgentConfig::from_bytes(inherit.as_bytes(), &inherit_path, None)
            .map(|_| ())
            .expect_err("from_bytes must refuse an inherited provider under deny");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "got {err}"
        );
        AgentConfig::from_bytes(keyed.as_bytes(), &keyed_path, None)
            .expect("keyed agent must still load under deny");

        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        // Prompt mode still loads a keyless ollama agent.
        std::fs::write(
            shai_dir.join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"prompt"}"#,
        )
        .unwrap();
        AgentConfig::from_bytes(keyless.as_bytes(), &keyless_path, None)
            .expect("prompt mode must still load a keyless ollama agent");

        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
        match prev_key {
            Some(v) => std::env::set_var("OLLAMA_API_KEY", v),
            None => std::env::remove_var("OLLAMA_API_KEY"),
        }
    }

    #[test]
    fn try_own_resolved_auth_reports_an_unreadable_agent_file() {
        use super::{deny_situation_for_agent, NamedAgentOwnAuth};
        use crate::config::anonymous_fallback::FallbackSituation;
        use crate::config::config::ShaiConfig;

        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();

        let dir = tempfile::TempDir::new().unwrap();
        let shai = dir.path().join("shai");
        let agents = shai.join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let primary: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();
        std::fs::write(
            shai.join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();

        std::fs::write(agents.join("broken.config.json"), "{ this is not json").unwrap();
        let err = AgentConfig::try_own_resolved_auth("broken")
            .expect_err("an unreadable agent file must be reported");
        assert!(
            err.contains("could not be loaded") && err.contains("broken.config.json"),
            "got {err}"
        );
        let sit = deny_situation_for_agent(Some(&primary), Some("broken"));
        let sit_err = sit.expect_err("deny classification must not hide a broken agent file");
        assert!(
            sit_err.contains("could not be loaded") && sit_err.contains("broken.config.json"),
            "got {sit_err}"
        );
        assert!(
            !sit_err.contains("No config found"),
            "must not report a missing primary, got {sit_err}"
        );

        // A file that parses as JSON but would not load as an agent is
        // reported the same way, not read as keyless or inheriting.
        for (label, body) in [
            (
                "a number",
                r#"{"name":"shape","description":"d","llm_provider":5}"#,
            ),
            (
                "a provider without a model",
                r#"{"name":"shape","description":"d","llm_provider":{"provider":"ollama","env_vars":{},"tool_method":"FunctionCall"}}"#,
            ),
            (
                "env_vars that are not strings",
                r#"{"name":"shape","description":"d","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":1},"model":"m","tool_method":"FunctionCall"}}"#,
            ),
            ("no description", r#"{"name":"shape"}"#),
        ] {
            std::fs::write(agents.join("shape.config.json"), body).unwrap();
            let err = AgentConfig::try_own_resolved_auth("shape")
                .expect_err("a schema-invalid agent file must be reported");
            assert!(
                err.contains("could not be loaded") && err.contains("shape.config.json"),
                "{label}: got {err}"
            );
            let sit_err = deny_situation_for_agent(None, Some("shape"))
                .expect_err("deny classification must report the load error");
            assert!(
                !sit_err.contains("No config found"),
                "{label}: got {sit_err}"
            );
        }
        // Well-formed files still classify.
        std::fs::write(
            agents.join("inherits.config.json"),
            r#"{"name":"inherits","description":"d"}"#,
        )
        .unwrap();
        assert_eq!(
            AgentConfig::try_own_resolved_auth("inherits").unwrap(),
            NamedAgentOwnAuth::InheritsPrimary
        );

        assert_eq!(
            AgentConfig::try_own_resolved_auth("missing").unwrap(),
            NamedAgentOwnAuth::InheritsPrimary
        );
        assert_eq!(
            deny_situation_for_agent(Some(&primary), Some("missing")).unwrap(),
            FallbackSituation::MissingConfig
        );
    }

    #[test]
    fn shape_errors_name_the_file_and_field_without_quoting_values() {
        use super::{deny_situation_for_agent, AgentConfig};

        const FAKE: &str = "sk-test-FAKE-0000";
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();

        let dir = tempfile::TempDir::new().unwrap();
        let agents = dir.path().join("shai").join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        for (label, body, field) in [
            (
                "llm_provider is a string",
                r#"{"name":"leak","description":"d","llm_provider":"sk-test-FAKE-0000"}"#,
                "llm_provider: invalid type: expected struct AgentProviderConfig",
            ),
            (
                "env_vars is a string",
                r#"{"name":"leak","description":"d","llm_provider":{"provider":"openai","env_vars":"sk-test-FAKE-0000","model":"m","tool_method":"FunctionCall"}}"#,
                "llm_provider.env_vars: invalid type: expected a map",
            ),
            (
                "tool_method is an unknown variant",
                r#"{"name":"leak","description":"d","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"m","tool_method":"sk-test-FAKE-0000"}}"#,
                "llm_provider.tool_method: unknown variant, expected",
            ),
            (
                "tool_method variant contains the separator",
                r#"{"name":"leak","description":"d","llm_provider":{"provider":"openai","env_vars":{},"model":"m","tool_method":"sk-test-FAKE-0000, expected `x`"}}"#,
                "llm_provider.tool_method: unknown variant",
            ),
            (
                "an env_vars key that looks like a secret",
                r#"{"name":"leak","description":"d","llm_provider":{"provider":"openai","env_vars":{"sk-test-FAKE-0000":5},"model":"m","tool_method":"FunctionCall"}}"#,
                "llm_provider.env_vars.<entry>: invalid type: expected a string",
            ),
        ] {
            std::fs::write(agents.join("leak.config.json"), body).unwrap();
            let err = AgentConfig::try_own_resolved_auth("leak")
                .expect_err("a schema-invalid agent file must be reported");
            let sit_err = deny_situation_for_agent(None, Some("leak"))
                .expect_err("deny classification must report the load error");
            for (which, text) in [
                ("Display", err.to_string()),
                ("Debug", format!("{err:?}")),
                ("classification Display", sit_err.to_string()),
                ("classification Debug", format!("{sit_err:?}")),
            ] {
                assert!(
                    !text.contains(FAKE),
                    "{label}: {which} must not quote the file's value, got {text}"
                );
                assert!(
                    text.contains("leak.config.json") && text.contains("could not be loaded"),
                    "{label}: {which} names the file, got {text}"
                );
                assert!(
                    text.contains(field),
                    "{label}: {which} names the field and the problem ({field}), got {text}"
                );
            }
        }
    }

    #[test]
    fn deserializing_an_agent_config_without_llm_provider_is_an_error() {
        // A bare deserialize (not through `agent_config_from_value`) must not
        // read the auth config or fill in a provider on its own: the broken,
        // missing and `deny` cases are decided where the policy is applied.
        let json = r#"{"name":"reviewer","description":"a named agent"}"#;
        let error = serde_json::from_str::<AgentConfig>(json)
            .expect_err("omitting llm_provider must not deserialize");
        let message = error.to_string();
        assert!(message.contains("llm_provider"), "{message}");
    }
}

#[cfg(test)]
mod builtin_tool_name_validation_tests {
    use super::{agent_config_from_value, validate_agent_shape};
    use crate::config::config::ShaiConfig;
    use crate::tools::TOOL_NAMES;

    const FAKE_TOOL_NAME: &str = "sk-test-FAKE-0000";

    /// Holds `ENV_TEST_LOCK` with `SHAI_ANONYMOUS_FALLBACK` unset (restored on drop).
    struct PromptEnv {
        previous: Option<std::ffi::OsString>,
        _lock: tokio::sync::MutexGuard<'static, ()>,
    }

    impl Drop for PromptEnv {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
                None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
            }
        }
    }

    fn prompt_env() -> PromptEnv {
        let lock = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        PromptEnv {
            previous,
            _lock: lock,
        }
    }

    fn keyed_primary() -> ShaiConfig {
        serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap()
    }

    fn agent_with_builtin(tools_builtin: &str) -> serde_json::Value {
        serde_json::from_str(&format!(
            r#"{{
                "name": "tools-test",
                "description": "builtin validation",
                "llm_provider": {{
                    "provider": "openai",
                    "env_vars": {{"OPENAI_API_KEY": "k"}},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }},
                "tools": {{ "builtin": {tools_builtin} }}
            }}"#
        ))
        .unwrap()
    }

    #[test]
    fn explicit_builtin_tool_names_load() {
        let _env = prompt_env();
        let loaded = agent_config_from_value(
            agent_with_builtin(r#"["read", "bash"]"#),
            Ok(keyed_primary()),
            None,
        )
        .unwrap();
        assert_eq!(loaded.tools.builtin, vec!["read", "bash"]);
    }

    #[test]
    fn empty_builtin_list_loads() {
        let _env = prompt_env();
        let loaded =
            agent_config_from_value(agent_with_builtin("[]"), Ok(keyed_primary()), None).unwrap();
        assert!(loaded.tools.builtin.is_empty());
    }

    #[test]
    fn wildcard_builtin_skips_name_validation() {
        let _env = prompt_env();
        let loaded =
            agent_config_from_value(agent_with_builtin(r#"["*"]"#), Ok(keyed_primary()), None)
                .unwrap();
        assert_eq!(loaded.tools.builtin, vec!["*"]);
    }

    #[test]
    fn unknown_builtin_tool_is_rejected_at_load_with_valid_names() {
        let _env = prompt_env();
        let error = agent_config_from_value(
            agent_with_builtin(r#"["not_a_real_tool"]"#),
            Ok(keyed_primary()),
            None,
        )
        .map(|_| ())
        .expect_err("unknown builtin must fail at load");
        let message = error.to_string();
        assert!(
            message.contains("tools.builtin[0]"),
            "names index not value: {message}"
        );
        assert!(
            !message.contains("not_a_real_tool"),
            "must not echo file value: {message}"
        );
        assert!(
            message.contains("known built-in tools are:"),
            "lists valid names: {message}"
        );
        assert!(
            message.contains(TOOL_NAMES[0]),
            "includes at least one valid name: {message}"
        );
    }

    #[test]
    fn load_error_does_not_echo_secret_like_builtin_names() {
        let _env = prompt_env();
        let tools_builtin = format!(r#"["{FAKE_TOOL_NAME}"]"#);
        let error = agent_config_from_value(
            agent_with_builtin(&tools_builtin),
            Ok(keyed_primary()),
            None,
        )
        .map(|_| ())
        .expect_err("fake-looking builtin name must fail at load");
        let message = error.to_string();
        assert!(
            !message.contains(FAKE_TOOL_NAME),
            "must not echo file value: {message}"
        );
        assert!(
            message.contains("tools.builtin[0]"),
            "names index: {message}"
        );
    }

    #[test]
    fn validate_agent_shape_rejects_unknown_builtin_by_index() {
        let _env = prompt_env();
        let value = agent_with_builtin(r#"["bogus_tool"]"#);
        let error = validate_agent_shape(&value).expect_err("shape validation must reject unknown");
        assert!(error.contains("tools.builtin[0]"), "names index: {error}");
        assert!(
            !error.contains("bogus_tool"),
            "must not echo file value: {error}"
        );
        assert!(error.contains("known built-in tools are:"));
    }

    #[test]
    fn wildcard_with_unknown_entry_still_errors_at_index() {
        let _env = prompt_env();
        let error = agent_config_from_value(
            agent_with_builtin(r#"["*", "bogus"]"#),
            Ok(keyed_primary()),
            None,
        )
        .map(|_| ())
        .expect_err("unknown entry after wildcard must fail");
        let message = error.to_string();
        assert!(
            message.contains("tools.builtin[1]"),
            "names wildcard companion index: {message}"
        );
        assert!(
            !message.contains("bogus"),
            "must not echo file value: {message}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_running_defaults_to_four_and_reads_from_the_config() {
        let tools: AgentTools = serde_json::from_str(r#"{"builtin": ["*"]}"#).unwrap();
        assert_eq!(tools.task.max_running, 4);
        let tools: AgentTools =
            serde_json::from_str(r#"{"builtin": ["*"], "task": {"max_running": 2}}"#).unwrap();
        assert_eq!(tools.task.max_running, 2);
        assert_eq!(AgentTools::default().task, TaskToolConfig::default());
    }

    #[test]
    fn a_wrong_task_setting_is_named_by_its_path() {
        let value: serde_json::Value = serde_json::from_str(
            r#"{"name":"a","description":"d","llm_provider":{"provider":"openai","env_vars":{},"model":"m","tool_method":"FunctionCall"},"tools":{"builtin":["*"],"task":{"max_running":"sk-test-FAKE-0000"}}}"#,
        )
        .unwrap();
        let err = deserialize_agent_shape(&value, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("tools.task.max_running"), "{err}");
        assert!(!err.contains("<entry>"), "{err}");
        assert!(!err.contains("sk-test-FAKE-0000"), "{err}");
    }

    #[test]
    fn validate_compaction_config_bounds_and_defaults() {
        let base = serde_json::json!({
            "name": "coder",
            "description": "test"
        });
        assert!(validate_agent_shape(&base).is_ok());

        for bad in [
            serde_json::json!({"name": "c", "description": "d", "compaction": {"max_context_tokens": 0}}),
            serde_json::json!({"name": "c", "description": "d", "compaction": {"summarize_threshold_percent": 49}}),
            serde_json::json!({"name": "c", "description": "d", "compaction": {"summarize_threshold_percent": 96}}),
            serde_json::json!({"name": "c", "description": "d", "compaction": {"summarize_timeout_secs": 0}}),
            serde_json::json!({"name": "c", "description": "d", "compaction": {"summarize_role": "   "}}),
        ] {
            assert!(
                validate_agent_shape(&bad).is_err(),
                "expected invalid compaction config to fail: {bad}"
            );
        }

        let valid = serde_json::json!({
            "name": "c",
            "description": "d",
            "compaction": {
                "auto_summarize": true,
                "max_context_tokens": 128000,
                "summarize_threshold_percent": 80,
                "keep_recent_tokens": 20000,
                "summarize_role": "summary",
                "summarize_timeout_secs": 120
            }
        });
        assert!(validate_agent_shape(&valid).is_ok());
    }
}
