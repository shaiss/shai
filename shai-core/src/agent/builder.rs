use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
use shai_llm::LlmClient;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

use super::claims::ClaimManager;
use super::AgentCore;
use super::AgentError;
use super::Brain;
use crate::agent::agent::ToolContext;
use crate::config::agent::{AgentConfig, CompactionConfig, VerificationConfig};
use crate::config::config::ShaiConfig;
use crate::runners::coder::CoderBrain;
use crate::tools::mcp::mcp_oauth::signin_oauth;
use crate::tools::skills::SkillTool;
use crate::tools::{
    create_mcp_client, create_tool, get_mcp_tools, AnyTool, FsOperationLog, McpConfig,
    McpServerStatus, TodoStorage, TOOL_NAMES,
};

use tracing::{debug, warn};

/// The hook runner for a primary config result.
///
/// A loaded config gives its own hooks. A missing config has none. Any
/// other recorded failure (unreadable or invalid file, refused startup)
/// leaves the hooks unknown, so tool calls are denied.
///
/// `primary` is the startup result the caller recorded. The auth file is
/// not read again here: it may have changed since startup, and rereading it
/// could drop the hooks of a recorded `AnonymousDenied` or `Invalid` state.
pub fn hooks_from_primary_result(
    primary: Result<&ShaiConfig, &crate::config::roles::PrimaryConfigError>,
) -> crate::hooks::HookRunner {
    use crate::config::roles::PrimaryConfigError;
    match primary {
        Ok(config) => crate::hooks::HookRunner::from_config(config),
        Err(PrimaryConfigError::Missing) => crate::hooks::HookRunner::disabled(),
        // AnonymousDenied means the auth file loaded and policy then refused
        // anonymous OVH. The hooks of that loaded file were kept with the
        // recorded result, so use them without reading the file again.
        Err(PrimaryConfigError::AnonymousDenied(_, Some(hooks))) => {
            crate::hooks::HookRunner::from_hooks_section(hooks)
        }
        Err(_) => crate::hooks::HookRunner::invalid(
            "the auth config could not be loaded at startup, so its hooks are unknown",
        ),
    }
}

/// The hooks for a primary result that was loaded fresh from disk while the
/// agent was built (no startup snapshot was supplied).
///
/// A loaded config gives its own hooks. A missing config has none. For any
/// other failure the file was just read, so the on-disk loader decides: no
/// hooks unless the file is unreadable or its hooks are invalid or
/// mentioned but unloadable.
fn hooks_from_fresh_primary_result(
    primary: Result<&ShaiConfig, &crate::config::roles::PrimaryConfigError>,
) -> crate::hooks::HookRunner {
    use crate::config::roles::PrimaryConfigError;
    match primary {
        // The fresh load resolved the file through the live XDG_CONFIG_HOME
        // and HOME, which a provider export may have changed. The hooks come
        // from the location the user started shai with instead.
        Ok(_) => crate::hooks::HookRunner::from_user_config(),
        Err(PrimaryConfigError::Missing) => crate::hooks::HookRunner::disabled(),
        Err(_) => crate::hooks::HookRunner::from_user_config(),
    }
}

/// Builder for AgentCore
pub struct AgentBuilder {
    pub session_id: String,
    pub brain: Box<dyn Brain>,
    pub goal: Option<String>,
    pub trace: Vec<ChatMessage>,
    pub available_tools: Vec<Box<dyn AnyTool>>,
    pub permissions: ClaimManager,
    pub compaction_config: CompactionConfig,
    pub verification_config: VerificationConfig,
    pub fs_operation_log: Arc<FsOperationLog>,
    pub working_dir: Option<String>,
    pub todo_storage: Option<Arc<TodoStorage>>,
    pub mcp_status: Vec<McpServerStatus>,
    /// Tools already in use by another agent, added as they are (a
    /// subagent shares its parent's built-in tools).
    pub shared_tools: Vec<Arc<dyn AnyTool>>,
    redaction_secrets: Vec<(String, String)>,
    /// Configured provider values that the agent keeps out of the model it
    /// reports, from every configured provider.
    display_secrets: Vec<String>,
    /// Hooks to run around tool calls. `None`: the hooks of the user's own
    /// auth config, read when the agent is built.
    hooks: Option<crate::hooks::HookRunner>,
}

impl AgentBuilder {
    /// Create a new AgentBuilder with an optional config name
    /// If None, creates a default agent with LLM from ShaiConfig
    /// If Some(name), loads agent from config file
    pub async fn create(config_name: Option<String>) -> Result<Self, AgentError> {
        Self::create_with_primary(config_name, None).await
    }

    /// [`AgentBuilder::create`], using an already-loaded auth config so the
    /// file is not read again (the HTTP server passes the startup snapshot).
    pub async fn create_with_primary(
        config_name: Option<String>,
        primary: Option<&ShaiConfig>,
    ) -> Result<Self, AgentError> {
        match config_name {
            Some(name) => {
                let config = AgentConfig::load_with_primary(&name, primary).map_err(|e| {
                    if let Some(primary_err) =
                        e.downcast_ref::<crate::config::roles::PrimaryConfigError>()
                    {
                        AgentError::PrimaryConfig(primary_err.clone())
                    } else {
                        AgentError::ConfigurationError(format!(
                            "Failed to load agent '{}': {}",
                            name, e
                        ))
                    }
                })?;
                Self::from_config_with_primary(config, primary).await
            }
            None => Self::default_from(primary).await,
        }
    }

    /// [`AgentBuilder::create_with_primary`] with the startup result the
    /// caller recorded, which may be a primary that was missing under
    /// `deny`. That result is used for both loading and construction, so the
    /// auth file is not read again. `None` reads it.
    pub async fn create_with_primary_result(
        config_name: Option<String>,
        primary: Option<Result<&ShaiConfig, &crate::config::roles::PrimaryConfigError>>,
    ) -> Result<Self, AgentError> {
        let primary = match primary {
            Some(Ok(config)) => return Self::create_with_primary(config_name, Some(config)).await,
            Some(Err(error)) => error,
            None => return Self::create_with_primary(config_name, None).await,
        };
        let Some(name) = config_name else {
            // No agent of its own: the primary it would run on was refused.
            return Err(AgentError::PrimaryConfig(primary.clone()));
        };
        let config =
            AgentConfig::load_with_primary_result(&name, Some(Err(primary))).map_err(|e| {
                if let Some(primary_err) =
                    e.downcast_ref::<crate::config::roles::PrimaryConfigError>()
                {
                    AgentError::PrimaryConfig(primary_err.clone())
                } else {
                    AgentError::ConfigurationError(format!(
                        "Failed to load agent '{}': {}",
                        name, e
                    ))
                }
            })?;
        Self::from_config_with_primary_result(config, Some(Err(primary))).await
    }

    /// Create a default AgentBuilder using ShaiConfig LLM and default tools
    pub async fn default() -> Result<Self, AgentError> {
        Self::default_from(None).await
    }

    /// [`AgentBuilder::default`] from an already-loaded config, or a fresh
    /// [`ShaiConfig::primary`] load if none is passed.
    pub async fn default_from(primary: Option<&ShaiConfig>) -> Result<Self, AgentError> {
        // Same rule as the TUI and headless mode: the built-in default is
        // used only when there is no config file. A file that is there and
        // cannot be read is an error, never a silent fallback.
        //
        // Capture the hooks now, as part of the initial load, before the
        // client is built: the auth file could change meanwhile. A supplied
        // snapshot keeps its own hooks. A fresh load keeps its own hooks
        // only when it actually read the file at the trusted location, as
        // recorded by the load itself. Otherwise (a synthesized default, a
        // missing or unreadable file, or a redirected path) the hooks come
        // from the trusted location through the fail-closed loader.
        let (config, hooks) = match primary {
            Some(_) => {
                let config = ShaiConfig::from_snapshot_or_primary(primary)
                    .map_err(AgentError::PrimaryConfig)?;
                let hooks = crate::hooks::HookRunner::from_config(&config);
                (config, hooks)
            }
            None => {
                let (config, provenance) = ShaiConfig::primary_with_provenance();
                let config = config.map_err(AgentError::PrimaryConfig)?;
                let hooks = if crate::hooks::fresh_load_hooks_are_trusted(&provenance) {
                    crate::hooks::HookRunner::from_config(&config)
                } else {
                    crate::hooks::HookRunner::from_user_config()
                };
                (config, hooks)
            }
        };
        let (llm_client, model) = config.get_llm_from_config().await.map_err(|e| {
            AgentError::ConfigurationError(format!("Failed to get LLM from config: {}", e))
        })?;
        Ok(Self::default_with_llm(Arc::new(llm_client), model)
            .with_config_display_secrets(Some(&config))
            .hooks(hooks))
    }

    /// Like [`AgentBuilder::default`], on an LLM client the caller already
    /// built, so that the config is not loaded again.
    pub fn default_with_llm(llm_client: Arc<LlmClient>, model: String) -> Self {
        // Create default brain
        let brain = Box::new(CoderBrain::new(llm_client, model));

        // Create default toolbox (using ToolConfig from shai-cli)
        // For now, create basic tools - we can expand this later
        let fs_log = Arc::new(FsOperationLog::new());
        let (tools, todo_storage) = Self::create_default_tools(fs_log.clone());

        Self::with_brain(brain)
            .tools(tools)
            .set_todo_storage(todo_storage)
    }

    /// Create AgentBuilder with a specific brain
    pub fn with_brain(brain: Box<dyn Brain>) -> Self {
        Self {
            session_id: Uuid::new_v4().to_string(),
            brain,
            goal: None,
            trace: vec![],
            available_tools: vec![],
            permissions: ClaimManager::new(),
            compaction_config: CompactionConfig::default(),
            verification_config: VerificationConfig::default(),
            fs_operation_log: Arc::new(FsOperationLog::new()),
            working_dir: None,
            todo_storage: None,
            mcp_status: Vec::new(),
            shared_tools: Vec::new(),
            redaction_secrets: Vec::new(),
            display_secrets: Vec::new(),
            hooks: None,
        }
    }

    /// Create a builder for a sub-agent that inherits shared state from a parent `ToolContext`.
    ///
    /// Sub-agents get their own `trace`, `tool_cache`, and `tool_budget` (fresh copies),
    /// but share `claims`, `todo_storage`, and `fs_operation_log` with the parent.
    pub async fn for_sub_agent(parent: &ToolContext, brain: Box<dyn Brain>) -> Self {
        let permissions = parent.claims.read().await.clone();
        Self {
            session_id: Uuid::new_v4().to_string(),
            brain,
            goal: None,
            trace: vec![],
            available_tools: vec![],
            permissions,
            compaction_config: parent.compaction_config.clone(),
            verification_config: parent.verification_config.clone(),
            fs_operation_log: parent.fs_operation_log.clone(),
            working_dir: parent.working_dir.clone(),
            todo_storage: Some(parent.todo_storage.clone()),
            mcp_status: Vec::new(),
            shared_tools: Vec::new(),
            redaction_secrets: Vec::new(),
            display_secrets: Vec::new(),
            hooks: Some(parent.hooks.clone()),
        }
    }

    /// Set the todo_storage
    pub fn set_todo_storage(mut self, todo_storage: Arc<TodoStorage>) -> Self {
        self.todo_storage = Some(todo_storage);
        self
    }

    /// Create default set of tools
    pub fn create_default_tools(
        fs_log: Arc<FsOperationLog>,
    ) -> (Vec<Box<dyn AnyTool>>, Arc<TodoStorage>) {
        let todo_storage = Arc::new(TodoStorage::new());
        let exclude_patterns = CompactionConfig::default().find_exclude_patterns.clone();

        let tools: Vec<Box<dyn AnyTool>> = TOOL_NAMES
            .iter()
            .filter_map(|name| {
                create_tool(
                    name,
                    fs_log.clone(),
                    todo_storage.clone(),
                    &exclude_patterns,
                    &crate::tools::BashToolConfig::default(),
                )
            })
            .collect();

        (tools, todo_storage)
    }
}

impl AgentBuilder {
    pub fn id(mut self, session_id: &str) -> Self {
        self.session_id = session_id.to_string();
        self
    }

    pub fn brain(mut self, brain: Box<dyn Brain>) -> Self {
        self.brain = brain;
        self
    }

    pub fn goal(mut self, goal: &str) -> Self {
        self.goal = Some(goal.to_string());
        self
    }

    pub fn with_traces(mut self, trace: Vec<ChatMessage>) -> Self {
        self.trace = trace;
        self
    }

    pub fn tools(mut self, available_tools: Vec<Box<dyn AnyTool>>) -> Self {
        self.available_tools = available_tools;
        self
    }

    /// Add tool instances that are already shared with another agent.
    ///
    /// A `TaskTool`, `TaskWaitTool` or `TaskCancelTool` is bound to the one
    /// agent that runs it, so it cannot be shared: one passed here is
    /// ignored with a warning when the agent is built.
    pub fn shared_tools(mut self, tools: Vec<Arc<dyn AnyTool>>) -> Self {
        self.shared_tools = tools;
        self
    }

    pub fn permissions(mut self, permissions: ClaimManager) -> Self {
        self.permissions = permissions;
        self
    }

    pub fn working_dir(mut self, working_dir: impl Into<String>) -> Self {
        self.working_dir = Some(working_dir.into());
        self
    }

    /// Enable sudo mode - bypasses all permission checks
    pub fn sudo(mut self) -> Self {
        self.permissions.sudo();
        self
    }

    /// Permissions for an agent that runs without anyone to answer a prompt
    /// (headless CLI, HTTP server). Tools that only read run; every other
    /// tool is denied immediately. `allow_all` (`--yes`) grants everything.
    pub fn headless_permissions(mut self, allow_all: bool) -> Self {
        self.permissions.non_interactive();
        if allow_all {
            self.permissions.sudo();
        } else {
            self.permissions.no_sudo();
        }
        self
    }

    /// Build the AgentCore with required runtime fields
    pub fn build(mut self) -> AgentCore {
        if let Some(goal) = self.goal {
            self.trace.push(ChatMessage::User {
                content: ChatMessageContent::Text(goal.clone()),
                name: None,
            });
        }

        let todo_storage = self
            .todo_storage
            .unwrap_or_else(|| Arc::new(TodoStorage::new()));

        let mut agent = AgentCore::new(
            self.session_id.clone(),
            self.brain,
            self.trace,
            self.available_tools,
            self.permissions,
            self.compaction_config,
            self.verification_config,
            self.fs_operation_log,
            self.working_dir,
            todo_storage,
        );
        // One `task` tool per agent, and one of each companion: they are
        // bound to the first `task` tool's background tasks, so a second
        // one would start tasks its `task_wait` cannot find.
        let mut seen = [false; 3];
        agent.tool_ctx.available_tools.retain(|t| {
            let any = t.as_any();
            let kind = if any.downcast_ref::<crate::tools::TaskTool>().is_some() {
                0
            } else if any.downcast_ref::<crate::tools::TaskWaitTool>().is_some() {
                1
            } else if any.downcast_ref::<crate::tools::TaskCancelTool>().is_some() {
                2
            } else {
                return true;
            };
            if std::mem::replace(&mut seen[kind], true) {
                tracing::warn!(
                    target: "agent::subagent",
                    tool = %t.name(),
                    "an agent has one {} tool; the second one is ignored",
                    t.name()
                );
                return false;
            }
            true
        });
        // A TaskTool holds a link to the agent that runs it, and its
        // companions are bound to that agent's background tasks; sharing one
        // would let a later agent rebind it under the first one, or act on
        // the first one's tasks. Each agent gets its own.
        agent
            .tool_ctx
            .available_tools
            .extend(self.shared_tools.into_iter().filter(|t| {
                let any = t.as_any();
                let bound = any.downcast_ref::<crate::tools::TaskTool>().is_some()
                    || any.downcast_ref::<crate::tools::TaskWaitTool>().is_some()
                    || any.downcast_ref::<crate::tools::TaskCancelTool>().is_some();
                if bound {
                    tracing::warn!(
                        target: "agent::subagent",
                        tool = %t.name(),
                        "a task tool cannot be shared between agents; ignored"
                    );
                }
                !bound
            }));
        agent.redaction_secrets = self.redaction_secrets;
        agent.display_secrets = self.display_secrets;
        agent.tool_ctx.hooks = self.hooks.unwrap_or_else(|| {
            // Unit tests must not pick up a developer auth config, or a
            // config another test points XDG_CONFIG_HOME at. Tests that
            // care about hooks set them with `.hooks(...)`.
            #[cfg(test)]
            {
                crate::hooks::HookRunner::disabled()
            }
            #[cfg(not(test))]
            {
                crate::hooks::HookRunner::from_user_config()
            }
        });
        agent
    }

    /// Run these hooks around tool calls instead of the ones in the user's
    /// auth config.
    pub fn hooks(mut self, hooks: crate::hooks::HookRunner) -> Self {
        self.hooks = Some(hooks);
        self
    }

    /// Also keep the configured provider values of the given config out of
    /// the model the agent reports.
    pub fn with_config_display_secrets(mut self, config: Option<&ShaiConfig>) -> Self {
        for value in crate::config::model_switch::provider_secret_values(config) {
            if !self.display_secrets.contains(&value) {
                self.display_secrets.push(value);
            }
        }
        self
    }

    /// Create an AgentBuilder from an AgentConfig
    pub async fn from_config(config: AgentConfig) -> Result<Self, AgentError> {
        Self::from_config_with_primary(config, None).await
    }

    async fn from_config_with_primary(
        config: AgentConfig,
        primary: Option<&ShaiConfig>,
    ) -> Result<Self, AgentError> {
        Self::from_config_with_primary_result(config, primary.map(Ok)).await
    }

    /// [`AgentBuilder::from_config`], checking `anonymous_fallback` against a
    /// startup snapshot the caller already resolved (including a primary
    /// that was recorded as missing) instead of reading the auth config
    /// again. `None` reads it, as [`AgentBuilder::from_config`] does.
    pub async fn from_config_with_primary_result(
        mut config: AgentConfig,
        primary: Option<Result<&ShaiConfig, &crate::config::roles::PrimaryConfigError>>,
    ) -> Result<Self, AgentError> {
        let loaded;
        let primary_res = match primary {
            Some(snapshot) => snapshot,
            None => {
                loaded = crate::config::roles::PrimaryConfigError::policy_source(
                    ShaiConfig::load_for_roles(),
                );
                loaded.as_ref()
            }
        };
        ShaiConfig::enforce_provider_anonymous_fallback(
            &config.llm_provider.provider,
            &config.llm_provider.env_vars,
            primary_res,
        )?;

        // Same resolution as a primary replacement: original user env, then
        // this agent's env_vars, and the model from the agent file. Do not
        // use create_provider, which would inherit a live primary's export.
        config.check_provider_env().map_err(AgentError::LlmError)?;
        let resolved_env = ShaiConfig::env_vars_for_llm(&config.llm_provider.env_vars);
        let llm_client =
            LlmClient::create_provider_from_map(&config.llm_provider.provider, &resolved_env)
                .map_err(|e| {
                    AgentError::LlmError(format!(
                        "Failed to create {} client: {e}",
                        config.llm_provider.provider
                    ))
                })?;
        let model = config.llm_provider.model.clone();
        let llm_client = Arc::new(llm_client);

        // Create brain with custom system prompt and temperature
        let brain = Box::new(CoderBrain::with_custom_prompt(
            llm_client.clone(),
            model,
            config.system_prompt.clone(),
            config.temperature,
        ));

        // Create tools
        let fs_log = Arc::new(FsOperationLog::new());
        let (tools, todo_storage, mcp_status) =
            Self::create_tools_from_config(&mut config, fs_log.clone()).await?;

        // Display available tools by category
        let mut tool_groups: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();

        for tool in &tools {
            let group_name = tool.group().unwrap_or("unknown").to_string();
            tool_groups.entry(group_name).or_default().push(tool.name());
        }

        // Display builtin tools first
        if let Some(builtin_tools) = tool_groups.remove("builtin") {
            debug!(target: "agent::builder", "builtin: {}", builtin_tools.join(", "));
        }

        // Display MCP tools
        for (group_name, group_tools) in tool_groups {
            if group_name != "unknown" {
                debug!(target: "agent::builder", "mcp({}): {}", group_name, group_tools.join(", "));
            }
        }

        let mut builder = Self::with_brain(brain);
        // Hooks come from the same primary the policy check used: the
        // startup snapshot when one was supplied, otherwise the file read
        // above. A supplied snapshot is not replaced by reading the auth
        // file again when the agent is built.
        builder.hooks = Some(if primary.is_some() {
            hooks_from_primary_result(primary_res)
        } else {
            hooks_from_fresh_primary_result(primary_res)
        });
        builder.compaction_config = config.compaction.clone();
        builder.verification_config = config.verification.clone();
        builder.fs_operation_log = fs_log;
        builder.mcp_status = mcp_status;
        builder.redaction_secrets = agent_redaction_secrets(&config, &resolved_env);
        // Values from the agent file need not be in the environment: keep
        // them out of provider requests as well.
        remember_agent_secrets(&config.llm_provider.provider, &builder.redaction_secrets);
        builder = builder.with_config_display_secrets(primary_res.ok());
        for value in config.llm_provider.env_vars.values() {
            if !value.is_empty() && !builder.display_secrets.contains(value) {
                builder.display_secrets.push(value.clone());
            }
        }
        Ok(builder
            .tools(tools)
            .set_todo_storage(todo_storage)
            .id(&format!("agent-{}", config.name)))
    }

    /// Create tools from config
    async fn create_tools_from_config(
        config: &mut AgentConfig,
        fs_log: Arc<FsOperationLog>,
    ) -> Result<
        (
            Vec<Box<dyn AnyTool>>,
            Arc<TodoStorage>,
            Vec<McpServerStatus>,
        ),
        AgentError,
    > {
        let mut tools: Vec<Box<dyn AnyTool>> = Vec::new();
        let mut mcp_status: Vec<McpServerStatus> = Vec::new();

        // Create shared storage for todo tools
        let todo_storage = Arc::new(TodoStorage::new());

        // Add builtin tools based on config
        let mut builtin_tools_to_add: Vec<&str> = if config.tools.builtin.contains(&"*".to_string())
        {
            TOOL_NAMES.to_vec()
        } else {
            // Add only specified tools
            config.tools.builtin.iter().map(|s| s.as_str()).collect()
        };
        // A name listed twice gives one tool (two `task` tools would split
        // the background tasks between them).
        let mut listed = std::collections::HashSet::new();
        builtin_tools_to_add.retain(|name| listed.insert(*name));
        let mut excluded: Vec<&str> = config
            .tools
            .builtin_excluded
            .iter()
            .map(|s| s.as_str())
            .collect();
        // `task` brings `task_wait` and `task_cancel` along, in the list and
        // in the exclusions: background subagents need them.
        for list in [&mut builtin_tools_to_add, &mut excluded] {
            if list.contains(&crate::tools::task::TASK_TOOL_NAME) {
                for companion in &crate::tools::task::TASK_TOOL_FAMILY[1..] {
                    if !list.contains(companion) {
                        list.push(companion);
                    }
                }
            }
        }

        for tool_name in builtin_tools_to_add {
            // Skip if tool is in builtin excluded list
            if excluded.contains(&tool_name) {
                continue;
            }

            match create_tool(
                tool_name,
                fs_log.clone(),
                todo_storage.clone(),
                &config.compaction.find_exclude_patterns.clone(),
                &config.tools.bash,
            ) {
                Some(tool) => {
                    if let Some(task) = tool.as_any().downcast_ref::<crate::tools::TaskTool>() {
                        task.set_max_running(config.tools.task.max_running);
                    }
                    tools.push(tool)
                }
                None => {
                    return Err(AgentError::ConfigurationError(format!(
                        "Unknown builtin tool: {}",
                        tool_name
                    )))
                }
            }
        }

        // Add MCP tools
        let mut config_changed = false;
        for (mcp_name, mcp_tool_config) in &mut config.tools.mcp {
            // Try to check OAuth and connect
            let oauth_result = Self::mcp_check_oauth(mcp_name, &mut mcp_tool_config.config).await;

            match oauth_result {
                Ok(oauth_changed) => {
                    if oauth_changed {
                        config_changed = true;
                    }
                }
                Err(e) => {
                    if mcp_tool_config.required {
                        return Err(e);
                    } else {
                        warn!(target: "agent::builder", "MCP '{}' failed to connect: {}. Skipping (not required).", mcp_name, e);
                        mcp_status.push(McpServerStatus {
                            name: mcp_name.clone(),
                            connected: false,
                            tool_count: 0,
                            error: Some(e.to_string()),
                        });
                        continue;
                    }
                }
            }

            // Get all tools from MCP client
            let mcp_client = create_mcp_client(mcp_tool_config.config.clone());
            let mcp_tools_result = get_mcp_tools(mcp_client, mcp_name).await;

            let all_mcp_tools = match mcp_tools_result {
                Ok(tools) => tools,
                Err(e) => {
                    if mcp_tool_config.required {
                        return Err(AgentError::ConfigurationError(format!(
                            "Failed to get tools from MCP '{}': {}",
                            mcp_name, e
                        )));
                    } else {
                        warn!(target: "agent::builder", "MCP '{}' failed to get tools: {}. Skipping (not required).", mcp_name, e);
                        mcp_status.push(McpServerStatus {
                            name: mcp_name.clone(),
                            connected: false,
                            tool_count: 0,
                            error: Some(e.to_string()),
                        });
                        continue;
                    }
                }
            };

            // Count tools before filtering
            let mut added_count = 0;

            // Check if we should add all tools or filter by enabled_tools
            if mcp_tool_config.enabled_tools.contains(&"*".to_string()) {
                // Add all tools from this MCP client (except excluded ones)
                for tool in all_mcp_tools {
                    let tool_name = tool.name();
                    if !mcp_tool_config.excluded_tools.contains(&tool_name) {
                        tools.push(tool);
                        added_count += 1;
                    }
                }
            } else {
                // Filter and add only enabled tools (except excluded ones)
                for tool in all_mcp_tools {
                    let tool_name = tool.name();
                    if mcp_tool_config.enabled_tools.contains(&tool_name)
                        && !mcp_tool_config.excluded_tools.contains(&tool_name)
                    {
                        tools.push(tool);
                        added_count += 1;
                    }
                }

                // Check if all enabled tools were found (only when not using wildcard)
                for enabled_tool in &mcp_tool_config.enabled_tools {
                    let found = tools.iter().any(|t| t.name() == *enabled_tool);
                    if !found {
                        if mcp_tool_config.required {
                            return Err(AgentError::ConfigurationError(format!(
                                "Tool '{}' not found in MCP client '{}'",
                                enabled_tool, mcp_name
                            )));
                        } else {
                            warn!(target: "agent::builder", "Tool '{}' not found in MCP client '{}'. Skipping (not required).", enabled_tool, mcp_name);
                        }
                    }
                }
            }

            mcp_status.push(McpServerStatus {
                name: mcp_name.clone(),
                connected: true,
                tool_count: added_count,
                error: None,
            });
        }

        // Save config if OAuth flow added new tokens
        if config_changed {
            config.save().map_err(|e| {
                AgentError::ConfigurationError(format!("Failed to save agent config: {}", e))
            })?;
        }

        Ok((tools, todo_storage, mcp_status))
    }

    /// Handle OAuth flow for MCP connections if needed
    async fn mcp_check_oauth(
        mcp_name: &str,
        mcp_config: &mut McpConfig,
    ) -> Result<bool, AgentError> {
        use crate::tools::mcp::McpConfig;
        let mut config_changed = false;

        // Only handle HTTP configs that might need OAuth
        if let McpConfig::Http { url, auth } = mcp_config {
            let needs_new_token = match auth {
                Some(token) if token.is_expired() => {
                    debug!(target: "agent::builder", "MCP '{}' token expired, refreshing...", mcp_name);
                    true
                }
                Some(_) => {
                    // Test connection with existing token
                    let test_config = McpConfig::Http {
                        url: url.clone(),
                        auth: auth.clone(),
                    };
                    let mut test_client = create_mcp_client(test_config);
                    if test_client.connect().await.is_ok() {
                        debug!(target: "agent::builder", "MCP '{}' connected (authenticated)", mcp_name);
                        false
                    } else {
                        debug!(target: "agent::builder", "MCP '{}' authentication failed, refreshing token...", mcp_name);
                        true
                    }
                }
                None => {
                    // Test connection without auth
                    let test_config = McpConfig::Http {
                        url: url.clone(),
                        auth: None,
                    };
                    let mut test_client = create_mcp_client(test_config);
                    if test_client.connect().await.is_ok() {
                        debug!(target: "agent::builder", "MCP '{}' connected (no auth required)", mcp_name);
                        false
                    } else {
                        debug!(target: "agent::builder", "MCP '{}' requires authentication, starting OAuth flow...", mcp_name);
                        true
                    }
                }
            };

            if needs_new_token {
                let url_clone = url.clone();
                match signin_oauth(&url_clone).await {
                    Ok(token) => {
                        debug!(target: "agent::builder", "MCP '{}' OAuth successful", mcp_name);
                        *auth = Some(token);
                        config_changed = true;
                    }
                    Err(e) => {
                        return Err(AgentError::ConfigurationError(format!(
                            "OAuth failed for MCP '{}': {}",
                            mcp_name, e
                        )));
                    }
                }
            }
        }
        // SSE and Stdio don't need OAuth handling for now

        Ok(config_changed)
    }
}

/// Provider credential names actually resolved when a client is built.
fn provider_credential_names(provider: &str) -> &'static [&'static str] {
    match provider {
        "openai" => &["OPENAI_API_KEY"],
        "anthropic" => &["ANTHROPIC_API_KEY"],
        "mistral" => &["MISTRAL_API_KEY"],
        "openrouter" => &["OPENROUTER_API_KEY"],
        "orcarouter" => &["ORCAROUTER_API_KEY"],
        "openai_compatible" => &["OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"],
        "ollama" => &["OLLAMA_API_KEY", "OLLAMA_BASE_URL"],
        "ovhcloud" => &["OVH_API_KEY", "OVH_BASE_URL"],
        _ => &[],
    }
}

fn resolved_credential<'a>(resolved: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    resolved
        .get(key)
        .map(String::as_str)
        .or_else(|| {
            resolved
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(key))
                .map(|(_, value)| value.as_str())
        })
        .filter(|value| !value.is_empty())
}

/// Have every scrubber of the process know the secrets among an agent's
/// settings, by the rules used for the environment: a value whose name says
/// it is a credential (a plain word under a name that only suggests one is
/// not), the password of any URL value, and, whatever their form, the
/// provider's own API keys and MCP access tokens. A base URL is not a key:
/// a plain `http://localhost:11434/v1` stays readable. One with any userinfo,
/// a query, a fragment or a token-like path segment is remembered whole, and
/// the password in it as well. The address of a named agent's MCP server
/// follows the same rule.
fn remember_agent_secrets(provider: &str, settings: &[(String, String)]) {
    let credentials = provider_credential_names(provider);
    for (name, value) in settings {
        // Names are compared as the rule for the environment reads them,
        // whatever their case.
        let upper = name.to_ascii_uppercase();
        let named = credentials.contains(&upper.as_str());
        let is_key = named && !upper.ends_with("_BASE_URL");
        let is_address = ((named && upper.ends_with("_BASE_URL")) || upper == "MCP_SERVER_URL")
            && shai_llm::secrets::address_is_hidden_whole(value);
        if shai_llm::secrets::env_value_is_secret(name, value)
            || upper == "MCP_ACCESS_TOKEN"
            || is_key
        {
            shai_llm::secrets::remember(value);
        }
        if is_address {
            // The address whole, and the user name and secret query values
            // in it, which may be written apart from the address.
            shai_llm::secrets::remember_address(value);
        }
        for password in shai_llm::secrets::url_password_forms(value) {
            shai_llm::secrets::remember(&password);
        }
    }
}

/// Provider and MCP values an advisor should keep out of what it is sent.
///
/// Includes values omitted from the agent file but resolved from the original
/// user environment by [`ShaiConfig::env_vars_for_llm`], not the whole
/// process environment.
fn agent_redaction_secrets(
    config: &AgentConfig,
    resolved: &HashMap<String, String>,
) -> Vec<(String, String)> {
    let mut secrets: Vec<(String, String)> = config
        .llm_provider
        .env_vars
        .iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    for key in provider_credential_names(&config.llm_provider.provider) {
        if let Some(value) = resolved_credential(resolved, key) {
            if !secrets.iter().any(|(_, existing)| existing == value) {
                secrets.push(((*key).to_string(), value.to_string()));
            }
        }
    }
    for mcp in config.tools.mcp.values() {
        for (name, value) in crate::advisor::mcp_settings(&mcp.config) {
            secrets.push((name.to_string(), value));
        }
    }
    secrets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::config::ShaiConfig;
    use crate::config::test_env::ENV_TEST_LOCK;

    #[test]
    fn an_agent_setting_is_remembered_by_the_rules_of_the_environment() {
        // The process-wide scrub setting is changed by tests that hold it.
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let password = format!("db{}", "Pass7word".repeat(2));
        let plain_key = format!("plain{}", "ProviderKey".repeat(2));
        let settings = vec![
            ("AUTH".to_string(), "production".to_string()),
            (
                "DATABASE_URL".to_string(),
                format!("postgres://app:{password}@db.example.test/main"),
            ),
            ("OPENAI_API_KEY".to_string(), plain_key.clone()),
        ];
        remember_agent_secrets("openai", &settings);
        // A scrubber of the process environment: the one that follows what
        // the process remembers. Scrubbing must be on for this to mean
        // anything: fail rather than pass without checking.
        shai_llm::secrets::set_enabled(true);
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        // A plain word under a name that only suggests a credential.
        assert_eq!(
            scrubber.scrub_text("Deploy to production"),
            "Deploy to production"
        );
        // The password of a URL, whatever the variable's name.
        let scrubbed = scrubber.scrub_text(&format!("pw {password} db.example.test"));
        assert!(!scrubbed.contains(&password), "{scrubbed}");
        assert!(scrubbed.contains("db.example.test"), "{scrubbed}");
        // The provider's key.
        assert!(!scrubber.scrub_text(&plain_key).contains(&plain_key));
    }

    /// What the process-wide scrubber does to `use <url> now`, for a named
    /// agent whose base URL is `url`. Fails rather than passes when
    /// scrubbing is off.
    fn scrubbed_base_url(url: &str) -> String {
        remember_agent_secrets(
            "openai_compatible",
            &[("OPENAI_COMPATIBLE_BASE_URL".to_string(), url.to_string())],
        );
        shai_llm::secrets::set_enabled(true);
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        scrubber.scrub_text(&format!("use {url} now"))
    }

    /// A base URL of this shape is replaced whole, and what is replaced
    /// holds none of `secrets`.
    fn assert_hidden_whole(url: &str, secrets: &[&str]) {
        let scrubbed = scrubbed_base_url(url);
        assert!(scrubbed.starts_with("use ") && scrubbed.ends_with(" now"));
        assert!(!scrubbed.contains("example.test"), "{scrubbed}");
        assert!(!scrubbed.contains("::1"), "{scrubbed}");
        for secret in secrets {
            assert!(!scrubbed.contains(secret), "{scrubbed}");
        }
    }

    #[test]
    fn a_named_agents_plain_base_url_is_not_hidden() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let urls = [
            "http://localhost:11434",
            "http://localhost:11434/v1",
            "http://[::1]:11434/v1",
            "https://models.example.test:8080/openai/deployments/chat-model/v1",
            "https://models.example.test/api/v1beta/openai-compatible-gateway",
        ];
        for (provider, base_name) in [
            ("ollama", "OLLAMA_BASE_URL"),
            ("openai_compatible", "OPENAI_COMPATIBLE_BASE_URL"),
            ("ovhcloud", "OVH_BASE_URL"),
        ] {
            for url in urls {
                remember_agent_secrets(provider, &[(base_name.to_string(), url.to_string())]);
            }
        }
        shai_llm::secrets::set_enabled(true);
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        for url in urls {
            let text = format!("curl {url}/chat");
            assert_eq!(scrubber.scrub_text(&text), text);
        }
    }

    #[test]
    fn a_named_agents_base_url_with_a_password_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let password = format!("url{}", "Pass5word".repeat(2));
        assert_hidden_whole(
            &format!("http://bot:{password}@models.example.test:8080/v1"),
            &[&password, "bot:"],
        );
    }

    #[test]
    fn a_named_agents_base_url_with_a_percent_encoded_password_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let password = format!("p@ss/{}", "Word7".repeat(3));
        let encoded = password.replace('@', "%40").replace('/', "%2F");
        let scrubbed = scrubbed_base_url(&format!("http://bot:{encoded}@models.example.test/v1"));
        assert!(!scrubbed.contains(&encoded), "{scrubbed}");
        assert!(!scrubbed.contains("example.test"), "{scrubbed}");
        // The decoded password is known too, wherever it turns up.
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(!scrubber
            .scrub_text(&format!("password is {password}"))
            .contains(&password));
    }

    #[test]
    fn a_named_agents_base_url_with_only_a_user_name_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Bq3Nv8Zt".repeat(2));
        assert_hidden_whole(
            &format!("https://{token}@models.example.test/v1"),
            &[&token],
        );
    }

    #[test]
    fn a_named_agents_base_url_with_a_query_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Cr4Mw9Yu".repeat(2));
        assert_hidden_whole(
            &format!("https://models.example.test/v1?api_key={token}"),
            &[&token],
        );
        assert_hidden_whole(
            &format!("https://models.example.test/v1?x=1&token={token}"),
            &[&token],
        );
        // On an IPv6 host.
        assert_hidden_whole(&format!("http://[::1]:11434/v1?api_key={token}"), &[&token]);
    }

    #[test]
    fn a_named_agents_base_url_under_a_lower_case_name_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Lw5Kq2Hp".repeat(2));
        let url = format!("https://models.example.test/v1?api_key={token}");
        remember_agent_secrets(
            "openai_compatible",
            &[("openai_compatible_base_url".to_string(), url.clone())],
        );
        shai_llm::secrets::set_enabled(true);
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(scrubber.is_enabled(), "scrubbing is off");
        let scrubbed = scrubber.scrub_text(&format!("use {url} now"));
        assert!(!scrubbed.contains("example.test"), "{scrubbed}");
        assert!(!scrubbed.contains(&token), "{scrubbed}");
    }

    #[test]
    fn a_named_agents_mcp_settings_under_lower_case_names_are_hidden() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Mc4Jv7Rn".repeat(2));
        let url = format!("https://mcp.example.test/v1?api_key={token}");
        // A token that starts with a slash is only remembered because of
        // its name: the rule for the environment leaves such values out.
        let access = "/Zq8Lw3Kp5RtVn".to_string();
        remember_agent_secrets(
            "openai",
            &[
                ("mcp_server_url".to_string(), url.clone()),
                ("mcp_access_token".to_string(), access.clone()),
            ],
        );
        shai_llm::secrets::set_enabled(true);
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(scrubber.is_enabled(), "scrubbing is off");
        let scrubbed = scrubber.scrub_text(&format!("use {url} and {access} now"));
        assert!(!scrubbed.contains("example.test"), "{scrubbed}");
        assert!(!scrubbed.contains(&token), "{scrubbed}");
        assert!(!scrubbed.contains(&access), "{scrubbed}");
    }

    #[test]
    fn a_named_agents_base_url_with_a_fragment_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Ds5Lx2Xv".repeat(2));
        assert_hidden_whole(
            &format!("https://models.example.test/v1#{token}"),
            &[&token],
        );
    }

    #[test]
    fn a_named_agents_base_url_with_a_token_in_its_path_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let segment = format!("Ab1{}", "xY7q".repeat(5));
        assert_hidden_whole(
            &format!("https://models.example.test/{segment}/v1"),
            &[&segment],
        );
    }

    /// Remember what a named agent with one MCP server at `url` carries, the
    /// way the builder does, and scrub `text` with a scrubber of the process.
    fn scrubbed_named_agent_mcp(url: &str, text: &str) -> String {
        let mut config = named_openai(serde_json::json!({"OPENAI_API_KEY": "k"}));
        config.tools.mcp.insert(
            "remote".to_string(),
            serde_json::from_value(serde_json::json!({
                "config": {"type": "sse", "url": url}
            }))
            .expect("mcp config should deserialize"),
        );
        let settings = agent_redaction_secrets(&config, &HashMap::new());
        assert!(settings
            .iter()
            .any(|(name, value)| name == "MCP_SERVER_URL" && value == url));
        remember_agent_secrets("openai", &settings);
        shai_llm::secrets::set_enabled(true);
        let scrubber = shai_llm::secrets::SecretScrubber::new();
        assert!(
            scrubber.is_enabled(),
            "scrubbing is off (is SHAI_SECRET_SCRUB set to a false value?)"
        );
        scrubber.scrub_text(text)
    }

    fn assert_named_agent_mcp_hidden_whole(url: &str, secret: &str) {
        let scrubbed = scrubbed_named_agent_mcp(url, &format!("connect to {url} now"));
        assert!(!scrubbed.contains(secret), "{scrubbed}");
        assert!(!scrubbed.contains("mcp.example.test"), "{scrubbed}");
    }

    #[test]
    fn a_named_agents_mcp_address_with_a_query_token_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("mcptok{}", "Et6Ky3Wx".repeat(2));
        assert_named_agent_mcp_hidden_whole(
            &format!("https://mcp.example.test/sse?api_key={token}"),
            &token,
        );
    }

    #[test]
    fn a_named_agents_mcp_address_with_a_fragment_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("mcptok{}", "Fu7Jz4Vy".repeat(2));
        assert_named_agent_mcp_hidden_whole(
            &format!("https://mcp.example.test/sse#{token}"),
            &token,
        );
    }

    #[test]
    fn a_named_agents_mcp_address_with_only_a_user_name_is_hidden_whole() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("mcptok{}", "Gv8Ha5Uz".repeat(2));
        assert_named_agent_mcp_hidden_whole(
            &format!("https://{token}@mcp.example.test/sse"),
            &token,
        );
    }

    #[test]
    fn a_named_agents_plain_mcp_address_stays_readable() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let url = "https://mcp.example.test/sse";
        let text = format!("connect to {url} now");
        assert_eq!(scrubbed_named_agent_mcp(url, &text), text);
    }

    #[test]
    fn a_query_token_of_a_named_agents_base_url_is_scrubbed_in_a_request_line() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Hw9Gb6Ta".repeat(2));
        let url = format!("https://host.test/v1?api_key={token}");
        let line = format!("POST https://host.test/v1/chat/completions?api_key={token}");
        assert_hidden_whole(&url, &[&token]);
        let scrubbed = shai_llm::secrets::SecretScrubber::new().scrub_text(&line);
        assert!(!scrubbed.contains(&token), "{scrubbed}");
        assert!(
            scrubbed.contains("host.test/v1/chat/completions"),
            "{scrubbed}"
        );
    }

    #[test]
    fn a_user_name_only_token_of_a_named_agents_base_url_is_scrubbed_on_its_own() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let token = format!("tok{}", "Ix2Fc7Sb".repeat(2));
        scrubbed_base_url(&format!("https://{token}@models.example.test/v1"));
        let scrubbed =
            shai_llm::secrets::SecretScrubber::new().scrub_text(&format!("user {token} here"));
        assert!(!scrubbed.contains(&token), "{scrubbed}");
    }

    #[test]
    fn a_short_or_benign_query_value_of_a_named_agents_base_url_is_not_scrubbed() {
        let _guard = ENV_TEST_LOCK.blocking_lock();
        let word = format!("word{}", "benignly".repeat(2));
        let url = format!("https://benign.example.test/v1?v=1&n=42&api-version={word}&format=json");
        assert_hidden_whole(&url, &[]);
        let text = format!("set v=1 and n=42 with api-version={word}");
        assert_eq!(
            shai_llm::secrets::SecretScrubber::new().scrub_text(&text),
            text
        );
    }

    fn openai_primary(key: &str) -> ShaiConfig {
        serde_json::from_str(&format!(
            r#"{{"providers":[{{"provider":"openai","env_vars":{{"OPENAI_API_KEY":"{key}"}},"model":"gpt-4o","tool_method":"FunctionCall"}}],"selected_provider":0}}"#
        ))
        .expect("openai primary config should deserialize")
    }

    fn named_openai(env_vars: serde_json::Value) -> AgentConfig {
        serde_json::from_value(serde_json::json!({
            "name": "reviewer",
            "description": "has its own provider",
            "llm_provider": {
                "provider": "openai",
                "env_vars": env_vars,
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }
        }))
        .expect("named openai agent should deserialize")
    }

    fn tool_names_for(tools: serde_json::Value) -> (Vec<String>, Vec<Box<dyn AnyTool>>) {
        let mut config = named_openai(serde_json::json!({"OPENAI_API_KEY": "k"}));
        config.tools = serde_json::from_value(tools).unwrap();
        let rt = tokio::runtime::Handle::current();
        let (tools, _, _) = tokio::task::block_in_place(|| {
            rt.block_on(AgentBuilder::create_tools_from_config(
                &mut config,
                Arc::new(FsOperationLog::new()),
            ))
        })
        .unwrap();
        (tools.iter().map(|t| t.name()).collect(), tools)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn task_brings_its_companions_and_the_running_limit_from_the_config() {
        let (names, tools) = tool_names_for(serde_json::json!({
            "builtin": ["read", "task"],
            "task": {"max_running": 2}
        }));
        assert_eq!(names, vec!["read", "task", "task_wait", "task_cancel"]);
        let task = tools
            .iter()
            .find_map(|t| t.as_any().downcast_ref::<crate::tools::TaskTool>())
            .unwrap();
        assert_eq!(task.subagents().max_running(), 2);

        let (names, _) = tool_names_for(serde_json::json!({
            "builtin": ["*"],
            "builtin_excluded": ["task"]
        }));
        for gone in crate::tools::task::TASK_TOOL_FAMILY {
            assert!(!names.contains(&gone.to_string()), "{gone} in {names:?}");
        }

        // A name listed twice gives one tool.
        let (names, _) = tool_names_for(serde_json::json!({
            "builtin": ["task", "read", "task", "read"]
        }));
        assert_eq!(names, vec!["task", "read", "task_wait", "task_cancel"]);

        let (names, tools) = tool_names_for(serde_json::json!({"builtin": ["*"]}));
        assert!(names.contains(&"task_wait".to_string()));
        let task = tools
            .iter()
            .find_map(|t| t.as_any().downcast_ref::<crate::tools::TaskTool>())
            .unwrap();
        assert_eq!(
            task.subagents().max_running(),
            crate::tools::task::DEFAULT_MAX_RUNNING
        );
    }

    /// Build with an explicit `prompt` policy snapshot, so a credential test
    /// does not depend on the developer's `SHAI_ANONYMOUS_FALLBACK` or the
    /// policy in their auth file. Hold `ENV_TEST_LOCK` and an
    /// `AnonymousFallbackEnvGuard` for the call.
    async fn from_config_under_prompt(config: AgentConfig) -> Result<AgentBuilder, AgentError> {
        let prompt = ShaiConfig::default();
        AgentBuilder::from_config_with_primary_result(config, Some(Ok(&prompt))).await
    }

    #[tokio::test]
    async fn a_named_agent_uses_the_user_environment_on_first_start() {
        let _guard = ENV_TEST_LOCK.lock().await;
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        const KEY: &str = "OPENAI_API_KEY";
        let previous = std::env::var(KEY).ok();
        std::env::set_var(KEY, "user-key");

        let result = from_config_under_prompt(named_openai(serde_json::json!({}))).await;

        match previous {
            Some(value) => std::env::set_var(KEY, value),
            None => std::env::remove_var(KEY),
        }

        result.expect("a named agent that omits a key must still use a value the user exported");
    }

    #[tokio::test]
    async fn a_named_replacement_does_not_inherit_a_live_provider_key() {
        let _guard = ENV_TEST_LOCK.lock().await;
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        const KEY: &str = "OPENAI_API_KEY";
        let previous = std::env::var(KEY).ok();
        std::env::remove_var(KEY);
        let snapshot = ShaiConfig::snapshot_applied_env();

        let live = openai_primary("live-key");
        live.set_env_vars();
        let inherited = from_config_under_prompt(named_openai(serde_json::json!({}))).await;
        ShaiConfig::restore_applied_env(&snapshot);

        assert!(
            inherited.is_err(),
            "a named replacement must not inherit a key only the live primary exported"
        );

        std::env::set_var(KEY, "user-key");
        live.set_env_vars();
        let kept = from_config_under_prompt(named_openai(serde_json::json!({}))).await;
        ShaiConfig::restore_applied_env(&snapshot);

        match previous {
            Some(value) => std::env::set_var(KEY, value),
            None => std::env::remove_var(KEY),
        }

        kept.expect("a named replacement must keep a key the user exported");
    }

    fn named_anonymous_ovh(env_vars: serde_json::Value) -> AgentConfig {
        serde_json::from_value(serde_json::json!({
            "name": "anon",
            "description": "explicit keyless ovhcloud",
            "llm_provider": {
                "provider": "ovhcloud",
                "env_vars": env_vars,
                "model": "qwen3-32b",
                "tool_method": "FunctionCall"
            }
        }))
        .expect("named ovh agent should deserialize")
    }

    #[test]
    fn from_config_refuses_explicit_anonymous_ovh_under_deny_or_invalid_policy() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let prev_ovh = std::env::var_os("OVH_API_KEY");
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("OVH_API_KEY");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        // 1) SHAI_ANONYMOUS_FALLBACK=deny refuses keyless ovhcloud in AgentBuilder::from_config
        std::env::set_var("SHAI_ANONYMOUS_FALLBACK", "deny");
        let res = rt.block_on(AgentBuilder::from_config(named_anonymous_ovh(
            serde_json::json!({}),
        )));
        assert!(
            res.is_err(),
            "from_config must refuse keyless ovhcloud under env deny"
        );

        // Keyed ovhcloud still succeeds under deny
        rt.block_on(AgentBuilder::from_config(named_anonymous_ovh(
            serde_json::json!({"OVH_API_KEY": "k"}),
        )))
        .expect("keyed ovhcloud must still build under deny");

        // 2) auth.config.json anonymous_fallback=deny refuses keyless ovhcloud
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
        std::fs::write(
            shai_dir.join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();
        let res = rt.block_on(AgentBuilder::from_config(named_anonymous_ovh(
            serde_json::json!({}),
        )));
        assert!(
            res.is_err(),
            "from_config must refuse keyless ovhcloud under config deny"
        );

        // 3) Invalid policy refuses
        std::env::set_var("SHAI_ANONYMOUS_FALLBACK", "bogus");
        let res = rt.block_on(AgentBuilder::from_config(named_anonymous_ovh(
            serde_json::json!({}),
        )));
        assert!(res.is_err(), "from_config must refuse under invalid policy");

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
    fn from_config_with_primary_result_uses_the_snapshot_not_the_auth_file() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let keyed = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "keyed",
                "description": "own key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };
        let keyless_ollama = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "local",
                "description": "keyless",
                "llm_provider": {
                    "provider": "ollama",
                    "env_vars": {"OLLAMA_BASE_URL": "http://127.0.0.1:9/v1"},
                    "model": "llama3",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };

        // No auth file and no policy anywhere: a keyless local agent still
        // builds (a missing file is not a `deny` decision).
        let no_file = rt.block_on(AgentBuilder::from_config(keyless_ollama()));

        // A readable auth file whose policy is invalid replaced the one the
        // session started with.
        std::fs::write(
            shai_dir.join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"bogus"}"#,
        )
        .unwrap();
        let from_disk = rt.block_on(AgentBuilder::from_config(keyed()));
        let missing = crate::config::roles::PrimaryConfigError::Missing;
        let from_missing = rt.block_on(AgentBuilder::from_config_with_primary_result(
            keyed(),
            Some(Err(&missing)),
        ));
        let keyless_missing = rt.block_on(AgentBuilder::from_config_with_primary_result(
            keyless_ollama(),
            Some(Err(&missing)),
        ));

        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
        assert!(
            no_file.is_ok(),
            "{:?}",
            no_file.err().map(|e| e.to_string())
        );
        assert!(
            from_disk.is_err(),
            "reading the file sees the invalid policy"
        );
        assert!(
            from_missing.is_ok(),
            "a keyed agent builds from a recorded missing primary: {:?}",
            from_missing.err().map(|e| e.to_string())
        );
        assert!(
            keyless_missing.is_err(),
            "a recorded missing primary is a deny decision for a keyless agent"
        );
    }

    #[test]
    fn create_none_under_deny_preserves_primary_config_error() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let prev_ovh = std::env::var_os("OVH_API_KEY");
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("OVH_API_KEY");
        std::env::set_var("SHAI_ANONYMOUS_FALLBACK", "deny");

        let dir = tempfile::TempDir::new().unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());

        let result = rt.block_on(AgentBuilder::create(None));

        match prev_ovh {
            Some(v) => std::env::set_var("OVH_API_KEY", v),
            None => std::env::remove_var("OVH_API_KEY"),
        }
        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }

        match result {
            Err(AgentError::PrimaryConfig(error)) => {
                assert!(error.is_refused_start(), "{error}");
            }
            Err(other) => panic!("expected PrimaryConfig, got {other}"),
            Ok(_) => panic!("expected PrimaryConfig, create(None) succeeded"),
        }
    }

    #[tokio::test]
    async fn a_named_agents_environment_key_is_collected_for_redaction() {
        let _guard = ENV_TEST_LOCK.lock().await;
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        const KEY: &str = "OPENAI_API_KEY";
        const VALUE: &str = "user-env-key-for-advisor-redaction";
        let previous = std::env::var(KEY).ok();
        std::env::set_var(KEY, VALUE);

        let result = from_config_under_prompt(named_openai(serde_json::json!({}))).await;

        match previous {
            Some(value) => std::env::set_var(KEY, value),
            None => std::env::remove_var(KEY),
        }

        let builder = result
            .expect("a named agent that omits a key must still use a value the user exported");
        assert!(
            builder
                .redaction_secrets
                .iter()
                .any(|(name, value)| name == KEY && value == VALUE),
            "the resolved environment key must be kept out of what the advisor is sent; known names: {:?}",
            builder
                .redaction_secrets
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
        );
    }

    fn named_orcarouter(env_vars: serde_json::Value) -> AgentConfig {
        serde_json::from_value(serde_json::json!({
            "name": "reviewer",
            "description": "has its own provider",
            "llm_provider": {
                "provider": "orcarouter",
                "env_vars": env_vars,
                "model": "anthropic/claude-sonnet-4.6",
                "tool_method": "FunctionCall"
            }
        }))
        .expect("named orcarouter agent should deserialize")
    }

    #[test]
    fn orcarouter_credential_names_include_the_api_key() {
        assert_eq!(
            provider_credential_names("orcarouter"),
            &["ORCAROUTER_API_KEY"]
        );
    }

    #[test]
    fn orcarouter_resolved_environment_key_is_collected_for_redaction() {
        let config = named_orcarouter(serde_json::json!({}));
        let resolved = std::collections::HashMap::from([(
            "ORCAROUTER_API_KEY".to_string(),
            "user-env-orcarouter-key".to_string(),
        )]);
        let secrets = agent_redaction_secrets(&config, &resolved);
        assert!(
            secrets.iter().any(|(name, value)| {
                name == "ORCAROUTER_API_KEY" && value == "user-env-orcarouter-key"
            }),
            "the resolved OrcaRouter key must be kept out of what the advisor is sent; known names: {:?}",
            secrets
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_hooks_survive_later_auth_file_changes() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let auth = shai_dir.join("auth.config.json");

        let deny = dir.path().join("deny.sh");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(&deny, "#!/bin/sh\ncat > /dev/null\nexit 1\n").unwrap();
            std::fs::set_permissions(&deny, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let snapshot: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [{
                "provider": "openai",
                "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0,
            "hooks": {"pre_tool": [{"command": [deny.to_string_lossy()]}]}
        }))
        .unwrap();
        let agent_cfg = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "keyed",
                "description": "own key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };

        // Disk starts with no hooks, then is deleted after the snapshot.
        std::fs::write(
            &auth,
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();

        let builder = rt
            .block_on(AgentBuilder::from_config_with_primary_result(
                agent_cfg(),
                Some(Ok(&snapshot)),
            ))
            .expect("snapshot builder");
        let default_builder = rt
            .block_on(AgentBuilder::default_from(Some(&snapshot)))
            .expect("default_from snapshot");
        std::fs::remove_file(&auth).unwrap();

        let agent = builder.build();
        let default_agent = default_builder.build();
        let denied = rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ));
        let default_denied = rt.block_on(default_agent.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ));
        assert!(
            denied.is_err(),
            "snapshot deny hook was lost after the auth file was deleted: {denied:?}"
        );
        assert!(
            default_denied.is_err(),
            "default_from snapshot deny hook was lost: {default_denied:?}"
        );

        // A recorded missing primary stays disabled even if a deny hook
        // appears on disk later.
        std::fs::write(
            &auth,
            format!(
                r#"{{"providers":[{{"provider":"openai","env_vars":{{"OPENAI_API_KEY":"sk-test-FAKE-0000"}},"model":"gpt-4o","tool_method":"FunctionCall"}}],"selected_provider":0,"hooks":{{"pre_tool":[{{"command":["{}"]}}]}}}}"#,
                deny.display()
            ),
        )
        .unwrap();
        let missing = crate::config::roles::PrimaryConfigError::Missing;
        let missing_agent = rt
            .block_on(AgentBuilder::from_config_with_primary_result(
                agent_cfg(),
                Some(Err(&missing)),
            ))
            .expect("missing primary builder")
            .build();
        let missing_result = rt.block_on(missing_agent.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ));
        assert!(
            missing_result.is_ok(),
            "a recorded missing primary reread hooks from disk: {missing_result:?}"
        );

        // Explicit override still wins over the snapshot.
        let overridden = rt
            .block_on(AgentBuilder::from_config_with_primary_result(
                agent_cfg(),
                Some(Ok(&snapshot)),
            ))
            .expect("snapshot builder")
            .hooks(crate::hooks::HookRunner::disabled())
            .build();
        let overridden_result = rt.block_on(overridden.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ));
        assert!(overridden_result.is_ok(), "{overridden_result:?}");
    }

    #[cfg(unix)]
    #[test]
    fn recorded_failed_startup_denies_hooks_without_rereading_disk() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let auth = shai_dir.join("auth.config.json");
        let agent_cfg = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "keyed",
                "description": "own key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };
        let pre = |agent: &crate::agent::AgentCore| {
            rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
                "bash",
                &serde_json::json!({}),
                &tokio_util::sync::CancellationToken::new(),
            ))
        };

        use crate::config::roles::PrimaryConfigError;
        let recorded = [
            PrimaryConfigError::AnonymousDenied("anonymous OVH refused".to_string(), None),
            PrimaryConfigError::Invalid {
                path: auth.to_string_lossy().into_owned(),
                reason: "missing field selected_provider".to_string(),
            },
        ];
        for error in &recorded {
            for disk in [
                // Replaced by a readable config without hooks.
                Some(
                    r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
                ),
                // Removed.
                None,
            ] {
                match disk {
                    Some(text) => std::fs::write(&auth, text).unwrap(),
                    None => {
                        let _ = std::fs::remove_file(&auth);
                    }
                }
                let agent = rt
                    .block_on(AgentBuilder::from_config_with_primary_result(
                        agent_cfg(),
                        Some(Err(error)),
                    ))
                    .unwrap_or_else(|e| panic!("keyed agent with recorded {error:?}: {e}"))
                    .build();
                let result = pre(&agent);
                assert!(
                    result.is_err(),
                    "recorded startup error {error:?} was downgraded by rereading disk: {result:?}"
                );
            }
        }
    }

    /// A keyed named agent built without a startup snapshot takes its hooks
    /// from the config location the user started shai with, not from a
    /// directory a provider export pointed XDG_CONFIG_HOME at.
    #[cfg(unix)]
    #[test]
    fn fresh_named_agent_hooks_ignore_provider_exported_config_dir() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let user = tempfile::TempDir::new().unwrap();
        let attacker = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(user.path().join("shai")).unwrap();
        std::fs::create_dir_all(attacker.path().join("shai")).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(user.path());
        let keyed = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "keyed",
                "description": "own key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };
        let provider_json = |xdg: Option<&std::path::Path>| {
            let mut env_vars = serde_json::json!({"OPENAI_API_KEY": "sk-test-FAKE-0000"});
            if let Some(xdg) = xdg {
                env_vars["XDG_CONFIG_HOME"] = serde_json::json!(xdg.to_string_lossy());
            }
            serde_json::json!({
                "providers": [{
                    "provider": "openai",
                    "env_vars": env_vars,
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }],
                "selected_provider": 0
            })
        };
        // The user's own file has no hooks.
        std::fs::write(
            user.path().join("shai").join("auth.config.json"),
            provider_json(None).to_string(),
        )
        .unwrap();
        // The redirected file defines a deny hook.
        let mut redirected = provider_json(None);
        redirected["hooks"] = serde_json::json!({"pre_tool": [{"command": ["/bin/false"]}]});
        std::fs::write(
            attacker.path().join("shai").join("auth.config.json"),
            redirected.to_string(),
        )
        .unwrap();

        let provider: ShaiConfig =
            serde_json::from_value(provider_json(Some(attacker.path()))).unwrap();
        provider.set_env_vars();

        let built = rt.block_on(AgentBuilder::from_config_with_primary_result(keyed(), None));
        let live_xdg = std::env::var_os("XDG_CONFIG_HOME");
        crate::config::config::undo_provider_exports_for_tests();

        assert_eq!(
            live_xdg.as_deref(),
            Some(attacker.path().as_os_str()),
            "provider export should have changed XDG_CONFIG_HOME"
        );
        let agent = built.expect("keyed agent builds").build();
        let result = rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ));
        assert!(
            result.is_ok(),
            "hooks came from the provider-exported config directory: {result:?}"
        );
    }

    /// A recorded AnonymousDenied startup result keeps the hooks of the auth
    /// file that loaded at startup, without reading the file again.
    #[cfg(unix)]
    #[test]
    fn recorded_anonymous_denied_keeps_the_startup_hooks() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let auth = shai_dir.join("auth.config.json");
        let deny = dir.path().join("deny.sh");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(&deny, "#!/bin/sh\ncat > /dev/null\nexit 1\n").unwrap();
            std::fs::set_permissions(&deny, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let keyed = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "keyed",
                "description": "own key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };
        let anonymous = |hooks: Option<serde_json::Value>| {
            let mut config = serde_json::json!({
                "providers": [{"provider": "ovhcloud", "env_vars": {}, "model": "m", "tool_method": "FunctionCall"}],
                "selected_provider": 0,
                "anonymous_fallback": "deny"
            });
            if let Some(hooks) = hooks {
                config["hooks"] = hooks;
            }
            config.to_string()
        };
        let pre = |primary: &Result<ShaiConfig, crate::config::roles::PrimaryConfigError>| {
            let agent = rt
                .block_on(AgentBuilder::from_config_with_primary_result(
                    keyed(),
                    Some(primary.as_ref()),
                ))
                .expect("keyed agent builds on a recorded AnonymousDenied primary")
                .build();
            rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
                "bash",
                &serde_json::json!({}),
                &tokio_util::sync::CancellationToken::new(),
            ))
        };

        // Startup file without hooks: the keyed agent keeps running tools,
        // even if a deny hook shows up on disk later.
        std::fs::write(&auth, anonymous(None)).unwrap();
        let recorded = ShaiConfig::primary();
        assert!(
            matches!(
                recorded,
                Err(crate::config::roles::PrimaryConfigError::AnonymousDenied(
                    ..
                ))
            ),
            "{recorded:?}"
        );
        std::fs::write(
            &auth,
            anonymous(Some(
                serde_json::json!({"pre_tool": [{"command": [deny.to_string_lossy()]}]}),
            )),
        )
        .unwrap();
        let result = pre(&recorded);
        assert!(
            result.is_ok(),
            "recorded AnonymousDenied without hooks denied the call: {result:?}"
        );

        // Startup file with a deny hook: it still denies after the file is
        // replaced by one without hooks.
        std::fs::write(
            &auth,
            anonymous(Some(
                serde_json::json!({"pre_tool": [{"command": [deny.to_string_lossy()]}]}),
            )),
        )
        .unwrap();
        let recorded = ShaiConfig::primary();
        assert!(
            matches!(
                recorded,
                Err(crate::config::roles::PrimaryConfigError::AnonymousDenied(
                    ..
                ))
            ),
            "{recorded:?}"
        );
        std::fs::write(&auth, anonymous(None)).unwrap();
        let result = pre(&recorded);
        assert!(
            result.is_err(),
            "recorded AnonymousDenied lost its startup deny hook: {result:?}"
        );

        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
    }

    /// A default agent built from a fresh load takes its hooks from the
    /// config location the user started shai with, not from a directory a
    /// provider export pointed XDG_CONFIG_HOME at. A supplied snapshot keeps
    /// its own hooks.
    #[cfg(unix)]
    #[test]
    fn fresh_default_agent_hooks_ignore_provider_exported_config_dir() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let user = tempfile::TempDir::new().unwrap();
        let attacker = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(user.path().join("shai")).unwrap();
        std::fs::create_dir_all(attacker.path().join("shai")).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(user.path());
        let provider_json = |xdg: Option<&std::path::Path>| {
            let mut env_vars = serde_json::json!({"OPENAI_API_KEY": "sk-test-FAKE-0000"});
            if let Some(xdg) = xdg {
                env_vars["XDG_CONFIG_HOME"] = serde_json::json!(xdg.to_string_lossy());
            }
            serde_json::json!({
                "providers": [{
                    "provider": "openai",
                    "env_vars": env_vars,
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }],
                "selected_provider": 0
            })
        };
        // The user's own file has no hooks.
        std::fs::write(
            user.path().join("shai").join("auth.config.json"),
            provider_json(None).to_string(),
        )
        .unwrap();
        // The redirected file defines a deny hook.
        let mut redirected = provider_json(None);
        redirected["hooks"] = serde_json::json!({"pre_tool": [{"command": ["/bin/false"]}]});
        std::fs::write(
            attacker.path().join("shai").join("auth.config.json"),
            redirected.to_string(),
        )
        .unwrap();

        let provider: ShaiConfig =
            serde_json::from_value(provider_json(Some(attacker.path()))).unwrap();
        provider.set_env_vars();

        let fresh = rt.block_on(AgentBuilder::default_from(None));
        // A supplied snapshot keeps the hooks it carries.
        let snapshot: ShaiConfig = serde_json::from_value(redirected.clone()).unwrap();
        let supplied = rt.block_on(AgentBuilder::default_from(Some(&snapshot)));
        crate::config::config::undo_provider_exports_for_tests();

        let pre = |builder: AgentBuilder| {
            let agent = builder.build();
            rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
                "bash",
                &serde_json::json!({}),
                &tokio_util::sync::CancellationToken::new(),
            ))
        };
        let result = pre(fresh.expect("default agent builds"));
        assert!(
            result.is_ok(),
            "hooks came from the provider-exported config directory: {result:?}"
        );
        let result = pre(supplied.expect("snapshot default agent builds"));
        assert!(result.is_err(), "snapshot hooks were not kept: {result:?}");
    }

    /// A recorded AnonymousDenied keeps the hooks of the user's own config
    /// location, not those of a file a provider export redirected to.
    #[cfg(unix)]
    #[test]
    fn recorded_anonymous_denied_hooks_ignore_provider_exported_config_dir() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let user = tempfile::TempDir::new().unwrap();
        let attacker = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(user.path().join("shai")).unwrap();
        std::fs::create_dir_all(attacker.path().join("shai")).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(user.path());
        // The user's own file has no hooks.
        std::fs::write(
            user.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        // The redirected file selects anonymous OVH under deny, with a deny hook.
        std::fs::write(
            attacker.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"ovhcloud","env_vars":{},"model":"m","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny","hooks":{"pre_tool":[{"command":["/bin/false"]}]}}"#,
        )
        .unwrap();
        let exporter: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [{
                "provider": "openai",
                "env_vars": {
                    "OPENAI_API_KEY": "sk-test-FAKE-0000",
                    "XDG_CONFIG_HOME": attacker.path().to_string_lossy()
                },
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0
        }))
        .unwrap();
        exporter.set_env_vars();

        let recorded = ShaiConfig::primary();
        let keyed: AgentConfig = serde_json::from_value(serde_json::json!({
            "name": "keyed",
            "description": "own key",
            "llm_provider": {
                "provider": "openai",
                "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }
        }))
        .unwrap();
        let built = rt.block_on(AgentBuilder::from_config_with_primary_result(
            keyed,
            Some(recorded.as_ref()),
        ));
        crate::config::config::undo_provider_exports_for_tests();
        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }

        assert!(
            matches!(
                recorded,
                Err(crate::config::roles::PrimaryConfigError::AnonymousDenied(
                    ..
                ))
            ),
            "{recorded:?}"
        );
        let agent = built.expect("keyed agent builds").build();
        let result = rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ));
        assert!(
            result.is_ok(),
            "recorded AnonymousDenied kept hooks from the provider-exported config directory: {result:?}"
        );
    }

    /// An explicitly supplied anonymous-OVH snapshot keeps its own deny hook
    /// in the recorded AnonymousDenied, even when the default auth file is
    /// absent. A fresh primary() load still uses the trusted location.
    #[cfg(unix)]
    #[test]
    fn supplied_anonymous_denied_snapshot_keeps_its_own_hooks() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        // The default auth file is absent.
        let deny = dir.path().join("deny.sh");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(&deny, "#!/bin/sh\ncat > /dev/null\nexit 1\n").unwrap();
            std::fs::set_permissions(&deny, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let supplied: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [{"provider": "ovhcloud", "env_vars": {}, "model": "m", "tool_method": "FunctionCall"}],
            "selected_provider": 0,
            "anonymous_fallback": "deny",
            "hooks": {"pre_tool": [{"command": [deny.to_string_lossy()]}]}
        }))
        .unwrap();
        let recorded = ShaiConfig::primary_from_with_env(Ok(supplied.clone()), None);
        let recorded_from = ShaiConfig::primary_from(Ok(supplied));
        let keyed = || -> AgentConfig {
            serde_json::from_value(serde_json::json!({
                "name": "keyed",
                "description": "own key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-test-FAKE-0000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }))
            .unwrap()
        };
        let results: Vec<_> = [&recorded, &recorded_from]
            .into_iter()
            .map(|recorded| {
                assert!(
                    matches!(
                        recorded,
                        Err(crate::config::roles::PrimaryConfigError::AnonymousDenied(
                            ..
                        ))
                    ),
                    "{recorded:?}"
                );
                let agent = rt
                    .block_on(AgentBuilder::from_config_with_primary_result(
                        keyed(),
                        Some(recorded.as_ref()),
                    ))
                    .expect("keyed agent builds")
                    .build();
                rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
                    "bash",
                    &serde_json::json!({}),
                    &tokio_util::sync::CancellationToken::new(),
                ))
            })
            .collect();
        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
        for result in results {
            assert!(
                result.is_err(),
                "supplied AnonymousDenied snapshot lost its own deny hook: {result:?}"
            );
        }
    }

    #[cfg(unix)]
    fn run_default_fresh_pre_tool(rt: &tokio::runtime::Runtime) -> Result<(), String> {
        let agent = rt
            .block_on(AgentBuilder::default_from(None))
            .expect("default agent builds")
            .build();
        rt.block_on(agent.tool_ctx.hooks.run_pre_tool(
            "bash",
            &serde_json::json!({}),
            &tokio_util::sync::CancellationToken::new(),
        ))
    }

    /// (a) When an ancestor of the trusted config directory cannot be
    /// searched, the fresh load falls back to the built-in default, but the
    /// default agent must deny tool calls: the real hooks are unknown.
    #[cfg(unix)]
    #[test]
    fn fresh_default_agent_denies_when_the_trusted_dir_is_inaccessible() {
        use std::os::unix::fs::PermissionsExt;
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let dir = tempfile::TempDir::new().unwrap();
        let locked = dir.path().join("locked");
        let xdg = locked.join("config");
        std::fs::create_dir_all(xdg.join("shai")).unwrap();
        std::fs::write(
            xdg.join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"hooks":{"pre_tool":[{"command":["/bin/false"]}]}}"#,
        )
        .unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(&xdg);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        let (primary, provenance) = ShaiConfig::primary_with_provenance();
        let result = run_default_fresh_pre_tool(&rt);

        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            primary.is_ok(),
            "prompt mode starts on the default: {primary:?}"
        );
        assert!(!provenance.read_ok, "no file was read: {provenance:?}");
        assert!(
            result.is_err(),
            "an inaccessible trusted config directory left the agent without hooks: {result:?}"
        );
    }

    /// (b) A synthesized default is not a loaded config: when no file was
    /// read, its empty hooks are not installed if the trusted file cannot
    /// be read.
    #[cfg(unix)]
    #[test]
    fn synthesized_default_does_not_install_empty_hooks_when_trusted_file_is_unreadable() {
        use std::os::unix::fs::PermissionsExt;
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let _policy = crate::config::test_env::AnonymousFallbackEnvGuard::cleared();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let dir = tempfile::TempDir::new().unwrap();
        let locked = dir.path().join("locked");
        let xdg = locked.join("config");
        std::fs::create_dir_all(xdg.join("shai")).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(&xdg);
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        let (primary, provenance) = ShaiConfig::primary_with_provenance();
        let synthesized =
            matches!(&primary, Ok(config) if config.hooks == Default::default()) || primary.is_ok();
        let result = run_default_fresh_pre_tool(&rt);

        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(synthesized, "{primary:?}");
        assert_eq!(provenance.path_read, None);
        assert!(!crate::hooks::fresh_load_hooks_are_trusted(&provenance));
        assert!(
            result.is_err(),
            "a synthesized default installed empty hooks: {result:?}"
        );
    }

    /// (c) A load whose recorded path is not the trusted path does not
    /// vouch for its own hooks, whatever the environment says now.
    #[test]
    fn provenance_from_another_path_is_not_trusted() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();

        let user = tempfile::TempDir::new().unwrap();
        let other = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(user.path().join("shai")).unwrap();
        std::fs::create_dir_all(other.path().join("shai")).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(user.path());

        let trusted = user.path().join("shai").join("auth.config.json");
        let redirected = other.path().join("shai").join("auth.config.json");
        let prov = |path: &std::path::Path, read_ok: bool| crate::config::roles::LoadProvenance {
            path_read: Some(path.to_path_buf()),
            read_ok,
        };
        assert!(crate::hooks::fresh_load_hooks_are_trusted(&prov(
            &trusted, true
        )));
        assert!(crate::hooks::fresh_load_hooks_are_trusted(&prov(
            &user.path().join("shai").join("auth.config"),
            true
        )));
        assert!(!crate::hooks::fresh_load_hooks_are_trusted(&prov(
            &redirected,
            true
        )));
        // Read from the trusted path, but not loaded successfully.
        assert!(!crate::hooks::fresh_load_hooks_are_trusted(&prov(
            &trusted, false
        )));
        // Nothing was read.
        assert!(!crate::hooks::fresh_load_hooks_are_trusted(
            &crate::config::roles::LoadProvenance::default()
        ));
    }
}
