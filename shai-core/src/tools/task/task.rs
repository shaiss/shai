// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! The `task` tool: hand a self-contained task to a subagent and get its
//! final report back.
//!
//! The subagent is a fresh agent in the same process and working copy. It
//! does not see the parent's conversation, only the text the parent writes
//! in `context` and `task`, and it gets back nothing but its last message.
//!
//! Security invariants:
//! * permissions are a snapshot of the parent's [`ClaimManager`] taken at
//!   spawn time; the subagent holds no controller and cannot change them;
//! * the subagent's tools are a subset of the parent's built-in tools (the
//!   same instances, so the same limits), never `task` itself and never MCP
//!   tools;
//! * a prompt for a tool that needs approval goes to whoever answers the
//!   parent's prompts, under the same request id, and nowhere else; when the
//!   parent has no one to ask, the subagent is non-interactive too;
//! * a background subagent is always non-interactive: nobody may be
//!   watching when it needs an answer, so what would need a prompt is
//!   refused (an auto-approved or sudo parent still passes that on);
//! * at most [`Subagents::max_running`] subagents of a session run at once;
//!   over that a spawn is refused, and subagents never start subagents.

use super::background::{Subagents, TaskInfo};
use super::catalog::{notice_safe, notice_safe_bounded, SubagentCatalog, DEFAULT_AGENT};
use super::definition::SubagentDefinition;
use super::model::{choose_model, ChosenModel, ConfigModels, SubagentModels};
use super::wait::{TaskCancelTool, TaskWaitTool};
use crate::agent::{
    Agent, AgentBuilder, AgentController, AgentCore, AgentEvent, Brain, ClaimManager,
    InternalAgentEvent, PublicAgentState,
};
use crate::config::agent::{CompactionConfig, VerificationConfig};
use crate::runners::coder::CoderBrain;
use crate::tools::types::{AnyTool, Tool, ToolCapability, ToolResult};
use crate::tools::{create_tool, FsOperationLog, TodoStorage, BUILTIN_TOOL_GROUP, TOOL_NAMES};
use async_trait::async_trait;
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use shai_llm::{ToolCallMethod, ToolDescription};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use tokio::sync::{broadcast, RwLock};
use tokio_util::sync::CancellationToken;

/// Name of the tool.
pub const TASK_TOOL_NAME: &str = "task";

/// Name of the tool that collects background results.
pub const TASK_WAIT_TOOL_NAME: &str = "task_wait";

/// Name of the tool that stops background subagents.
pub const TASK_CANCEL_TOOL_NAME: &str = "task_cancel";

/// The tools that start or manage subagents. A subagent gets none of them.
pub const TASK_TOOL_FAMILY: &[&str] = &[TASK_TOOL_NAME, TASK_WAIT_TOOL_NAME, TASK_CANCEL_TOOL_NAME];

/// Longest report handed back to the parent, in characters.
pub const MAX_REPORT_CHARS: usize = 12_000;

/// Tools that hold per-agent state and are created fresh for a subagent
/// rather than shared with the parent.
const PER_AGENT_TOOLS: &[&str] = &["todo_read", "todo_write"];

/// Built-in tools a subagent may be given: every built-in except `task`,
/// `task_wait` and `task_cancel`.
pub fn subagent_tool_names() -> Vec<&'static str> {
    TOOL_NAMES
        .iter()
        .copied()
        .filter(|name| !TASK_TOOL_FAMILY.contains(name))
        .collect()
}

/// Parameters of the `task` tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TaskParams {
    /// Name of the subagent to start. Defaults to `task`.
    #[serde(default)]
    pub agent: Option<String>,
    /// What the subagent must do, and what its report must contain.
    pub task: String,
    /// Everything the subagent needs to know: it does not see this
    /// conversation.
    #[serde(default)]
    pub context: Option<String>,
    /// Start it in the background and return its id at once; collect the
    /// result with `task_wait`.
    #[serde(default)]
    pub background: bool,
}

/// What a running agent lends its `task` tool. Set when the agent starts.
#[derive(Clone)]
pub(crate) struct ParentLink {
    claims: Arc<RwLock<ClaimManager>>,
    public_event_tx: Option<broadcast::Sender<AgentEvent>>,
    internal_tx: broadcast::Sender<InternalAgentEvent>,
    working_dir: Option<String>,
    compaction_config: CompactionConfig,
    verification_config: VerificationConfig,
    fs_operation_log: Arc<FsOperationLog>,
    brain: Arc<RwLock<Box<dyn Brain>>>,
    /// The parent's built-in tools, minus every `task` tool.
    pub(crate) builtin_tools: Vec<Arc<dyn AnyTool>>,
    method: ToolCallMethod,
    /// The agent has `task_wait`, so a background result can be collected.
    can_wait: bool,
}

/// Where a test can find the event sender of the last subagent started.
#[cfg(test)]
pub(crate) type ChildEventsHook = Arc<Mutex<Option<broadcast::Sender<AgentEvent>>>>;
#[cfg(not(test))]
#[derive(Clone, Default)]
pub(crate) struct ChildEventsHook;

/// The `task` tool.
pub struct TaskTool {
    catalog: Arc<SubagentCatalog>,
    models: Arc<dyn SubagentModels>,
    parent: Mutex<Option<ParentLink>>,
    /// The catalog notices have been put in a tool result already.
    notices_reported: std::sync::atomic::AtomicBool,
    /// The running count and the background tasks of this session.
    subagents: Arc<Subagents>,
    /// The event sender of the last subagent started, so a test can flood
    /// its channel.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) last_child_events: ChildEventsHook,
}

impl Default for TaskTool {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskTool {
    /// A tool with the agents found for the current project and user, and
    /// pinned models resolved through the user's config.
    pub fn new() -> Self {
        Self::with_catalog(
            SubagentCatalog::discover(&subagent_tool_names()),
            Arc::new(ConfigModels::from_disk()),
        )
    }

    pub fn with_catalog(catalog: SubagentCatalog, models: Arc<dyn SubagentModels>) -> Self {
        Self {
            catalog: Arc::new(catalog),
            models,
            parent: Mutex::new(None),
            notices_reported: std::sync::atomic::AtomicBool::new(false),
            subagents: Arc::new(Subagents::default()),
            last_child_events: Default::default(),
        }
    }

    pub fn catalog(&self) -> &SubagentCatalog {
        &self.catalog
    }

    /// The running count and background tasks of the session this tool
    /// belongs to.
    pub fn subagents(&self) -> &Arc<Subagents> {
        &self.subagents
    }

    /// How many subagents may run at once (see [`Subagents::set_max_running`]).
    pub fn set_max_running(&self, max_running: usize) {
        self.subagents.set_max_running(max_running);
    }

    fn bind(&self, link: ParentLink) {
        *self.parent.lock().unwrap_or_else(|p| p.into_inner()) = Some(link);
    }

    pub(crate) fn link(&self) -> Option<ParentLink> {
        self.parent
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

impl AgentCore {
    /// Lend every `task` tool of this agent what it needs to start
    /// subagents. Called when the agent starts, once its event channel is in
    /// place.
    pub(crate) fn attach_task_tools(&self) {
        let tasks: Vec<&TaskTool> = self
            .tool_ctx
            .available_tools
            .iter()
            .filter_map(|t| t.as_any().downcast_ref::<TaskTool>())
            .collect();
        if tasks.is_empty() {
            return;
        }
        let builtin_tools: Vec<Arc<dyn AnyTool>> = self
            .tool_ctx
            .available_tools
            .iter()
            .filter(|t| {
                t.group() == Some(BUILTIN_TOOL_GROUP)
                    && !TASK_TOOL_FAMILY.contains(&t.name().as_str())
                    && t.as_any().downcast_ref::<TaskTool>().is_none()
                    && t.as_any().downcast_ref::<TaskWaitTool>().is_none()
                    && t.as_any().downcast_ref::<TaskCancelTool>().is_none()
            })
            .cloned()
            .collect();
        // `task_wait` and `task_cancel` work on the background tasks of the
        // (first) `task` tool.
        let subagents = tasks[0].subagents.clone();
        let mut can_wait = false;
        for tool in &self.tool_ctx.available_tools {
            if let Some(wait) = tool.as_any().downcast_ref::<TaskWaitTool>() {
                wait.bind(subagents.clone());
                can_wait = true;
            }
            if let Some(cancel) = tool.as_any().downcast_ref::<TaskCancelTool>() {
                cancel.bind(subagents.clone());
            }
        }
        let link = ParentLink {
            claims: self.tool_ctx.claims.clone(),
            public_event_tx: self.tool_ctx.public_event_tx.clone(),
            internal_tx: self.tool_ctx.internal_tx.clone(),
            working_dir: self.tool_ctx.working_dir.clone(),
            compaction_config: self.tool_ctx.compaction_config.clone(),
            verification_config: self.tool_ctx.verification_config.clone(),
            fs_operation_log: self.tool_ctx.fs_operation_log.clone(),
            brain: self.brain.clone(),
            builtin_tools,
            method: self.method,
            can_wait,
        };
        for task in tasks {
            task.bind(link.clone());
            // Tell the user about agents that come with the project.
            if let Some(tx) = &link.public_event_tx {
                for notice in task.catalog.notices() {
                    let _ = tx.send(AgentEvent::SubagentsNotice {
                        notice: notice.clone(),
                    });
                }
            }
        }
    }

    /// Cancel the background subagents still running, because the turn
    /// that started them ended or was stopped (`why`). Leaves a notice.
    pub(crate) async fn stop_background_subagents(&self, why: &str) {
        let mut stopped: Vec<TaskInfo> = Vec::new();
        for tool in &self.tool_ctx.available_tools {
            if let Some(task) = tool.as_any().downcast_ref::<TaskTool>() {
                stopped.extend(task.subagents.cancel_all());
            }
        }
        if stopped.is_empty() {
            return;
        }
        let ids: Vec<String> = stopped.iter().map(|t| t.id.clone()).collect();
        tracing::info!(target: "agent::subagent", tasks = %ids.join(", "), why, "background subagents cancelled");
        let _ = self
            .emit_event(AgentEvent::SubagentsNotice {
                notice: notice_safe_bounded(
                    &format!(
                        "subagents: cancelled {} background task{} still running ({}): {why}",
                        ids.len(),
                        if ids.len() == 1 { "" } else { "s" },
                        ids.join(", ")
                    ),
                    3 * 80,
                ),
            })
            .await;
    }
}

impl ToolDescription for TaskTool {
    fn name(&self) -> String {
        TASK_TOOL_NAME.to_string()
    }

    fn description(&self) -> String {
        let mut text = String::from(
            "Start a subagent on a self-contained task and wait for its final report.\n\
             The subagent starts with a blank conversation: it does not see this one. Put everything it needs \
             (goal, constraints, relevant paths, what to report) in `context` and `task`.\n\
             It returns only its last message. Several `task` calls in one reply run at the same time, \
             and all of them share this working copy: never give two of them edits to the same files.\n\
             With `background: true` the call returns a task id at once and the subagent keeps working; \
             start several that way, then collect their reports with `task_wait` (it waits for all of them by default). \
             A background subagent cannot ask for approval: anything that would need it is refused. \
             Background subagents still running when your turn ends are cancelled.\n\
             Delegate work that is large and separable; do small or tightly coupled work yourself.\n\nAgents:",
        );
        for agent in self.catalog.agents() {
            text.push_str(&format!("\n- {}: {}", agent.name, agent.description));
        }
        text
    }

    fn parameters_schema(&self) -> serde_json::Value {
        let names: Vec<&str> = self.catalog.names();
        serde_json::json!({
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "description": format!("Subagent to start (default: {DEFAULT_AGENT})."),
                    "enum": names,
                },
                "task": {
                    "type": "string",
                    "description": "What the subagent must do, and what its report must contain."
                },
                "context": {
                    "type": "string",
                    "description": "Background the subagent needs: it does not see this conversation."
                },
                "background": {
                    "type": "boolean",
                    "description": "Run it in the background and return its task id at once; collect the report with task_wait. Default false: wait for the report."
                }
            },
            "required": ["task"]
        })
    }

    fn group(&self) -> Option<&str> {
        Some(BUILTIN_TOOL_GROUP)
    }
}

#[async_trait]
impl Tool for TaskTool {
    type Params = TaskParams;

    /// Starting a subagent needs no approval of its own: each tool call the
    /// subagent makes is checked against the permissions it inherited.
    fn capabilities(&self) -> &'static [ToolCapability] {
        &[]
    }

    async fn execute(
        &self,
        params: TaskParams,
        cancel_token: Option<CancellationToken>,
    ) -> ToolResult {
        let Some(link) = self.link() else {
            return ToolResult::error(
                "the task tool is not attached to a running agent".to_string(),
            );
        };
        let name = params
            .agent
            .as_deref()
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .unwrap_or(DEFAULT_AGENT);
        let Some(def) = self.catalog.get(name) else {
            let mut error = format!(
                "unknown subagent '{name}'; available: {}",
                self.catalog.names().join(", ")
            );
            if let Some(problem) = self.catalog.problem_for(name) {
                error.push_str(&format!(". A file for it could not be used: {problem}"));
            }
            return ToolResult::error(error);
        };
        if params.task.trim().is_empty() {
            return ToolResult::error("'task' must not be empty".to_string());
        }

        if params.background && !link.can_wait {
            return ToolResult::error(format!(
                "this agent has no {TASK_WAIT_TOOL_NAME} tool, so a background result could not be collected; call {TASK_TOOL_NAME} without 'background'"
            ));
        }

        let parent_model = link.brain.read().await.current_model();
        let chosen = match choose_model(def, self.models.as_ref(), parent_model) {
            Ok(chosen) => chosen,
            Err(error) => return ToolResult::error(error),
        };
        let slot = match self.subagents.try_acquire() {
            Ok(slot) => slot,
            Err(full) => return ToolResult::error(full.to_string()),
        };

        if params.background {
            let result =
                self.start_background(def, chosen, link.clone(), first_message(&params), slot);
            return self.with_notices(result, &link);
        }

        let label = chosen.label();
        let result = run_subagent(
            &self.last_child_events,
            def,
            chosen,
            &link,
            first_message(&params),
            cancel_token.unwrap_or_default(),
            false,
        )
        .await;
        drop(slot);
        // Say which model it ran on, failed or not.
        let result = match result {
            ToolResult::Error {
                error,
                metadata: None,
            } => ToolResult::error_with_metadata(
                error,
                HashMap::from([
                    ("agent".to_string(), serde_json::json!(def.name)),
                    ("model".to_string(), serde_json::json!(label)),
                ]),
            ),
            other => other,
        };
        self.with_notices(result, &link)
    }
}

impl TaskTool {
    /// Start the subagent in the background and say how to collect it.
    fn start_background(
        &self,
        def: &SubagentDefinition,
        chosen: ChosenModel,
        link: ParentLink,
        goal: String,
        slot: super::background::Slot,
    ) -> ToolResult {
        let label = chosen.label();
        let def = def.clone();
        let hook = self.last_child_events.clone();
        let events = link.public_event_tx.clone();
        let start_events = link.public_event_tx.clone();
        let agent = def.name.clone();
        let info = self.subagents.spawn(
            &agent,
            &label,
            slot,
            move |cancel| async move {
                run_subagent(&hook, &def, chosen, &link, goal, cancel, true).await
            },
            move |info, result| {
                let outcome = match result {
                    ToolResult::Success { .. } => "finished".to_string(),
                    ToolResult::Error { error, .. } if error.ends_with("was cancelled") => {
                        "was cancelled".to_string()
                    }
                    ToolResult::Error { .. } => "failed".to_string(),
                    ToolResult::Denied => "was denied".to_string(),
                };
                tracing::info!(target: "agent::subagent", task = %info.id, agent = %notice_safe(&info.agent), outcome = %outcome, "background subagent ended");
                if let Some(tx) = &events {
                    let _ = tx.send(AgentEvent::SubagentsNotice {
                        notice: notice_safe_bounded(
                            &format!(
                                "subagents: background task {} ({}) {outcome}; collect it with {TASK_WAIT_TOOL_NAME}",
                                info.id, info.agent
                            ),
                            3 * 80,
                        ),
                    });
                }
            },
        );
        tracing::info!(target: "agent::subagent", task = %info.id, agent = %notice_safe(&info.agent), model = %info.model, "background subagent started");
        if let Some(tx) = &start_events {
            let _ = tx.send(AgentEvent::SubagentsNotice {
                notice: notice_safe_bounded(
                    &format!(
                        "subagents: background task {} started: {} on {}",
                        info.id, info.agent, info.model
                    ),
                    3 * 80,
                ),
            });
        }
        let mut metadata = HashMap::new();
        metadata.insert("task_id".to_string(), serde_json::json!(info.id));
        metadata.insert("agent".to_string(), serde_json::json!(info.agent));
        metadata.insert("model".to_string(), serde_json::json!(info.model));
        metadata.insert("background".to_string(), serde_json::json!(true));
        ToolResult::success_with_metadata(
            format!(
                "[subagent {} · {} · background task {}]\n\nStarted in the background. Collect its report with {TASK_WAIT_TOOL_NAME} (ids: [\"{}\"]).",
                info.agent, info.model, info.id, info.id
            ),
            metadata,
        )
    }
}

impl TaskTool {
    /// Put the catalog notices in front of the first result, when there is
    /// no event channel to show them on (the agent is driven without one).
    fn with_notices(&self, result: ToolResult, link: &ParentLink) -> ToolResult {
        use std::sync::atomic::Ordering;
        if link.public_event_tx.is_some()
            || self.catalog.notices().is_empty()
            || self.notices_reported.swap(true, Ordering::SeqCst)
        {
            return result;
        }
        let header = self.catalog.notices().join("\n");
        match result {
            ToolResult::Success { output, metadata } => ToolResult::Success {
                output: format!("{header}\n\n{output}"),
                metadata,
            },
            ToolResult::Error { error, metadata } => ToolResult::Error {
                error: format!("{header}\n\n{error}"),
                metadata,
            },
            other => other,
        }
    }
}

/// The subagent's first (and only) user message.
fn first_message(params: &TaskParams) -> String {
    match params
        .context
        .as_deref()
        .map(str::trim)
        .filter(|c| !c.is_empty())
    {
        Some(context) => format!("# Context\n\n{context}\n\n# Task\n\n{}", params.task.trim()),
        None => params.task.trim().to_string(),
    }
}

/// System prompt template of a subagent: shai's usual prompt (environment,
/// AGENTS.md, memory, skills), then the subagent's own persona.
pub(crate) fn subagent_prompt_template(def: &SubagentDefinition, tools: &[String]) -> String {
    let tools_line = if tools.is_empty() {
        "You have no tools at all.".to_string()
    } else {
        format!(
            "Your tools are exactly these, and no others: {}.",
            tools.join(", ")
        )
    };
    format!(
        "{{{{CODER_BASE_PROMPT}}}}\n\n\
         # Subagent: {name}\n\n\
         You are running as the subagent \"{name}\", started by another agent to do one task. \
         You do not see that agent's conversation: what you know about the task is in the first message. \
         Nobody can answer questions, so work on your own until the task is done or cannot be done. \
         Your last message is your report and the only thing the other agent receives: make it complete and self-contained.\n\n\
         {tools_line} If the task needs a tool you do not have, do not look for a way around it: \
         stop at once and report \"I don't have tool X\" for each missing tool, with what you could do without it.\n\n\
         {prompt}",
        name = def.name,
        prompt = def.prompt
    )
}

/// A subagent's tools: new instances of the per-agent ones, and the
/// parent's own instances of the others.
struct SubagentToolset {
    fresh: Vec<Box<dyn AnyTool>>,
    shared: Vec<Arc<dyn AnyTool>>,
}

/// The tools a subagent gets: those it asks for (or the default set) that
/// the parent has too.
fn subagent_tools(
    def: &SubagentDefinition,
    link: &ParentLink,
    todo_storage: &Arc<TodoStorage>,
) -> SubagentToolset {
    let wanted: Vec<&str> = match &def.tools {
        Some(tools) => tools.iter().map(String::as_str).collect(),
        None => subagent_tool_names(),
    };
    let parent_has: HashSet<String> = link.builtin_tools.iter().map(|t| t.name()).collect();

    let mut fresh: Vec<Box<dyn AnyTool>> = Vec::new();
    let mut shared: Vec<Arc<dyn AnyTool>> = Vec::new();
    for name in wanted {
        if name == TASK_TOOL_NAME || !parent_has.contains(name) {
            tracing::debug!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), tool = %name, "tool not given: the parent agent does not have it");
            continue;
        }
        if PER_AGENT_TOOLS.contains(&name) {
            if let Some(tool) = create_tool(
                name,
                link.fs_operation_log.clone(),
                todo_storage.clone(),
                &link.compaction_config.find_exclude_patterns,
                &Default::default(),
            ) {
                fresh.push(tool);
            }
        } else if let Some(tool) = link.builtin_tools.iter().find(|t| t.name() == name) {
            shared.push(tool.clone());
        }
    }
    SubagentToolset { fresh, shared }
}

/// Terminates the subagent if the `task` call is dropped before it ends
/// (the parent cancelled the call).
struct ChildGuard {
    controller: Option<AgentController>,
}

impl ChildGuard {
    fn disarm(&mut self) {
        self.controller = None;
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(controller) = self.controller.take() {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let _ = controller.terminate().await;
                });
            }
        }
    }
}

async fn run_subagent(
    #[cfg_attr(not(test), allow(unused_variables))] hook: &ChildEventsHook,
    def: &SubagentDefinition,
    chosen: ChosenModel,
    link: &ParentLink,
    goal: String,
    cancel: CancellationToken,
    background: bool,
) -> ToolResult {
    let label = chosen.label();

    // Permissions: what the parent has right now, never more. Without an
    // event channel nobody can be asked; in the background nobody may be
    // watching. Either way, what would need a prompt is refused.
    let mut claims = link.claims.read().await.clone();
    if link.public_event_tx.is_none() || background {
        claims.non_interactive();
    }
    let forward_prompts = !claims.is_non_interactive() && !claims.is_sudo();

    let todo_storage = Arc::new(TodoStorage::new());
    let toolset = subagent_tools(def, link, &todo_storage);
    let tool_names: Vec<String> = toolset
        .fresh
        .iter()
        .map(|t| t.name())
        .chain(toolset.shared.iter().map(|t| t.name()))
        .collect();

    let brain = CoderBrain::with_custom_prompt(
        chosen.llm.clone(),
        chosen.model.clone(),
        subagent_prompt_template(def, &tool_names),
        0.0,
    )
    .with_reasoning_effort(def.thinking.map(|t| t.reasoning_effort()));

    let mut builder = AgentBuilder::with_brain(Box::new(brain))
        .id(&format!(
            "subagent-{}-{}",
            def.name,
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ))
        .goal(&goal)
        .tools(toolset.fresh)
        .shared_tools(toolset.shared)
        .permissions(claims)
        .set_todo_storage(todo_storage);
    builder.compaction_config = link.compaction_config.clone();
    builder.verification_config = link.verification_config.clone();
    builder.fs_operation_log = link.fs_operation_log.clone();
    if let Some(dir) = &link.working_dir {
        builder = builder.working_dir(dir.clone());
    }
    let mut child = builder.build();
    child.method = link.method;

    let mut events = child.watch();
    let controller = child.controller();
    #[cfg(test)]
    if let Some(tx) = child.tool_ctx.public_event_tx.clone() {
        *hook.lock().unwrap_or_else(|p| p.into_inner()) = Some(tx);
    }
    let child_internal = child.tool_ctx.internal_tx.clone();
    let mut parent_internal = link.internal_tx.subscribe();
    let mut guard = ChildGuard {
        controller: Some(controller.clone()),
    };

    tracing::info!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), model = %label, "subagent started");
    let run = tokio::spawn(async move { child.run().await });
    tokio::pin!(run);

    let mut forwarded: HashSet<String> = HashSet::new();
    let mut model_error: Option<String> = None;
    let mut denied = false;
    let mut released = false;
    let mut cancelled = false;
    let mut lagged = false;
    let mut events_open = true;

    let outcome = loop {
        tokio::select! {
            joined = &mut run => break joined,
            event = events.recv(), if events_open => match event {
                Ok(event) => handle_event(
                    event,
                    def,
                    link,
                    forward_prompts,
                    &mut forwarded,
                    &mut model_error,
                    &mut denied,
                    &mut released,
                    &controller,
                ).await,
                Err(broadcast::error::RecvError::Lagged(missed)) => {
                    // Events were dropped, possibly a permission prompt. The
                    // subagent would then wait for an answer nobody was
                    // shown: stop it now instead.
                    tracing::warn!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), missed, "subagent events missed; stopping it");
                    lagged = true;
                    let _ = controller.terminate().await;
                }
                Err(broadcast::error::RecvError::Closed) => events_open = false,
            },
            answer = parent_internal.recv(), if forward_prompts => {
                if let Ok(InternalAgentEvent::PermissionResponseReceived { request_id, response }) = answer {
                    if forwarded.remove(&request_id) {
                        let _ = child_internal.send(InternalAgentEvent::PermissionResponseReceived {
                            request_id,
                            response,
                        });
                    }
                }
            },
            _ = cancel.cancelled(), if !cancelled => {
                cancelled = true;
                let _ = controller.terminate().await;
            }
        }
    };
    guard.disarm();

    // Events emitted right before the end (a model error, for one).
    while let Ok(event) = events.try_recv() {
        match event {
            AgentEvent::BrainResult {
                thought: Err(error),
                ..
            } => {
                model_error.get_or_insert(error.to_string());
            }
            AgentEvent::ToolCallCompleted { result, .. } if result.is_denied() => denied = true,
            _ => {}
        }
    }

    tracing::info!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), cancelled, failed = model_error.is_some(), "subagent finished");

    if cancelled {
        return ToolResult::error(format!("subagent '{}' was cancelled", def.name));
    }
    if lagged {
        return ToolResult::error(format!(
            "subagent '{}' was stopped: some of its events were missed, possibly a permission prompt",
            def.name
        ));
    }
    let result = match outcome {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            return ToolResult::error(format!("subagent '{}' failed: {error}", def.name))
        }
        Err(join_error) => {
            return ToolResult::error(format!("subagent '{}' failed: {join_error}", def.name))
        }
    };
    if let Some(error) = model_error {
        return ToolResult::error(format!(
            "subagent '{}' stopped on a model error: {error}",
            def.name
        ));
    }
    let Some(report) = last_report(&result.trace) else {
        // A denied tool call ends the subagent's turn, as it does the
        // parent's, and there is nobody to tell it what to do instead.
        return ToolResult::error(if denied {
            format!(
                "subagent '{}' stopped: a tool call it needed was denied",
                def.name
            )
        } else {
            format!("subagent '{}' finished without a report", def.name)
        });
    };

    let mut metadata = HashMap::new();
    metadata.insert("agent".to_string(), serde_json::json!(def.name));
    metadata.insert("model".to_string(), serde_json::json!(label));
    metadata.insert(
        "model_source".to_string(),
        serde_json::json!(chosen.source.to_string()),
    );
    ToolResult::success_with_metadata(
        format!(
            "[subagent {} · {} ({})]\n\n{}",
            def.name,
            label,
            chosen.source,
            truncate_report(&report, MAX_REPORT_CHARS)
        ),
        metadata,
    )
}

#[allow(clippy::too_many_arguments)]
async fn handle_event(
    event: AgentEvent,
    def: &SubagentDefinition,
    link: &ParentLink,
    forward_prompts: bool,
    forwarded: &mut HashSet<String>,
    model_error: &mut Option<String>,
    denied: &mut bool,
    released: &mut bool,
    controller: &AgentController,
) {
    match event {
        AgentEvent::StatusChanged {
            new_status: PublicAgentState::Paused,
            ..
        } if !*released => {
            // The subagent finished its turn. Let it go: without a
            // controller a paused agent completes.
            *released = true;
            let mut controller = controller.clone();
            let _ = controller.drop().await;
        }
        AgentEvent::BrainResult {
            thought: Err(error),
            ..
        } => {
            model_error.get_or_insert(error.to_string());
        }
        AgentEvent::ToolCallCompleted { result, .. } if result.is_denied() => {
            *denied = true;
        }
        AgentEvent::PermissionRequired {
            request_id,
            mut request,
        } if forward_prompts => {
            if let Some(tx) = &link.public_event_tx {
                request.operation = format!("subagent '{}': {}", def.name, request.operation);
                forwarded.insert(request_id.clone());
                let _ = tx.send(AgentEvent::PermissionRequired {
                    request_id,
                    request,
                });
            }
        }
        _ => {}
    }
}

/// Text of the last assistant message that has some.
fn last_report(trace: &[ChatMessage]) -> Option<String> {
    trace.iter().rev().find_map(|message| match message {
        ChatMessage::Assistant {
            content: Some(ChatMessageContent::Text(text)),
            ..
        } if !text.trim().is_empty() => Some(text.trim().to_string()),
        _ => None,
    })
}

/// At most `max` characters of `report`, with a note when cut.
pub(crate) fn truncate_report(report: &str, max: usize) -> String {
    let total = report.chars().count();
    if total <= max {
        return report.to_string();
    }
    let kept: String = report.chars().take(max).collect();
    format!("{kept}\n\n[report truncated: {max} of {total} characters shown]")
}
