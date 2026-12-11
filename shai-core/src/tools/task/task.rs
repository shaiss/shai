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
//! * the subagent's tools are a subset of the parent's built-in tools,
//!   never `task` itself and never MCP tools; `read`, `edit` and `write`
//!   are its own instances over its own operation log, so it must read a
//!   file itself before editing it and never drains the parent's pending
//!   edits; the other tools are the parent's instances, with the same limits;
//! * a prompt for a tool that needs approval goes to whoever answers the
//!   parent's prompts, under the same request id, and nowhere else; when the
//!   parent has no one to ask, the subagent is non-interactive too.

use super::catalog::{SubagentCatalog, DEFAULT_AGENT};
use super::definition::SubagentDefinition;
use super::model::{choose_model, ChosenModel, ConfigModels, SubagentModels};
use crate::agent::{
    Agent, AgentBuilder, AgentController, AgentCore, AgentEvent, Brain, ClaimManager,
    InternalAgentEvent, PermissionResponse, PublicAgentState,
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{broadcast, RwLock};
use tokio_util::sync::CancellationToken;

/// Name of the tool.
pub const TASK_TOOL_NAME: &str = "task";

/// Longest report handed back to the parent, in characters. The parent's
/// tool-output compaction can lower it (see [`report_limit_bytes`]).
pub const MAX_REPORT_CHARS: usize = 12_000;

/// Longest tool result, in bytes, that the parent's tool-output compaction
/// keeps whole (it counts bytes and drops a line it cannot fit whole).
pub(crate) fn output_limit_bytes(config: &CompactionConfig) -> usize {
    if config.enabled {
        config.max_output_chars
    } else {
        usize::MAX
    }
}

/// Share of the output limit the catalog notices may take when they go in
/// front of a result (one part in four).
const NOTICES_SHARE: usize = 4;

/// Tools that hold per-agent state and are created fresh for a subagent
/// rather than shared with the parent. The file tools hold the operation
/// log (files read, edits waiting for verification).
const PER_AGENT_TOOLS: &[&str] = &["todo_read", "todo_write", "read", "edit", "write"];

/// Built-in tools a subagent may be given: every built-in except `task`.
pub fn subagent_tool_names() -> Vec<&'static str> {
    TOOL_NAMES
        .iter()
        .copied()
        .filter(|name| *name != TASK_TOOL_NAME)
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
    brain: Arc<RwLock<Box<dyn Brain>>>,
    /// The parent's cache of `read` results, cleared after a subagent call
    /// because the subagent may have changed the files.
    read_cache: ReadCache,
    /// Generation of the parent's read cache (see `ToolCache::read_generation`).
    read_generation: Arc<AtomicU64>,
    /// The parent's built-in tools, minus every `task` tool.
    pub(crate) builtin_tools: Vec<Arc<dyn AnyTool>>,
    pub(crate) method: ToolCallMethod,
}

/// The `task` tool.
pub struct TaskTool {
    catalog: Arc<SubagentCatalog>,
    models: Arc<dyn SubagentModels>,
    parent: Mutex<Option<ParentLink>>,
    /// The catalog notices have been put in a tool result already.
    notices_reported: std::sync::atomic::AtomicBool,
    /// The event sender of the last subagent started, so a test can flood
    /// its channel.
    #[cfg(test)]
    pub(crate) last_child_events: Mutex<Option<broadcast::Sender<AgentEvent>>>,
    /// The internal sender of the last subagent started, so a test can see
    /// the answers it is given.
    #[cfg(test)]
    pub(crate) last_child_internal: Mutex<Option<broadcast::Sender<InternalAgentEvent>>>,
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
            #[cfg(test)]
            last_child_events: Mutex::new(None),
            #[cfg(test)]
            last_child_internal: Mutex::new(None),
        }
    }

    pub fn catalog(&self) -> &SubagentCatalog {
        &self.catalog
    }

    /// Tool-call method for subagents started from now on.
    fn set_method(&self, method: ToolCallMethod) {
        if let Some(link) = self
            .parent
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_mut()
        {
            link.method = method;
        }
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
    /// Pass a tool-call method switch on to every `task` tool of this agent.
    /// Not a re-attach, which would announce the project agents again.
    pub(crate) fn refresh_task_tool_method(&self) {
        for tool in &self.tool_ctx.available_tools {
            if let Some(task) = tool.as_any().downcast_ref::<TaskTool>() {
                task.set_method(self.method);
            }
        }
    }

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
                    && t.name() != TASK_TOOL_NAME
                    && t.as_any().downcast_ref::<TaskTool>().is_none()
            })
            .cloned()
            .collect();
        let link = ParentLink {
            claims: self.tool_ctx.claims.clone(),
            public_event_tx: self.tool_ctx.public_event_tx.clone(),
            internal_tx: self.tool_ctx.internal_tx.clone(),
            working_dir: self.tool_ctx.working_dir.clone(),
            compaction_config: self.tool_ctx.compaction_config.clone(),
            verification_config: self.tool_ctx.verification_config.clone(),
            brain: self.brain.clone(),
            read_cache: self.tool_ctx.tool_cache.read_cache.clone(),
            read_generation: self.tool_ctx.tool_cache.read_generation.clone(),
            builtin_tools,
            method: self.method,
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
}

// Written by hand, not with #[tool]: the description and the `agent` enum
// come from the discovered catalog, which the macro cannot express.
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
        // Every result of an attached call, errors included, can carry the
        // catalog notices. They are taken first so the report is sized to
        // fit next to them.
        let limit = output_limit_bytes(&link.compaction_config);
        let notices = self.take_notices(&link, limit / NOTICES_SHARE);
        let prefix = notices.map(|n| format!("{n}\n\n")).unwrap_or_default();
        let result = self
            .execute_attached(params, cancel_token, &link, prefix.len())
            .await;
        prepend(&prefix, result)
    }
}

/// `prefix` in front of a result's text.
fn prepend(prefix: &str, result: ToolResult) -> ToolResult {
    if prefix.is_empty() {
        return result;
    }
    match result {
        ToolResult::Success { output, metadata } => ToolResult::Success {
            output: format!("{prefix}{output}"),
            metadata,
        },
        ToolResult::Error { error, metadata } => ToolResult::Error {
            error: format!("{prefix}{error}"),
            metadata,
        },
        other => other,
    }
}

impl TaskTool {
    async fn execute_attached(
        &self,
        params: TaskParams,
        cancel_token: Option<CancellationToken>,
        link: &ParentLink,
        reserved: usize,
    ) -> ToolResult {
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
        // A file that would have defined this agent was skipped: say why,
        // since a lower-priority definition runs instead.
        let note = self
            .catalog
            .skipped_before(def)
            .map(|problem| format!("[note: a file for '{name}' was skipped: {problem}]\n\n"));

        let parent_model = link.brain.read().await.current_model();
        let chosen = match choose_model(def, self.models.as_ref(), parent_model) {
            Ok(chosen) => chosen,
            Err(error) => return ToolResult::error(error),
        };

        let note = note.unwrap_or_default();

        // Invalidated however the call ends: before it returns, or when it
        // is dropped (cancelled).
        let reset = ReadCacheReset::new(link);
        let result = run_subagent(
            self,
            def,
            chosen,
            link,
            first_message(&params),
            cancel_token.unwrap_or_default(),
            reserved + note.len(),
        )
        .await;
        // Done before the result reaches the parent, so its next `read`
        // cannot be served from before the subagent's edits.
        reset.reset().await;
        match result {
            ToolResult::Success { output, metadata } => ToolResult::Success {
                output: format!("{note}{output}"),
                metadata,
            },
            result => result,
        }
    }

    /// The catalog notices, at most `max_bytes` of them, to put in front of
    /// the first result when there is no event channel to show them on (the
    /// agent is driven without one). `None` once taken, or when there is an
    /// event channel.
    fn take_notices(&self, link: &ParentLink, max_bytes: usize) -> Option<String> {
        if link.public_event_tx.is_some()
            || self.catalog.notices().is_empty()
            || self.notices_reported.swap(true, Ordering::SeqCst)
        {
            return None;
        }
        Some(cap_lines(self.catalog.notices(), max_bytes))
    }
}

/// The lines joined, keeping whole lines while they fit in `max_bytes`
/// together with a closing "[N more notices not shown]" line.
pub(crate) fn cap_lines(lines: &[String], max_bytes: usize) -> String {
    let all = lines.join("\n");
    if all.len() <= max_bytes {
        return all;
    }
    let mut out = String::new();
    for (shown, line) in lines.iter().enumerate() {
        let more = format!("[{} more notices not shown]", lines.len() - shown);
        let sep = if out.is_empty() { 0 } else { 1 };
        // Room for this line and for the marker after it, unless it is the
        // last line.
        let after = if shown + 1 < lines.len() {
            1 + format!("[{} more notices not shown]", lines.len() - shown - 1).len()
        } else {
            0
        };
        if out.len() + sep + line.len() + after > max_bytes {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&more);
            return out;
        }
        if sep == 1 {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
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
pub(crate) fn subagent_prompt_template(def: &SubagentDefinition) -> String {
    format!(
        "{{{{CODER_BASE_PROMPT}}}}\n\n\
         # Subagent: {name}\n\n\
         You are running as the subagent \"{name}\", started by another agent to do one task. \
         You do not see that agent's conversation: what you know about the task is in the first message. \
         Nobody can answer questions, so work on your own until the task is done or cannot be done. \
         Your last message is your report and the only thing the other agent receives: make it complete and self-contained.\n\n\
         {prompt}",
        name = def.name,
        prompt = def.prompt
    )
}

/// A subagent's tools: new instances of the per-agent ones (over the
/// subagent's own operation log), and the parent's own instances of the
/// others.
pub(crate) struct SubagentToolset {
    pub(crate) fresh: Vec<Box<dyn AnyTool>>,
    pub(crate) shared: Vec<Arc<dyn AnyTool>>,
}

/// The tools a subagent gets: those it asks for (or the default set) that
/// the parent has too.
pub(crate) fn subagent_tools(
    def: &SubagentDefinition,
    link: &ParentLink,
    todo_storage: &Arc<TodoStorage>,
    fs_log: &Arc<FsOperationLog>,
) -> SubagentToolset {
    let wanted: Vec<&str> = match &def.tools {
        Some(tools) => tools.iter().map(String::as_str).collect(),
        None => subagent_tool_names(),
    };
    let parent_has: HashSet<String> = link.builtin_tools.iter().map(|t| t.name()).collect();

    let mut fresh: Vec<Box<dyn AnyTool>> = Vec::new();
    let mut shared: Vec<Arc<dyn AnyTool>> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for name in wanted {
        let name = runtime_tool_name(name);
        // Each tool once: a repeated name would offer the model two
        // identical tools (and two identical schemas in structured output).
        if !seen.insert(name) {
            continue;
        }
        if name == TASK_TOOL_NAME || !parent_has.contains(name) {
            tracing::debug!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), tool = %name, "tool not given: the parent agent does not have it");
            continue;
        }
        if PER_AGENT_TOOLS.contains(&name) {
            if let Some(tool) = create_tool(
                name,
                fs_log.clone(),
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

/// The name a tool registers under, for a name a definition may ask for.
/// They match except for `skills`, whose tool is called `skill`.
fn runtime_tool_name(name: &str) -> &str {
    match name {
        "skills" => "skill",
        other => other,
    }
}

type ReadCache = Arc<RwLock<Vec<(String, String)>>>;

/// Invalidates the parent's `read` cache: once a subagent ran, a cached
/// read may hold contents from before its edits. [`Self::reset`] does it
/// before the call returns; if the call is dropped first (cancelled), the
/// drop does it as well as it can.
struct ReadCacheReset {
    cache: ReadCache,
    generation: Arc<AtomicU64>,
    done: bool,
}

impl ReadCacheReset {
    fn new(link: &ParentLink) -> Self {
        Self {
            cache: link.read_cache.clone(),
            generation: link.read_generation.clone(),
            done: false,
        }
    }

    /// Clear the cache and bump its generation under the write lock, so
    /// that a parent `read` that overlapped the subagent cannot store its
    /// (possibly pre-edit) result afterwards.
    async fn reset(mut self) {
        let mut cache = self.cache.write().await;
        self.generation.fetch_add(1, Ordering::SeqCst);
        cache.clear();
        self.done = true;
    }
}

impl Drop for ReadCacheReset {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        // No await here: bump the generation now, so no overlapping read
        // stores its result, and clear the cache now or as soon as the lock
        // is free.
        self.generation.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut cache) = self.cache.try_write() {
            cache.clear();
        } else if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let cache = self.cache.clone();
            handle.spawn(async move { cache.write().await.clear() });
        }
    }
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
    _tool: &TaskTool,
    def: &SubagentDefinition,
    chosen: ChosenModel,
    link: &ParentLink,
    goal: String,
    cancel: CancellationToken,
    reserved: usize,
) -> ToolResult {
    let label = chosen.label();

    // Permissions: what the parent has right now, never more.
    let mut claims = link.claims.read().await.clone();
    if link.public_event_tx.is_none() {
        claims.non_interactive();
    }
    let forward_prompts = !claims.is_non_interactive() && !claims.is_sudo();

    let todo_storage = Arc::new(TodoStorage::new());
    // The subagent's own log: its edits are verified in its own loop, and
    // it cannot drain the parent's pending edits or use the parent's reads.
    let child_log = Arc::new(FsOperationLog::new());
    let toolset = subagent_tools(def, link, &todo_storage, &child_log);

    let brain = CoderBrain::with_custom_prompt(
        chosen.llm.clone(),
        chosen.model.clone(),
        subagent_prompt_template(def),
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
    builder.fs_operation_log = child_log;
    if let Some(dir) = &link.working_dir {
        builder = builder.working_dir(dir.clone());
    }
    let mut child = builder.build();
    child.method = link.method;

    let mut events = child.watch();
    let controller = child.controller();
    #[cfg(test)]
    if let Some(tx) = child.tool_ctx.public_event_tx.clone() {
        *_tool
            .last_child_events
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(tx);
    }
    let child_internal = child.tool_ctx.internal_tx.clone();
    #[cfg(test)]
    {
        *_tool
            .last_child_internal
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(child_internal.clone());
    }
    let mut parent_internal = link.internal_tx.subscribe();
    let mut guard = ChildGuard {
        controller: Some(controller.clone()),
    };

    tracing::info!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), model = %label, "subagent started");
    let run = tokio::spawn(async move { child.run().await });
    tokio::pin!(run);

    let mut gate = PromptGate::new(forward_prompts);
    let mut model_error: Option<String> = None;
    let mut denied = false;
    let mut released = false;
    let mut cancelled = false;
    let mut events_open = true;
    // When to abort the subagent's task if it has not ended after a lag.
    let mut abort_at: Option<tokio::time::Instant> = None;

    let outcome = loop {
        // Events first: a lag must be seen before any answer is passed on.
        tokio::select! {
            biased;
            joined = &mut run => break joined,
            event = events.recv(), if events_open => match event {
                Ok(event) => handle_event(
                    event,
                    def,
                    link,
                    &mut gate,
                    &child_internal,
                    &mut model_error,
                    &mut denied,
                    &mut released,
                    &controller,
                ).await,
                Err(broadcast::error::RecvError::Lagged(missed)) => {
                    tracing::warn!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), missed, "subagent events missed; stopping it");
                    stop_after_lag(&mut gate, &child_internal, &controller, &mut abort_at).await;
                }
                Err(broadcast::error::RecvError::Closed) => events_open = false,
            },
            _ = tokio::time::sleep_until(abort_at.unwrap_or_else(tokio::time::Instant::now)), if abort_at.is_some() => {
                // `terminate` failed or the subagent did not stop in time.
                abort_at = None;
                run.abort();
            },
            answer = parent_internal.recv(), if gate.takes_answers() => {
                if let Ok(InternalAgentEvent::PermissionResponseReceived { request_id, response }) = answer {
                    // Read every event the subagent has sent so far before
                    // passing an answer on: if some were missed, the answer
                    // must not reach it.
                    loop {
                        match events.try_recv() {
                            Ok(event) => handle_event(
                                event,
                                def,
                                link,
                                &mut gate,
                                &child_internal,
                                &mut model_error,
                                &mut denied,
                                &mut released,
                                &controller,
                            ).await,
                            Err(broadcast::error::TryRecvError::Lagged(missed)) => {
                                tracing::warn!(target: "agent::subagent", agent = %super::catalog::notice_safe(&def.name), missed, "subagent events missed; stopping it");
                                stop_after_lag(&mut gate, &child_internal, &controller, &mut abort_at).await;
                            }
                            Err(_) => break,
                        }
                    }
                    if gate.answer(&request_id) {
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
    let mut lagged = gate.lagged();
    drain_trailing_events(&mut events, &mut model_error, &mut denied, &mut lagged);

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
    // A denied tool call ends the subagent's turn, as it does the
    // parent's, and there is nobody to tell it what to do instead. Text it
    // wrote next to the denied call is narration, not a report.
    if denied {
        return ToolResult::error(format!(
            "subagent '{}' stopped: a tool call it needed was denied",
            def.name
        ));
    }
    let Some(report) = last_report(&result.trace) else {
        return ToolResult::error(format!("subagent '{}' finished without a report", def.name));
    };

    let mut metadata = HashMap::new();
    metadata.insert("agent".to_string(), serde_json::json!(def.name));
    metadata.insert("model".to_string(), serde_json::json!(label));
    metadata.insert(
        "model_source".to_string(),
        serde_json::json!(chosen.source.to_string()),
    );
    // The whole result (what goes in front of it included) must fit the
    // parent's tool-output limit: the report gets what is left.
    let header = format!(
        "[subagent {} · {} ({})]\n\n",
        def.name, label, chosen.source
    );
    let room = output_limit_bytes(&link.compaction_config)
        .saturating_sub(reserved)
        .saturating_sub(header.len());
    ToolResult::success_with_metadata(
        format!("{header}{}", fit_report(&report, MAX_REPORT_CHARS, room)),
        metadata,
    )
}

/// `report` whole if it fits `max_chars` characters and `room` bytes,
/// otherwise cut so that the cut text and its truncation note together fit.
pub(crate) fn fit_report(report: &str, max_chars: usize, room: usize) -> String {
    let total = report.chars().count();
    if total <= max_chars && report.len() <= room {
        return report.to_string();
    }
    // Longest the note can be: it never shows more than `total`.
    let marker = truncation_note(total, total).len();
    truncate_report_within(report, max_chars, room.saturating_sub(marker))
}

fn truncation_note(kept: usize, total: usize) -> String {
    format!("\n\n[report truncated: {kept} of {total} characters shown]")
}

/// How long a subagent gets to stop after a lag before its task is aborted.
const LAG_STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(2);

/// Events were dropped, possibly a permission prompt. The subagent would
/// then wait for an answer nobody was shown: stop it now instead. Prompts
/// already shown are denied, so a later approval cannot run a tool after
/// events were missed, and no prompt or answer is passed on again.
async fn stop_after_lag(
    gate: &mut PromptGate,
    child_internal: &broadcast::Sender<InternalAgentEvent>,
    controller: &AgentController,
    abort_at: &mut Option<tokio::time::Instant>,
) {
    let Some(pending) = gate.lag() else {
        return;
    };
    for request_id in pending {
        let _ = child_internal.send(InternalAgentEvent::PermissionResponseReceived {
            request_id,
            response: PermissionResponse::Forbidden,
        });
    }
    *abort_at = Some(match controller.terminate().await {
        Ok(()) => tokio::time::Instant::now() + LAG_STOP_GRACE,
        Err(_) => tokio::time::Instant::now(),
    });
}

/// Which of a subagent's permission prompts go to the parent's user, and
/// which answers come back. Fails closed: once events were missed, no
/// prompt is forwarded and no answer is passed on, ever.
#[derive(Debug)]
pub(crate) struct PromptGate {
    forward: bool,
    lagged: bool,
    forwarded: HashSet<String>,
}

impl PromptGate {
    /// `forward`: whether prompts go to the parent at all.
    pub(crate) fn new(forward: bool) -> Self {
        Self {
            forward,
            lagged: false,
            forwarded: HashSet::new(),
        }
    }

    /// Whether a prompt may be shown to the parent's user now.
    pub(crate) fn may_forward(&self) -> bool {
        self.forward && !self.lagged
    }

    /// Record a prompt shown to the parent's user.
    pub(crate) fn forwarded(&mut self, request_id: &str) {
        if self.may_forward() {
            self.forwarded.insert(request_id.to_string());
        }
    }

    /// Forget a prompt that could not be shown after all.
    pub(crate) fn withdraw(&mut self, request_id: &str) {
        self.forwarded.remove(request_id);
    }

    /// Whether answers from the parent are still read.
    pub(crate) fn takes_answers(&self) -> bool {
        self.may_forward()
    }

    /// Whether the answer to `request_id` goes to the subagent: only for a
    /// prompt that was shown, once, and never after a lag.
    pub(crate) fn answer(&mut self, request_id: &str) -> bool {
        !self.lagged && self.forwarded.remove(request_id)
    }

    /// Events were missed. The first time, the prompts still waiting for an
    /// answer (to be denied); `None` after that.
    pub(crate) fn lag(&mut self) -> Option<Vec<String>> {
        if self.lagged {
            return None;
        }
        self.lagged = true;
        let mut pending: Vec<String> = self.forwarded.drain().collect();
        pending.sort();
        Some(pending)
    }

    pub(crate) fn lagged(&self) -> bool {
        self.lagged
    }
}

/// Read what is left on the subagent's event channel once it ended. A lag
/// here also means events were missed (a trailing model error or denial
/// among them, perhaps), as it does while the subagent runs.
pub(crate) fn drain_trailing_events(
    events: &mut broadcast::Receiver<AgentEvent>,
    model_error: &mut Option<String>,
    denied: &mut bool,
    lagged: &mut bool,
) {
    loop {
        match events.try_recv() {
            Ok(AgentEvent::BrainResult {
                thought: Err(error),
                ..
            }) => {
                model_error.get_or_insert(error.to_string());
            }
            Ok(AgentEvent::ToolCallCompleted { result, .. }) if result.is_denied() => {
                *denied = true
            }
            Ok(_) => {}
            Err(broadcast::error::TryRecvError::Lagged(_)) => *lagged = true,
            Err(_) => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_event(
    event: AgentEvent,
    def: &SubagentDefinition,
    link: &ParentLink,
    gate: &mut PromptGate,
    child_internal: &broadcast::Sender<InternalAgentEvent>,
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
        } if gate.may_forward() => {
            let shown = link.public_event_tx.as_ref().is_some_and(|tx| {
                request.operation = format!("subagent '{}': {}", def.name, request.operation);
                gate.forwarded(&request_id);
                tx.send(AgentEvent::PermissionRequired {
                    request_id: request_id.clone(),
                    request,
                })
                .is_ok()
            });
            if !shown {
                // Nobody can see the prompt (no receiver left): deny it now
                // instead of leaving the subagent waiting for an answer.
                gate.withdraw(&request_id);
                let _ = child_internal.send(InternalAgentEvent::PermissionResponseReceived {
                    request_id,
                    response: PermissionResponse::Forbidden,
                });
            }
        }
        AgentEvent::PermissionRequired { request_id, .. } => {
            // Not forwarded (events were missed): deny rather than wait.
            let _ = child_internal.send(InternalAgentEvent::PermissionResponseReceived {
                request_id,
                response: PermissionResponse::Forbidden,
            });
        }
        _ => {}
    }
}

/// The subagent's final reply: the text of the last assistant message with
/// some, unless an assistant message after it (or the message itself) still
/// asks for tool calls, which makes its text narration, not a report.
pub(crate) fn last_report(trace: &[ChatMessage]) -> Option<String> {
    for message in trace.iter().rev() {
        let ChatMessage::Assistant {
            content,
            tool_calls,
            ..
        } = message
        else {
            continue;
        };
        if tool_calls.as_ref().is_some_and(|calls| !calls.is_empty()) {
            return None;
        }
        if let Some(ChatMessageContent::Text(text)) = content {
            if !text.trim().is_empty() {
                return Some(text.trim().to_string());
            }
        }
    }
    None
}

/// At most `max` characters of `report`, with a note when cut.
#[cfg(test)]
pub(crate) fn truncate_report(report: &str, max: usize) -> String {
    truncate_report_within(report, max, usize::MAX)
}

/// At most `max_chars` characters and `max_bytes` bytes of `report` (cut on
/// a character boundary), with a note when cut.
pub(crate) fn truncate_report_within(report: &str, max_chars: usize, max_bytes: usize) -> String {
    let total = report.chars().count();
    if total <= max_chars && report.len() <= max_bytes {
        return report.to_string();
    }
    let mut end = 0;
    let mut kept = 0;
    for (index, c) in report.char_indices() {
        if kept == max_chars || index + c.len_utf8() > max_bytes {
            break;
        }
        end = index + c.len_utf8();
        kept += 1;
    }
    format!("{}{}", &report[..end], truncation_note(kept, total))
}
