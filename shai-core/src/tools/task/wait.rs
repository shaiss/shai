// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! `task_wait` and `task_cancel`: collect and stop background subagents.

use super::background::{
    wait_timeout, Cancelled, Subagents, WaitEnd, Waited, DEFAULT_WAIT_SECS, MAX_WAIT_SECS,
};
use super::task::{TASK_CANCEL_TOOL_NAME, TASK_TOOL_NAME, TASK_WAIT_TOOL_NAME};
use crate::tools::types::{Tool, ToolCapability, ToolResult};
use crate::tools::BUILTIN_TOOL_GROUP;
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use shai_llm::ToolDescription;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// Most ids one call may name.
const MAX_IDS: usize = 32;

/// One id or a list of ids.
fn one_or_many<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Ids {
        One(String),
        Many(Vec<String>),
    }
    Ok(match Ids::deserialize(deserializer)? {
        Ids::One(id) => vec![id],
        Ids::Many(ids) => ids,
    })
}

/// Whether to wait for every task or for the first one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum WaitMode {
    #[default]
    All,
    Any,
}

/// Parameters of `task_wait`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TaskWaitParams {
    /// Ids returned by background `task` calls.
    #[serde(deserialize_with = "one_or_many")]
    pub ids: Vec<String>,
    /// `all` (default) or `any`.
    #[serde(default)]
    pub mode: WaitMode,
    /// Seconds to wait at most.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

/// Parameters of `task_cancel`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TaskCancelParams {
    #[serde(deserialize_with = "one_or_many")]
    pub ids: Vec<String>,
}

fn check_ids(ids: &[String]) -> Result<(), String> {
    if ids.is_empty() {
        return Err("'ids' must name at least one task id".to_string());
    }
    if ids.len() > MAX_IDS {
        return Err(format!("'ids' may name at most {MAX_IDS} tasks"));
    }
    Ok(())
}

/// An id as it may be shown back: what the model wrote, cleaned and short.
fn shown(id: &str) -> String {
    super::catalog::notice_safe_bounded(id, 24)
}

/// The `task_wait` tool.
#[derive(Default)]
pub struct TaskWaitTool {
    subagents: Mutex<Option<Arc<Subagents>>>,
}

impl TaskWaitTool {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn bind(&self, subagents: Arc<Subagents>) {
        *self.subagents.lock().unwrap_or_else(|p| p.into_inner()) = Some(subagents);
    }

    fn subagents(&self) -> Option<Arc<Subagents>> {
        self.subagents
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

impl ToolDescription for TaskWaitTool {
    fn name(&self) -> String {
        TASK_WAIT_TOOL_NAME.to_string()
    }

    fn description(&self) -> String {
        format!(
            "Wait for background subagents started with `{TASK_TOOL_NAME}` (`background: true`) and return their reports.\n\
             By default it waits until every id given has finished; with `mode: \"any\"` it returns as soon as one has. \
             Each finished report is returned once, with the same header as a blocking `{TASK_TOOL_NAME}` call; \
             tasks that are still running when it returns keep running and can be waited for again. \
             It waits {DEFAULT_WAIT_SECS} seconds at most unless `timeout_secs` says otherwise (up to {MAX_WAIT_SECS})."
        )
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Task ids returned by background task calls, e.g. [\"bg-1\", \"bg-2\"]."
                },
                "mode": {
                    "type": "string",
                    "enum": ["all", "any"],
                    "description": "all (default): wait for every task. any: return when the first one finishes."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_WAIT_SECS,
                    "description": format!("Seconds to wait at most (default {DEFAULT_WAIT_SECS}).")
                }
            },
            "required": ["ids"]
        })
    }

    fn group(&self) -> Option<&str> {
        Some(BUILTIN_TOOL_GROUP)
    }
}

#[async_trait]
impl Tool for TaskWaitTool {
    type Params = TaskWaitParams;

    fn capabilities(&self) -> &'static [ToolCapability] {
        &[]
    }

    async fn execute(
        &self,
        params: TaskWaitParams,
        cancel_token: Option<CancellationToken>,
    ) -> ToolResult {
        let Some(subagents) = self.subagents() else {
            return ToolResult::error(format!(
                "{TASK_WAIT_TOOL_NAME} has no background tasks to wait for: this agent has no {TASK_TOOL_NAME} tool"
            ));
        };
        if let Err(error) = check_ids(&params.ids) {
            return ToolResult::error(error);
        }
        let timeout = wait_timeout(params.timeout_secs);
        let cancel = cancel_token.unwrap_or_default();
        let (items, timed_out) = match subagents
            .wait(&params.ids, params.mode == WaitMode::Any, timeout, &cancel)
            .await
        {
            WaitEnd::Done(items) => (items, false),
            WaitEnd::TimedOut(items) => (items, true),
            WaitEnd::Cancelled => {
                return ToolResult::error(format!("{TASK_WAIT_TOOL_NAME} was cancelled"))
            }
        };
        render_wait(&items, timed_out, timeout.as_secs())
    }
}

/// The text `task_wait` returns.
fn render_wait(items: &[Waited], timed_out: bool, timeout_secs: u64) -> ToolResult {
    let mut sections = Vec::new();
    let mut finished = Vec::new();
    let mut running = Vec::new();
    let mut unknown = Vec::new();
    for item in items {
        match item {
            Waited::Finished(info, result) => {
                finished.push(info.id.clone());
                let (status, body) = match result {
                    ToolResult::Success { output, .. } => ("finished", output.clone()),
                    ToolResult::Error { error, .. } => ("failed", error.clone()),
                    ToolResult::Denied => ("denied", "the subagent was denied".to_string()),
                };
                sections.push(format!("[task {} · {status}]\n{body}", info.id));
            }
            Waited::Running(info) => {
                running.push(info.id.clone());
                sections.push(format!(
                    "[task {} · still running: {} on {}]",
                    info.id, info.agent, info.model
                ));
            }
            Waited::Unknown(id) => {
                unknown.push(shown(id));
                sections.push(format!(
                    "[task {} · unknown: never started, already collected, or cancelled]",
                    shown(id)
                ));
            }
        }
    }
    let mut text = String::new();
    if timed_out {
        text.push_str(&format!(
            "Stopped waiting after {timeout_secs} s; {} task(s) still running. Wait again or cancel them with {TASK_CANCEL_TOOL_NAME}.\n\n",
            running.len()
        ));
    }
    text.push_str(&sections.join("\n\n"));
    let mut metadata = HashMap::new();
    metadata.insert("finished".to_string(), serde_json::json!(finished));
    metadata.insert("running".to_string(), serde_json::json!(running));
    metadata.insert("unknown".to_string(), serde_json::json!(unknown));
    metadata.insert("timed_out".to_string(), serde_json::json!(timed_out));
    if finished.is_empty() && running.is_empty() {
        ToolResult::error_with_metadata(text, metadata)
    } else {
        ToolResult::success_with_metadata(text, metadata)
    }
}

/// The `task_cancel` tool.
#[derive(Default)]
pub struct TaskCancelTool {
    subagents: Mutex<Option<Arc<Subagents>>>,
}

impl TaskCancelTool {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn bind(&self, subagents: Arc<Subagents>) {
        *self.subagents.lock().unwrap_or_else(|p| p.into_inner()) = Some(subagents);
    }
}

impl ToolDescription for TaskCancelTool {
    fn name(&self) -> String {
        TASK_CANCEL_TOOL_NAME.to_string()
    }

    fn description(&self) -> String {
        format!(
            "Stop background subagents started with `{TASK_TOOL_NAME}` (`background: true`). \
             A stopped task's work so far is lost and it cannot be waited for. \
             A task that has already finished is left alone: collect it with `{TASK_WAIT_TOOL_NAME}`."
        )
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Task ids to stop, e.g. [\"bg-1\"]."
                }
            },
            "required": ["ids"]
        })
    }

    fn group(&self) -> Option<&str> {
        Some(BUILTIN_TOOL_GROUP)
    }
}

#[async_trait]
impl Tool for TaskCancelTool {
    type Params = TaskCancelParams;

    fn capabilities(&self) -> &'static [ToolCapability] {
        &[]
    }

    async fn execute(
        &self,
        params: TaskCancelParams,
        _cancel_token: Option<CancellationToken>,
    ) -> ToolResult {
        let subagents = self
            .subagents
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let Some(subagents) = subagents else {
            return ToolResult::error(format!(
                "{TASK_CANCEL_TOOL_NAME} has no background tasks to stop: this agent has no {TASK_TOOL_NAME} tool"
            ));
        };
        if let Err(error) = check_ids(&params.ids) {
            return ToolResult::error(error);
        }
        let lines: Vec<String> = subagents
            .cancel(&params.ids)
            .into_iter()
            .map(|outcome| match outcome {
                Cancelled::Stopped(info) => format!("{}: cancelled ({})", info.id, info.agent),
                Cancelled::AlreadyFinished(info) => format!(
                    "{}: already finished; collect it with {TASK_WAIT_TOOL_NAME}",
                    info.id
                ),
                Cancelled::Unknown(id) => format!("{}: unknown task id", shown(&id)),
            })
            .collect();
        ToolResult::success(lines.join("\n"))
    }
}
