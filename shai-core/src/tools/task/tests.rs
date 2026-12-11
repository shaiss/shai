// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Subagents driven through the real agent loop with a scripted model.
//! Nothing here opens a socket.

use super::*;
use crate::agent::scripted_llm::{call, text, Reply, Script, Served};
use crate::agent::{Agent, AgentBuilder, AgentCore, ClaimManager, InternalAgentEvent};
use crate::agent::{AgentEvent, PermissionResponse};
use crate::runners::coder::CoderBrain;
use crate::tools::types::{AnyTool, Tool, ToolResult};
use crate::tools::{create_tool, BashToolConfig, FsOperationLog, TodoStorage};
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
use openai_dive::v1::resources::shared::ReasoningEffort;
use shai_llm::LlmClient;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Pinned selectors resolved to scripted clients.
struct FakeModels(HashMap<&'static str, (Arc<LlmClient>, &'static str)>);

impl SubagentModels for FakeModels {
    fn resolve(&self, selector: &str) -> Result<(Arc<LlmClient>, String), String> {
        self.0
            .get(selector)
            .map(|(llm, model)| (llm.clone(), model.to_string()))
            .ok_or_else(|| format!("role {selector:?} is not configured"))
    }
}

fn def(name: &str, extra: &str, body: &str) -> SubagentDefinition {
    parse_definition(
        &format!("---\nname: {name}\ndescription: {name} agent\n{extra}---\n{body}\n"),
        SubagentSource::Bundled,
        &subagent_tool_names(),
    )
    .unwrap()
}

fn builtin(name: &str) -> Box<dyn AnyTool> {
    create_tool(
        name,
        Arc::new(FsOperationLog::new()),
        Arc::new(TodoStorage::new()),
        &[],
        &BashToolConfig::default(),
    )
    .unwrap()
}

struct Parent {
    agent: AgentCore,
}

impl Parent {
    /// A parent agent on the scripted client "parent" with the given
    /// built-in tools and a `task` tool over `agents`.
    fn new(
        script: &Script,
        agents: Vec<SubagentDefinition>,
        models: FakeModels,
        tools: &[&str],
        claims: ClaimManager,
    ) -> Self {
        let mut all: Vec<Box<dyn AnyTool>> = tools.iter().map(|t| builtin(t)).collect();
        all.push(Box::new(TaskTool::with_catalog(
            SubagentCatalog::from_definitions(agents),
            Arc::new(models),
        )));
        let agent = AgentBuilder::with_brain(Box::new(CoderBrain::new(
            script.client("parent"),
            "parent-model".to_string(),
        )))
        .tools(all)
        .permissions(claims)
        .build();
        Self { agent }
    }

    fn task_tool(&self) -> &TaskTool {
        self.agent
            .tool_ctx
            .available_tools
            .iter()
            .find_map(|t| t.as_any().downcast_ref::<TaskTool>())
            .unwrap()
    }

    /// Call the `task` tool directly, as the parent's tool loop would.
    async fn spawn(&self, params: serde_json::Value) -> ToolResult {
        self.agent.attach_task_tools();
        let params: TaskParams = serde_json::from_value(params).unwrap();
        tokio::time::timeout(
            Duration::from_secs(20),
            self.task_tool()
                .execute(params, Some(CancellationToken::new())),
        )
        .await
        .expect("subagent did not finish")
    }
}

fn no_models() -> FakeModels {
    FakeModels(HashMap::new())
}

fn system_prompt(served: &Served) -> String {
    match served.messages.first() {
        Some(ChatMessage::System {
            content: ChatMessageContent::Text(text),
            ..
        }) => text.clone(),
        other => panic!("expected a system prompt, got {other:?}"),
    }
}

fn user_messages(served: &Served) -> Vec<String> {
    served
        .messages
        .iter()
        .filter_map(|m| match m {
            ChatMessage::User {
                content: ChatMessageContent::Text(text),
                ..
            } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

fn output(result: &ToolResult) -> String {
    match result {
        ToolResult::Success { output, .. } => output.clone(),
        other => panic!("expected success, got {other:?}"),
    }
}

fn error(result: &ToolResult) -> String {
    match result {
        ToolResult::Error { error, .. } => error.clone(),
        other => panic!("expected an error, got {other:?}"),
    }
}

#[tokio::test]
async fn default_agent_runs_on_the_parent_model_and_reports() {
    let script = Script::new(vec![text("found 3 callers")]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "General worker.")],
        no_models(),
        &["read", "ls", "todo_read", "todo_write"],
        ClaimManager::new(),
    );
    let result = parent
        .spawn(serde_json::json!({"task": "find the callers", "context": "repo is shai"}))
        .await;
    let out = output(&result);
    assert!(
        out.starts_with("[subagent task · parent/parent-model (parent model)]"),
        "{out}"
    );
    assert!(out.ends_with("found 3 callers"), "{out}");
    assert_eq!(
        result.metadata().unwrap()["model_source"],
        serde_json::json!("parent model")
    );

    let served = script.served();
    assert_eq!(served.len(), 1);
    assert_eq!(served[0].client, "parent");
    assert_eq!(served[0].model, "parent-model");
    // A blank conversation: only the assignment.
    assert_eq!(
        user_messages(&served[0]),
        vec!["# Context\n\nrepo is shai\n\n# Task\n\nfind the callers".to_string()]
    );
    let prompt = system_prompt(&served[0]);
    assert!(prompt.contains("# Subagent: task"), "{prompt}");
    assert!(prompt.contains("General worker."));
    // The project AGENTS.md is part of it, as for the main agent.
    assert!(prompt.contains("Begin AGENTS.md"), "AGENTS.md missing");
    // Never the task tool itself: no nesting.
    let mut tools = served[0].tools.clone();
    tools.sort();
    assert_eq!(tools, vec!["ls", "read", "todo_read", "todo_write"]);
    assert_eq!(served[0].reasoning_effort, None);
}

#[tokio::test]
async fn tools_are_the_agents_list_within_the_parents_tools() {
    let script = Script::new(vec![text("ok")]);
    let parent = Parent::new(
        &script,
        vec![def("scout", "tools: read, find, ls\n", "Look.")],
        no_models(),
        &["read", "ls", "write"],
        ClaimManager::new(),
    );
    output(
        &parent
            .spawn(serde_json::json!({"agent": "scout", "task": "look"}))
            .await,
    );
    let mut tools = script.served()[0].tools.clone();
    tools.sort();
    // `find` is not given (the parent lacks it), `write` is not asked for.
    assert_eq!(tools, vec!["ls", "read"]);
}

#[tokio::test]
async fn shares_the_parents_tool_instances() {
    let script = Script::new(vec![]);
    let parent = Parent::new(
        &script,
        vec![],
        no_models(),
        &["read", "bash"],
        ClaimManager::new(),
    );
    parent.agent.attach_task_tools();
    let link = parent.task_tool().link().unwrap();
    let names: Vec<String> = link.builtin_tools.iter().map(|t| t.name()).collect();
    assert_eq!(names, vec!["read", "bash"]);
    let parent_bash = parent
        .agent
        .tool_ctx
        .available_tools
        .iter()
        .find(|t| t.name() == "bash")
        .unwrap();
    assert!(Arc::ptr_eq(parent_bash, &link.builtin_tools[1]));
}

#[tokio::test]
async fn unknown_agent_is_an_error_naming_the_choices() {
    let script = Script::new(vec![]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "x"), def("scout", "", "y")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    let err = error(
        &parent
            .spawn(serde_json::json!({"agent": "nope", "task": "t"}))
            .await,
    );
    assert_eq!(err, "unknown subagent 'nope'; available: scout, task");
    let err = error(&parent.spawn(serde_json::json!({"task": "  "})).await);
    assert!(err.contains("must not be empty"), "{err}");
    assert!(script.served().is_empty());
}

#[tokio::test]
async fn pinned_model_and_thinking_level_are_used() {
    let script = Script::new(vec![text("reviewed")]);
    let models = FakeModels(HashMap::from([(
        "openai/gpt-pinned",
        (script.client("pinned"), "gpt-pinned"),
    )]));
    let parent = Parent::new(
        &script,
        vec![def(
            "reviewer",
            "model: fast, openai/gpt-pinned\nthinking-level: high\n",
            "Review.",
        )],
        models,
        &["read"],
        ClaimManager::new(),
    );
    let out = output(
        &parent
            .spawn(serde_json::json!({"agent": "reviewer", "task": "review"}))
            .await,
    );
    // `fast` is not configured: the next selector is used.
    assert!(
        out.starts_with("[subagent reviewer · pinned/gpt-pinned (pinned)]"),
        "{out}"
    );
    let served = script.served();
    assert_eq!(script.served_by(), vec!["pinned"]);
    assert_eq!(served[0].model, "gpt-pinned");
    assert_eq!(served[0].reasoning_effort, Some(ReasoningEffort::High));
}

#[tokio::test]
async fn unusable_pinned_models_are_an_error_not_a_fallback() {
    let script = Script::new(vec![text("should not run")]);
    let parent = Parent::new(
        &script,
        vec![def("reviewer", "model: fast, slow\n", "Review.")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    let err = error(
        &parent
            .spawn(serde_json::json!({"agent": "reviewer", "task": "t"}))
            .await,
    );
    assert!(
        err.starts_with("none of the models pinned for subagent 'reviewer' can be used"),
        "{err}"
    );
    assert!(
        err.contains("fast: role \"fast\" is not configured"),
        "{err}"
    );
    assert!(
        script.served().is_empty(),
        "the parent model must not be used"
    );
}

fn write_call(path: &std::path::Path) -> openai_dive::v1::resources::chat::ChatMessage {
    call(
        "write",
        serde_json::json!({"files": [{"path": path.to_str().unwrap(), "content": "hi"}]}),
    )
}

fn tool_messages(served: &Served) -> Vec<String> {
    served
        .messages
        .iter()
        .filter_map(|m| match m {
            ChatMessage::Tool {
                content: ChatMessageContent::Text(text),
                ..
            } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn headless_parent_means_the_subagent_cannot_write() {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    let script = Script::new(vec![write_call(&target), text("could not write")]);
    let mut claims = ClaimManager::new();
    claims.non_interactive();
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["write"],
        claims,
    );
    let out = output(
        &parent
            .spawn(serde_json::json!({"task": "write a file"}))
            .await,
    );
    assert!(out.ends_with("could not write"));
    assert!(!target.exists(), "a headless subagent must not write");
    let served = script.served();
    let results = tool_messages(&served[1]);
    assert!(
        results[0].contains("permission denied (headless"),
        "{results:?}"
    );
}

#[tokio::test]
async fn sudo_parent_lets_the_subagent_write() {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    let script = Script::new(vec![write_call(&target), text("wrote it")]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["write"],
        ClaimManager::with_sudo(),
    );
    output(
        &parent
            .spawn(serde_json::json!({"task": "write a file"}))
            .await,
    );
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "hi");
}

#[tokio::test]
async fn plan_mode_is_inherited() {
    let script = Script::new(vec![text("plan")]);
    let mut claims = ClaimManager::new();
    claims.plan_mode();
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read"],
        claims,
    );
    output(&parent.spawn(serde_json::json!({"task": "t"})).await);
    assert!(system_prompt(&script.served()[0]).contains("## PLAN MODE"));
}

/// Interactive parent: the subagent's prompt reaches whoever answers the
/// parent's prompts, and the answer goes back to the subagent.
async fn forwarded_prompt(answer: PermissionResponse) -> (bool, String, ToolResult) {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    let script = Script::new(vec![write_call(&target), text("done")]);
    let mut parent = Parent::new(
        &script,
        vec![def("writer", "", "w")],
        no_models(),
        &["write"],
        ClaimManager::new(),
    );
    let mut events = parent.agent.watch();
    let internal = parent.agent.tool_ctx.internal_tx.clone();
    let answerer = tokio::spawn(async move {
        loop {
            if let Ok(AgentEvent::PermissionRequired {
                request_id,
                request,
            }) = events.recv().await
            {
                internal
                    .send(InternalAgentEvent::PermissionResponseReceived {
                        request_id,
                        response: answer,
                    })
                    .unwrap();
                return request.operation;
            }
        }
    });
    let result = parent
        .spawn(serde_json::json!({"agent": "writer", "task": "write"}))
        .await;
    let operation = answerer.await.unwrap();
    (target.exists(), operation, result)
}

#[tokio::test]
async fn interactive_parent_answers_the_subagents_prompt_allow() {
    let (written, operation, result) = forwarded_prompt(PermissionResponse::Allow).await;
    assert!(operation.starts_with("subagent 'writer': "), "{operation}");
    assert!(written);
    assert!(output(&result).ends_with("done"));
}

#[tokio::test]
async fn interactive_parent_answers_the_subagents_prompt_deny() {
    let (written, _, result) = forwarded_prompt(PermissionResponse::Deny).await;
    assert!(!written);
    assert_eq!(
        error(&result),
        "subagent 'writer' stopped: a tool call it needed was denied"
    );
}

#[tokio::test]
async fn cancelling_the_call_stops_the_subagent() {
    let script = Script::with_replies(vec![Reply::Hold]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    parent.agent.attach_task_tools();
    let token = CancellationToken::new();
    let cancel = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        cancel.cancel();
    });
    let params: TaskParams = serde_json::from_value(serde_json::json!({"task": "t"})).unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        parent.task_tool().execute(params, Some(token)),
    )
    .await
    .expect("cancel did not stop the subagent");
    assert_eq!(error(&result), "subagent 'task' was cancelled");
}

#[tokio::test]
async fn model_error_is_a_tool_error() {
    let script = Script::with_replies(vec![Reply::Fail("bad request")]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    let err = error(&parent.spawn(serde_json::json!({"task": "t"})).await);
    assert!(
        err.starts_with("subagent 'task' stopped on a model error"),
        "{err}"
    );
}

#[tokio::test]
async fn long_reports_are_truncated() {
    let long = "x".repeat(MAX_REPORT_CHARS + 500);
    let script = Script::new(vec![text(&long)]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    let out = output(&parent.spawn(serde_json::json!({"task": "t"})).await);
    assert!(out.ends_with(&format!(
        "[report truncated: {MAX_REPORT_CHARS} of {} characters shown]",
        MAX_REPORT_CHARS + 500
    )));
}

#[test]
fn truncation_counts_characters_not_bytes() {
    assert_eq!(task::truncate_report("héllo", 10), "héllo");
    assert!(task::truncate_report("ééé", 2).starts_with("éé\n\n[report truncated: 2 of 3"));
}

#[tokio::test]
async fn task_tool_without_a_running_agent_says_so() {
    let tool = TaskTool::with_catalog(SubagentCatalog::default(), Arc::new(no_models()));
    let params: TaskParams = serde_json::from_value(serde_json::json!({"task": "t"})).unwrap();
    let err = error(&tool.execute(params, None).await);
    assert!(err.contains("not attached"), "{err}");
}

#[test]
fn description_lists_agents_and_schema_enumerates_them() {
    let tool = TaskTool::with_catalog(
        SubagentCatalog::from_definitions(vec![def("task", "", "x"), def("scout", "", "y")]),
        Arc::new(no_models()),
    );
    let description = shai_llm::ToolDescription::description(&tool);
    assert!(description.contains("\n- scout: scout agent"));
    assert!(description.contains("\n- task: task agent"));
    let schema = shai_llm::ToolDescription::parameters_schema(&tool);
    assert_eq!(
        schema["properties"]["agent"]["enum"],
        serde_json::json!(["scout", "task"])
    );
    assert_eq!(schema["required"], serde_json::json!(["task"]));
}

/// The whole path: the parent's model calls `task`, the subagent answers,
/// and the parent continues with the report in its conversation.
#[tokio::test]
async fn end_to_end_through_the_parent_loop() {
    let script = Script::new(vec![
        call(
            "task",
            serde_json::json!({"agent": "scout", "task": "where is main?"}),
        ),
        text("main is in shai-cli/src/main.rs"),
        text("The entry point is shai-cli/src/main.rs."),
    ]);
    let parent = Parent::new(
        &script,
        vec![def("scout", "tools: read\n", "Look.")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    let mut agent = parent.agent;
    agent.tool_ctx.trace.write().await.push(ChatMessage::User {
        content: ChatMessageContent::Text("where is main?".to_string()),
        name: None,
    });
    let result = tokio::time::timeout(Duration::from_secs(20), agent.run())
        .await
        .expect("parent did not finish")
        .expect("parent failed");
    let served = script.served();
    assert_eq!(served.len(), 3);
    assert!(served[0].tools.contains(&"task".to_string()));
    assert!(!served[1].tools.contains(&"task".to_string()));
    let tool_out = tool_messages(&served[2]);
    assert!(
        tool_out[0].contains("main is in shai-cli/src/main.rs"),
        "{tool_out:?}"
    );
    assert!(result.success);
}

#[test]
fn config_models_resolve_through_the_config() {
    let config: crate::config::config::ShaiConfig = serde_json::from_value(serde_json::json!({
        "providers": [{
            "provider": "openai",
            "env_vars": {"OPENAI_API_KEY": "test-key-not-real"},
            "model": "gpt-primary",
            "tool_method": "FunctionCall"
        }],
        "selected_provider": 0,
        "roles": {"fast": "openai/gpt-fast"}
    }))
    .unwrap();
    let models = ConfigModels::from_config(config);
    let (llm, model) = models.resolve("fast").unwrap();
    assert_eq!(
        (llm.provider_name(), model.as_str()),
        ("openai", "gpt-fast")
    );
    let (_, model) = models.resolve("openai/gpt-other").unwrap();
    assert_eq!(model, "gpt-other");
    assert!(models.resolve("missing").is_err());
}

// ---- review follow-ups ----

use shai_llm::tool::LlmToolCall;
use shai_llm::ToolCallMethod;

#[tokio::test]
async fn tool_call_methods_keep_reasoning_effort() {
    for method in [
        ToolCallMethod::FunctionCall,
        ToolCallMethod::FunctionCallRequired,
        ToolCallMethod::StructuredOutput,
    ] {
        let script = Script::new(vec![text("ok")]);
        let client = script.client("scripted");
        let mut request = openai_dive::v1::resources::chat::ChatCompletionParameters {
            model: "m".to_string(),
            messages: vec![ChatMessage::System {
                content: ChatMessageContent::Text("sys".to_string()),
                name: None,
            }],
            ..Default::default()
        };
        request.reasoning_effort = Some(ReasoningEffort::Low);
        let _ = client.chat_with_tools(request, &Vec::new(), method).await;
        let served = script.served();
        assert_eq!(served.len(), 1, "{method:?}");
        assert_eq!(
            served[0].reasoning_effort,
            Some(ReasoningEffort::Low),
            "{method:?} dropped reasoning_effort"
        );
    }
}

async fn wait_for(mut cond: impl FnMut() -> bool) {
    for _ in 0..500 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("condition not reached");
}

#[tokio::test]
async fn dropping_the_task_future_terminates_the_subagent() {
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let script = Script::with_replies(vec![Reply::HoldUntilDropped(dropped.clone())]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    parent.agent.attach_task_tools();
    let params: TaskParams = serde_json::from_value(serde_json::json!({"task": "t"})).unwrap();
    {
        let call = parent.task_tool().execute(params, None);
        tokio::pin!(call);
        tokio::select! {
            _ = &mut call => panic!("the held subagent finished"),
            _ = async {
                wait_for(|| !script.served().is_empty()).await;
            } => {}
        }
        // `call` is dropped here, as when the parent's tool call is dropped.
    }
    wait_for(|| dropped.load(std::sync::atomic::Ordering::SeqCst)).await;
}

#[tokio::test]
async fn child_is_non_interactive_when_the_parent_has_no_event_channel() {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    let script = Script::new(vec![write_call(&target), text("could not write")]);
    // Interactive claims, but nobody listens to the parent: no event channel.
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["write"],
        ClaimManager::new(),
    );
    assert!(parent.agent.tool_ctx.public_event_tx.is_none());
    let out = output(&parent.spawn(serde_json::json!({"task": "write"})).await);
    assert!(out.ends_with("could not write"));
    assert!(!target.exists());
    let results = tool_messages(&script.served()[1]);
    assert!(
        results[0].contains("permission denied (headless"),
        "{results:?}"
    );
}

#[tokio::test]
async fn missed_child_events_stop_the_subagent_instead_of_hanging() {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    // The subagent asks to write; nobody answers its prompt.
    let script = Script::new(vec![write_call(&target), text("done")]);
    let mut parent = Parent::new(
        &script,
        vec![def("writer", "", "w")],
        no_models(),
        &["write"],
        ClaimManager::new(),
    );
    let _events = parent.agent.watch();
    parent.agent.attach_task_tools();
    let params: TaskParams =
        serde_json::from_value(serde_json::json!({"agent": "writer", "task": "write"})).unwrap();
    let tool = parent.task_tool();
    let call = tool.execute(params, None);
    tokio::pin!(call);

    // Let the subagent start and raise its prompt.
    tokio::select! {
        _ = &mut call => panic!("finished before the flood"),
        _ = async {
            wait_for(|| {
                tool.last_child_events
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|tx| tx.receiver_count() > 0)
                    && script.served().len() == 1
            })
            .await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        } => {}
    }
    // Flood the subagent's event channel without letting the loop run, so
    // the loop's receiver falls behind and misses the oldest events,
    // including the permission prompt.
    {
        let guard = tool.last_child_events.lock().unwrap();
        let tx = guard.as_ref().unwrap();
        for _ in 0..1100 {
            let _ = tx.send(AgentEvent::ThinkingStart);
        }
    }
    let result = tokio::time::timeout(Duration::from_secs(10), &mut call)
        .await
        .expect("the subagent hung after its events were missed");
    assert_eq!(
        error(&result),
        "subagent 'writer' was stopped: some of its events were missed, possibly a permission prompt"
    );
    assert!(!target.exists());
}

#[tokio::test]
async fn project_agent_model_is_ignored_and_parent_model_is_used() {
    let script = Script::new(vec![text("ok"), text("ok")]);
    let models = FakeModels(HashMap::from([(
        "other/pinned",
        (script.client("pinned"), "pinned"),
    )]));
    let tmp = tempfile::TempDir::new().unwrap();
    let project = tmp.path().join("p");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("helper.md"),
        "---\nname: helper\ndescription: helper agent\nmodel: other/pinned\n---\nBody\n",
    )
    .unwrap();
    let user = tmp.path().join("u");
    std::fs::create_dir_all(&user).unwrap();
    std::fs::write(
        user.join("mine.md"),
        "---\nname: mine\ndescription: mine agent\nmodel: other/pinned\n---\nBody\n",
    )
    .unwrap();
    let catalog = SubagentCatalog::discover_in(Some(&project), Some(&user), &subagent_tool_names());
    let mut parent = Parent::new(&script, vec![], models, &["read"], ClaimManager::new());
    // Swap in the discovered catalog.
    let tools = &mut parent.agent.tool_ctx.available_tools;
    let position = tools
        .iter()
        .position(|t| t.as_any().downcast_ref::<TaskTool>().is_some())
        .unwrap();
    tools[position] = Arc::new(TaskTool::with_catalog(
        catalog,
        Arc::new(FakeModels(HashMap::from([(
            "other/pinned",
            (script.client("pinned"), "pinned"),
        )]))),
    ));

    let mut events = parent.agent.watch();
    output(
        &parent
            .spawn(serde_json::json!({"agent": "helper", "task": "t"}))
            .await,
    );
    output(
        &parent
            .spawn(serde_json::json!({"agent": "mine", "task": "t"}))
            .await,
    );
    assert_eq!(script.served_by(), vec!["parent", "pinned"]);

    let mut notices = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let AgentEvent::SubagentsNotice { notice } = event {
            notices.push(notice);
        }
    }
    assert!(
        notices
            .iter()
            .any(|n| n.contains("project agent 'helper' loaded")),
        "{notices:?}"
    );
    assert!(
        notices
            .iter()
            .any(|n| n.contains("project agent 'helper' asked for model other/pinned; ignored")),
        "{notices:?}"
    );
    assert!(!notices.iter().any(|n| n.contains("'mine'")), "{notices:?}");
}

#[tokio::test]
async fn without_an_event_channel_notices_go_in_front_of_the_first_result() {
    let script = Script::new(vec![text("one"), text("two")]);
    let tmp = tempfile::TempDir::new().unwrap();
    std::fs::write(
        tmp.path().join("helper.md"),
        "---\nname: helper\ndescription: h\nmodel: other/x\n---\nBody\n",
    )
    .unwrap();
    let catalog = SubagentCatalog::discover_in(Some(tmp.path()), None, &subagent_tool_names());
    let mut parent = Parent::new(&script, vec![], no_models(), &["read"], ClaimManager::new());
    let tools = &mut parent.agent.tool_ctx.available_tools;
    let position = tools
        .iter()
        .position(|t| t.as_any().downcast_ref::<TaskTool>().is_some())
        .unwrap();
    tools[position] = Arc::new(TaskTool::with_catalog(catalog, Arc::new(no_models())));
    assert!(parent.agent.tool_ctx.public_event_tx.is_none());

    let first = output(
        &parent
            .spawn(serde_json::json!({"agent": "helper", "task": "t"}))
            .await,
    );
    assert!(
        first.starts_with("subagents: project agent 'helper' loaded"),
        "{first}"
    );
    assert!(
        first.contains("asked for model other/x; ignored"),
        "{first}"
    );
    assert!(first.ends_with("one"), "{first}");

    let second = output(
        &parent
            .spawn(serde_json::json!({"agent": "helper", "task": "t"}))
            .await,
    );
    assert!(!second.contains("subagents:"), "{second}");
}

#[tokio::test]
async fn the_prompt_lists_exactly_the_subagents_tools() {
    let script = Script::new(vec![text("ok"), text("ok")]);
    let parent = Parent::new(
        &script,
        vec![
            def("scout", "tools: read, ls, bash\n", "Look."),
            def("bare", "tools: []\n", "Think."),
        ],
        no_models(),
        &["read", "ls", "write"],
        ClaimManager::new(),
    );
    output(
        &parent
            .spawn(serde_json::json!({"agent": "scout", "task": "look"}))
            .await,
    );
    output(
        &parent
            .spawn(serde_json::json!({"agent": "bare", "task": "think"}))
            .await,
    );
    let served = script.served();
    let prompt = system_prompt(&served[0]);
    // `bash` is asked for but the parent lacks it; `write` is the parent's
    // but not asked for. Neither is listed.
    assert!(
        prompt.contains("Your tools are exactly these, and no others: read, ls."),
        "{prompt}"
    );
    assert!(
        prompt.contains("report \"I don't have tool X\""),
        "{prompt}"
    );
    let bare = system_prompt(&served[1]);
    assert!(bare.contains("You have no tools at all."), "{bare}");
    assert!(served[1].tools.is_empty());
}

// ---- background subagents, task_wait, task_cancel, the running limit ----

use crate::agent::InternalAgentState;
use std::sync::atomic::{AtomicBool, Ordering};

impl Parent {
    fn wait_tool(&self) -> &TaskWaitTool {
        self.agent
            .tool_ctx
            .available_tools
            .iter()
            .find_map(|t| t.as_any().downcast_ref::<TaskWaitTool>())
            .unwrap()
    }

    fn cancel_tool(&self) -> &TaskCancelTool {
        self.agent
            .tool_ctx
            .available_tools
            .iter()
            .find_map(|t| t.as_any().downcast_ref::<TaskCancelTool>())
            .unwrap()
    }

    async fn wait(&self, params: serde_json::Value) -> ToolResult {
        let params: TaskWaitParams = serde_json::from_value(params).unwrap();
        tokio::time::timeout(
            Duration::from_secs(20),
            self.wait_tool()
                .execute(params, Some(CancellationToken::new())),
        )
        .await
        .expect("task_wait did not return")
    }

    async fn cancel(&self, params: serde_json::Value) -> ToolResult {
        let params: TaskCancelParams = serde_json::from_value(params).unwrap();
        self.cancel_tool().execute(params, None).await
    }
}

/// A model `selector` served by its own script, so that what a background
/// subagent is answered does not race with anyone else.
fn models_on(scripts: &[(&'static str, &Script)]) -> FakeModels {
    FakeModels(
        scripts
            .iter()
            .map(|(selector, script)| (*selector, (script.client(selector), *selector)))
            .collect(),
    )
}

fn task_id(result: &ToolResult) -> String {
    result.metadata().unwrap()["task_id"]
        .as_str()
        .unwrap()
        .to_string()
}

const WITH_WAIT: &[&str] = &["read", "ls", "task_wait", "task_cancel"];

#[tokio::test]
async fn a_background_task_returns_an_id_and_task_wait_collects_its_report() {
    let script = Script::new(vec![text("found 3 callers")]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "General worker.")],
        no_models(),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let started = parent
        .spawn(serde_json::json!({"task": "find the callers", "background": true}))
        .await;
    let out = output(&started);
    let id = task_id(&started);
    assert_eq!(id, "bg-1");
    assert!(
        out.starts_with("[subagent task · parent/parent-model · background task bg-1]"),
        "{out}"
    );
    assert!(out.contains("task_wait"), "{out}");

    let waited = parent.wait(serde_json::json!({"ids": [id]})).await;
    let out = output(&waited);
    // The same header as a blocking call, under the task's own line.
    assert!(
        out.starts_with(
            "[task bg-1 · finished]\n[subagent task · parent/parent-model (parent model)]\n\nfound 3 callers"
        ),
        "{out}"
    );
    assert_eq!(
        waited.metadata().unwrap()["finished"],
        serde_json::json!(["bg-1"])
    );
    // Collected once: a second wait does not know it any more.
    let again = parent.wait(serde_json::json!({"ids": "bg-1"})).await;
    assert!(error(&again).contains("[task bg-1 · unknown"), "{again:?}");
    assert_eq!(parent.task_tool().subagents().running(), 0);
}

#[tokio::test]
async fn several_background_tasks_and_wait_all() {
    let child = Script::new(vec![text("report"), text("report"), text("report")]);
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![def("worker", "model: child\n", "Work.")],
        models_on(&[("child", &child)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let mut ids = Vec::new();
    for n in 0..3 {
        let started = parent
            .spawn(serde_json::json!({"agent": "worker", "task": format!("part {n}"), "background": true}))
            .await;
        ids.push(task_id(&started));
    }
    assert_eq!(ids, vec!["bg-1", "bg-2", "bg-3"]);
    let waited = parent.wait(serde_json::json!({"ids": ids})).await;
    let out = output(&waited);
    for id in ["bg-1", "bg-2", "bg-3"] {
        assert!(
            out.contains(&format!(
                "[task {id} · finished]\n[subagent worker · child/child (pinned)]\n\nreport"
            )),
            "{out}"
        );
    }
    assert_eq!(child.served().len(), 3);
    assert_eq!(
        waited.metadata().unwrap()["timed_out"],
        serde_json::json!(false)
    );
    assert_eq!(parent.task_tool().subagents().running(), 0);
}

#[tokio::test]
async fn wait_any_returns_the_first_and_task_cancel_stops_the_other() {
    let fast = Script::new(vec![text("quick answer")]);
    let held = Arc::new(AtomicBool::new(false));
    let slow = Script::with_replies(vec![Reply::HoldUntilDropped(held.clone())]);
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![
            def("fast", "model: fast\n", "F."),
            def("slow", "model: slow\n", "S."),
        ],
        models_on(&[("fast", &fast), ("slow", &slow)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let a = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "slow", "task": "t", "background": true}))
            .await,
    );
    let b = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "fast", "task": "t", "background": true}))
            .await,
    );
    let waited = parent
        .wait(serde_json::json!({"ids": [a, b], "mode": "any"}))
        .await;
    let out = output(&waited);
    assert!(out.contains("[task bg-2 · finished]"), "{out}");
    assert!(out.contains("quick answer"), "{out}");
    assert!(
        out.contains("[task bg-1 · still running: slow on slow/slow]"),
        "{out}"
    );

    // A short timeout reports it as still running and leaves it be.
    let waited = parent
        .wait(serde_json::json!({"ids": ["bg-1"], "timeout_secs": 0}))
        .await;
    let out = output(&waited);
    assert!(out.starts_with("Stopped waiting after 0 s"), "{out}");
    assert!(!held.load(Ordering::SeqCst));

    let cancelled = output(
        &parent
            .cancel(serde_json::json!({"ids": ["bg-1", "bg-7"]}))
            .await,
    );
    assert_eq!(cancelled, "bg-1: cancelled (slow)\nbg-7: unknown task id");
    wait_for(|| held.load(Ordering::SeqCst)).await;
    wait_for(|| parent.task_tool().subagents().running() == 0).await;
}

#[tokio::test]
async fn over_the_limit_a_spawn_is_refused_until_one_ends() {
    let held = Arc::new(AtomicBool::new(false));
    let slow = Script::with_replies(vec![Reply::HoldUntilDropped(held.clone()), Reply::Hold]);
    let quick = Script::new(vec![text("done")]);
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![
            def("slow", "model: slow\n", "S."),
            def("quick", "model: quick\n", "Q."),
        ],
        models_on(&[("slow", &slow), ("quick", &quick)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    parent.task_tool().set_max_running(2);
    for _ in 0..2 {
        output(
            &parent
                .spawn(serde_json::json!({"agent": "slow", "task": "t", "background": true}))
                .await,
        );
    }
    // Blocking or background, a third one is refused, not queued.
    for background in [false, true] {
        let refused = error(
            &parent
                .spawn(serde_json::json!({"agent": "quick", "task": "t", "background": background}))
                .await,
        );
        assert!(
            refused.starts_with("subagent limit reached: 2 subagents are already running"),
            "{refused}"
        );
    }
    assert!(quick.served().is_empty());
    output(&parent.cancel(serde_json::json!({"ids": ["bg-1"]})).await);
    wait_for(|| parent.task_tool().subagents().running() == 1).await;
    let ran = output(
        &parent
            .spawn(serde_json::json!({"agent": "quick", "task": "t"}))
            .await,
    );
    assert!(ran.ends_with("done"), "{ran}");
    parent.task_tool().subagents().cancel_all();
}

#[tokio::test]
async fn a_background_subagent_never_prompts_and_is_refused_instead() {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    let child = Script::new(vec![write_call(&target), text("could not write")]);
    // An interactive parent: a blocking subagent's prompt would be shown.
    let mut parent = Parent::new(
        &Script::new(vec![]),
        vec![def("writer", "model: child\n", "w")],
        models_on(&[("child", &child)]),
        &["write", "task_wait"],
        ClaimManager::new(),
    );
    let mut events = parent.agent.watch();
    let id = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "writer", "task": "write", "background": true}))
            .await,
    );
    let out = output(&parent.wait(serde_json::json!({"ids": [id]})).await);
    assert!(out.ends_with("could not write"), "{out}");
    assert!(
        !target.exists(),
        "a background subagent must not write without approval"
    );
    let results = tool_messages(&child.served()[1]);
    assert!(results[0].contains("permission denied"), "{results:?}");
    while let Ok(event) = events.try_recv() {
        assert!(
            !matches!(event, AgentEvent::PermissionRequired { .. }),
            "a background subagent showed a prompt"
        );
    }
}

#[tokio::test]
async fn a_background_subagent_inherits_sudo_and_nothing_more() {
    let dir = tempfile::TempDir::new().unwrap();
    let target = dir.path().join("out.txt");
    let child = Script::new(vec![write_call(&target), text("wrote it")]);
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![def("writer", "model: child\n", "w")],
        models_on(&[("child", &child)]),
        &["write", "task_wait"],
        ClaimManager::with_sudo(),
    );
    let id = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "writer", "task": "write", "background": true}))
            .await,
    );
    output(&parent.wait(serde_json::json!({"ids": [id]})).await);
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "hi");

    // Plan mode is inherited in the background too.
    let child = Script::new(vec![text("plan")]);
    let mut claims = ClaimManager::new();
    claims.plan_mode();
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![def("planner", "model: child\n", "p")],
        models_on(&[("child", &child)]),
        &["read", "task_wait"],
        claims,
    );
    let id = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "planner", "task": "plan", "background": true}))
            .await,
    );
    output(&parent.wait(serde_json::json!({"ids": [id]})).await);
    assert!(system_prompt(&child.served()[0]).contains("## PLAN MODE"));
}

#[tokio::test]
async fn background_needs_task_wait() {
    let script = Script::new(vec![]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read"],
        ClaimManager::new(),
    );
    let err = error(
        &parent
            .spawn(serde_json::json!({"task": "t", "background": true}))
            .await,
    );
    assert!(err.contains("no task_wait tool"), "{err}");
    assert!(script.served().is_empty());
}

#[tokio::test]
async fn subagents_get_none_of_the_task_tools() {
    let script = Script::new(vec![text("ok")]);
    let parent = Parent::new(
        &script,
        vec![def("task", "", "w")],
        no_models(),
        &["read", "task_wait", "task_cancel"],
        ClaimManager::new(),
    );
    output(&parent.spawn(serde_json::json!({"task": "t"})).await);
    assert_eq!(script.served()[0].tools, vec!["read"]);
    for name in TASK_TOOL_FAMILY {
        assert!(!subagent_tool_names().contains(name), "{name}");
    }
}

#[tokio::test]
async fn background_start_and_end_are_announced_with_clean_notices() {
    let child = Script::new(vec![text("r")]);
    let mut parent = Parent::new(
        &Script::new(vec![]),
        vec![def("worker", "model: child\n", "w")],
        models_on(&[("child", &child)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let mut events = parent.agent.watch();
    let id = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "worker", "task": "t", "background": true}))
            .await,
    );
    output(&parent.wait(serde_json::json!({"ids": [id]})).await);
    let mut notices = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let Some(notice) = crate::agent::notice_text(&event) {
            notices.push(notice);
        }
    }
    assert!(
        notices.contains(
            &"subagents: background task bg-1 started: worker on child/child".to_string()
        ),
        "{notices:?}"
    );
    assert!(
        notices.contains(
            &"subagents: background task bg-1 (worker) finished; collect it with task_wait"
                .to_string()
        ),
        "{notices:?}"
    );
    for notice in &notices {
        assert!(
            !notice
                .chars()
                .any(crate::tools::task::catalog::is_unsafe_char),
            "{notice:?}"
        );
    }
}

#[tokio::test]
async fn the_end_of_the_turn_cancels_background_subagents() {
    let held = Arc::new(AtomicBool::new(false));
    let child = Script::with_replies(vec![Reply::HoldUntilDropped(held.clone())]);
    let mut parent = Parent::new(
        &Script::new(vec![]),
        vec![def("slow", "model: slow\n", "s")],
        models_on(&[("slow", &child)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let mut events = parent.agent.watch();
    output(
        &parent
            .spawn(serde_json::json!({"agent": "slow", "task": "t", "background": true}))
            .await,
    );
    wait_for(|| !child.served().is_empty()).await;
    parent.agent.set_state(InternalAgentState::Paused).await;
    wait_for(|| held.load(Ordering::SeqCst)).await;
    wait_for(|| parent.task_tool().subagents().running() == 0).await;
    assert!(parent.task_tool().subagents().pending().is_empty());
    let mut notices = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let Some(notice) = crate::agent::notice_text(&event) {
            notices.push(notice);
        }
    }
    assert!(
        notices
            .iter()
            .any(|n| n
                == "subagents: cancelled 1 background task still running (bg-1): the turn ended"),
        "{notices:?}"
    );
}

#[tokio::test]
async fn a_whole_parent_turn_leaves_nothing_running() {
    let held = Arc::new(AtomicBool::new(false));
    let child = Script::with_replies(vec![Reply::HoldUntilDropped(held.clone())]);
    let script = Script::new(vec![
        call(
            "task",
            serde_json::json!({"agent": "slow", "task": "t", "background": true}),
        ),
        text("I started it and stopped there."),
    ]);
    let parent = Parent::new(
        &script,
        vec![def("slow", "model: slow\n", "s")],
        models_on(&[("slow", &child)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let subagents = parent.task_tool().subagents().clone();
    let mut agent = parent.agent;
    agent.tool_ctx.trace.write().await.push(ChatMessage::User {
        content: ChatMessageContent::Text("go".to_string()),
        name: None,
    });
    let result = tokio::time::timeout(Duration::from_secs(20), agent.run())
        .await
        .expect("parent did not finish")
        .expect("parent failed");
    assert!(result.success);
    let served = script.served();
    assert!(served[0].tools.contains(&"task_wait".to_string()));
    let tool_out = tool_messages(&served[1]);
    assert!(tool_out[0].contains("background task bg-1"), "{tool_out:?}");
    wait_for(|| held.load(Ordering::SeqCst)).await;
    wait_for(|| subagents.running() == 0).await;
}

#[tokio::test]
async fn cancelling_task_wait_cancels_only_the_wait() {
    let child = Script::with_replies(vec![Reply::Hold]);
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![def("slow", "model: slow\n", "s")],
        models_on(&[("slow", &child)]),
        WITH_WAIT,
        ClaimManager::new(),
    );
    let id = task_id(
        &parent
            .spawn(serde_json::json!({"agent": "slow", "task": "t", "background": true}))
            .await,
    );
    let token = CancellationToken::new();
    token.cancel();
    let params: TaskWaitParams = serde_json::from_value(serde_json::json!({"ids": [id]})).unwrap();
    let result = parent.wait_tool().execute(params, Some(token)).await;
    assert_eq!(error(&result), "task_wait was cancelled");
    assert_eq!(parent.task_tool().subagents().pending().len(), 1);
    parent.task_tool().subagents().cancel_all();
}

#[tokio::test]
async fn task_wait_and_task_cancel_check_their_ids() {
    let parent = Parent::new(
        &Script::new(vec![]),
        vec![def("task", "", "w")],
        no_models(),
        WITH_WAIT,
        ClaimManager::new(),
    );
    parent.agent.attach_task_tools();
    let empty = parent.wait(serde_json::json!({"ids": []})).await;
    assert!(error(&empty).contains("at least one"), "{empty:?}");
    let many: Vec<String> = (0..40).map(|n| format!("bg-{n}")).collect();
    let too_many = parent.wait(serde_json::json!({"ids": many})).await;
    assert!(error(&too_many).contains("at most 32"), "{too_many:?}");
    let odd = parent
        .wait(serde_json::json!({"ids": ["\u{1b}[2Kbg-1\u{202E}"]}))
        .await;
    let text = error(&odd);
    assert!(
        !text
            .chars()
            .any(crate::tools::task::catalog::is_unsafe_char),
        "{text:?}"
    );
    let cancelled = output(&parent.cancel(serde_json::json!({"ids": "nope"})).await);
    assert_eq!(cancelled, "nope: unknown task id");
}

#[tokio::test]
async fn task_wait_without_a_task_tool_says_so() {
    let tool = TaskWaitTool::new();
    let params: TaskWaitParams =
        serde_json::from_value(serde_json::json!({"ids": ["bg-1"]})).unwrap();
    let err = error(&tool.execute(params, None).await);
    assert!(err.contains("no task tool"), "{err}");
}

#[test]
fn the_task_schema_offers_background_and_task_wait_documents_its_defaults() {
    use shai_llm::ToolDescription;
    let tool = TaskTool::with_catalog(
        SubagentCatalog::from_definitions(vec![def("task", "", "w")]),
        Arc::new(no_models()),
    );
    let schema = tool.parameters_schema();
    assert_eq!(schema["properties"]["background"]["type"], "boolean");
    assert!(tool.description().contains("task_wait"));
    let wait = TaskWaitTool::new();
    assert!(
        wait.description().contains("600 seconds"),
        "{}",
        wait.description()
    );
    assert_eq!(
        wait.parameters_schema()["properties"]["mode"]["enum"],
        serde_json::json!(["all", "any"])
    );
    assert_eq!(tool.subagents().max_running(), DEFAULT_MAX_RUNNING);
}
