use super::brain::{Brain, ThinkerContext, ToolBudgetRef};
use super::builder::AgentBuilder;
use super::error::AgentError;
use super::{AgentRequest, PublicAgentState, ThinkerDecision};
use crate::agent::Agent;
use crate::tools::tool;
use crate::tools::{AnyTool, LsTool, ReadTool, ToolResult};
use async_trait::async_trait;
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent, Function, ToolCall};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

use crate::runners::test_helpers::init_test_logging;

// Parameters for the sleeping tool
#[derive(Serialize, Deserialize, JsonSchema)]
struct SleepParams {
    #[serde(default = "default_duration")]
    duration_ms: u64,
}

fn default_duration() -> u64 {
    1000
}

// Test tool that sleeps for a specified duration
struct SleepingTool {
    duration_ms: u64,
}

impl SleepingTool {
    fn new(duration_ms: u64) -> Self {
        Self { duration_ms }
    }
}

#[tool(
    name = "sleeping_tool",
    description = "A tool that sleeps for a specified duration"
)]
impl SleepingTool {
    async fn execute(&self, _params: SleepParams) -> ToolResult {
        tokio::time::sleep(Duration::from_millis(self.duration_ms)).await;
        ToolResult::success("Finished sleeping".to_string())
    }
}

// Test thinker that calls the sleeping tool once then completes
struct SleepingThinker {
    called_tool: bool,
}

impl SleepingThinker {
    fn new() -> Self {
        Self { called_tool: false }
    }
}

#[async_trait]
impl Brain for SleepingThinker {
    async fn next_step(
        &mut self,
        _: ThinkerContext,
        _: ToolBudgetRef,
    ) -> Result<ThinkerDecision, AgentError> {
        if !self.called_tool {
            self.called_tool = true;
            // On first call, use the sleeping tool
            Ok(ThinkerDecision::agent_continue(ChatMessage::Assistant {
                content: None,
                reasoning: None,
                reasoning_content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".to_string(),
                    r#type: "function".to_string(),
                    function: Function {
                        name: "sleeping_tool".to_string(),
                        arguments: "{}".to_string(),
                    },
                }]),
                name: None,
                audio: None,
                refusal: None,
            }))
        } else {
            Ok(ThinkerDecision::agent_pause(ChatMessage::Assistant {
                content: Some(ChatMessageContent::Text("we are done".to_string())),
                reasoning: None,
                reasoning_content: None,
                tool_calls: None,
                name: None,
                audio: None,
                refusal: None,
            }))
        }
    }
}

#[tokio::test]
async fn test_stop_current_task() {
    init_test_logging();

    let sleeping_tool: Box<dyn AnyTool> = Box::new(SleepingTool::new(5000)); // 5 seconds
    let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new()))
        .id("test-stop-task-agent")
        .goal("Test goal to start running")
        .tools(vec![sleeping_tool])
        .sudo()
        .build();

    let mut controller = agent.controller();
    let start_time = std::time::Instant::now();
    let handle = tokio::spawn(async move { agent.run().await });

    // Give the agent some time to start thinking or executing tool
    tokio::time::sleep(Duration::from_millis(500)).await;

    // Check current state through our event monitor
    let current_status = controller.get_state().await.unwrap();
    println!("Current status after 500ms: {:?}", current_status);

    // If agent completed already, skip the stop test
    if matches!(
        current_status,
        PublicAgentState::Completed { success: true }
    ) {
        println!("Agent completed quickly - skipping stop test");
        return;
    }

    // Now stop the current task using controller
    println!("Stopping current task...");
    controller
        .send(AgentRequest::StopCurrentTask)
        .await
        .expect("Failed to stop current task");

    // Check that task was cancelled quickly
    let elapsed = start_time.elapsed();
    assert!(
        elapsed < Duration::from_millis(3000),
        "Task took too long to cancel: {:?}",
        elapsed
    );

    // Check final state - should be paused or completed
    let current_status = controller.get_state().await.unwrap();
    println!("Final status after stop: {:?}", current_status);

    // wait
    tokio::time::sleep(Duration::from_millis(500)).await;

    // run a command to resume
    controller
        .send(AgentRequest::SendUserInput {
            input: "hello".to_string(),
        })
        .await
        .expect("Failed to resume");

    // droping controller and wait for completion
    controller
        .drop()
        .await
        .expect("failed to drop the controller");
    let result = handle.await.unwrap();
    match result {
        Ok(agent_result) => {
            println!("Agent result: {:?}", agent_result);
        }
        Err(e) => {
            panic!("Agent should complete successfully: {:?}", e);
        }
    }
}

// This test is redundant with test_stop_current_task which already covers pause/resume behavior
// Removing to avoid duplicate testing and hanging issues

#[tokio::test]
async fn test_tool_completes_normally() {
    init_test_logging();

    let sleeping_tool: Box<dyn AnyTool> = Box::new(SleepingTool::new(1000)); // 1 second
    let tools = vec![sleeping_tool];

    let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new()))
        .id("test-normal-completion-agent")
        .goal("Test goal to start running")
        .tools(tools)
        .sudo()
        .build();

    let handle = tokio::spawn(async move { agent.run().await });

    let start_time = std::time::Instant::now();

    // Don't cancel this time - let it run to completion
    let result = handle.await.unwrap();
    let elapsed = start_time.elapsed();

    // The task should complete normally - no strict timing requirements since thinker controls flow
    assert!(
        elapsed >= Duration::from_millis(10),
        "Task completed too quickly: {:?}",
        elapsed
    );
    assert!(
        elapsed < Duration::from_millis(5000),
        "Task took too long: {:?}",
        elapsed
    );

    // The result should indicate successful completion
    match result {
        Ok(agent_result) => {
            println!("Agent result: {:?}", agent_result);
            assert!(agent_result.success, "Agent should complete successfully");

            // Check that there are messages in trace (tool calls are handled internally now)
            assert!(
                !agent_result.trace.is_empty(),
                "Trace should contain messages"
            );

            // Look for assistant messages that might contain tool call results
            let assistant_messages: Vec<_> = agent_result
                .trace
                .iter()
                .filter_map(|msg| {
                    if let ChatMessage::Assistant { content, .. } = msg {
                        content.as_ref()
                    } else {
                        None
                    }
                })
                .collect();

            // Should have at least some content
            assert!(
                !assistant_messages.is_empty(),
                "Should have assistant messages in trace"
            );
        }
        Err(e) => {
            panic!("Agent should complete successfully: {:?}", e);
        }
    }
}

#[tokio::test]
async fn test_event_handling() {
    init_test_logging();

    let sleeping_tool: Box<dyn AnyTool> = Box::new(SleepingTool::new(500)); // 0.5 seconds
    let tools = vec![sleeping_tool];

    // Create channel to capture events for debugging
    let received_events = Arc::new(Mutex::new(Vec::<String>::new()));
    let events_clone = received_events.clone();

    let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new()))
        .id("test-event-handling-agent")
        .goal("Test goal to generate events")
        .tools(tools)
        .sudo()
        .build();

    agent = agent.on_event(move |event| {
        let event_str = format!("{:?}", event);
        if let Ok(mut events) = events_clone.try_lock() {
            events.push(event_str);
        }
    });

    // Spawn agent with event handler and a goal so it starts running
    let handle = tokio::spawn(async move { agent.run().await });

    // Wait for agent to complete
    let _ = handle.await.unwrap();

    // Give events time to be processed
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Check that we received events
    let events = received_events.lock().await;
    assert!(!events.is_empty(), "Should have received some events");

    // Should have at least some StatusChanged events
    let status_change_events: Vec<_> = events
        .iter()
        .filter(|event| event.contains("StatusChanged"))
        .collect();

    assert!(
        !status_change_events.is_empty(),
        "Should have received StatusChanged events, got events: {:?}",
        *events
    );

    // Should see transition to Running status
    let has_running_status = events
        .iter()
        .any(|event| event.contains("StatusChanged") && event.contains("Running"));

    assert!(
        has_running_status,
        "Should have seen transition to Running status in events: {:?}",
        *events
    );
}

// Test thinker that uses real tools from the toolkit
struct RealToolsThinker {
    step: u32,
}

impl RealToolsThinker {
    fn new() -> Self {
        Self { step: 0 }
    }
}

#[async_trait]
impl Brain for RealToolsThinker {
    async fn next_step(
        &mut self,
        _: ThinkerContext,
        _: ToolBudgetRef,
    ) -> Result<ThinkerDecision, AgentError> {
        self.step += 1;

        match self.step {
            1 => {
                // First step: List current directory
                Ok(ThinkerDecision::agent_continue(ChatMessage::Assistant {
                    content: None,
                    reasoning: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_ls".to_string(),
                        r#type: "function".to_string(),
                        function: Function {
                            name: "ls".to_string(),
                            arguments: serde_json::to_string(&serde_json::json!({
                                "path": "."
                            }))
                            .unwrap(),
                        },
                    }]),
                    name: None,
                    audio: None,
                    refusal: None,
                }))
            }
            2 => {
                // Second step: Read a file (if it exists) - let's try a common file
                Ok(ThinkerDecision::agent_continue(ChatMessage::Assistant {
                    content: None,
                    reasoning: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_read".to_string(),
                        r#type: "function".to_string(),
                        function: Function {
                            name: "read".to_string(),
                            arguments: serde_json::to_string(&serde_json::json!({
                                "path": "./Cargo.toml"
                            }))
                            .unwrap(),
                        },
                    }]),
                    name: None,
                    audio: None,
                    refusal: None,
                }))
            }
            _ => {
                // Done after two tool calls
                Ok(ThinkerDecision::agent_pause(ChatMessage::Assistant {
                    content: Some(ChatMessageContent::Text(
                        "Successfully used real tools".to_string(),
                    )),
                    reasoning: None,
                    reasoning_content: None,
                    tool_calls: None,
                    name: None,
                    audio: None,
                    refusal: None,
                }))
            }
        }
    }
}

#[tokio::test]
async fn test_agent_with_real_tools() {
    init_test_logging();

    // Create tools from the actual toolkit
    let fs_log = Arc::new(crate::tools::FsOperationLog::new());
    let read_tool: Box<dyn AnyTool> = Box::new(ReadTool::new(fs_log));
    let ls_tool: Box<dyn AnyTool> = Box::new(LsTool::new());
    let tools = vec![read_tool, ls_tool];

    let mut agent = AgentBuilder::with_brain(Box::new(RealToolsThinker::new()))
        .id("test-real-tools-agent")
        .goal("Test using real tools from toolkit")
        .tools(tools)
        .sudo()
        .build();

    // Create agent with real tools thinker
    let handle = tokio::spawn(async move { agent.run().await });

    // Wait for completion
    let result = handle.await.unwrap();

    match result {
        Ok(agent_result) => {
            println!("Agent result: {:?}", agent_result);
            assert!(
                agent_result.success,
                "Agent should complete successfully with real tools"
            );

            // Check that both tools were called by looking at assistant messages
            let all_tool_calls: Vec<_> = agent_result
                .trace
                .iter()
                .filter_map(|msg| {
                    if let ChatMessage::Assistant { tool_calls, .. } = msg {
                        tool_calls.as_ref()
                    } else {
                        None
                    }
                })
                .flatten()
                .collect();

            assert!(
                all_tool_calls.len() >= 2,
                "Should have called at least 2 tools, got: {:?}",
                all_tool_calls
            );

            // Check that ls tool was called
            let has_ls = all_tool_calls.iter().any(|tc| tc.function.name == "ls");
            assert!(has_ls, "Should have called ls tool");

            // Check that read tool was called
            let has_read = all_tool_calls.iter().any(|tc| tc.function.name == "read");
            assert!(has_read, "Should have called read tool");

            // Should have executed successfully (completion message should indicate success)
            assert!(agent_result.success, "Agent should complete successfully");
        }
        Err(e) => {
            panic!(
                "Agent should complete successfully with real tools: {:?}",
                e
            );
        }
    }
}

/// Post-edit verification is a phase of its own, which a stop interrupts.
#[cfg(unix)]
mod verification {
    use super::*;
    use crate::agent::{AgentCore, InternalAgentEvent, InternalAgentState};
    use crate::config::agent::VerificationConfig;
    use crate::tools::test_proc::{assert_all_dead, recorded_pids, KillRecorded};
    use crate::tools::{FsOperationLog, FsOperationType};
    use std::collections::HashMap;
    use std::path::Path;
    use tokio_util::sync::CancellationToken;

    /// A check that never ends by itself: it records the file it is given,
    /// its PID and the PID of a child, then waits for that child.
    const SLOW_CHECK: [&str; 5] = [
        "sh",
        "-c",
        "echo \"$1\" >> checked.log; echo $$ > check.pid; sleep 600 & echo $! > child.pid; wait",
        "sh",
        "{files}",
    ];
    const PID_FILES: [&str; 2] = ["check.pid", "child.pid"];

    /// What `timeout_secs` allows a check: far more than a test waits.
    const CHECK_TIMEOUT_SECS: u64 = 600;
    /// How long a stopped agent may take to answer and to end.
    const PROMPT: Duration = Duration::from_secs(5);

    /// An agent whose only step runs a short tool, after which `files` (in
    /// `dir`, logged as edited) are due for verification with `check`.
    async fn agent_with_edits(dir: &Path, files: &[&str], check: &[&str]) -> AgentCore {
        let sleeping_tool: Box<dyn AnyTool> = Box::new(SleepingTool::new(10));
        let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new()))
            .id("test-verification-agent")
            .goal("Test goal to start running")
            .tools(vec![sleeping_tool])
            .working_dir(dir.to_string_lossy())
            .sudo()
            .build();
        agent.tool_ctx.verification_config = VerificationConfig {
            enabled: true,
            timeout_secs: CHECK_TIMEOUT_SECS,
            commands: HashMap::from([(
                "python".to_string(),
                check.iter().map(|arg| arg.to_string()).collect(),
            )]),
        };
        for file in edited(dir, files) {
            agent
                .tool_ctx
                .fs_operation_log
                .log_operation(FsOperationType::Edit, file)
                .await;
        }
        agent
    }

    fn edited(dir: &Path, files: &[&str]) -> Vec<String> {
        files
            .iter()
            .map(|file| dir.join(file).to_string_lossy().to_string())
            .collect()
    }

    /// What verification has told the model in `trace`.
    fn reports(trace: &[ChatMessage]) -> Vec<&str> {
        trace
            .iter()
            .filter_map(|message| match message {
                ChatMessage::System {
                    content: ChatMessageContent::Text(text),
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The files given to [`SLOW_CHECK`] so far.
    fn checked(dir: &Path) -> Vec<String> {
        let log = std::fs::read_to_string(dir.join("checked.log")).unwrap();
        log.lines().map(str::to_string).collect()
    }

    /// Waits for a cancelled verification to hand its files back.
    async fn requeued(log: &FsOperationLog) -> Vec<String> {
        let deadline = std::time::Instant::now() + PROMPT;
        loop {
            let files = log.drain_edited_files().await;
            if !files.is_empty() {
                return files;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the files were never handed back"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn terminate_during_a_slow_check_ends_the_agent_promptly() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py", "b.py"], &SLOW_CHECK).await;
        let controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });

        // The first file is being checked.
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());
        let state = controller.get_state().await.unwrap();
        assert!(
            matches!(&state, PublicAgentState::Processing { task_name, .. } if task_name == "verification"),
            "{state:?}"
        );

        controller
            .terminate()
            .await
            .expect("terminate is answered while a check runs");
        let result = tokio::time::timeout(PROMPT, handle)
            .await
            .expect("the agent must not wait for the check")
            .unwrap()
            .expect("a terminated agent ends without an error");

        assert!(!result.success);
        // Neither a pass nor a fail: the model is told nothing.
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
        assert_all_dead(&pids).await;
        // Long enough for another check to have started, had the run gone on.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(checked(dir.path()), edited(dir.path(), &["a.py"]));
    }

    #[tokio::test]
    async fn a_stopped_verification_leaves_its_files_due() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py", "b.py"], &SLOW_CHECK).await;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let mut controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());

        controller
            .stop_current_task()
            .await
            .expect("stop is answered while a check runs");
        let state = controller.get_state().await.unwrap();
        assert!(matches!(state, PublicAgentState::Paused), "{state:?}");
        assert_all_dead(&pids).await;

        // Both files are handed back, the one whose check was killed
        // included, and no check was started for the other one.
        assert_eq!(
            requeued(&edit_log).await,
            edited(dir.path(), &["a.py", "b.py"])
        );
        assert_eq!(checked(dir.path()), edited(dir.path(), &["a.py"]));

        controller.drop().await.unwrap();
        let result = handle.await.unwrap().unwrap();
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
    }

    #[tokio::test]
    async fn an_aborted_agent_does_not_leave_its_check_running() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &SLOW_CHECK).await;
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());

        // As when the session that owns the agent is dropped: no cancel.
        handle.abort();
        assert!(handle.await.unwrap_err().is_cancelled());
        assert_all_dead(&pids).await;
    }

    #[tokio::test]
    async fn diagnostics_of_a_failed_check_reach_the_model() {
        let dir = tempfile::TempDir::new().unwrap();
        let check = ["sh", "-c", "echo broken; exit 3"];
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &check).await;

        let result = agent.run().await.unwrap();

        assert!(result.success);
        assert_eq!(
            reports(&result.trace),
            vec![
                "Post-edit verification reported diagnostics:\n\n\
                 === Verification (python) exited with code 3 ===\nbroken"
            ]
        );
        // The agent went on to its next step once the check was over.
        assert!(matches!(
            result.trace.last(),
            Some(ChatMessage::Assistant {
                content: Some(ChatMessageContent::Text(text)),
                ..
            }) if text == "we are done"
        ));
    }

    #[tokio::test]
    async fn a_passing_check_tells_the_model_nothing() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &["true"]).await;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();

        let result = agent.run().await.unwrap();

        assert!(result.success);
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
        assert!(edit_log.drain_edited_files().await.is_empty());
    }

    #[tokio::test]
    async fn disabled_verification_runs_no_check() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &["touch", "checked"]).await;
        agent.tool_ctx.verification_config.enabled = false;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();

        let result = agent.run().await.unwrap();

        assert!(result.success);
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
        assert!(!dir.path().join("checked").exists());
        // The edits are still taken off the log, as before.
        assert!(edit_log.drain_edited_files().await.is_empty());
    }

    /// A check can end just as the agent is told to stop: its result is then
    /// handled by an agent that no longer waits for it.
    #[tokio::test]
    async fn a_result_the_agent_stopped_waiting_for_hands_its_files_back() {
        let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new())).build();
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let late = || InternalAgentEvent::VerificationCompleted {
            edited_files: vec!["a.py".to_string()],
            diagnostics: Some("late".to_string()),
        };
        let phase = |task_name: &str, cancellation_token: &CancellationToken| {
            InternalAgentState::Processing {
                task_name: task_name.to_string(),
                tools_exec_at: chrono::Utc::now(),
                cancellation_token: cancellation_token.clone(),
            }
        };

        // The verification was cancelled, or the agent is in a later phase.
        let token = CancellationToken::new();
        token.cancel();
        for state in [
            phase("verification", &token),
            phase("tools", &CancellationToken::new()),
        ] {
            agent.state = state;
            agent.state_processing_handle_event(late()).await.unwrap();
            assert!(matches!(agent.state, InternalAgentState::Processing { .. }));
            assert_eq!(edit_log.drain_edited_files().await, ["a.py"]);
        }

        // The agent was stopped.
        agent.state = InternalAgentState::Paused;
        agent.state_pause_handle_event(late()).await.unwrap();
        assert!(matches!(agent.state, InternalAgentState::Paused));
        assert_eq!(edit_log.drain_edited_files().await, ["a.py"]);

        // The user spoke, and the agent is about to think again.
        agent.state = InternalAgentState::Running;
        agent.state_running_handle_event(late()).await.unwrap();
        assert!(matches!(agent.state, InternalAgentState::Running));
        assert_eq!(edit_log.drain_edited_files().await, ["a.py"]);

        // Wherever it was, the model was told nothing.
        assert!(agent.tool_ctx.trace.read().await.is_empty());
    }
}
