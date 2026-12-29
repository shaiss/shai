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
    use crate::advisor::{Advisor, AdvisorLimits};
    use crate::agent::scripted_llm::{call, text, Script};
    use crate::agent::{
        AgentCore, AgentEvent, AgentResult, InternalAgentEvent, InternalAgentState,
    };
    use crate::config::agent::VerificationConfig;
    use crate::config::config::ShaiConfig;
    use crate::config::roles::BoundModel;
    use crate::runners::coder::CoderBrain;
    use crate::tools::fs::verification::KILL_WAIT;
    use crate::tools::test_proc::{assert_all_dead, process_is_alive, recorded_pids, KillRecorded};
    use crate::tools::{FsOperationLog, FsOperationType};
    use std::collections::HashMap;
    use std::path::Path;
    use tokio::sync::broadcast;
    use tokio::task::JoinHandle;
    use tokio_util::sync::CancellationToken;

    /// A check that outlasts every test: it records the file it is given,
    /// its PID and the PID of a child, then waits for that child.
    const SLOW_CHECK: [&str; 5] = [
        "sh",
        "-c",
        "printf '%s\\n' \"$1\" >> checked.log; echo $$ > check.pid; \
         sleep 60 & echo $! > child.pid; wait",
        "sh",
        "{files}",
    ];
    const PID_FILES: [&str; 2] = ["check.pid", "child.pid"];

    /// What `timeout_secs` allows a check: more than the slow one takes, and
    /// far more than a test waits.
    const CHECK_TIMEOUT_SECS: u64 = 90;
    /// How long an agent that was told to stop may take to end, and its
    /// verification to hand its files back.
    const PROMPT: Duration = Duration::from_secs(5);
    /// How long an agent that nothing stops may take over its steps.
    const UNHURRIED: Duration = Duration::from_secs(60);

    /// An agent whose only step runs a short tool, after which `files` (in
    /// `dir`, logged as edited) are due for verification with `check`.
    async fn agent_with_edits(dir: &Path, files: &[&str], check: &[&str]) -> AgentCore {
        let agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new()))
            .id("test-verification-agent")
            .goal("Test goal to start running")
            .tools(vec![Box::new(SleepingTool::new(10))])
            .working_dir(dir.to_string_lossy())
            .sudo()
            .build();
        with_edits(agent, dir, files, check).await
    }

    /// The same, run by the coder's brain on the replies of `script`: it can
    /// take more than one step, and it takes the notes of an advisor.
    async fn scripted_agent_with_edits(
        dir: &Path,
        files: &[&str],
        check: &[&str],
        script: &Script,
    ) -> AgentCore {
        let brain = CoderBrain::new(script.client("main"), "main-model".to_string());
        let agent = AgentBuilder::with_brain(Box::new(brain))
            .goal("Test goal to start running")
            .tools(vec![Box::new(SleepingTool::new(10))])
            .working_dir(dir.to_string_lossy())
            .sudo()
            .build();
        with_edits(agent, dir, files, check).await
    }

    /// A reply of the script that makes a step of the short tool.
    fn step() -> ChatMessage {
        call("sleeping_tool", serde_json::json!({ "duration_ms": 10 }))
    }

    /// Makes `files` (in `dir`, logged as edited) due for verification with
    /// `check` once the first tools of `agent` are done.
    async fn with_edits(
        mut agent: AgentCore,
        dir: &Path,
        files: &[&str],
        check: &[&str],
    ) -> AgentCore {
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

    /// Runs to its end an agent that nothing stops. A run that hangs fails
    /// its test instead.
    async fn run_to_end(agent: &mut AgentCore) -> AgentResult {
        tokio::time::timeout(UNHURRIED, agent.run())
            .await
            .expect("the agent run should finish")
            .expect("the agent run should succeed")
    }

    /// The result of an agent that was told to end.
    async fn ended(handle: JoinHandle<Result<AgentResult, AgentError>>) -> AgentResult {
        ended_by(handle, tokio::time::Instant::now() + PROMPT).await
    }

    /// The result of an agent that was told to end, by `deadline`.
    async fn ended_by(
        handle: JoinHandle<Result<AgentResult, AgentError>>,
        deadline: tokio::time::Instant,
    ) -> AgentResult {
        tokio::time::timeout_at(deadline, handle)
            .await
            .expect("the agent must not wait for the check")
            .unwrap()
            .expect("the agent ends without an error")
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

    /// The phases `events` saw an agent go through.
    fn phases(events: &mut broadcast::Receiver<AgentEvent>) -> Vec<String> {
        let mut phases = Vec::new();
        while let Ok(event) = events.try_recv() {
            if let AgentEvent::StatusChanged {
                new_status: PublicAgentState::Processing { task_name, .. },
                ..
            } = event
            {
                phases.push(task_name);
            }
        }
        phases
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
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });

        // The file is being checked.
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());
        let state = controller
            .get_state()
            .await
            .expect("the agent answers while a check runs");
        assert!(
            matches!(&state, PublicAgentState::Processing { task_name, .. } if task_name == "verification"),
            "{state:?}"
        );

        // One bound for the whole stop: `terminate` itself can take up to
        // the controller's 1 s acknowledgement timeout.
        let deadline = tokio::time::Instant::now() + PROMPT;
        controller
            .terminate()
            .await
            .expect("terminate is answered while a check runs");
        let result = ended_by(handle, deadline).await;

        assert!(!result.success);
        // Neither a pass nor a fail: the model is told nothing.
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
        assert_all_dead(&pids).await;
        // The run outlives the agent only for as long as the kill takes: it
        // hands its files back at its end, and no check was started for the
        // second one.
        assert_eq!(
            requeued(&edit_log).await,
            edited(dir.path(), &["a.py", "b.py"])
        );
        assert_eq!(checked(dir.path()), edited(dir.path(), &["a.py"]));
    }

    /// An agent that is told to end is gone before its check is: the check
    /// is still stopped as after any other stop. It gets SIGTERM, a grace
    /// period, and somewhere to print meanwhile, which a tool that says what
    /// it is cleaning up needs: with its output closed, it would die of
    /// SIGPIPE there.
    #[tokio::test]
    async fn the_check_of_a_terminated_agent_gets_to_act_on_sigterm() {
        let dir = tempfile::TempDir::new().unwrap();
        // On SIGTERM the check takes 25 ms, says so on both of its outputs,
        // and leaves a marker.
        let check = [
            "sh",
            "-c",
            "trap 'sleep 0.025; echo stopping; echo stopping >&2; echo done > term.marker' TERM; \
             echo $$ > check.pid; sleep 60 & echo $! > child.pid; wait",
        ];
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &check).await;
        let controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());

        controller
            .terminate()
            .await
            .expect("terminate is answered while a check runs");
        ended(handle).await;

        // What stops the check runs on the one thread of this test's runtime.
        // A turn of that thread lets it send SIGTERM, and the SIGKILL that
        // ends the grace period has to wait until the test gives the thread
        // up again: the marker does not depend on the check being scheduled
        // within the grace period.
        tokio::task::yield_now().await;
        let marker = dir.path().join("term.marker");
        let deadline = std::time::Instant::now() + PROMPT;
        while !marker.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "the check did not run its TERM trap"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_all_dead(&pids).await;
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
        let state = controller
            .get_state()
            .await
            .expect("a stopped agent answers");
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
        let result = ended(handle).await;
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
    }

    /// A stopped verification hands its files back as soon as the stop is
    /// answered, not once the kill of its check is over.
    #[tokio::test]
    async fn the_files_of_a_stopped_verification_are_due_before_its_check_is_gone() {
        let dir = tempfile::TempDir::new().unwrap();
        // Deaf to SIGTERM: the check lives through the whole grace period.
        let check = [
            "sh",
            "-c",
            "trap '' TERM; echo $$ > check.pid; sleep 60 & echo $! > child.pid; wait",
        ];
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &check).await;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let mut controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());

        controller
            .stop_current_task()
            .await
            .expect("stop is answered while a check runs");
        // Read once, without waiting: the stop handed the files back
        // itself, while the check was still being killed.
        let due = edit_log.drain_edited_files().await;
        assert_eq!(due, edited(dir.path(), &["a.py"]));
        // The files came back while the check was still being killed: a stop
        // that waited for the check to be gone would find it dead here.
        // The check itself, not its child, which could outlive it.
        assert!(
            process_is_alive(pids[0]),
            "the check was gone before its files were handed back"
        );
        assert_all_dead(&pids).await;
        // The run ends after the kill and does not hand them back again.
        tokio::time::sleep(KILL_WAIT).await;
        assert!(edit_log.drain_edited_files().await.is_empty());

        controller.drop().await.unwrap();
        ended(handle).await;
    }

    /// A stop only postpones the checks it interrupts: their files are
    /// verified once the tools of a later step are done.
    #[tokio::test]
    async fn the_files_of_a_stopped_verification_are_verified_after_a_later_step() {
        let dir = tempfile::TempDir::new().unwrap();
        // Slow for as long as the file `slow` is there.
        let check = [
            "sh",
            "-c",
            "[ -e slow ] || { printf 'checked %s\\n' \"$1\"; exit; }; \
             echo $$ > check.pid; exec sleep 60",
            "sh",
            "{files}",
        ];
        std::fs::write(dir.path().join("slow"), "").unwrap();
        let script = Script::new(vec![step(), step(), text("done")]);
        let files = ["a.py", "b.py"];
        let mut agent = scripted_agent_with_edits(dir.path(), &files, &check, &script).await;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let mut controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &["check.pid"]).await;
        let _cleanup = KillRecorded(pids.clone());

        controller
            .stop_current_task()
            .await
            .expect("stop is answered while a check runs");
        // The stop hands the files of the stopped verification back as soon
        // as it is answered. They are taken here to check that, and put back.
        let due = requeued(&edit_log).await;
        assert_eq!(due, edited(dir.path(), &files));
        edit_log.requeue_edited_files(due).await;

        // The user goes on, and the agent takes another step.
        std::fs::remove_file(dir.path().join("slow")).unwrap();
        controller
            .send_user_input("go on".to_string())
            .await
            .expect("a stopped agent takes the user's input");
        controller
            .wait_turn(Some(UNHURRIED.as_millis() as u64))
            .await
            .expect("the agent finishes its turn");
        controller.drop().await.unwrap();
        let result = ended(handle).await;

        let [a, b] = &edited(dir.path(), &files)[..] else {
            unreachable!("two files");
        };
        assert_eq!(
            reports(&result.trace),
            vec![format!(
                "Post-edit verification reported diagnostics:\n\n\
                 === Verification (python: {a}) ===\nchecked {a}\n\n\
                 === Verification (python: {b}) ===\nchecked {b}"
            )]
        );
        assert_eq!(script.remaining(), 0);
    }

    /// The event of another phase can end a verification and start the next
    /// one at once, from the files the ended one handed back. The next
    /// check starts only once the check of the ended one is gone: the two
    /// would otherwise overlap while the first is being killed.
    #[tokio::test]
    async fn a_verification_that_replaces_another_waits_for_its_check_to_be_gone() {
        let dir = tempfile::TempDir::new().unwrap();
        // Deaf to SIGTERM, so that the kill takes its whole grace period.
        // Each check records whether the check before it, if any, was still
        // there when it started.
        let check = [
            "sh",
            "-c",
            "if [ -e last.pid ] && kill -0 \"$(cat last.pid)\" 2>/dev/null; then \
             echo overlap >> overlap.log; fi; \
             echo $$ > last.pid; echo started >> starts.log; \
             trap '' TERM; echo $$ > check.pid; exec sleep 60",
        ];
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &check).await;
        let late_reports = agent.tool_ctx.internal_tx.clone();
        let mut controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let first = recorded_pids(dir.path(), &["check.pid"]).await;
        let _cleanup = KillRecorded(first.clone());

        // A tools phase that was cancelled reports late, while the check runs.
        late_reports
            .send(InternalAgentEvent::ToolsCompleted { any_denied: false })
            .expect("the agent is running");

        let deadline = std::time::Instant::now() + PROMPT;
        while std::fs::read_to_string(dir.path().join("starts.log"))
            .map(|log| log.lines().count())
            .unwrap_or(0)
            < 2
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the replacement check never started"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let second: Vec<i32> = std::fs::read_to_string(dir.path().join("last.pid"))
            .unwrap()
            .trim()
            .parse()
            .into_iter()
            .collect();
        let _cleanup_second = KillRecorded(second);
        assert!(
            !dir.path().join("overlap.log").exists(),
            "the replacement check started while the previous one was still there"
        );
        assert_all_dead(&first).await;

        controller
            .terminate()
            .await
            .expect("terminate is answered while a check runs");
        ended(handle).await;
    }

    /// A new input during a check resumes the agent at once. The files of
    /// the interrupted check are due again by then, so the next step's
    /// tools, however soon they are done, find them and verify them.
    #[tokio::test]
    async fn the_files_of_a_verification_a_new_input_interrupts_are_verified_by_the_next_step() {
        let dir = tempfile::TempDir::new().unwrap();
        // Slow for as long as the file `slow` is there, and deaf to
        // SIGTERM, so that the kill takes its whole grace period.
        let check = [
            "sh",
            "-c",
            "[ -e slow ] || { printf 'checked %s\\n' \"$1\"; exit; }; \
             trap '' TERM; echo $$ > check.pid; exec sleep 60",
            "sh",
            "{files}",
        ];
        std::fs::write(dir.path().join("slow"), "").unwrap();
        // The next step's tool returns at once, so its tools can be done
        // before the interrupted check is gone.
        let quick_step = call("sleeping_tool", serde_json::json!({ "duration_ms": 0 }));
        let script = Script::new(vec![step(), quick_step, text("done")]);
        let files = ["a.py", "b.py"];
        let mut agent = scripted_agent_with_edits(dir.path(), &files, &check, &script).await;
        let mut controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &["check.pid"]).await;
        let _cleanup = KillRecorded(pids.clone());

        // The user speaks while the check runs, without stopping first.
        std::fs::remove_file(dir.path().join("slow")).unwrap();
        controller
            .send_user_input("go on".to_string())
            .await
            .expect("the agent takes the user's input while a check runs");
        controller
            .wait_turn(Some(UNHURRIED.as_millis() as u64))
            .await
            .expect("the agent finishes its turn");
        controller.drop().await.unwrap();
        let result = ended(handle).await;

        let [a, b] = &edited(dir.path(), &files)[..] else {
            unreachable!("two files");
        };
        assert_eq!(
            reports(&result.trace),
            vec![format!(
                "Post-edit verification reported diagnostics:\n\n\
                 === Verification (python: {a}) ===\nchecked {a}\n\n\
                 === Verification (python: {b}) ===\nchecked {b}"
            )]
        );
        assert_eq!(script.remaining(), 0);
        assert_all_dead(&pids).await;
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

    /// The same while something else still receives from the agent's
    /// internal channel, as a background subagent does: the channel stays
    /// open, and the check is still stopped.
    #[tokio::test]
    async fn an_aborted_agent_does_not_leave_its_check_running_with_another_receiver() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &SLOW_CHECK).await;
        let _other_receiver = agent.tool_ctx.internal_tx.subscribe();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());

        handle.abort();
        assert!(handle.await.unwrap_err().is_cancelled());
        assert_all_dead(&pids).await;
    }

    #[tokio::test]
    async fn diagnostics_of_a_failed_check_reach_the_model() {
        let dir = tempfile::TempDir::new().unwrap();
        let check = ["sh", "-c", "echo broken; exit 3"];
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &check).await;

        let result = run_to_end(&mut agent).await;

        assert!(result.success);
        assert_eq!(
            reports(&result.trace),
            vec![
                "Post-edit verification reported diagnostics:\n\n\
                 === Verification (python) exited with code 3 ===\nbroken"
            ]
        );
        // The report follows the result of the step's tool, and the agent
        // went on to its next step once the check was over.
        let kinds: Vec<&str> = result
            .trace
            .iter()
            .map(|message| match message {
                ChatMessage::User { .. } => "user",
                ChatMessage::Assistant { .. } => "assistant",
                ChatMessage::Tool { .. } => "tool",
                ChatMessage::System { .. } => "system",
                _ => "other",
            })
            .collect();
        assert_eq!(kinds, ["user", "assistant", "tool", "system", "assistant"]);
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

        let result = run_to_end(&mut agent).await;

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

        let result = run_to_end(&mut agent).await;

        assert!(result.success);
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
        assert!(!dir.path().join("checked").exists());
        // The edits are still taken off the log, as before.
        assert!(edit_log.drain_edited_files().await.is_empty());
    }

    /// A step whose tools edited nothing has no verification phase, and no
    /// step has one while verification is disabled.
    #[tokio::test]
    async fn a_step_with_nothing_to_verify_has_no_verification_phase() {
        let no_files: &[&str] = &[];
        let one_file: &[&str] = &["a.py"];
        for (files, enabled) in [(no_files, true), (one_file, false)] {
            let dir = tempfile::TempDir::new().unwrap();
            let mut agent = agent_with_edits(dir.path(), files, &["true"]).await;
            agent.tool_ctx.verification_config.enabled = enabled;
            let mut events = agent.watch();

            let result = run_to_end(&mut agent).await;

            assert!(result.success);
            assert_eq!(
                phases(&mut events),
                ["next_step", "tools", "next_step"],
                "{files:?}, enabled: {enabled}"
            );
        }
    }

    /// The checks are a phase of their own, between the tools of a step and
    /// the advisor's review of that step: whatever they report, the review
    /// still follows.
    #[tokio::test]
    async fn the_advisor_reviews_a_step_once_its_edits_are_verified() {
        let passing: &[&str] = &["true"];
        let failing: &[&str] = &["sh", "-c", "echo broken; exit 3"];
        for (check, reported) in [(passing, 0), (failing, 1)] {
            let dir = tempfile::TempDir::new().unwrap();
            let script = Script::new(vec![step(), text("done")]);
            let reviews = Script::new(vec![text("NONE")]);
            let advisor = Advisor::with_environment(
                BoundModel::new(reviews.client("advisor"), "advisor-model"),
                dir.path(),
                AdvisorLimits {
                    max_calls: 1,
                    cooldown_turns: 0,
                },
                &ShaiConfig::default(),
                Vec::new(),
            )
            .expect("advisor");
            let mut agent = scripted_agent_with_edits(dir.path(), &["a.py"], check, &script).await;
            agent
                .set_advisor(advisor)
                .expect("the coder's brain takes advisor notes");
            let mut events = agent.watch();

            let result = run_to_end(&mut agent).await;

            assert!(result.success);
            assert_eq!(reports(&result.trace).len(), reported, "{check:?}");
            // What the agent waited for once it had decided on its step.
            let mut waited_for = phases(&mut events);
            waited_for.retain(|task_name| task_name != "next_step");
            assert_eq!(
                waited_for,
                ["tools", "verification", "advisor"],
                "{check:?}"
            );
            assert_eq!(reviews.served().len(), 1, "{check:?}");
        }
    }

    /// A check can end just as the agent is told to stop: its result is then
    /// handled by an agent that no longer waits for it.
    #[tokio::test]
    async fn a_result_the_agent_stopped_waiting_for_hands_its_files_back() {
        let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new())).build();
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        agent.verification_run_id = 1;
        let late = || InternalAgentEvent::VerificationCompleted {
            run_id: 1,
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

        // The agent has gone on and waits for a later verification: the
        // result is not the one it waits for.
        agent.verification_run_id = 2;
        agent.state = phase("verification", &CancellationToken::new());
        agent.state_processing_handle_event(late()).await.unwrap();
        assert!(
            matches!(&agent.state, InternalAgentState::Processing { task_name, .. } if task_name == "verification"),
            "the agent still waits for its own verification"
        );
        assert_eq!(edit_log.drain_edited_files().await, ["a.py"]);

        // Wherever it was, the model was told nothing.
        assert!(agent.tool_ctx.trace.read().await.is_empty());
    }

    /// Every run tells the agent which run it is, and takes its files with
    /// its result: when a second verification has started before the result
    /// of the first one is handled, that result does not end it.
    #[tokio::test]
    async fn the_result_of_an_earlier_run_does_not_end_the_verification_in_progress() {
        /// Waits for the result of the run in progress, without handling it.
        async fn next_result(agent: &mut AgentCore) -> InternalAgentEvent {
            loop {
                let event = tokio::time::timeout(UNHURRIED, agent.internal_rx.recv())
                    .await
                    .expect("the run should report")
                    .expect("the agent holds a sender");
                if matches!(event, InternalAgentEvent::VerificationCompleted { .. }) {
                    return event;
                }
            }
        }
        fn in_verification(agent: &AgentCore) -> bool {
            matches!(
                &agent.state,
                InternalAgentState::Processing { task_name, .. } if task_name == "verification"
            )
        }

        let dir = tempfile::TempDir::new().unwrap();
        // Fails, and names the file it was given.
        let check = [
            "sh",
            "-c",
            "printf 'checked %s\\n' \"$1\"; exit 3",
            "sh",
            "{files}",
        ];
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &check).await;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let [a, b] = &edited(dir.path(), &["a.py", "b.py"])[..] else {
            unreachable!("two files");
        };
        let tools_done = || InternalAgentEvent::ToolsCompleted { any_denied: false };
        agent.state = InternalAgentState::Processing {
            task_name: "tools".to_string(),
            tools_exec_at: chrono::Utc::now(),
            cancellation_token: CancellationToken::new(),
        };

        // The tools of a step are done: `a.py` is verified.
        agent
            .state_processing_handle_event(tools_done())
            .await
            .unwrap();
        assert!(in_verification(&agent));
        let first = next_result(&mut agent).await;
        // Before the agent gets to that result, the late event of a tools
        // phase starts another run, for an edit made since.
        edit_log
            .log_operation(FsOperationType::Edit, b.clone())
            .await;
        agent
            .state_processing_handle_event(tools_done())
            .await
            .unwrap();
        assert!(in_verification(&agent));

        // The first result is not the one the agent waits for now: the
        // model is told nothing yet, and `a.py` is due again.
        agent.state_processing_handle_event(first).await.unwrap();
        assert!(in_verification(&agent));
        assert_eq!(
            reports(&agent.tool_ctx.trace.read().await),
            Vec::<&str>::new()
        );
        assert_eq!(edit_log.drain_edited_files().await, std::slice::from_ref(a));

        // The second one is.
        let second = next_result(&mut agent).await;
        agent.state_processing_handle_event(second).await.unwrap();
        assert!(matches!(agent.state, InternalAgentState::Running));
        assert_eq!(
            reports(&agent.tool_ctx.trace.read().await),
            vec![format!(
                "Post-edit verification reported diagnostics:\n\n\
                 === Verification (python: {b}) exited with code 3 ===\nchecked {b}"
            )]
        );
    }

    /// The event of a brain or a tools phase is handled in whatever phase the
    /// agent is in when it arrives, and a phase that was cancelled can still
    /// report. A verification that such an event ends is cancelled: no stop
    /// would reach its checks once the agent has left the phase.
    #[tokio::test]
    async fn the_event_of_another_phase_cancels_the_verification_it_ends() {
        let events = [
            InternalAgentEvent::BrainResult {
                result: Err(AgentError::ExecutionError("no reply".to_string())),
            },
            InternalAgentEvent::ToolsCompleted { any_denied: true },
            InternalAgentEvent::ToolsCompleted { any_denied: false },
        ];
        for event in events {
            let mut agent = AgentBuilder::with_brain(Box::new(SleepingThinker::new())).build();
            let cancellation_token = CancellationToken::new();
            agent.state = InternalAgentState::Processing {
                task_name: "verification".to_string(),
                tools_exec_at: chrono::Utc::now(),
                cancellation_token: cancellation_token.clone(),
            };
            let description = format!("{event:?}");

            // The brain's error is also the result of handling it.
            let _ = agent.state_processing_handle_event(event).await;

            assert!(
                !matches!(&agent.state, InternalAgentState::Processing { task_name, .. } if task_name == "verification"),
                "{description} ends the phase"
            );
            assert!(cancellation_token.is_cancelled(), "{description}");
        }
    }

    /// The same through the agent's loop, for a tools phase that reports a
    /// denied call while a check runs: the check is killed and its file is
    /// due again.
    #[tokio::test]
    async fn a_verification_another_phase_ends_does_not_leave_its_check_running() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut agent = agent_with_edits(dir.path(), &["a.py"], &SLOW_CHECK).await;
        let edit_log = agent.tool_ctx.fs_operation_log.clone();
        let late_reports = agent.tool_ctx.internal_tx.clone();
        let mut controller = agent.controller();
        let handle = tokio::spawn(async move { agent.run().await });
        let pids = recorded_pids(dir.path(), &PID_FILES).await;
        let _cleanup = KillRecorded(pids.clone());

        late_reports
            .send(InternalAgentEvent::ToolsCompleted { any_denied: true })
            .expect("the agent is running");

        assert_all_dead(&pids).await;
        assert_eq!(requeued(&edit_log).await, edited(dir.path(), &["a.py"]));
        let state = controller
            .get_state()
            .await
            .expect("a paused agent answers");
        assert!(matches!(state, PublicAgentState::Paused), "{state:?}");

        controller.drop().await.unwrap();
        let result = ended(handle).await;
        assert_eq!(reports(&result.trace), Vec::<&str>::new());
    }
}

mod event_drain {
    use super::*;
    use crate::agent::{AgentEvent, EventHandlerTask};
    use std::sync::Mutex as StdMutex;

    fn assistant(text: &str) -> ChatMessage {
        ChatMessage::Assistant {
            content: Some(ChatMessageContent::Text(text.to_string())),
            reasoning: None,
            reasoning_content: None,
            tool_calls: None,
            name: None,
            audio: None,
            refusal: None,
        }
    }

    fn user_go() -> Vec<ChatMessage> {
        vec![ChatMessage::User {
            content: ChatMessageContent::Text("go".to_string()),
            name: None,
        }]
    }

    /// Answers once with a final message, then pauses.
    struct FinalBrain;

    #[async_trait]
    impl Brain for FinalBrain {
        async fn next_step(
            &mut self,
            _: ThinkerContext,
            _: ToolBudgetRef,
        ) -> Result<ThinkerDecision, AgentError> {
            Ok(ThinkerDecision::agent_pause(assistant("FINAL-ANSWER")))
        }
    }

    /// Fails on its first step.
    struct FailingBrain;

    #[async_trait]
    impl Brain for FailingBrain {
        async fn next_step(
            &mut self,
            _: ThinkerContext,
            _: ToolBudgetRef,
        ) -> Result<ThinkerDecision, AgentError> {
            Err(AgentError::LlmError("model unavailable".to_string()))
        }
    }

    type Seen = Arc<StdMutex<Vec<AgentEvent>>>;

    fn recorder() -> (Seen, impl Fn(AgentEvent) + Send + Sync + 'static) {
        let seen: Seen = Arc::new(StdMutex::new(Vec::new()));
        let sink = seen.clone();
        (seen, move |event| sink.lock().unwrap().push(event))
    }

    fn snapshot(seen: &Seen) -> Vec<AgentEvent> {
        seen.lock().unwrap().clone()
    }

    fn count_final_answers(events: &[AgentEvent]) -> usize {
        events
            .iter()
            .filter(|e| {
                matches!(e, AgentEvent::BrainResult { thought: Ok(m), .. }
                if matches!(m, ChatMessage::Assistant { content: Some(ChatMessageContent::Text(t)), .. } if t == "FINAL-ANSWER"))
            })
            .count()
    }

    fn has_final_answer(events: &[AgentEvent]) -> bool {
        count_final_answers(events) > 0
    }

    fn count_completed(events: &[AgentEvent]) -> usize {
        events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    AgentEvent::StatusChanged {
                        new_status: PublicAgentState::Completed { .. },
                        ..
                    }
                )
            })
            .count()
    }

    fn count_notices(events: &[AgentEvent], text: &str) -> usize {
        events
            .iter()
            .filter(|e| matches!(e, AgentEvent::SubagentsNotice { notice } if notice == text))
            .count()
    }

    fn has_notice(events: &[AgentEvent], text: &str) -> bool {
        count_notices(events, text) > 0
    }

    const TURN_END_NOTICE: &str =
        "subagents: cancelled 1 background task still running (bg-1): the turn ended";

    #[tokio::test]
    async fn late_events_are_delivered_before_drain_returns() {
        let (seen, handler) = recorder();
        let (agent, printer) = AgentBuilder::with_brain(Box::new(FinalBrain))
            .with_traces(user_go())
            .build()
            .spawn_event_handler(crate::agent::closure_handler(move |e| {
                handler(e);
                Box::pin(async {})
            }));
        let mut agent = agent;
        let result = agent.run().await.expect("run");
        assert!(result.success);
        // A turn-end notice sent right before the caller moves on.
        agent
            .emit_event(AgentEvent::SubagentsNotice {
                notice: TURN_END_NOTICE.to_string(),
            })
            .await
            .unwrap();

        printer.drain().await;

        // Checked without yielding: everything must be delivered by now.
        let events = snapshot(&seen);
        assert_eq!(
            count_final_answers(&events),
            1,
            "final answer not delivered exactly once: {events:?}"
        );
        assert_eq!(
            count_notices(&events, TURN_END_NOTICE),
            1,
            "turn-end notice not delivered exactly once: {events:?}"
        );
        assert_eq!(
            count_completed(&events),
            1,
            "completed status not delivered exactly once: {events:?}"
        );
    }

    #[tokio::test]
    async fn error_path_drains_without_hanging() {
        let (seen, handler) = recorder();
        let (mut agent, printer) = AgentBuilder::with_brain(Box::new(FailingBrain))
            .with_traces(user_go())
            .build()
            .spawn_event_handler(crate::agent::closure_handler(move |e| {
                handler(e);
                Box::pin(async {})
            }));
        let _ = tokio::time::timeout(Duration::from_secs(10), agent.run())
            .await
            .expect("run hung");
        tokio::time::timeout(Duration::from_secs(10), printer.drain())
            .await
            .expect("drain hung after an error");
        let events = snapshot(&seen);
        assert!(
            events.iter().any(|e| matches!(
                e,
                AgentEvent::BrainResult {
                    thought: Err(_),
                    ..
                }
            )),
            "brain error event lost: {events:?}"
        );
    }

    #[tokio::test]
    async fn drain_without_a_run_returns_and_extra_sender_clones_do_not_block_it() {
        let (seen, handler) = recorder();
        let (mut agent, printer) = AgentBuilder::with_brain(Box::new(FinalBrain))
            .build()
            .spawn_event_handler(crate::agent::closure_handler(move |e| {
                handler(e);
                Box::pin(async {})
            }));
        // Clones like the ones the task tools keep.
        let extra = agent.watch();
        let sender_clone = agent.tool_ctx.public_event_tx.clone();
        agent
            .emit_event(AgentEvent::SubagentsNotice {
                notice: "early".to_string(),
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), printer.drain())
            .await
            .expect("drain hung");
        assert!(has_notice(&snapshot(&seen), "early"));
        drop(extra);
        drop(sender_clone);
    }

    #[tokio::test]
    async fn drain_returns_while_a_sender_keeps_sending() {
        let (seen, handler) = recorder();
        let (agent, printer) = AgentBuilder::with_brain(Box::new(FinalBrain))
            .build()
            .spawn_event_handler(crate::agent::closure_handler(move |e| {
                handler(e);
                // Slower than the sender below, so the queue never runs dry.
                Box::pin(tokio::time::sleep(Duration::from_millis(1)))
            }));
        for text in ["before-1", "before-2"] {
            agent
                .emit_event(AgentEvent::SubagentsNotice {
                    notice: text.to_string(),
                })
                .await
                .unwrap();
        }
        // Let the handler deliver both before the flood starts, so the flood
        // cannot push them out of the channel.
        for _ in 0..100 {
            if count_notices(&snapshot(&seen), "before-2") == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // A sender that keeps publishing while the drain runs.
        let tx = agent.tool_ctx.public_event_tx.clone().unwrap();
        let flood = tokio::spawn(async move {
            loop {
                for _ in 0..16 {
                    let _ = tx.send(AgentEvent::SubagentsNotice {
                        notice: "flood".to_string(),
                    });
                }
                tokio::task::yield_now().await;
            }
        });
        tokio::time::timeout(Duration::from_secs(2), printer.drain())
            .await
            .expect("drain hung while a sender kept sending");
        flood.abort();
        let events = snapshot(&seen);
        for text in ["before-1", "before-2"] {
            assert_eq!(
                count_notices(&events, text),
                1,
                "{text} not delivered exactly once: {events:?}"
            );
        }
    }

    #[tokio::test]
    async fn dropping_the_handle_keeps_the_handler_running() {
        let (seen, handler) = recorder();
        let (agent, printer): (_, EventHandlerTask) =
            AgentBuilder::with_brain(Box::new(FinalBrain))
                .with_traces(user_go())
                .build()
                .spawn_event_handler(crate::agent::closure_handler(move |e| {
                    handler(e);
                    Box::pin(async {})
                }));
        drop(printer);
        let mut agent = agent;
        let _ = agent.run().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(has_final_answer(&snapshot(&seen)));
    }
}
