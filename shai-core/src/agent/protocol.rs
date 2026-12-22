use crate::agent::AgentError;
use openai_dive::v1::resources::chat::ChatMessage;
use shai_llm::ToolCallMethod;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{timeout, Duration};

use super::{PermissionResponse, PublicAgentState, UserResponse};
use crate::config::model_switch::{ModelSwitch, ModelSwitchOutcome, SessionModel};
use crate::tools::task::ThinkingLevel;

/// Commands that can be sent to a running agent
#[derive(Clone)]
pub enum AgentRequest {
    /// Stop the Agent
    Terminate,
    /// Stop the currently executing task
    StopCurrentTask,
    /// Regenerate the last response (removes last assistant message and re-thinks)
    Regenerate,
    /// Get current agent state
    GetState,
    /// Get the conversation trace
    GetTrace,
    /// Send user input (cancels current task, adds to trace, resumes agent)
    SendUserInput { input: String },
    /// Send multiple messages as a trace (cancels current task, adds all to trace, resumes agent)
    SendTrace { messages: Vec<ChatMessage> },
    /// Load a trace without starting to think (stays paused)
    LoadTrace { messages: Vec<ChatMessage> },
    /// Switch method for tool call
    SwitchToolCallMethod { method: Option<ToolCallMethod> },
    /// Set the LLM sampling temperature
    SetTemperature { temperature: f32 },
    /// Set the session reasoning effort (`None` is `auto`)
    SetReasoningEffort(Option<ThinkingLevel>),
    /// Read the session reasoning effort
    GetReasoningEffort,
    /// Send user input (cancels current task, adds to trace, resumes agent)
    UserQueryResponse {
        request_id: String,
        response: UserResponse,
    },
    /// Send user input (cancels current task, adds to trace, resumes agent)
    UserPermissionResponse {
        request_id: String,
        response: PermissionResponse,
    },
    /// Wait until the agent reaches the Paused state
    WaitTurn,
    /// Manage sudo mode: Some(true) = enable, Some(false) = disable, None = get status
    /// Always returns current sudo status after operation
    Sudo(Option<bool>),
    /// Manage plan mode: Some(true) = enable, Some(false) = disable, None = get status
    PlanMode(Option<bool>),
    /// Set active system prompts by name
    SetActivePrompts(Vec<String>),
    /// Drop controller IO, this closes it for all controller.
    /// Once this is done, it cannot be reopen!
    Droping,
    /// Switch the model this session sends its requests to.
    ///
    /// Only applied while the agent is paused (idle between turns). While a
    /// turn is running the request is rejected and the active client is left
    /// unchanged. The conversation trace is never touched.
    SwitchModel(ModelSwitch),
    /// Get the provider and model this session sends its requests to
    GetCurrentModel,
    /// Manually summarize older conversation history (only while paused)
    Compact { focus: Option<String> },
}

impl std::fmt::Debug for AgentRequest {
    /// Same output as a derived Debug, except that the /compact focus is
    /// user text that may hold a credential: only whether it was given is
    /// shown, never its content.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Terminate => f.write_str("Terminate"),
            Self::StopCurrentTask => f.write_str("StopCurrentTask"),
            Self::Regenerate => f.write_str("Regenerate"),
            Self::GetState => f.write_str("GetState"),
            Self::GetTrace => f.write_str("GetTrace"),
            Self::SendUserInput { input } => f
                .debug_struct("SendUserInput")
                .field("input", input)
                .finish(),
            Self::SendTrace { messages } => f
                .debug_struct("SendTrace")
                .field("messages", messages)
                .finish(),
            Self::LoadTrace { messages } => f
                .debug_struct("LoadTrace")
                .field("messages", messages)
                .finish(),
            Self::SwitchToolCallMethod { method } => f
                .debug_struct("SwitchToolCallMethod")
                .field("method", method)
                .finish(),
            Self::SetTemperature { temperature } => f
                .debug_struct("SetTemperature")
                .field("temperature", temperature)
                .finish(),
            Self::SetReasoningEffort(effort) => {
                f.debug_tuple("SetReasoningEffort").field(effort).finish()
            }
            Self::GetReasoningEffort => f.write_str("GetReasoningEffort"),
            Self::UserQueryResponse {
                request_id,
                response,
            } => f
                .debug_struct("UserQueryResponse")
                .field("request_id", request_id)
                .field("response", response)
                .finish(),
            Self::UserPermissionResponse {
                request_id,
                response,
            } => f
                .debug_struct("UserPermissionResponse")
                .field("request_id", request_id)
                .field("response", response)
                .finish(),
            Self::WaitTurn => f.write_str("WaitTurn"),
            Self::Sudo(value) => f.debug_tuple("Sudo").field(value).finish(),
            Self::PlanMode(value) => f.debug_tuple("PlanMode").field(value).finish(),
            Self::SetActivePrompts(prompts) => {
                f.debug_tuple("SetActivePrompts").field(prompts).finish()
            }
            Self::Droping => f.write_str("Droping"),
            Self::SwitchModel(switch) => f.debug_tuple("SwitchModel").field(switch).finish(),
            Self::GetCurrentModel => f.write_str("GetCurrentModel"),
            Self::Compact { focus } => f
                .debug_struct("Compact")
                .field("focus", &focus.as_ref().map(|_| "<redacted>"))
                .finish(),
        }
    }
}

/// Commands that can be sent to a running agent
#[derive(Debug, Clone)]
pub enum AgentResponse {
    Ack,
    Method {
        method: ToolCallMethod,
    },
    Temperature {
        temperature: f32,
    },
    ReasoningEffort {
        effort: Option<ThinkingLevel>,
    },
    State {
        state: PublicAgentState,
    },
    Trace {
        trace: Vec<ChatMessage>,
    },
    SudoStatus {
        enabled: bool,
    },
    PlanModeStatus {
        enabled: bool,
    },
    PromptsStatus {
        prompts: Vec<String>,
    },
    /// Result of [`AgentRequest::SwitchModel`]
    ModelSwitch(ModelSwitchOutcome),
    /// Result of [`AgentRequest::GetCurrentModel`]; `None` when the agent's
    /// brain has no model client
    CurrentModel {
        current: Option<SessionModel>,
    },
    /// Result of [`AgentRequest::Compact`]
    Compact(CompactStartOutcome),
    Error {
        error: String,
    },
}

/// Immediate result of a manual `/compact` request.
#[derive(Clone, PartialEq, Eq)]
pub enum CompactStartOutcome {
    /// Compaction task started; completion arrives via
    /// `AgentEvent::ContextSummarized` or `AgentEvent::ContextSummarizeFailed`.
    Started,
    /// Request could not start (e.g. agent not paused or nothing to compact).
    Rejected { reason: String },
}

impl std::fmt::Debug for CompactStartOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompactStartOutcome::Started => f.write_str("Started"),
            CompactStartOutcome::Rejected { reason } => {
                use crate::runners::compacter::summarize::bound_reason;
                f.debug_struct("Rejected")
                    .field("reason", &bound_reason(reason, &[]))
                    .finish()
            }
        }
    }
}

/// Commands that can be sent to a running agent
#[derive(Debug)]
pub struct SentCommand {
    pub command: AgentRequest,
    pub backchannel: oneshot::Sender<AgentResponse>,
}

/// What a front-end can read of the agent's current client right now.
#[derive(Clone)]
pub enum CurrentClientState {
    /// The client and model the brain uses.
    Client((std::sync::Arc<shai_llm::LlmClient>, String)),
    /// A step holds the brain, so it cannot be read right now.
    Busy,
    /// The brain has no model client, or the controller has no brain.
    None,
}

/// Controller for sending commands to an agent
#[derive(Clone)]
pub struct AgentController {
    pub txcmd: mpsc::UnboundedSender<SentCommand>,
    /// The agent's brain, so a front-end can read which client and model it
    /// uses without a round trip. `None` for controllers made in tests.
    pub brain: Option<std::sync::Arc<tokio::sync::RwLock<Box<dyn super::Brain>>>>,
}

impl AgentController {
    /// Send a command to the agent
    pub async fn send(&self, command: AgentRequest) -> Result<AgentResponse, AgentError> {
        let (tx, rx) = oneshot::channel();
        self.txcmd
            .send(SentCommand {
                command,
                backchannel: tx,
            })
            .map_err(|_| AgentError::SessionClosed)?;

        let result = timeout(Duration::from_millis(1000), rx).await;

        match result {
            Ok(value) => value.map_err(|_| {
                AgentError::ExecutionError("Command response channel closed".to_string())
            }),
            Err(_) => Err(AgentError::TimeoutError),
        }
    }

    pub async fn drop(&mut self) -> Result<(), AgentError> {
        self.send(AgentRequest::Droping).await?;
        Ok(())
    }

    pub async fn terminate(&self) -> Result<(), AgentError> {
        self.send(AgentRequest::Terminate).await.map(|_| Ok(()))?
    }

    pub async fn stop_current_task(&self) -> Result<(), AgentError> {
        self.send(AgentRequest::StopCurrentTask)
            .await
            .map(|_| Ok(()))?
    }

    /// Remove the last assistant message(s) and re-think from the last user input
    pub async fn regenerate(&self) -> Result<(), AgentError> {
        self.send(AgentRequest::Regenerate).await.map(|_| Ok(()))?
    }

    pub async fn set_method(
        &self,
        method: Option<ToolCallMethod>,
    ) -> Result<ToolCallMethod, AgentError> {
        match self
            .send(AgentRequest::SwitchToolCallMethod { method })
            .await?
        {
            AgentResponse::Method { method } => Ok(method),
            _ => Err(AgentError::InvalidResponse(
                "Expected Method response".to_string(),
            )),
        }
    }

    pub async fn set_temperature(&self, temperature: f32) -> Result<f32, AgentError> {
        match self
            .send(AgentRequest::SetTemperature { temperature })
            .await?
        {
            AgentResponse::Temperature { temperature } => Ok(temperature),
            _ => Err(AgentError::InvalidResponse(
                "Expected Temperature response".to_string(),
            )),
        }
    }

    /// Set the session reasoning effort. `None` restores `auto`.
    pub async fn set_reasoning_effort(
        &self,
        effort: Option<ThinkingLevel>,
    ) -> Result<Option<ThinkingLevel>, AgentError> {
        match self.send(AgentRequest::SetReasoningEffort(effort)).await? {
            AgentResponse::ReasoningEffort { effort } => Ok(effort),
            _ => Err(AgentError::InvalidResponse(
                "Expected ReasoningEffort response".to_string(),
            )),
        }
    }

    /// Current session reasoning effort (`None` is `auto`).
    pub async fn reasoning_effort(&self) -> Result<Option<ThinkingLevel>, AgentError> {
        match self.send(AgentRequest::GetReasoningEffort).await? {
            AgentResponse::ReasoningEffort { effort } => Ok(effort),
            _ => Err(AgentError::InvalidResponse(
                "Expected ReasoningEffort response".to_string(),
            )),
        }
    }

    pub async fn send_user_input(&self, input: String) -> Result<(), AgentError> {
        self.send(AgentRequest::SendUserInput { input })
            .await
            .map(|_| Ok(()))?
    }

    pub async fn send_trace(&self, messages: Vec<ChatMessage>) -> Result<(), AgentError> {
        self.send(AgentRequest::SendTrace { messages })
            .await
            .map(|_| Ok(()))?
    }

    /// Load a trace without starting to think (stays paused)
    pub async fn load_trace(&self, messages: Vec<ChatMessage>) -> Result<(), AgentError> {
        self.send(AgentRequest::LoadTrace { messages })
            .await
            .map(|_| Ok(()))?
    }

    pub async fn response_user_query(
        &self,
        request_id: String,
        response: UserResponse,
    ) -> Result<(), AgentError> {
        self.send(AgentRequest::UserQueryResponse {
            request_id,
            response,
        })
        .await
        .map(|_| Ok(()))?
    }

    pub async fn response_permission_request(
        &self,
        request_id: String,
        response: PermissionResponse,
    ) -> Result<(), AgentError> {
        self.send(AgentRequest::UserPermissionResponse {
            request_id,
            response,
        })
        .await
        .map(|_| Ok(()))?
    }

    pub async fn get_state(&self) -> Result<PublicAgentState, AgentError> {
        match self.send(AgentRequest::GetState).await? {
            AgentResponse::State { state } => Ok(state),
            _ => Err(AgentError::InvalidResponse(
                "Expected State response".to_string(),
            )),
        }
    }

    pub async fn get_trace(&self) -> Result<Vec<ChatMessage>, AgentError> {
        match self.send(AgentRequest::GetTrace).await? {
            AgentResponse::Trace { trace } => Ok(trace),
            _ => Err(AgentError::InvalidResponse(
                "Expected Trace response".to_string(),
            )),
        }
    }

    /// Wait until the agent reaches the Paused state
    pub async fn wait_turn(&self, timeout_ms: Option<u64>) -> Result<(), AgentError> {
        let (tx, rx) = oneshot::channel();
        self.txcmd
            .send(SentCommand {
                command: AgentRequest::WaitTurn,
                backchannel: tx,
            })
            .map_err(|_| AgentError::SessionClosed)?;

        let response = if let Some(ms) = timeout_ms {
            timeout(Duration::from_millis(ms), rx)
                .await
                .map_err(|_| AgentError::TimeoutError)?
        } else {
            rx.await
        }
        .map_err(|_| AgentError::ExecutionError("Command response channel closed".to_string()))?;

        match response {
            AgentResponse::Ack => Ok(()),
            AgentResponse::Error { error } => Err(AgentError::ExecutionError(error)),
            _ => Err(AgentError::InvalidResponse(
                "Expected Ack response for WaitTurn".to_string(),
            )),
        }
    }

    /// Enable sudo mode - bypasses all permission checks
    pub async fn sudo(&self) -> Result<bool, AgentError> {
        match self.send(AgentRequest::Sudo(Some(true))).await? {
            AgentResponse::SudoStatus { enabled } => Ok(enabled),
            _ => Err(AgentError::InvalidResponse(
                "Expected SudoStatus response".to_string(),
            )),
        }
    }

    /// Disable sudo mode - re-enables permission checks
    pub async fn no_sudo(&self) -> Result<bool, AgentError> {
        match self.send(AgentRequest::Sudo(Some(false))).await? {
            AgentResponse::SudoStatus { enabled } => Ok(enabled),
            _ => Err(AgentError::InvalidResponse(
                "Expected SudoStatus response".to_string(),
            )),
        }
    }

    /// Check if sudo mode is enabled
    pub async fn is_sudo(&self) -> Result<bool, AgentError> {
        match self.send(AgentRequest::Sudo(None)).await? {
            AgentResponse::SudoStatus { enabled } => Ok(enabled),
            _ => Err(AgentError::InvalidResponse(
                "Expected SudoStatus response".to_string(),
            )),
        }
    }

    /// Enable plan mode - denies all tool execution (read-only)
    pub async fn plan_mode(&self) -> Result<bool, AgentError> {
        match self.send(AgentRequest::PlanMode(Some(true))).await? {
            AgentResponse::PlanModeStatus { enabled } => Ok(enabled),
            _ => Err(AgentError::InvalidResponse(
                "Expected PlanModeStatus response".to_string(),
            )),
        }
    }

    /// Disable plan mode - re-enables tool execution
    pub async fn no_plan_mode(&self) -> Result<bool, AgentError> {
        match self.send(AgentRequest::PlanMode(Some(false))).await? {
            AgentResponse::PlanModeStatus { enabled } => Ok(enabled),
            _ => Err(AgentError::InvalidResponse(
                "Expected PlanModeStatus response".to_string(),
            )),
        }
    }

    /// Check if plan mode is enabled
    pub async fn is_plan_mode(&self) -> Result<bool, AgentError> {
        match self.send(AgentRequest::PlanMode(None)).await? {
            AgentResponse::PlanModeStatus { enabled } => Ok(enabled),
            _ => Err(AgentError::InvalidResponse(
                "Expected PlanModeStatus response".to_string(),
            )),
        }
    }

    /// Set active system prompts by name
    pub async fn set_active_prompts(
        &self,
        prompts: Vec<String>,
    ) -> Result<Vec<String>, AgentError> {
        match self.send(AgentRequest::SetActivePrompts(prompts)).await? {
            AgentResponse::PromptsStatus { prompts } => Ok(prompts),
            _ => Err(AgentError::InvalidResponse(
                "Expected PromptsStatus response".to_string(),
            )),
        }
    }

    /// Switch the model this session sends its requests to, while paused.
    pub async fn switch_model(
        &self,
        switch: ModelSwitch,
    ) -> Result<ModelSwitchOutcome, AgentError> {
        match self.send(AgentRequest::SwitchModel(switch)).await? {
            AgentResponse::ModelSwitch(outcome) => Ok(outcome),
            AgentResponse::Error { error } => Err(AgentError::ExecutionError(error)),
            _ => Err(AgentError::InvalidResponse(
                "Expected ModelSwitch response".to_string(),
            )),
        }
    }

    /// Get the provider and model this session sends its requests to
    pub async fn current_model(&self) -> Result<Option<SessionModel>, AgentError> {
        match self.send(AgentRequest::GetCurrentModel).await? {
            AgentResponse::CurrentModel { current } => Ok(current),
            _ => Err(AgentError::InvalidResponse(
                "Expected CurrentModel response".to_string(),
            )),
        }
    }

    /// The client and model the agent's brain uses now, read with a single
    /// `try_read`, so the answer cannot change between two lock attempts.
    pub fn current_client_state(&self) -> CurrentClientState {
        let Some(brain) = self.brain.as_ref() else {
            return CurrentClientState::None;
        };
        match brain.try_read() {
            Err(_) => CurrentClientState::Busy,
            Ok(brain) => match brain.current_model() {
                Some(current) => CurrentClientState::Client(current),
                None => CurrentClientState::None,
            },
        }
    }

    /// Trigger manual LLM summarization of older conversation history.
    /// Only accepted while the agent is paused.
    pub async fn compact(&self, focus: Option<String>) -> Result<CompactStartOutcome, AgentError> {
        match self.send(AgentRequest::Compact { focus }).await? {
            AgentResponse::Compact(outcome) => Ok(outcome),
            AgentResponse::Error { error } => Err(AgentError::ExecutionError(error)),
            _ => Err(AgentError::InvalidResponse(
                "Expected Compact response".to_string(),
            )),
        }
    }

    /// Get active system prompts
    pub async fn get_active_prompts(&self) -> Result<Vec<String>, AgentError> {
        match self.send(AgentRequest::SetActivePrompts(vec![])).await? {
            AgentResponse::PromptsStatus { prompts } => Ok(prompts),
            _ => Err(AgentError::InvalidResponse(
                "Expected PromptsStatus response".to_string(),
            )),
        }
    }
}

#[cfg(test)]
mod agent_request_debug_tests {
    use super::*;

    #[test]
    fn compact_focus_is_not_printed_in_debug() {
        let req = AgentRequest::Compact {
            focus: Some("sk-secret-focus-token".to_string()),
        };
        let dbg = format!("{:?}", req);
        assert!(!dbg.contains("sk-secret-focus-token"), "{dbg}");
        assert_eq!(dbg, "Compact { focus: Some(\"<redacted>\") }");
        assert_eq!(
            format!("{:?}", AgentRequest::Compact { focus: None }),
            "Compact { focus: None }"
        );
        let sent = format!(
            "{:?}",
            AgentRequest::SendUserInput {
                input: "hello".to_string()
            }
        );
        assert_eq!(sent, "SendUserInput { input: \"hello\" }");
    }
}
