use super::InternalAgentState;
use crate::agent::{AgentCore, AgentError, InternalAgentEvent};
use crate::tools::fs::verification::{run_verification, VerificationOutcome};
use chrono::Utc;
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
use tokio_util::sync::CancellationToken;
use tracing::debug;

/// Name of the processing phase spent on post-edit verification.
pub(crate) const VERIFICATION_TASK: &str = "verification";

impl AgentCore {
    pub async fn state_processing_handle_event(
        &mut self,
        event: InternalAgentEvent,
    ) -> Result<(), AgentError> {
        match event {
            InternalAgentEvent::CancelTask => self.cancel_task().await,
            InternalAgentEvent::BrainResult { result } => self.process_next_step(result).await,
            InternalAgentEvent::ToolsCompleted { any_denied } => {
                if any_denied {
                    self.set_state(InternalAgentState::Paused).await;
                } else if !self.start_verification().await {
                    // Nothing to verify: the step is over. Otherwise the
                    // agent waits for the checks in a `Processing` phase of
                    // their own.
                    self.finish_step().await;
                }
                Ok(())
            }
            InternalAgentEvent::VerificationCompleted {
                edited_files,
                diagnostics,
            } => self.finish_verification(edited_files, diagnostics).await,
            InternalAgentEvent::AdvisorCompleted { review_id, outcome } => {
                self.finish_advisor_review(review_id, outcome).await
            }
            _ => Ok(()),
        }
    }

    /// After a step's tools, verify the files they edited if that is enabled.
    ///
    /// Returns true when checks were started. They run in a task of their
    /// own and the agent spends a `Processing` phase waiting for them, as it
    /// does for its tools: the loop keeps serving commands meanwhile, so a
    /// stop cancels the checks instead of waiting for them. The phase ends in
    /// [`AgentCore::finish_verification`].
    async fn start_verification(&mut self) -> bool {
        let edited_files = self.tool_ctx.fs_operation_log.drain_edited_files().await;
        let config = self.tool_ctx.verification_config.clone();
        if !config.enabled || edited_files.is_empty() {
            return false;
        }

        let working_dir = self.tool_ctx.working_dir.clone();
        let fs_operation_log = self.tool_ctx.fs_operation_log.clone();
        let results = self.tool_ctx.internal_tx.clone();
        let cancellation_token = CancellationToken::new();
        let cancelled = cancellation_token.clone();
        tokio::spawn(async move {
            let run = run_verification(&edited_files, &working_dir, &config, &cancelled);
            let outcome = tokio::select! {
                outcome = run => outcome,
                // The agent is gone without a cancel (its task was aborted):
                // dropping the run kills the check in progress.
                _ = results.closed() => return,
            };
            let diagnostics = match outcome {
                VerificationOutcome::Clean => None,
                VerificationOutcome::Diagnostics(diagnostics) => Some(diagnostics),
                // Neither a pass nor a fail: the files are still to be
                // verified, once a later step's tools are done.
                VerificationOutcome::Cancelled => {
                    debug!(target: "agent::verification", "verification cancelled");
                    fs_operation_log.requeue_edited_files(edited_files).await;
                    return;
                }
            };
            // The agent takes the files with the result: if it stopped
            // waiting meanwhile, it is the one to hand them back.
            let _ = results.send(InternalAgentEvent::VerificationCompleted {
                edited_files,
                diagnostics,
            });
        });

        self.set_state(InternalAgentState::Processing {
            task_name: VERIFICATION_TASK.to_string(),
            tools_exec_at: Utc::now(),
            cancellation_token,
        })
        .await;
        true
    }

    /// Take the diagnostics of the checks and let the agent continue.
    async fn finish_verification(
        &mut self,
        edited_files: Vec<String>,
        diagnostics: Option<String>,
    ) -> Result<(), AgentError> {
        let waiting = matches!(
            &self.state,
            InternalAgentState::Processing { task_name, cancellation_token, .. }
                if task_name == VERIFICATION_TASK && !cancellation_token.is_cancelled()
        );
        if !waiting {
            self.drop_verification_result(edited_files).await;
            return Ok(());
        }

        if let Some(diagnostics) = diagnostics {
            // Inject as a System message: a Tool message would need a
            // matching assistant tool_call id, which providers validate
            self.tool_ctx.trace.write().await.push(ChatMessage::System {
                content: ChatMessageContent::Text(format!(
                    "Post-edit verification reported diagnostics:\n\n{}",
                    diagnostics
                )),
                name: None,
            });
        }
        self.finish_step().await;
        Ok(())
    }

    /// A verification result the agent stopped waiting for (it was told to
    /// stop, or the user spoke) is not used: it must not move the agent out
    /// of whatever it is doing now, and its diagnostics would land anywhere
    /// in the trace. Its files are due again instead, as after a cancelled
    /// verification.
    pub(crate) async fn drop_verification_result(&self, edited_files: Vec<String>) {
        debug!(target: "agent::verification", "dropping a late verification result");
        self.tool_ctx
            .fs_operation_log
            .requeue_edited_files(edited_files)
            .await;
    }

    /// The step's tools are done and what they edited has been verified.
    async fn finish_step(&mut self) {
        if !self.start_advisor_review().await {
            // No review is due: go straight to the next step.
            // Otherwise the agent waits for the advisor in a
            // `Processing` phase of its own.
            self.set_state(InternalAgentState::Running).await;
        }
    }

    /// cancel all pending tasks
    async fn cancel_task(&mut self) -> Result<(), AgentError> {
        let InternalAgentState::Processing {
            cancellation_token, ..
        } = &self.state
        else {
            return Err(AgentError::InvalidState(format!(
                "state Processing expected but current state is : {:?}",
                self.state.to_public()
            )));
        };

        cancellation_token.cancel();
        Ok(())
    }
}
