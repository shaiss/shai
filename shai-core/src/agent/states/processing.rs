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
            InternalAgentEvent::CompactionCompleted {
                run_id,
                trigger,
                tokens_before,
                outcome,
            } => {
                self.finish_compaction(run_id, trigger, tokens_before, outcome)
                    .await
            }
            InternalAgentEvent::BrainResult { result } => {
                self.stop_verification_left_behind().await;
                self.process_next_step(result).await
            }
            InternalAgentEvent::ToolsCompleted { any_denied } => {
                self.stop_verification_left_behind().await;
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
                run_id,
                edited_files,
                diagnostics,
            } => {
                self.finish_verification(run_id, edited_files, diagnostics)
                    .await
            }
            InternalAgentEvent::AdvisorCompleted { review_id, outcome } => {
                self.finish_advisor_review(review_id, outcome).await
            }
            _ => Ok(()),
        }
    }

    /// After a step's tools, verify the files they edited if that is enabled.
    ///
    /// Returns true when a run was started, whether or not it has a check
    /// for any of these files. The run has a task of its own and the agent
    /// spends a `Processing` phase waiting for it, as it does for its tools:
    /// the loop keeps serving commands meanwhile, so a stop cancels the
    /// checks instead of waiting for them. The phase ends in
    /// [`AgentCore::finish_verification`].
    async fn start_verification(&mut self) -> bool {
        let edited_files = self.tool_ctx.fs_operation_log.drain_edited_files().await;
        let config = self.tool_ctx.verification_config.clone();
        if !config.enabled || edited_files.is_empty() {
            return false;
        }
        // Kept by the agent too: a cancel that ends this run hands its
        // files back itself, before the run has stopped its check.
        self.verification_files =
            std::sync::Arc::new(tokio::sync::Mutex::new(edited_files.clone()));
        let shared_files = self.verification_files.clone();
        // A run this one replaces may still be stopping its check.
        let previous_run = self.verification_task.take();

        self.verification_run_id += 1;
        let run_id = self.verification_run_id;
        let working_dir = self.tool_ctx.working_dir.clone();
        let fs_operation_log = self.tool_ctx.fs_operation_log.clone();
        let results = self.tool_ctx.internal_tx.clone();
        let agent_gone = self.agent_gone.clone();
        let cancellation_token = CancellationToken::new();
        let cancelled = cancellation_token.clone();
        self.verification_task = Some(tokio::spawn(async move {
            // A cancelled run hands its files back before its check is
            // gone. The check of this run must not overlap that shutdown:
            // the two could fight over the same locks or files. This run
            // starts its check only once the previous run has ended, which
            // it does once its check is gone. The wait is this run's own:
            // a cancel answers the agent without waiting for it, and a run
            // cancelled while it waits still ends only after the previous
            // one, so that the run after it waits for that one too.
            if let Some(previous_run) = previous_run {
                let _ = previous_run.await;
            }
            let outcome = if cancelled.is_cancelled() {
                VerificationOutcome::Cancelled
            } else if agent_gone.is_cancelled() {
                // The agent went away while this run waited.
                return;
            } else {
                let run = run_verification(&edited_files, &working_dir, &config, &cancelled);
                tokio::pin!(run);
                tokio::select! {
                    outcome = &mut run => outcome,
                    _ = agent_gone.cancelled() => {
                        if !cancelled.is_cancelled() {
                            // The agent is gone without a cancel (its task
                            // was aborted): dropping the run kills the check
                            // in progress.
                            return;
                        }
                        // The phase was cancelled and the agent is gone
                        // already. The cancel is stopping the check: the run
                        // gets to finish that, as it does while the agent
                        // lives.
                        run.await
                    }
                }
            };
            let diagnostics = match outcome {
                VerificationOutcome::Clean => None,
                VerificationOutcome::Diagnostics(diagnostics) => Some(diagnostics),
                // Neither a pass nor a fail: the files are still to be
                // verified, once a later step's tools are done.
                VerificationOutcome::Cancelled => {
                    debug!(target: "agent::verification", "verification cancelled");
                    // A cancel that ended the phase already handed the
                    // files back. One that did not (the run was cancelled
                    // with its agent, which is gone) leaves it to the run.
                    hand_back_shared_files(&shared_files, &fs_operation_log).await;
                    return;
                }
            };
            // The agent takes the files with the result: if it stopped
            // waiting meanwhile, it is the one to hand them back. A cancel
            // that took them already handed them back, and the result would
            // hand them back a second time if it is rejected: nothing is
            // published then.
            let edited_files = std::mem::take(&mut *shared_files.lock().await);
            if edited_files.is_empty() {
                return;
            }
            let _ = results.send(InternalAgentEvent::VerificationCompleted {
                run_id,
                edited_files,
                diagnostics,
            });
        }));

        self.set_state(InternalAgentState::Processing {
            task_name: VERIFICATION_TASK.to_string(),
            tools_exec_at: Utc::now(),
            cancellation_token,
        })
        .await;
        true
    }

    /// Take the diagnostics of the checks and let the agent continue.
    ///
    /// Only the latest run can be the one the agent waits for: the result of
    /// an earlier run, stopped just as it ended, must not pass for the result
    /// of the run that is in progress now.
    async fn finish_verification(
        &mut self,
        run_id: u64,
        edited_files: Vec<String>,
        diagnostics: Option<String>,
    ) -> Result<(), AgentError> {
        let waiting = run_id == self.verification_run_id
            && self
                .verification_phase_token()
                .is_some_and(|token| !token.is_cancelled());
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

    /// A verification result the agent does not wait for is not used. The
    /// agent was told to stop, the user spoke, or the event of another phase
    /// ended the verification, and a later run may be in progress by now:
    /// the result must not move the agent out of whatever it is doing, and
    /// its diagnostics would land anywhere in the trace. Its files are due
    /// again instead, as after a cancelled verification.
    pub(crate) async fn drop_verification_result(&self, edited_files: Vec<String>) {
        debug!(target: "agent::verification", "dropping a late verification result");
        self.tool_ctx
            .fs_operation_log
            .requeue_edited_files(edited_files)
            .await;
    }

    /// Stops the checks of a verification phase that the event of another
    /// phase is about to end.
    ///
    /// The event of a brain or a tools phase is handled in whatever phase
    /// the agent is in when it arrives. A phase that was cancelled can
    /// still report, and the phase its late event starts leaves the one in
    /// progress behind, still running: a verification can therefore be
    /// ended by the event of a phase that is not its own. The agent would
    /// leave it without a cancel, and no stop would reach its checks any
    /// more: they are cancelled here instead, and their files are due
    /// again.
    async fn stop_verification_left_behind(&mut self) {
        if let Some(cancellation_token) = self.verification_phase_token() {
            cancellation_token.cancel();
            self.hand_back_cancelled_verification().await;
        }
    }

    /// The cancellation token of the phase in progress, if that phase is a
    /// post-edit verification.
    fn verification_phase_token(&self) -> Option<CancellationToken> {
        match &self.state {
            InternalAgentState::Processing {
                task_name,
                cancellation_token,
                ..
            } if task_name == VERIFICATION_TASK => Some(cancellation_token.clone()),
            _ => None,
        }
    }

    /// Hands back the files of the verification run in progress once a
    /// cancel has ended it, so that they are due again from now on.
    ///
    /// The run hands them back itself when it ends, but only once it has
    /// stopped its check, which takes the kill's grace period. By then the
    /// agent may have gone on: a new input resumes it at once, and the
    /// tools of its next step can be done, and drain the edited files,
    /// before the run hands its files back. Those files would then miss
    /// that step's verification. The agent hands them back here instead,
    /// and the run, which no longer has them, does not hand them back a
    /// second time.
    ///
    /// The run shares these files with the agent, so that they are still
    /// handed back by the run if the agent is gone before the run ends.
    pub(crate) async fn hand_back_cancelled_verification(&mut self) {
        hand_back_shared_files(&self.verification_files, &self.tool_ctx.fs_operation_log).await;
    }

    /// Ends a step: its tools are done, and so is the verification of what
    /// they edited, when there was one.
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
        // The turn's token first: from then on a `task` call of this turn
        // can no longer register a background subagent, so the sweep below
        // misses none, even one launched while it is announcing.
        let token = match &self.state {
            InternalAgentState::Processing {
                cancellation_token, ..
            } => Some(cancellation_token.clone()),
            _ => None,
        };
        if let Some(token) = &token {
            token.cancel();
            // A canceled compaction run must not be applied if its completion
            // was already queued.
            self.invalidate_compaction_run();
            if self.verification_phase_token().is_some() {
                self.hand_back_cancelled_verification().await;
            }
        }
        // Stopping the task stops the subagents it left running too.
        self.stop_background_subagents("the task was stopped").await;
        if token.is_none() {
            return Err(AgentError::InvalidState(format!(
                "state Processing expected but current state is : {:?}",
                self.state.to_public()
            )));
        }
        Ok(())
    }
}

/// Hands back the files a verification run and its agent share, leaving
/// none, and returns once they are in the operation log.
///
/// The lock is held from taking the files until they are back in the log.
/// The other side, which then finds none left, waits for the lock and so
/// returns only once the files are due again: it cannot go on, and let a
/// later step drain the edited files, while the requeue is still under way.
async fn hand_back_shared_files(
    files: &tokio::sync::Mutex<Vec<String>>,
    log: &crate::tools::FsOperationLog,
) {
    let mut shared = files.lock().await;
    if !shared.is_empty() {
        let taken = std::mem::take(&mut *shared);
        log.requeue_edited_files(taken).await;
    }
}
