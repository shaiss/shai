// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! AgentCore integration for LLM-summarized context compaction (auto, overflow,
//! and manual `/compact [focus]`).

use std::sync::Arc;

use chrono::Utc;
use shai_llm::client::LlmClient;
use tokio_util::sync::CancellationToken;

use crate::agent::protocol::CompactStartOutcome;
use crate::agent::{
    AgentCore, AgentError, AgentEvent, InternalAgentEvent, InternalAgentState, ThinkerDecision,
};
use crate::config::config::ShaiConfig;
use crate::config::model_switch;
use crate::runners::compacter::summarize::{
    estimate_trace_tokens, next_backoff_floor, should_auto_summarize, split_trace_safely,
    summarize_trace, CompactionTrigger, SummarizeFailure, SummarizeParams, SummarizeSuccess,
};
use openai_dive::v1::resources::chat::ChatMessage;

/// Place a message appended after a compaction snapshot into the compacted
/// trace.
///
/// A late tool result is kept only when the compacted trace still contains
/// the assistant message that made its call and does not already contain a
/// result for it. It is inserted right after that assistant message's
/// contiguous block of tool results, so the call and its results stay
/// together. Otherwise it is dropped, so the trace never holds an orphaned
/// or duplicate tool result. Other late messages are appended at the end.
fn place_late_entry(trace: &mut Vec<ChatMessage>, entry: ChatMessage) {
    let ChatMessage::Tool { tool_call_id, .. } = &entry else {
        trace.push(entry);
        return;
    };
    let declares_call = |m: &ChatMessage| {
        matches!(
            m,
            ChatMessage::Assistant { tool_calls: Some(calls), .. }
                if calls.iter().any(|c| &c.id == tool_call_id)
        )
    };
    let Some(call_idx) = trace.iter().position(declares_call) else {
        return;
    };
    let already_answered = trace
        .iter()
        .any(|m| matches!(m, ChatMessage::Tool { tool_call_id: id, .. } if id == tool_call_id));
    if already_answered {
        return;
    }
    let mut insert_at = call_idx + 1;
    while matches!(trace.get(insert_at), Some(ChatMessage::Tool { .. })) {
        insert_at += 1;
    }
    trace.insert(insert_at, entry);
}

/// Processing phase name while LLM context compaction is running.
pub(crate) const COMPACTION_TASK: &str = "context_compaction";

/// True when `error` represents a provider context-window overflow.
pub(crate) fn is_context_overflow_error(error: &AgentError) -> bool {
    match error {
        AgentError::LlmError(msg) => {
            msg.starts_with("Context window exceeded")
                || shai_llm::describe_context_overflow(msg).is_some()
        }
        _ => false,
    }
}

impl AgentCore {
    /// Resolve the LLM client, model name, and redacted display label for
    /// summarization.
    ///
    /// When `compaction.summarize_role` is set, resolves that role via
    /// `ShaiConfig::resolve_role` and FAILS CLOSED on any misconfiguration
    /// (never silently falls back to the session model).
    fn resolve_summarizer_target(
        &mut self,
    ) -> Result<(Arc<LlmClient>, String, String), SummarizeFailure> {
        let known = self.known_display_secrets();
        if let Some(role_name) = self.tool_ctx.compaction_config.summarize_role.clone() {
            let cfg = match self.summarize_roles_config.clone() {
                Some(cfg) => cfg,
                None => ShaiConfig::load_for_roles()
                    .map_err(|e| SummarizeFailure::RoleConfig(e.to_string()))?,
            };
            // Keep every configured provider value out of summarizer inputs and
            // emitted notices/events.
            self.add_display_secrets(model_switch::provider_secret_values(Some(&cfg)));
            let known = self.known_display_secrets();

            // Redact against every secret the agent knows (provider and
            // non-provider, such as MCP credentials), so that an invalid role
            // name holding such a secret is redacted before it is truncated.
            let resolved = cfg
                .resolve_role_with_known(&role_name, &known)
                .map_err(|e| SummarizeFailure::RoleConfig(e.to_string()))?;
            let Some(resolved) = resolved else {
                let safe_role = model_switch::redact_with(&role_name, &known);
                return Err(SummarizeFailure::RoleConfig(format!(
                    "summarize_role '{}' is not configured in roles",
                    safe_role
                )));
            };
            let bound = resolved
                .bind()
                .map_err(|e| SummarizeFailure::RoleConfig(e.to_string()))?;
            let raw_label = format!(
                "{}/{} (role {})",
                bound.provider(),
                bound.model(),
                role_name
            );
            let label = model_switch::redact_with(&raw_label, &known);
            return Ok((bound.llm().clone(), bound.model().to_string(), label));
        }

        let current = self
            .brain
            .try_read()
            .ok()
            .and_then(|brain| brain.current_model());
        let Some((llm, model)) = current else {
            return Err(SummarizeFailure::NoModelClient);
        };
        let raw_label = format!("{}/{}", llm.provider_name(), model);
        let label = model_switch::redact_with(&raw_label, &known);
        Ok((llm, model, label))
    }

    /// Spawn a cancellable compaction task. Returns `Ok(())` when spawned, or
    /// `Err(failure)` if compaction could not start synchronously.
    async fn start_compaction(
        &mut self,
        trigger: CompactionTrigger,
        tokens_before: usize,
        focus: Option<String>,
    ) -> Result<(), SummarizeFailure> {
        let trace = self.tool_ctx.trace.read().await.clone();
        self.compaction_snapshot_len = Some(trace.len());
        if split_trace_safely(
            &trace,
            self.tool_ctx.compaction_config.keep_recent_tokens,
            self.tool_ctx.compaction_config.max_context_tokens,
        )
        .is_none()
        {
            return Err(SummarizeFailure::NothingToCompact);
        }

        let (llm, model, summarizer_label) = self.resolve_summarizer_target()?;
        let tool_metadata = self
            .tool_ctx
            .tool_cache
            .tool_call_metadata
            .read()
            .await
            .clone();
        let config = self.tool_ctx.compaction_config.clone();
        let redaction_secrets = self.redaction_secrets.clone();
        let display_secrets = self.known_display_secrets();
        let tx = self.tool_ctx.internal_tx.clone();

        self.compaction_run_id = self.compaction_run_id.wrapping_add(1);
        let run_id = self.compaction_run_id;
        self.active_compaction_run_id = Some(run_id);
        let cancellation_token = CancellationToken::new();
        let task_token = cancellation_token.clone();

        tokio::spawn(async move {
            let outcome = summarize_trace(SummarizeParams {
                llm,
                model,
                summarizer_label,
                trace: &trace,
                tool_metadata: &tool_metadata,
                config: &config,
                tokens_before,
                focus: focus.as_deref(),
                redaction_secrets: &redaction_secrets,
                display_secrets: &display_secrets,
                cancel_token: task_token.clone(),
            })
            .await;

            // If cancelled while in flight, do not deliver a stale result.
            if task_token.is_cancelled() {
                return;
            }
            let _ = tx.send(InternalAgentEvent::CompactionCompleted {
                run_id,
                trigger,
                tokens_before,
                outcome,
            });
        });

        self.set_state(InternalAgentState::Processing {
            task_name: COMPACTION_TASK.to_string(),
            tools_exec_at: Utc::now(),
            cancellation_token,
        })
        .await;
        Ok(())
    }

    /// Context size for compaction decisions.
    ///
    /// With a provider usage report, this is the report plus the estimated
    /// growth of the trace since the snapshot that request sent. The report
    /// includes the system prompt, tool schemas, and framing, which the trace
    /// estimate does not, so growth is measured as a delta between estimates
    /// rather than by comparing the estimate with the report. Without a
    /// report, the estimate of the current trace is used.
    pub(crate) fn effective_context_tokens(&self, trace: &[ChatMessage]) -> usize {
        let estimate = estimate_trace_tokens(trace);
        match self.last_context_tokens {
            Some(reported) => reported.saturating_add(
                estimate.saturating_sub(self.last_context_trace_estimate.unwrap_or(estimate)),
            ),
            None => estimate,
        }
    }

    /// Check whether threshold-based automatic summarization should run before
    /// the next brain step, and start it if due.
    ///
    /// Returns `true` when a compaction task was spawned (caller should wait
    /// for `CompactionCompleted` before spawning the brain step).
    pub(crate) async fn maybe_start_auto_compaction(&mut self) -> bool {
        let config = self.tool_ctx.compaction_config.clone();
        let trace = self.tool_ctx.trace.read().await.clone();
        let current_tokens = self.effective_context_tokens(&trace);

        if !should_auto_summarize(
            &config,
            current_tokens,
            self.auto_compact_backoff_until_tokens,
        ) {
            return false;
        }
        if split_trace_safely(&trace, config.keep_recent_tokens, config.max_context_tokens)
            .is_none()
        {
            return false;
        }

        match self
            .start_compaction(CompactionTrigger::Auto, current_tokens, None)
            .await
        {
            Ok(()) => true,
            Err(failure) => {
                let reason = failure.public_reason(&self.known_display_secrets());
                self.auto_compact_backoff_until_tokens = Some(next_backoff_floor(
                    current_tokens,
                    config.max_context_tokens,
                ));
                let _ = self
                    .emit_event(AgentEvent::ContextSummarizeFailed {
                        trigger: CompactionTrigger::Auto,
                        reason,
                    })
                    .await;
                false
            }
        }
    }

    /// Attempt one overflow-triggered compaction and retry on a context-overflow
    /// error, ONLY when `compaction.auto_summarize` is enabled.
    ///
    /// Returns `true` when a compaction task was spawned; `false` when the
    /// caller should surface `original_error` immediately.
    pub(crate) async fn try_start_overflow_compaction(
        &mut self,
        original_error: AgentError,
    ) -> bool {
        if !self.tool_ctx.compaction_config.auto_summarize
            || self.overflow_retry_used
            || !is_context_overflow_error(&original_error)
        {
            return false;
        }
        self.overflow_retry_used = true;

        let trace = self.tool_ctx.trace.read().await.clone();
        let current_tokens = self.effective_context_tokens(&trace);

        self.pending_overflow_error = Some(original_error);
        match self
            .start_compaction(CompactionTrigger::Overflow, current_tokens, None)
            .await
        {
            Ok(()) => true,
            Err(failure) => {
                self.pending_overflow_error = None;
                let reason = failure.public_reason(&self.known_display_secrets());
                self.auto_compact_backoff_until_tokens = Some(next_backoff_floor(
                    current_tokens,
                    self.tool_ctx.compaction_config.max_context_tokens,
                ));
                let _ = self
                    .emit_event(AgentEvent::ContextSummarizeFailed {
                        trigger: CompactionTrigger::Overflow,
                        reason,
                    })
                    .await;
                false
            }
        }
    }

    /// Handle a manual `/compact [focus]` request. Only accepted while paused.
    pub(crate) async fn request_manual_compaction(
        &mut self,
        focus: Option<String>,
    ) -> CompactStartOutcome {
        if !matches!(self.state, InternalAgentState::Paused) {
            return CompactStartOutcome::Rejected {
                reason: format!(
                    "cannot compact while the agent is {}; wait for the current turn to finish",
                    self.state.to_public()
                ),
            };
        }

        let trace = self.tool_ctx.trace.read().await.clone();
        let current_tokens = self.effective_context_tokens(&trace);

        match self
            .start_compaction(CompactionTrigger::Manual, current_tokens, focus)
            .await
        {
            Ok(()) => CompactStartOutcome::Started,
            Err(failure) => {
                let reason = failure.public_reason(&self.known_display_secrets());
                // Emit failure event when misconfigured role or client error;
                // for NothingToCompact the Rejected reason is already clear.
                if !matches!(failure, SummarizeFailure::NothingToCompact) {
                    let _ = self
                        .emit_event(AgentEvent::ContextSummarizeFailed {
                            trigger: CompactionTrigger::Manual,
                            reason: reason.clone(),
                        })
                        .await;
                }
                CompactStartOutcome::Rejected { reason }
            }
        }
    }

    /// Mark any live compaction run as no longer current, so that a
    /// completion queued before a cancellation or a new turn is dropped.
    pub(crate) fn invalidate_compaction_run(&mut self) {
        self.active_compaction_run_id = None;
    }

    /// Whether the agent is in the compaction phase right now.
    fn in_compaction_phase(&self) -> bool {
        matches!(
            &self.state,
            InternalAgentState::Processing { task_name, .. } if task_name == COMPACTION_TASK
        )
    }

    /// Apply the result of a completed compaction run.
    pub(crate) async fn finish_compaction(
        &mut self,
        run_id: u64,
        trigger: CompactionTrigger,
        tokens_before: usize,
        outcome: Result<SummarizeSuccess, SummarizeFailure>,
    ) -> Result<(), AgentError> {
        if run_id != self.compaction_run_id
            || self.active_compaction_run_id != Some(run_id)
            || !self.in_compaction_phase()
        {
            return Ok(());
        }
        self.active_compaction_run_id = None;

        match outcome {
            Ok(success) => {
                // Atomic swap under a single write lock. Messages appended
                // after the snapshot (for example a late result of a
                // canceled tool) are kept in the compacted trace without
                // breaking tool call and result pairing.
                let snapshot_len = self.compaction_snapshot_len.take();
                let (applied_messages_after, applied_tokens_after) = {
                    let mut trace_guard = self.tool_ctx.trace.write().await;
                    let late: Vec<ChatMessage> = match snapshot_len {
                        Some(len) if trace_guard.len() > len => trace_guard[len..].to_vec(),
                        _ => Vec::new(),
                    };
                    let mut new_trace = success.new_trace;
                    for entry in late {
                        place_late_entry(&mut new_trace, entry);
                    }
                    let estimate = estimate_trace_tokens(&new_trace);
                    let count = new_trace.len();
                    *trace_guard = new_trace;
                    (count, estimate)
                };
                self.last_context_tokens = Some(applied_tokens_after);
                self.last_context_trace_estimate = Some(applied_tokens_after);
                self.auto_compact_backoff_until_tokens = None;
                self.pending_overflow_error = None;

                let _ = self
                    .emit_event(AgentEvent::ContextSummarized {
                        trigger,
                        messages_before: success.messages_before,
                        messages_after: applied_messages_after,
                        tokens_before: success.tokens_before,
                        tokens_after_estimate: applied_tokens_after,
                        summarizer: success.summarizer,
                    })
                    .await;

                match trigger {
                    CompactionTrigger::Manual => {
                        self.set_state(InternalAgentState::Paused).await;
                    }
                    CompactionTrigger::Auto | CompactionTrigger::Overflow => {
                        self.spawn_brain_step().await;
                    }
                }
                Ok(())
            }
            Err(failure) => {
                // Failure or non-shrinking output leaves the trace byte-identical.
                let reason = failure.public_reason(&self.known_display_secrets());
                let _ = self
                    .emit_event(AgentEvent::ContextSummarizeFailed { trigger, reason })
                    .await;

                match trigger {
                    CompactionTrigger::Manual => {
                        self.set_state(InternalAgentState::Paused).await;
                        Ok(())
                    }
                    CompactionTrigger::Auto => {
                        self.auto_compact_backoff_until_tokens = Some(next_backoff_floor(
                            tokens_before,
                            self.tool_ctx.compaction_config.max_context_tokens,
                        ));
                        self.spawn_brain_step().await;
                        Ok(())
                    }
                    CompactionTrigger::Overflow => {
                        self.auto_compact_backoff_until_tokens = Some(next_backoff_floor(
                            tokens_before,
                            self.tool_ctx.compaction_config.max_context_tokens,
                        ));
                        let original = self.pending_overflow_error.take().unwrap_or_else(|| {
                            AgentError::LlmError("Context window exceeded".to_string())
                        });
                        self.handle_brain_error::<ThinkerDecision>(Err(original))
                            .await
                            .map(|_| ())
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::scripted_llm::{call, text, Reply, Script};
    use crate::agent::{Agent, AgentBuilder, PublicAgentState};
    use crate::config::agent::CompactionConfig;
    use crate::runners::coder::CoderBrain;
    use crate::runners::compacter::summarize::is_summary_message;
    use crate::tools::fs::operation_log::FsOperationLog;
    use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    fn user_msg(content: &str) -> ChatMessage {
        ChatMessage::User {
            content: ChatMessageContent::Text(content.to_string()),
            name: None,
        }
    }

    fn build_agent(script: &Script, compaction: CompactionConfig) -> AgentCore {
        let (tools, todos) = AgentBuilder::create_default_tools(Arc::new(FsOperationLog::new()));
        let brain = CoderBrain::new(script.client("session"), "session-model".to_string());
        let mut builder = AgentBuilder::with_brain(Box::new(brain))
            .tools(tools)
            .set_todo_storage(todos)
            .sudo();
        builder.compaction_config = compaction;
        builder.build()
    }

    async fn wait_for(
        events: &mut tokio::sync::broadcast::Receiver<AgentEvent>,
        pred: impl Fn(&AgentEvent) -> bool,
    ) -> Vec<AgentEvent> {
        let mut seen = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let ev = tokio::time::timeout_at(deadline, events.recv())
                .await
                .expect("timed out waiting for event")
                .expect("event channel closed");
            let done = pred(&ev);
            seen.push(ev);
            if done {
                return seen;
            }
        }
    }

    fn is_paused(ev: &AgentEvent) -> bool {
        matches!(
            ev,
            AgentEvent::StatusChanged {
                new_status: PublicAgentState::Paused,
                ..
            }
        )
    }

    #[tokio::test]
    async fn auto_compaction_uses_latest_usage_not_cumulative_and_triggers_at_threshold() {
        // Window = 4000, threshold = 80% = 3200 tokens.
        // Initial trace is ~1360 estimated tokens (< 3200).
        // Step 1: usage 2000 + 200 = 2200 (< 3200) -> tool call (no compaction).
        // Step 2: usage 2000 + 200 = 2200 (< 3200; cumulative would be 4400 > 3200!) -> tool call (no compaction).
        // Step 3: usage 3100 + 200 = 3300 (>= 3200) -> tool call -> triggers auto compaction!
        // Step 4 (summarizer, 0 tools): short summary.
        // Step 5 (brain after compaction): final answer.
        let script = Script::with_replies(vec![
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 2_000,
                completion_tokens: 200,
            },
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 2_000,
                completion_tokens: 200,
            },
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 3_100,
                completion_tokens: 200,
            },
            Reply::Message(text("Compact summary of earlier work.")),
            Reply::Message(text("All done.")),
        ]);

        let initial_trace = vec![
            user_msg(&"Initial detailed request ".repeat(80)),
            text(&"Earlier detailed analysis ".repeat(80)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: Some(4_000),
            summarize_threshold_percent: 80,
            keep_recent_tokens: 100,
            ..CompactionConfig::default()
        };

        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();
        controller
            .send_user_input("continue".to_string())
            .await
            .unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        let summarized_events: Vec<_> = seen
            .iter()
            .filter(|e| matches!(e, AgentEvent::ContextSummarized { .. }))
            .collect();
        assert_eq!(
            summarized_events.len(),
            1,
            "must compact exactly once when latest usage >= 800, not on cumulative usage"
        );
        match summarized_events[0] {
            AgentEvent::ContextSummarized {
                trigger,
                messages_before,
                messages_after,
                tokens_before,
                ..
            } => {
                assert_eq!(*trigger, CompactionTrigger::Auto);
                assert!(*messages_after < *messages_before);
                // The report (3300) plus the estimated growth of the trace since the
                // snapshot that report's request sent, after the returned assistant
                // message (the tool result appended after it). The assistant
                // message itself is already in the report.
                assert_eq!(*tokens_before, 3_313);
            }
            _ => unreachable!(),
        }

        let served = script.served();
        // 3 brain steps, 7 summarizer calls (the small window's chunk budget
        // splits this middle into seven chunks), 1 brain step after compaction.
        assert_eq!(served.len(), 11);
        // Requests 3 to 9 are the summarizer calls: zero tools!
        for req in &served[3..10] {
            assert!(req.tools.is_empty());
        }
        // The brain step after compaction sees the User summary right after system prompt.
        assert!(is_summary_message(&served[10].messages[1]).is_some());
    }

    #[tokio::test]
    async fn auto_compaction_does_not_run_when_max_context_tokens_unset() {
        let script = Script::with_replies(vec![
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 200_000,
                completion_tokens: 5_000,
            },
            Reply::Message(text("Done without compacting.")),
        ]);
        let initial_trace = vec![
            user_msg(&"big context ".repeat(100)),
            text(&"big reply ".repeat(100)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: None,
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();
        controller.send_user_input("go".to_string()).await.unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            !seen
                .iter()
                .any(|e| matches!(e, AgentEvent::ContextSummarized { .. })),
            "threshold auto-compaction must not run when max_context_tokens is None"
        );
        assert_eq!(script.served().len(), 2);
    }

    #[tokio::test]
    async fn overflow_recovery_compacts_once_and_retries_once_when_enabled() {
        let script = Script::with_replies(vec![
            Reply::Fail("context_length_exceeded: too many tokens"),
            Reply::Message(text("Short summary after overflow.")),
            Reply::Message(text("Recovered answer.")),
        ]);
        let initial_trace = vec![
            user_msg(&"long history ".repeat(120)),
            text(&"long assistant ".repeat(120)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: None,
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();
        controller
            .send_user_input("next step".to_string())
            .await
            .unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(seen.iter().any(|e| matches!(
            e,
            AgentEvent::ContextSummarized {
                trigger: CompactionTrigger::Overflow,
                ..
            }
        )));
        assert!(seen.iter().any(|e| matches!(
            e,
            AgentEvent::BrainResult {
                thought: Ok(ChatMessage::Assistant {
                    content: Some(ChatMessageContent::Text(t)),
                    ..
                }),
                ..
            } if t == "Recovered answer."
        )));
        assert_eq!(script.served().len(), 3);
        assert!(script.served()[1].tools.is_empty());
    }

    #[tokio::test]
    async fn overflow_recovery_disabled_when_auto_summarize_false() {
        let script = Script::with_replies(vec![Reply::Fail(
            "context_length_exceeded: too many tokens",
        )]);
        let initial_trace = vec![
            user_msg(&"long history ".repeat(120)),
            text(&"long assistant ".repeat(120)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: false,
            max_context_tokens: Some(1_000),
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        controller
            .send_user_input("next step".to_string())
            .await
            .unwrap();
        let seen = wait_for(&mut events, |e| {
            matches!(
                e,
                AgentEvent::BrainResult {
                    thought: Err(_),
                    ..
                }
            )
        })
        .await;
        let final_trace = controller.get_trace().await.unwrap();
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            !seen.iter().any(|e| matches!(
                e,
                AgentEvent::ContextSummarized { .. } | AgentEvent::ContextSummarizeFailed { .. }
            )),
            "auto_summarize = false must be a hard off switch"
        );
        assert!(seen.iter().any(|e| matches!(
            e,
            AgentEvent::BrainResult {
                thought: Err(AgentError::LlmError(msg)),
                ..
            } if msg.starts_with("Context window exceeded")
        )));
        // Original trace + the user message we sent, untouched.
        assert_eq!(final_trace.len(), initial_trace.len() + 1);
        assert_eq!(script.served().len(), 1);
    }

    #[tokio::test]
    async fn overflow_failure_leaves_trace_identical_and_surfaces_original_error_without_raw_body()
    {
        let raw_secret = "sk-live-RAWPROVIDERERRORSECRET999";
        let script = Script::with_replies(vec![
            Reply::Fail("context_length_exceeded: prompt too long"),
            Reply::Fail("HTTP 502 raw body sk-live-RAWPROVIDERERRORSECRET999 internal stack"),
        ]);
        let initial_trace = vec![
            user_msg(&"long history ".repeat(120)),
            text(&"long assistant ".repeat(120)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        controller.send_user_input("go".to_string()).await.unwrap();
        let seen = wait_for(&mut events, |e| {
            matches!(
                e,
                AgentEvent::BrainResult {
                    thought: Err(_),
                    ..
                }
            )
        })
        .await;
        let final_trace = controller.get_trace().await.unwrap();
        controller.terminate().await.unwrap();
        let _ = handle.await;

        let fail_ev = seen
            .iter()
            .find_map(|e| match e {
                AgentEvent::ContextSummarizeFailed { trigger, reason } => Some((*trigger, reason)),
                _ => None,
            })
            .expect("ContextSummarizeFailed must be emitted");
        assert_eq!(fail_ev.0, CompactionTrigger::Overflow);
        assert!(!fail_ev.1.contains(raw_secret));
        assert!(!fail_ev.1.contains("HTTP 502"));
        assert!(!fail_ev.1.contains("internal stack"));

        assert!(seen.iter().any(|e| matches!(
            e,
            AgentEvent::BrainResult {
                thought: Err(AgentError::LlmError(msg)),
                ..
            } if msg.starts_with("Context window exceeded")
        )));
        assert_eq!(final_trace.len(), initial_trace.len() + 1);
        assert!(is_summary_message(&final_trace[0]).is_none());
    }

    #[tokio::test]
    async fn manual_compact_with_focus_recompaction_and_rejected_while_running() {
        let script = Script::with_replies(vec![
            Reply::Message(text("First summary keeping auth decisions.")),
            Reply::Message(text("Second rolling summary including auth decisions.")),
            Reply::Hold,
        ]);
        let initial_trace = vec![
            user_msg(&"Auth task details ".repeat(100)),
            text(&"Explored auth.rs ".repeat(100)),
            user_msg("latest message"),
        ];
        let cfg = CompactionConfig {
            auto_summarize: false,
            max_context_tokens: None,
            keep_recent_tokens: 40,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();

        // 1. Manual /compact <focus> works while paused even with max_context_tokens = None.
        let outcome = controller
            .compact(Some("keep auth decisions".to_string()))
            .await
            .unwrap();
        assert_eq!(outcome, CompactStartOutcome::Started);
        let seen1 = wait_for(&mut events, is_paused).await;
        assert!(seen1.iter().any(|e| matches!(
            e,
            AgentEvent::ContextSummarized {
                trigger: CompactionTrigger::Manual,
                ..
            }
        )));
        let trace1 = controller.get_trace().await.unwrap();
        assert_eq!(
            is_summary_message(&trace1[0]),
            Some("First summary keeping auth decisions.")
        );

        // 2. Add more turns and re-compact: verify prior summary is passed in <previous_summary>.
        controller
            .load_trace(vec![
                user_msg(&"Second phase work ".repeat(100)),
                text(&"Second phase results ".repeat(100)),
                user_msg("final question"),
            ])
            .await
            .unwrap();
        let outcome2 = controller.compact(None).await.unwrap();
        assert_eq!(outcome2, CompactStartOutcome::Started);
        let _ = wait_for(&mut events, is_paused).await;

        let served = script.served();
        assert_eq!(served.len(), 2);
        let second_req_user = match &served[1].messages[1] {
            ChatMessage::User {
                content: ChatMessageContent::Text(t),
                ..
            } => t,
            other => panic!("expected User message, got {:?}", other),
        };
        assert!(second_req_user.contains("<previous_summary>"));
        assert!(second_req_user.contains("First summary keeping auth decisions."));

        // 3. While running (Reply::Hold), manual /compact is rejected immediately.
        controller
            .send_user_input("start long step".to_string())
            .await
            .unwrap();
        let _ = wait_for(&mut events, |e| {
            matches!(
                e,
                AgentEvent::StatusChanged {
                    new_status: PublicAgentState::Processing { .. },
                    ..
                }
            )
        })
        .await;
        let rejected = controller.compact(None).await.unwrap();
        assert!(matches!(rejected, CompactStartOutcome::Rejected { .. }));

        controller.terminate().await.unwrap();
        let _ = handle.await;
    }

    #[tokio::test]
    async fn summarize_role_fail_closed_on_misconfig_and_succeeds_when_configured() {
        // Case 1: misconfigured role -> fail closed, NEVER calls session model, trace untouched.
        let secret_role_name = "sk-live-MISCONFIGROLE999";
        let script = Script::with_replies(vec![Reply::Message(text("should never be called"))]);
        let initial_trace = vec![
            user_msg(&"work ".repeat(100)),
            text(&"reply ".repeat(100)),
            user_msg("tail"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 20,
            summarize_role: Some(secret_role_name.to_string()),
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        agent.set_summarize_roles_config(ShaiConfig::default());
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        let out = controller.compact(None).await.unwrap();
        match out {
            CompactStartOutcome::Rejected { reason } => {
                assert!(!reason.contains(secret_role_name));
            }
            CompactStartOutcome::Started => panic!("misconfigured role must fail closed"),
        }
        assert_eq!(
            script.served().len(),
            0,
            "must never fall back to session model"
        );
        assert_eq!(
            controller.get_trace().await.unwrap().len(),
            initial_trace.len()
        );
        controller.terminate().await.unwrap();
        let _ = handle.await;

        // Case 2: valid summarize_role pointing to a mockito OpenAI-compatible server.
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                serde_json::json!({
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fast-summary-model",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Role-generated concise summary."
                        },
                        "finish_reason": "stop"
                    }]
                })
                .to_string(),
            )
            .create_async()
            .await;

        let mut env_vars = HashMap::new();
        env_vars.insert("OPENAI_COMPATIBLE_BASE_URL".to_string(), server.url());
        env_vars.insert(
            "OPENAI_COMPATIBLE_API_KEY".to_string(),
            "UNUSUAL_ROLE_KEY_777888".to_string(),
        );
        let role_cfg: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [{
                "provider": "openai_compatible",
                "env_vars": env_vars,
                "model": "main-model",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0,
            "roles": {
                "summary": "openai_compatible/fast-summary-model"
            }
        }))
        .unwrap();

        let script2 = Script::with_replies(vec![Reply::Message(text("session unused"))]);
        let cfg2 = CompactionConfig {
            keep_recent_tokens: 20,
            summarize_role: Some("summary".to_string()),
            ..CompactionConfig::default()
        };
        let mut agent2 = build_agent(&script2, cfg2);
        agent2.set_summarize_roles_config(role_cfg);
        let controller2 = agent2.controller();
        let mut events2 = agent2.watch();
        let handle2 = tokio::spawn(async move { agent2.run().await });

        let _ = wait_for(&mut events2, is_paused).await;
        controller2.load_trace(initial_trace).await.unwrap();
        assert_eq!(
            controller2.compact(None).await.unwrap(),
            CompactStartOutcome::Started
        );
        let seen2 = wait_for(&mut events2, is_paused).await;
        controller2.terminate().await.unwrap();
        let _ = handle2.await;

        mock.assert_async().await;
        assert_eq!(script2.served().len(), 0);
        let ev = seen2
            .iter()
            .find_map(|e| match e {
                AgentEvent::ContextSummarized { summarizer, .. } => Some(summarizer.clone()),
                _ => None,
            })
            .expect("ContextSummarized expected");
        assert!(ev.contains("fast-summary-model"));
        assert!(ev.contains("role summary"));
        assert!(!ev.contains("UNUSUAL_ROLE_KEY_777888"));
    }

    #[tokio::test]
    async fn cancellation_and_timeout_leave_trace_byte_identical() {
        // 1. Cancellation drops the in-flight request and leaves trace untouched.
        let dropped = Arc::new(AtomicBool::new(false));
        let started = Arc::new(tokio::sync::Notify::new());
        let script = Script::with_replies(vec![Reply::HoldUntilDroppedSignaled(
            dropped.clone(),
            started.clone(),
        )]);
        let initial_trace = vec![
            user_msg(&"work ".repeat(100)),
            text(&"reply ".repeat(100)),
            user_msg("tail"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 20,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        assert_eq!(
            controller.compact(None).await.unwrap(),
            CompactStartOutcome::Started
        );
        // Wait until the summarizer request has actually reached the provider,
        // so the stop below always cancels an in-flight request.
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .expect("summarizer request reached the provider");
        controller.stop_current_task().await.unwrap();
        let _ = wait_for(&mut events, is_paused).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            dropped.load(Ordering::SeqCst),
            "in-flight request must be dropped"
        );
        assert_eq!(
            controller.get_trace().await.unwrap().len(),
            initial_trace.len()
        );
        controller.terminate().await.unwrap();
        let _ = handle.await;

        // 2. Timeout leaves trace untouched and emits ContextSummarizeFailed.
        let script2 = Script::with_replies(vec![Reply::Hold]);
        let cfg2 = CompactionConfig {
            keep_recent_tokens: 20,
            summarize_timeout_secs: 1,
            ..CompactionConfig::default()
        };
        let mut agent2 = build_agent(&script2, cfg2);
        let controller2 = agent2.controller();
        let mut events2 = agent2.watch();
        let handle2 = tokio::spawn(async move { agent2.run().await });

        let _ = wait_for(&mut events2, is_paused).await;
        controller2.load_trace(initial_trace.clone()).await.unwrap();
        assert_eq!(
            controller2.compact(None).await.unwrap(),
            CompactStartOutcome::Started
        );
        let seen2 = wait_for(&mut events2, is_paused).await;
        assert!(seen2.iter().any(|e| matches!(
            e,
            AgentEvent::ContextSummarizeFailed {
                trigger: CompactionTrigger::Manual,
                reason,
            } if reason.contains("timed out")
        )));
        assert_eq!(
            controller2.get_trace().await.unwrap().len(),
            initial_trace.len()
        );
        controller2.terminate().await.unwrap();
        let _ = handle2.await;
    }

    #[tokio::test]
    async fn non_shrinking_backoff_prevents_auto_compaction_loop() {
        // Window 16_000, threshold 80% = 12_800.
        // Step 1 reports 13_000 tokens (>= 12_800) -> auto-compaction runs and
        // the summarizer returns a huge non-shrinking summary -> fails with
        // NotSmaller and sets backoff.
        // Step 2 (after failure) runs brain step, returns tool call with 13_000 tokens -> backoff prevents re-triggering!
        // Step 3 runs brain step directly and finishes.
        let script = Script::with_replies(vec![
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 12_900,
                completion_tokens: 100,
            },
            // Summarizer returns huge non-shrinking text:
            Reply::Message(text(&"way too long summary ".repeat(100))),
            // Brain step after failed compaction, still 13_000 tokens:
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 12_900,
                completion_tokens: 100,
            },
            // Next brain step (NO second summarizer call because of backoff!):
            Reply::Message(text("Finished cleanly.")),
        ]);
        let initial_trace = vec![user_msg("short old"), text("short reply")];
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: Some(16_000),
            summarize_threshold_percent: 80,
            keep_recent_tokens: 10,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();
        controller.send_user_input("go".to_string()).await.unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        let fail_count = seen
            .iter()
            .filter(|e| matches!(e, AgentEvent::ContextSummarizeFailed { .. }))
            .count();
        assert_eq!(
            fail_count, 1,
            "backoff must prevent repeated compaction attempts"
        );
        assert!(seen.iter().any(|e| matches!(
            e,
            AgentEvent::ContextSummarizeFailed { reason, .. }
                if reason.contains("not smaller")
        )));
        let served = script.served();
        assert_eq!(
            served.len(),
            4,
            "brain step, summarizer, brain step, brain step"
        );
        assert!(
            served[1].tools.is_empty(),
            "the summarizer must actually be called"
        );
    }

    #[tokio::test]
    async fn overflow_recovery_retries_at_most_once() {
        let script = Script::with_replies(vec![
            Reply::Fail("context_length_exceeded: first overflow"),
            Reply::Message(text("Short summary.")),
            Reply::Fail("context_length_exceeded: still too big"),
        ]);
        let initial_trace = vec![
            user_msg(&"long history ".repeat(120)),
            text(&"long assistant ".repeat(120)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();
        controller.send_user_input("go".to_string()).await.unwrap();
        let seen = wait_for(&mut events, |e| {
            matches!(
                e,
                AgentEvent::BrainResult {
                    thought: Err(_),
                    ..
                }
            )
        })
        .await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        let count = seen
            .iter()
            .filter(|e| matches!(e, AgentEvent::ContextSummarized { .. }))
            .count();
        assert_eq!(
            count, 1,
            "overflow recovery must compact at most once per step"
        );
        assert_eq!(script.served().len(), 3);
    }
    /// A configured provider secret longer than the 80-character echo limit,
    /// placed in compaction.summarize_role, must be redacted before the role
    /// name is truncated, so that not even its prefix reaches the /compact
    /// rejection reason, the ContextSummarizeFailed event, the notice or Debug.
    #[tokio::test]
    async fn long_configured_secret_in_summarize_role_never_leaks_prefix() {
        let secret = format!("CfgSecretLongValue{}{}", "Q7".repeat(50), "TAILMARK");
        assert!(secret.len() > 80);
        let prefix80: String = secret.chars().take(80).collect();
        let prefix40: String = secret.chars().take(40).collect();

        let mut env_vars = HashMap::new();
        env_vars.insert("OPENAI_COMPATIBLE_API_KEY".to_string(), secret.clone());
        let roles_cfg: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [{
                "provider": "openai_compatible",
                "env_vars": env_vars,
                "model": "main-model",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0,
            "roles": {}
        }))
        .unwrap();

        let script = Script::with_replies(vec![Reply::Message(text("should never be called"))]);
        let initial_trace = vec![
            user_msg(&"work ".repeat(100)),
            text(&"reply ".repeat(100)),
            user_msg("tail"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 20,
            summarize_role: Some(secret.clone()),
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        agent.set_summarize_roles_config(roles_cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        let outcome = controller.compact(None).await.unwrap();
        let reason = match outcome {
            CompactStartOutcome::Rejected { reason } => reason,
            CompactStartOutcome::Started => panic!("invalid summarize_role must fail closed"),
        };
        let seen = wait_for(&mut events, |e| {
            matches!(e, AgentEvent::ContextSummarizeFailed { .. })
        })
        .await;

        let failed = seen
            .iter()
            .find(|e| matches!(e, AgentEvent::ContextSummarizeFailed { .. }))
            .expect("ContextSummarizeFailed expected");
        let notice = crate::agent::notice_text(failed).expect("failure notice");
        let outputs = [
            ("rejection reason", reason.clone()),
            ("event Debug", format!("{:?}", failed)),
            ("notice", notice),
            (
                "outcome Debug",
                format!(
                    "{:?}",
                    CompactStartOutcome::Rejected {
                        reason: reason.clone()
                    }
                ),
            ),
        ];
        for (what, out) in &outputs {
            assert!(!out.contains(&secret), "{what} leaks the secret: {out}");
            assert!(
                !out.contains(&prefix80),
                "{what} leaks the 80-char prefix: {out}"
            );
            assert!(!out.contains(&prefix40), "{what} leaks a prefix: {out}");
            assert!(!out.contains("TAILMARK"), "{what} leaks the tail: {out}");
        }
        assert_eq!(
            script.served().len(),
            0,
            "must never fall back to session model"
        );
        assert_eq!(
            controller.get_trace().await.unwrap().len(),
            initial_trace.len()
        );
        controller.terminate().await.unwrap();
        let _ = handle.await;
    }

    /// Session save/restore round trip after a manual compaction: the saved
    /// session holds the compacted trace (summary as a User message plus the
    /// kept tail), and a restored agent continues from it.
    #[tokio::test]
    async fn session_save_restore_round_trip_after_compaction() {
        use crate::session::persist::SessionData;

        let script = Script::with_replies(vec![
            Reply::Message(text("Round trip summary.")),
            Reply::Message(text("continued")),
        ]);
        let initial_trace = vec![
            user_msg(&"first task ".repeat(100)),
            text(&"first answer ".repeat(100)),
            user_msg("latest question"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 10,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg.clone());
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });
        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        assert_eq!(
            controller.compact(None).await.unwrap(),
            CompactStartOutcome::Started
        );
        let _ = wait_for(&mut events, is_paused).await;
        let compacted = controller.get_trace().await.unwrap();
        controller.terminate().await.unwrap();
        let _ = handle.await;
        assert!(compacted.len() < initial_trace.len());
        assert_eq!(
            is_summary_message(&compacted[0]),
            Some("Round trip summary.")
        );

        // Save in the session file format and restore it from disk.
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("round-trip.json");
        let now = chrono::Utc::now();
        let data = SessionData {
            session_id: "round-trip".to_string(),
            name: Some("round trip".to_string()),
            created_at: now,
            updated_at: now,
            trace: compacted.clone(),
        };
        std::fs::write(&file, serde_json::to_string_pretty(&data).unwrap()).unwrap();
        let restored: SessionData =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&restored.trace).unwrap(),
            serde_json::to_value(&compacted).unwrap()
        );

        // A new agent restored from the saved trace continues with the summary.
        let script2 = Script::with_replies(vec![Reply::Message(text("after restore"))]);
        let mut agent2 = build_agent(&script2, cfg);
        let controller2 = agent2.controller();
        let mut events2 = agent2.watch();
        let handle2 = tokio::spawn(async move { agent2.run().await });
        let _ = wait_for(&mut events2, is_paused).await;
        controller2.load_trace(restored.trace).await.unwrap();
        controller2
            .send_user_input("continue after restore".to_string())
            .await
            .unwrap();
        let _ = wait_for(&mut events2, is_paused).await;
        controller2.terminate().await.unwrap();
        let _ = handle2.await;
        let served = script2.served();
        assert_eq!(served.len(), 1);
        assert!(
            served[0]
                .messages
                .iter()
                .any(|m| is_summary_message(m) == Some("Round trip summary.")),
            "restored request must carry the summary"
        );
    }

    /// After a /model switch, automatic compaction summarizes with the
    /// switched model's client, not the original one.
    #[tokio::test]
    async fn auto_compaction_after_model_switch_uses_switched_client() {
        let start = Script::with_replies(vec![Reply::Message(text("start must not summarize"))]);
        let next = Script::with_replies(vec![
            Reply::WithUsage {
                message: call("todo_read", serde_json::json!({})),
                prompt_tokens: 3_100,
                completion_tokens: 200,
            },
            Reply::Message(text("Summary by the switched model.")),
            Reply::Message(text("All done.")),
        ]);
        let initial_trace = vec![
            user_msg(&"Initial detailed request ".repeat(80)),
            text(&"Earlier detailed analysis ".repeat(80)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: Some(4_000),
            summarize_threshold_percent: 80,
            keep_recent_tokens: 100,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&start, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });
        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();

        controller
            .switch_model(crate::config::model_switch::ModelSwitch::new(
                next.client("switched"),
                "switched-model",
            ))
            .await
            .unwrap();

        controller
            .send_user_input("continue".to_string())
            .await
            .unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            seen.iter().any(|e| matches!(
                e,
                AgentEvent::ContextSummarized {
                    trigger: CompactionTrigger::Auto,
                    ..
                }
            )),
            "auto compaction expected after the switch"
        );
        assert_eq!(start.served().len(), 0, "original client must not be used");
        assert_eq!(
            next.served().len(),
            9,
            "brain step, seven summarizer chunks, brain step"
        );
        assert!(
            next.served()[1].tools.is_empty(),
            "summarizer gets zero tools"
        );
    }

    /// A non-provider configured secret (such as an MCP credential kept in the
    /// agent's redaction secrets) longer than the 80-character echo limit,
    /// placed in compaction.summarize_role, must be redacted before the role
    /// name is truncated.
    #[tokio::test]
    async fn long_non_provider_secret_in_summarize_role_never_leaks_prefix() {
        let secret = format!("McpOnlyDisplaySecret{}{}", "Zx9".repeat(31), "ENDMARK");
        assert_eq!(secret.len(), 120);
        let prefix80: String = secret.chars().take(80).collect();
        let prefix40: String = secret.chars().take(40).collect();

        let script = Script::with_replies(vec![Reply::Message(text("should never be called"))]);
        let initial_trace = vec![
            user_msg(&"work ".repeat(100)),
            text(&"reply ".repeat(100)),
            user_msg("tail"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 20,
            summarize_role: Some(secret.clone()),
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        agent
            .redaction_secrets
            .push(("MCP_ACCESS_TOKEN".to_string(), secret.clone()));
        assert!(agent.known_display_secrets().contains(&secret));
        // Roles config with no provider secrets at all.
        agent.set_summarize_roles_config(ShaiConfig::default());
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        let outcome = controller.compact(None).await.unwrap();
        let reason = match outcome {
            CompactStartOutcome::Rejected { reason } => reason,
            CompactStartOutcome::Started => panic!("invalid summarize_role must fail closed"),
        };
        let seen = wait_for(&mut events, |e| {
            matches!(e, AgentEvent::ContextSummarizeFailed { .. })
        })
        .await;
        assert_eq!(
            script.served().len(),
            0,
            "must never fall back to session model"
        );
        assert_eq!(
            controller.get_trace().await.unwrap().len(),
            initial_trace.len()
        );
        controller.terminate().await.unwrap();
        let _ = handle.await;

        let failed = seen
            .iter()
            .find(|e| matches!(e, AgentEvent::ContextSummarizeFailed { .. }))
            .expect("ContextSummarizeFailed expected");
        let event_reason = match failed {
            AgentEvent::ContextSummarizeFailed { reason, .. } => reason.clone(),
            _ => unreachable!(),
        };
        let notice = crate::agent::notice_text(failed).expect("failure notice");
        let outputs = [
            ("rejection reason", reason.clone()),
            ("event reason", event_reason),
            ("event Debug", format!("{:?}", failed)),
            ("notice", notice),
            (
                "outcome Debug",
                format!(
                    "{:?}",
                    CompactStartOutcome::Rejected {
                        reason: reason.clone()
                    }
                ),
            ),
        ];
        for (what, out) in &outputs {
            assert!(!out.contains(&secret), "{what} leaks the secret: {out}");
            assert!(
                !out.contains(&prefix80),
                "{what} leaks the 80-char prefix: {out}"
            );
            assert!(!out.contains(&prefix40), "{what} leaks a prefix: {out}");
            assert!(!out.contains("ENDMARK"), "{what} leaks the tail: {out}");
        }
    }
    fn brain_error(e: &AgentEvent) -> bool {
        matches!(
            e,
            AgentEvent::BrainResult {
                thought: Err(_),
                ..
            }
        )
    }

    fn message_text(m: &ChatMessage) -> Option<&str> {
        match m {
            ChatMessage::User {
                content: ChatMessageContent::Text(t),
                ..
            }
            | ChatMessage::Assistant {
                content: Some(ChatMessageContent::Text(t)),
                ..
            } => Some(t.as_str()),
            _ => None,
        }
    }

    /// After an overflow whose recovery failed, regenerating the step gives it
    /// a fresh overflow-recovery allowance.
    #[tokio::test]
    async fn regenerate_restores_overflow_recovery_allowance() {
        let script = Script::with_replies(vec![
            Reply::Fail("context_length_exceeded: first overflow"),
            Reply::Fail("summarizer unavailable"),
            Reply::Fail("context_length_exceeded: overflow after regenerate"),
            Reply::Message(text("Summary after regenerate.")),
            Reply::Message(text("Recovered after regenerate.")),
        ]);
        let initial_trace = vec![
            user_msg(&"long history ".repeat(120)),
            text(&"long assistant ".repeat(120)),
        ];
        let cfg = CompactionConfig {
            auto_summarize: true,
            keep_recent_tokens: 50,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace).await.unwrap();
        controller.send_user_input("go".to_string()).await.unwrap();
        let _ = wait_for(&mut events, brain_error).await;
        assert_eq!(script.served().len(), 2);

        controller.regenerate().await.unwrap();
        let seen = wait_for(&mut events, |e| {
            brain_error(e) || matches!(e, AgentEvent::BrainResult { thought: Ok(_), .. })
        })
        .await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            seen.iter().any(|e| matches!(
                e,
                AgentEvent::ContextSummarized {
                    trigger: CompactionTrigger::Overflow,
                    ..
                }
            )),
            "regenerated step must be allowed to recover from overflow"
        );
        assert_eq!(script.served().len(), 5);
    }

    /// A compaction completion queued before SendUserInput canceled the run
    /// must not be applied once the new turn is processing: the new user
    /// message stays in the trace.
    #[tokio::test]
    async fn stale_compaction_completion_after_new_input_is_ignored() {
        use crate::runners::compacter::summarize::SummarizeSuccess;

        let started = Arc::new(tokio::sync::Notify::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let script = Script::with_replies(vec![
            Reply::HoldUntilDroppedSignaled(dropped.clone(), started.clone()),
            Reply::Message(text("answer to the new message")),
        ]);
        let initial_trace = vec![
            user_msg(&"work ".repeat(100)),
            text(&"reply ".repeat(100)),
            user_msg("tail"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 20,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let tx = agent.tool_ctx.internal_tx.clone();
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        assert_eq!(
            controller.compact(None).await.unwrap(),
            CompactStartOutcome::Started
        );
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .expect("summarizer request reached the provider");

        // New input cancels the manual compaction and starts a new turn.
        controller
            .send_user_input("brand new user message".to_string())
            .await
            .unwrap();
        let _ = wait_for(&mut events, |e| {
            matches!(
                e,
                AgentEvent::StatusChanged {
                    new_status: PublicAgentState::Processing { .. },
                    ..
                }
            )
        })
        .await;

        // The canceled run's completion arrives late, while the new turn runs.
        tx.send(InternalAgentEvent::CompactionCompleted {
            run_id: 1,
            trigger: CompactionTrigger::Manual,
            tokens_before: 100,
            outcome: Ok(SummarizeSuccess {
                new_trace: vec![user_msg("stale compacted snapshot")],
                messages_before: 3,
                messages_after: 1,
                tokens_before: 100,
                tokens_after_estimate: 10,
                summarizer: "session/session-model".to_string(),
                chunks_used: 1,
            }),
        })
        .unwrap();
        let _ = wait_for(&mut events, is_paused).await;
        let trace = controller.get_trace().await.unwrap();
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            trace
                .iter()
                .any(|m| message_text(m) == Some("brand new user message")),
            "new user message must be preserved: {:?}",
            trace
        );
        assert!(
            !trace
                .iter()
                .any(|m| message_text(m) == Some("stale compacted snapshot")),
            "stale completion must not replace the trace"
        );
        assert!(trace.len() > initial_trace.len());
    }

    /// A trace replaced or extended after a step reported a small context size
    /// is measured again, so threshold compaction still triggers.
    #[tokio::test]
    async fn send_trace_clears_stale_context_size_before_threshold_check() {
        let script = Script::with_replies(vec![
            Reply::WithUsage {
                message: text("short answer"),
                prompt_tokens: 90,
                completion_tokens: 10,
            },
            Reply::Message(text("Summary of the large trace.")),
            Reply::Message(text("done")),
        ]);
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: Some(4_000),
            summarize_threshold_percent: 80,
            keep_recent_tokens: 100,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller
            .send_user_input("hello".to_string())
            .await
            .unwrap();
        let _ = wait_for(&mut events, is_paused).await;
        assert_eq!(script.served().len(), 1);

        // SendTrace appends a large conversation while the cached size is 100.
        controller
            .send_trace(vec![
                user_msg(&"large earlier request ".repeat(400)),
                text(&"large earlier answer ".repeat(400)),
                user_msg("please continue"),
            ])
            .await
            .unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            seen.iter().any(|e| matches!(
                e,
                AgentEvent::ContextSummarized {
                    trigger: CompactionTrigger::Auto,
                    ..
                }
            )),
            "threshold compaction must use the updated trace size"
        );
    }
    /// LoadTrace while a manual compaction is processing cancels it, returns
    /// the agent to Paused instead of leaving it stuck in Processing, and a
    /// late completion from the canceled run does not replace the loaded trace.
    #[tokio::test]
    async fn load_trace_during_compaction_returns_to_paused_and_drops_stale_completion() {
        use crate::runners::compacter::summarize::SummarizeSuccess;

        let started = Arc::new(tokio::sync::Notify::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let script = Script::with_replies(vec![Reply::HoldUntilDroppedSignaled(
            dropped.clone(),
            started.clone(),
        )]);
        let initial_trace = vec![
            user_msg(&"work ".repeat(100)),
            text(&"reply ".repeat(100)),
            user_msg("tail"),
        ];
        let cfg = CompactionConfig {
            keep_recent_tokens: 20,
            ..CompactionConfig::default()
        };
        let mut agent = build_agent(&script, cfg);
        let tx = agent.tool_ctx.internal_tx.clone();
        let controller = agent.controller();
        let mut events = agent.watch();
        let handle = tokio::spawn(async move { agent.run().await });

        let _ = wait_for(&mut events, is_paused).await;
        controller.load_trace(initial_trace.clone()).await.unwrap();
        assert_eq!(
            controller.compact(None).await.unwrap(),
            CompactStartOutcome::Started
        );
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .expect("summarizer request reached the provider");

        controller
            .load_trace(vec![user_msg("loaded while compacting")])
            .await
            .unwrap();
        let seen = wait_for(&mut events, is_paused).await;
        assert!(seen.iter().any(is_paused), "agent must return to Paused");

        // The in-flight summarizer request must actually be dropped, not
        // left pending. Poll with a bound so the check cannot hang.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while !dropped.load(Ordering::SeqCst) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            dropped.load(Ordering::SeqCst),
            "LoadTrace must drop the in-flight summarizer request"
        );

        // Late completion from the canceled run (the first compaction run).
        tx.send(InternalAgentEvent::CompactionCompleted {
            run_id: 1,
            trigger: CompactionTrigger::Manual,
            tokens_before: 100,
            outcome: Ok(SummarizeSuccess {
                new_trace: vec![user_msg("stale compacted snapshot")],
                messages_before: 3,
                messages_after: 1,
                tokens_before: 100,
                tokens_after_estimate: 10,
                summarizer: "session/session-model".to_string(),
                chunks_used: 1,
            }),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let trace = controller.get_trace().await.unwrap();
        // The agent is still usable: a manual compaction can start again.
        let again = controller.compact(None).await.unwrap();
        controller.terminate().await.unwrap();
        let _ = handle.await;

        assert!(
            trace
                .iter()
                .any(|m| message_text(m) == Some("loaded while compacting")),
            "loaded message must be kept: {:?}",
            trace
        );
        assert!(
            !trace
                .iter()
                .any(|m| message_text(m) == Some("stale compacted snapshot")),
            "stale completion must not replace the trace"
        );
        assert!(
            !matches!(again, CompactStartOutcome::Rejected { ref reason } if reason.contains("cannot compact while")),
            "agent must not be stuck in Processing: {:?}",
            again
        );
    }
    /// Tool results appended after a usage report raise the context size by
    /// the estimated growth since the snapshot that request sent, even when
    /// the trace estimate stays below the report. A result appended after the
    /// next request took its snapshot is still counted on the check after it.
    #[tokio::test]
    async fn tool_result_growth_counts_reported_plus_delta_across_threshold() {
        use crate::runners::compacter::summarize::estimate_trace_tokens;

        // Window 10_000, threshold 80% = 8_000.
        let cfg = CompactionConfig {
            auto_summarize: true,
            max_context_tokens: Some(10_000),
            summarize_threshold_percent: 80,
            keep_recent_tokens: 100,
            ..CompactionConfig::default()
        };
        let script = Script::with_replies(vec![]);
        let mut agent = build_agent(&script, cfg);

        let snapshot = vec![
            user_msg(&"Initial detailed request ".repeat(80)),
            text(&"Earlier detailed analysis ".repeat(80)),
        ];
        let snapshot_estimate = estimate_trace_tokens(&snapshot);
        // The report is well above the trace estimate (system prompt, tool
        // schemas, framing) but below the threshold.
        let reported = 7_500.max(snapshot_estimate + 1_000);
        assert!(
            reported < 8_000,
            "reported {reported} must start below 8000"
        );

        *agent.tool_ctx.trace.write().await = snapshot.clone();
        agent.last_context_tokens = Some(reported);
        // The report includes the returned assistant message, so the baseline
        // is the snapshot plus that message's estimate.
        let assistant = call("todo_read", serde_json::json!({}));
        let assistant_estimate =
            crate::runners::compacter::summarize::estimate_message_chars(&assistant)
                .div_ceil(crate::runners::compacter::summarize::CHARS_PER_TOKEN_ESTIMATE);
        let baseline = snapshot_estimate + assistant_estimate;
        agent.last_context_trace_estimate = Some(baseline);
        let mut with_assistant = snapshot.clone();
        with_assistant.push(assistant);
        assert_eq!(
            agent.effective_context_tokens(&with_assistant),
            reported,
            "the returned assistant message must not be counted again"
        );

        // A tool result of about 600 estimated tokens is appended.
        let tool_output = "tool output line ".repeat(110);
        agent
            .tool_ctx
            .trace
            .write()
            .await
            .extend(with_assistant.clone());
        agent.tool_ctx.trace.write().await.push(ChatMessage::Tool {
            tool_call_id: "call_1".to_string(),
            content: ChatMessageContent::Text(tool_output.clone()),
        });
        let grown = agent.tool_ctx.trace.read().await.clone();
        let grown_estimate = estimate_trace_tokens(&grown);
        assert!(
            grown_estimate < reported,
            "estimate {grown_estimate} stays below the report {reported}"
        );
        let effective = agent.effective_context_tokens(&grown);
        assert_eq!(effective, reported + (grown_estimate - baseline));
        assert!(
            effective >= 8_000,
            "reported {reported} + delta must cross 8000, got {effective}"
        );

        // Late result: the next brain request snapshots the trace, then a
        // canceled tool appends its result, then that request reports usage.
        let late_snapshot_estimate = grown_estimate;
        agent.pending_brain_snapshot_estimate = Some(late_snapshot_estimate);
        agent.tool_ctx.trace.write().await.push(ChatMessage::Tool {
            tool_call_id: "call_late".to_string(),
            content: ChatMessageContent::Text(tool_output),
        });
        // The response stores the snapshot estimate, not the live trace.
        agent.last_context_tokens = Some(reported);
        agent.last_context_trace_estimate = agent.pending_brain_snapshot_estimate;
        let after_late = agent.tool_ctx.trace.read().await.clone();
        let after_late_estimate = estimate_trace_tokens(&after_late);
        assert_eq!(
            agent.effective_context_tokens(&after_late),
            reported + (after_late_estimate - late_snapshot_estimate),
            "late tool result must still count as growth"
        );
        assert!(after_late_estimate > late_snapshot_estimate);
    }
    /// A tool result appended to the trace after compaction took its snapshot
    /// (for example a late result of a canceled tool) is kept after the
    fn tool_result(id: &str, text: &str) -> ChatMessage {
        ChatMessage::Tool {
            tool_call_id: id.to_string(),
            content: ChatMessageContent::Text(text.to_string()),
        }
    }

    fn call_id_of(message: &ChatMessage) -> String {
        match message {
            ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } => calls[0].id.clone(),
            other => panic!("expected tool call, got {:?}", other),
        }
    }

    /// Apply a compaction result to an agent whose snapshot had the given
    /// length, after the given late entries were appended.
    async fn finish_with_late_entries(
        snapshot: Vec<ChatMessage>,
        late: Vec<ChatMessage>,
        compacted: Vec<ChatMessage>,
    ) -> (AgentCore, tokio::sync::broadcast::Receiver<AgentEvent>) {
        let script = Script::with_replies(vec![]);
        let mut agent = build_agent(&script, CompactionConfig::default());
        let snapshot_len = snapshot.len();
        let mut trace = snapshot;
        trace.extend(late);
        *agent.tool_ctx.trace.write().await = trace;
        agent.compaction_snapshot_len = Some(snapshot_len);
        agent.compaction_run_id = 7;
        agent.active_compaction_run_id = Some(7);
        agent
            .set_state(InternalAgentState::Processing {
                task_name: COMPACTION_TASK.to_string(),
                tools_exec_at: Utc::now(),
                cancellation_token: CancellationToken::new(),
            })
            .await;
        let events = agent.watch();
        agent
            .finish_compaction(
                7,
                CompactionTrigger::Manual,
                100,
                Ok(SummarizeSuccess {
                    messages_after: compacted.len(),
                    new_trace: compacted,
                    messages_before: 6,
                    tokens_before: 100,
                    tokens_after_estimate: 10,
                    summarizer: "session/session-model".to_string(),
                    chunks_used: 1,
                }),
            )
            .await
            .unwrap();
        (agent, events)
    }

    fn summarized_metrics(
        events: &mut tokio::sync::broadcast::Receiver<AgentEvent>,
    ) -> (usize, usize) {
        while let Ok(ev) = events.try_recv() {
            if let AgentEvent::ContextSummarized {
                messages_after,
                tokens_after_estimate,
                ..
            } = ev
            {
                return (messages_after, tokens_after_estimate);
            }
        }
        panic!("no ContextSummarized event");
    }

    /// A late tool result whose assistant call is kept in the compacted trace
    /// is inserted right after that call's block of tool results, and the
    /// event metrics describe the stored trace.
    #[tokio::test]
    async fn late_tool_result_appended_during_compaction_is_preserved() {
        use crate::runners::compacter::summarize::{estimate_trace_tokens, SummarizeSuccess};

        let call_a = call("todo_read", serde_json::json!({}));
        let id_a = call_id_of(&call_a);
        let call_b = call("todo_read", serde_json::json!({}));
        let id_b = call_id_of(&call_b);
        let snapshot = vec![
            user_msg(&"work ".repeat(100)),
            call_a.clone(),
            call_b.clone(),
        ];
        let compacted = vec![
            user_msg("compacted summary"),
            call_a,
            tool_result(&id_a, "result a"),
            call_b,
            user_msg("later question"),
        ];
        let (agent, mut events) = finish_with_late_entries(
            snapshot,
            vec![tool_result(&id_b, "late result b")],
            compacted,
        )
        .await;

        let trace = agent.tool_ctx.trace.read().await.clone();
        assert_eq!(trace.len(), 6, "late result kept: {:?}", trace);
        assert!(
            matches!(&trace[4], ChatMessage::Tool { tool_call_id, .. } if tool_call_id == &id_b),
            "late result must follow its call group: {:?}",
            trace
        );
        assert!(matches!(&trace[5], ChatMessage::User { .. }));
        let estimate = estimate_trace_tokens(&trace);
        assert_eq!(agent.last_context_tokens, Some(estimate));
        assert_eq!(agent.last_context_trace_estimate, Some(estimate));
        assert_eq!(summarized_metrics(&mut events), (trace.len(), estimate));
    }

    /// A late tool result whose assistant call was summarized away is
    /// dropped, so the trace never holds an orphaned tool result. A late
    /// result that is already present is not duplicated.
    #[tokio::test]
    async fn late_tool_result_without_its_call_or_already_answered_is_dropped() {
        use crate::runners::compacter::summarize::{estimate_trace_tokens, SummarizeSuccess};

        let call_a = call("todo_read", serde_json::json!({}));
        let id_a = call_id_of(&call_a);
        let snapshot = vec![user_msg(&"work ".repeat(100)), call_a.clone()];

        // Call summarized away.
        let compacted = vec![user_msg("compacted summary"), user_msg("tail")];
        let (agent, mut events) = finish_with_late_entries(
            snapshot.clone(),
            vec![tool_result("call_gone", "late orphan")],
            compacted.clone(),
        )
        .await;
        let trace = agent.tool_ctx.trace.read().await.clone();
        assert_eq!(trace.len(), compacted.len(), "orphan dropped: {:?}", trace);
        assert!(!trace.iter().any(|m| matches!(m, ChatMessage::Tool { .. })));
        let estimate = estimate_trace_tokens(&trace);
        assert_eq!(summarized_metrics(&mut events), (trace.len(), estimate));

        // Result already present for the kept call.
        let compacted = vec![
            user_msg("compacted summary"),
            call_a,
            tool_result(&id_a, "result a"),
        ];
        let (agent, _) = finish_with_late_entries(
            snapshot,
            vec![tool_result(&id_a, "late duplicate")],
            compacted.clone(),
        )
        .await;
        let trace = agent.tool_ctx.trace.read().await.clone();
        assert_eq!(
            trace.len(),
            compacted.len(),
            "duplicate dropped: {:?}",
            trace
        );
    }
}
