use crate::agent::brain::ToolBudgetRef;
use crate::agent::{
    AgentCore, AgentError, AgentEvent, InternalAgentEvent, InternalAgentState, ThinkerContext,
    ThinkerDecision, ThinkerFlowControl,
};
use chrono::Utc;
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
use tokio_util::sync::CancellationToken;
use tracing::info;

impl AgentCore {
    /// Launch a brain task to decide next step
    pub async fn spawn_next_step(&mut self) {
        // Every result of the previous step is in the trace and no request is
        // in flight: the one point where the session may change model or
        // compact older conversation history.
        self.prewalk_if_due().await;
        if self.maybe_start_auto_compaction().await {
            return;
        }
        self.spawn_brain_step().await;
    }

    /// Launch the brain LLM step directly (after any prewalk or compaction).
    pub(crate) async fn spawn_brain_step(&mut self) {
        let cancellation_token = CancellationToken::new();
        let cancel_token_clone = cancellation_token.clone();
        let trace = self.tool_ctx.trace.read().await.clone();
        // Estimate of exactly the trace this request sends, so a later
        // threshold check can add whatever was appended after this snapshot.
        self.pending_brain_snapshot_estimate = Some(
            crate::runners::compacter::summarize::estimate_trace_tokens(&trace),
        );
        let tx_clone = self.tool_ctx.internal_tx.clone();
        let available_tools = self.tool_ctx.available_tools.clone();
        let method = self.method;
        let max_trace_chars = self.tool_ctx.compaction_config.max_trace_chars;
        let temperature = *self.temperature.read().await;
        let reasoning_effort = *self.reasoning_effort.read().await;
        let is_plan_mode = self.tool_ctx.claims.read().await.is_plan_mode();
        let active_prompts = self.tool_ctx.claims.read().await.active_prompts().to_vec();
        let tool_call_count = *self.tool_ctx.tool_budget.count.read().await;
        let max_tool_calls = self.tool_ctx.tool_budget.max_calls;
        let soft_tool_calls = self.tool_ctx.tool_budget.soft_limit;
        let budget = ToolBudgetRef {
            count: tool_call_count,
            max_calls: max_tool_calls,
            soft_limit: soft_tool_calls,
        };
        let context = ThinkerContext {
            trace,
            available_tools,
            method,
            max_trace_chars,
            temperature,
            reasoning_effort,
            is_plan_mode,
            active_prompts,
            tool_call_metadata: self.tool_ctx.tool_cache.tool_call_metadata.clone(),
            advisor_note: self.take_advisor_note(),
        };
        let brain = self.brain.clone();

        //////////////////////// TOKIO SPAWN
        tokio::spawn(async move {
            tokio::select! {
                result = async {
                    brain.write().await.next_step(context, budget).await
                } => {
                    let _ = tx_clone.send(InternalAgentEvent::BrainResult {
                        result
                    });
                }
                _ = cancel_token_clone.cancelled() => {
                    // Brain thinking was cancelled, no need to send result
                }
            }
        });
        //////////////////////// TOKIO SPAWN

        self.set_state(InternalAgentState::Processing {
            task_name: "next_step".to_string(),
            tools_exec_at: Utc::now(),
            cancellation_token,
        })
        .await;
    }

    /// Process a brain task result
    pub async fn process_next_step(
        &mut self,
        result: Result<ThinkerDecision, AgentError>,
    ) -> Result<(), AgentError> {
        if let Err(ref error) = result {
            if self.try_start_overflow_compaction(error.clone()).await {
                return Ok(());
            }
        }
        let ThinkerDecision {
            message,
            flow,
            token_usage,
        } = self.handle_brain_error(result).await?;
        self.overflow_retry_used = false;
        self.last_context_tokens =
            token_usage.map(|(input, output, _)| (input as usize).saturating_add(output as usize));
        // Pair the report with the estimate of the snapshot this request
        // sent, not the live trace, which may have grown meanwhile (for
        // example by a late result of a canceled tool).
        // The report already includes the completion tokens of the returned
        // assistant message, so the baseline includes that message's
        // estimate. It is added to the snapshot estimate rather than taken
        // from the live trace, so a late result of a canceled tool appended
        // while the request was in flight is still counted as growth.
        self.last_context_trace_estimate = if self.last_context_tokens.is_some() {
            self.pending_brain_snapshot_estimate.map(|snapshot| {
                // Only an assistant message is appended to the trace; any
                // other role is rejected and never stored.
                let returned = if matches!(message, ChatMessage::Assistant { .. }) {
                    crate::runners::compacter::summarize::estimate_message_chars(&message)
                        .div_ceil(crate::runners::compacter::summarize::CHARS_PER_TOKEN_ESTIMATE)
                } else {
                    0
                };
                snapshot.saturating_add(returned)
            })
        } else {
            None
        };
        let ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
            ..
        } = message.clone()
        else {
            return self
                .handle_brain_error::<ThinkerDecision>(Err(AgentError::InvalidResponse(format!(
                    "ChatMessage::Assistant expected, but got {:?} instead",
                    message
                ))))
                .await
                .map(|_| ());
        };

        // Add the message to trace
        info!(target: "agent::think", reasoning_content = ?reasoning_content, content = ?content);
        let trace = self.tool_ctx.trace.clone();
        trace.write().await.push(message.clone());

        // Emit event to external consumers
        let _ = self
            .emit_event(AgentEvent::BrainResult {
                timestamp: Utc::now(),
                thought: Ok(message.clone()),
            })
            .await;

        // Emit token usage event if available
        if let Some((input_tokens, output_tokens, cached_tokens)) = token_usage {
            let _ = self
                .emit_event(AgentEvent::TokenUsage {
                    input_tokens,
                    output_tokens,
                    cached_tokens,
                })
                .await;
        }

        // run tool call if any
        let tool_calls_from_brain = tool_calls.unwrap_or(vec![]);
        if !tool_calls_from_brain.is_empty() {
            // Check max tool calls per turn limit
            if !self
                .tool_ctx
                .tool_budget
                .try_increment(tool_calls_from_brain.len())
                .await
            {
                let max_tool_calls = self.tool_ctx.tool_budget.max_calls.unwrap();
                // Inject a wrap-up message for each tool call to satisfy the LLM's tool_call_id requirements
                let wrap_up = format!(
                    "You have reached the maximum number of tool calls ({}) for this turn. Please summarize what you've accomplished and provide your final answer.",
                    max_tool_calls
                );
                for tc in &tool_calls_from_brain {
                    self.tool_ctx.trace.write().await.push(ChatMessage::Tool {
                        tool_call_id: tc.id.clone(),
                        content: ChatMessageContent::Text(wrap_up.clone()),
                    });
                }
                self.set_state(InternalAgentState::Running).await;
                return Ok(());
            }
            self.spawn_tools(tool_calls_from_brain).await;
            return Ok(());
        }

        // no tool call, thus we rely on flow control
        match flow {
            ThinkerFlowControl::AgentContinue => {
                self.set_state(InternalAgentState::Running).await;
            }
            ThinkerFlowControl::AgentPause => {
                self.set_state(InternalAgentState::Paused).await;
            }
        }
        Ok(())
    }

    // Helper method that emits error events before returning the error
    pub(crate) async fn handle_brain_error<T>(
        &mut self,
        result: Result<T, AgentError>,
    ) -> Result<T, AgentError> {
        match result {
            Ok(value) => Ok(value),
            Err(error) => {
                self.set_state(InternalAgentState::Paused).await;
                let _ = self
                    .emit_event(AgentEvent::BrainResult {
                        timestamp: Utc::now(),
                        thought: Err(error.clone()),
                    })
                    .await;
                Err(error)
            }
        }
    }
}
