use std::sync::Arc;

use crate::agent::{
    AgentCore, AgentEvent, ClaimManager, InternalAgentEvent, InternalAgentState, PermissionRequest,
    PermissionResponse,
};
use crate::runners::compacter::compact_tool_result;
use crate::tools::{AnyTool, ToolCall, ToolCapability, ToolResult};
use chrono::{TimeDelta, Utc};
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent, ToolCall as LlmToolCall};
use serde_json::from_str;
use tokio::sync::{broadcast, RwLock};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use tracing::info;
use uuid::Uuid;

impl AgentCore {
    /// Spawn a cancellable coroutine that runs all tool call in parrallel and waits for them to finish
    pub async fn spawn_tools(&mut self, tool_calls: Vec<LlmToolCall>) {
        let cancellation_token = CancellationToken::new();
        let cancel_clone = cancellation_token.clone();
        let tool_ctx = self.tool_ctx.clone();

        // Spawn a task to wait for all tool executions
        let mut join_handles = Vec::new();

        // Spawn all tool executions
        for tc in tool_calls {
            let handle = Self::spawn_tool_static(tc, cancel_clone.clone(), tool_ctx.clone());
            join_handles.push(handle);
        }

        // Wait for all tools to complete or be cancelled
        tokio::spawn(async move {
            tokio::select! {
                _ = cancel_clone.cancelled() => {
                    // Tools were cancelled, no need to send completion event
                }
                any_denied = async {
                    // wait for all tools completion and collect denial status
                    let mut result = false;
                    for handle in join_handles {
                        if let Ok(was_denied) = handle.await {
                            result = result || was_denied;
                        }
                    }
                    result
                } => {
                    // All tools completed, move to Running state
                    let _ = tool_ctx.internal_tx.send(InternalAgentEvent::ToolsCompleted { any_denied });
                }
            }
        });

        // Set state to Processing with cancellation token
        self.set_state(InternalAgentState::Processing {
            task_name: "tools".to_string(),
            tools_exec_at: Utc::now(),
            cancellation_token,
        })
        .await;
    }

    /// Spawn a cancellable coroutine that runs a single tool call
    /// coordinating the appropriate tool specific event (start/completed)
    fn spawn_tool_static(
        tc: LlmToolCall,
        cancel_token: CancellationToken,
        tool_ctx: crate::agent::agent::ToolContext,
    ) -> tokio::task::JoinHandle<bool> {
        tokio::spawn(async move {
            let public_event_tx = &tool_ctx.public_event_tx;
            let tool_cache = &tool_ctx.tool_cache;
            let trace = &tool_ctx.trace;
            let compaction_config = &tool_ctx.compaction_config;
            let working_dir = &tool_ctx.working_dir;
            let todo_storage = &tool_ctx.todo_storage;

            let tc_for_error = tc.clone();
            match Self::tool_exist(tool_ctx.available_tools.clone(), tc) {
                // tool does not exist, we fail immediately
                Err(tool_result) => {
                    // Answer the tool call in the trace so the LLM sees the error
                    // (and the list of available tools) on its next step. Without
                    // this the assistant tool_call has no matching tool message and
                    // the model keeps retrying the same unknown tool.
                    trace.write().await.push(ChatMessage::Tool {
                        tool_call_id: tc_for_error.id.clone(),
                        content: ChatMessageContent::Text(tool_result.to_string()),
                    });
                    if let Some(tx) = public_event_tx.clone() {
                        let _ = tx.send(AgentEvent::ToolCallCompleted {
                            duration: TimeDelta::zero(),
                            call: ToolCall {
                                tool_call_id: tc_for_error.id.clone(),
                                tool_name: tc_for_error.function.name.clone(),
                                parameters: serde_json::Value::Null,
                            },
                            result: tool_result,
                            original_bytes: 0,
                            compacted_bytes: 0,
                        });
                    }
                    false
                }

                Ok((tool, mut call)) => {
                    // Captured now: `tool` is moved when the call is executed.
                    let is_builtin = tool.group() == Some(crate::tools::BUILTIN_TOOL_GROUP);

                    // Inject agent's working_dir as default for bash tool if not specified
                    if call.tool_name == "bash" {
                        if let Some(dir) = &working_dir {
                            if let Some(obj) = call.parameters.as_object_mut() {
                                obj.entry("working_dir")
                                    .or_insert(serde_json::Value::String(dir.clone()));
                            }
                        }
                    }

                    let start = Utc::now();

                    // Emit tool call started event
                    if let Some(tx) = public_event_tx.clone() {
                        let _ = tx.send(AgentEvent::ToolCallStarted {
                            timestamp: start,
                            call: call.clone(),
                        });
                    }

                    // Normalize command for cache lookup (bash only)
                    let normalized_command = if call.tool_name == "bash" {
                        call.parameters
                            .get("command")
                            .and_then(|v| v.as_str())
                            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                    } else {
                        None
                    };

                    // Check command cache
                    let cached_output = if let Some(ref cmd) = normalized_command {
                        let cache = tool_cache.command_cache.read().await;
                        cache
                            .iter()
                            .rev()
                            .find(|(c, _)| c == cmd)
                            .map(|(_, output)| output.clone())
                    } else {
                        None
                    };

                    // Check read cache for read tool calls
                    let read_cache_key = if call.tool_name == "read" {
                        // Build cache key from all file specs in the files array
                        call.parameters
                            .get("files")
                            .and_then(|v| v.as_array())
                            .map(|files| {
                                files
                                    .iter()
                                    .map(|f| {
                                        let path =
                                            f.get("path").and_then(|v| v.as_str()).unwrap_or("");
                                        let offset =
                                            f.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                                        let limit =
                                            f.get("limit").and_then(|v| v.as_u64()).unwrap_or(0);
                                        let outline = f
                                            .get("outline")
                                            .and_then(|v| v.as_bool())
                                            .unwrap_or(false);
                                        format!("{}:{}:{}:{}", path, offset, limit, outline)
                                    })
                                    .collect::<Vec<_>>()
                                    .join("|")
                            })
                    } else {
                        None
                    };

                    // Generation of the read cache this call started under.
                    let read_started = tool_cache.read_started();
                    let cached_read = if let Some(ref key) = read_cache_key {
                        tool_cache.cached_read(key).await
                    } else {
                        None
                    };

                    // Execute or use cached result. A cached result is still a
                    // tool call: pre_tool hooks get to deny it, and post_tool
                    // hooks observe it.
                    let cancelled =
                        || ToolResult::error("tool call was cancelled by the user".to_string());
                    let mut result: Option<ToolResult> = None;
                    let mut skip_pre_hooks = false;
                    let mut cached_outputs: Vec<(String, bool)> = Vec::new();
                    if let Some(cached) = cached_output {
                        cached_outputs.push((cached, false));
                    } else if let Some(cached) = cached_read {
                        cached_outputs.push((cached, true));
                    }
                    if let Some((cached, is_read)) = cached_outputs.pop() {
                        if tool_ctx.hooks.is_disabled() {
                            // No hooks: replay the cached result exactly as before.
                            result = Some(ToolResult::success(cached));
                        } else {
                            // Permission first, as for a fresh call: a cached call
                            // must not run a hook program when the permission
                            // rules or plan mode would stop it.
                            let permitted = Self::cached_call_permitted(
                                &tool,
                                &call,
                                &tool_ctx.claims,
                                public_event_tx,
                                &tool_ctx.internal_tx,
                                &cancel_token,
                            )
                            .await;
                            match permitted {
                                Err(refusal) => result = Some(refusal),
                                Ok(false) => result = Some(ToolResult::denied()),
                                Ok(true) => {
                                    let pre = tokio::select! {
                                        biased;
                                        _ = cancel_token.cancelled() => None,
                                        pre = tool_ctx.hooks.run_pre_tool(
                                            &call.tool_name,
                                            &call.parameters,
                                            &cancel_token,
                                        ) => Some(pre),
                                    };
                                    match pre {
                                        None => result = Some(cancelled()),
                                        Some(Err(reason)) => {
                                            result = Some(ToolResult::error(reason))
                                        }
                                        Some(Ok(())) => {
                                            // Revalidate a cached read after the
                                            // hook: an edit or a subagent may have
                                            // invalidated it while the hook ran.
                                            let still_cached = if is_read {
                                                match &read_cache_key {
                                                    Some(key) => tool_cache.cached_read(key).await,
                                                    None => None,
                                                }
                                            } else {
                                                Some(cached)
                                            };
                                            if let Some(output) = still_cached {
                                                if cancel_token.is_cancelled() {
                                                    result = Some(cancelled());
                                                } else {
                                                    let cached_result = ToolResult::success(output);
                                                    let cached_text = cached_result.to_string();
                                                    tokio::select! {
                                                        biased;
                                                        _ = cancel_token.cancelled() => {}
                                                        _ = tool_ctx.hooks.run_post_tool(
                                                            &call.tool_name,
                                                            &call.parameters,
                                                            !cached_result.is_success(),
                                                            &cached_text,
                                                            &cancel_token,
                                                        ) => {}
                                                    }
                                                    // The cached result is already complete.
                                                    // Cancelling an observational post_tool
                                                    // hook must not rewrite it as cancelled.
                                                    result = Some(cached_result);
                                                }
                                            } else {
                                                // The entry is gone: fall through
                                                // to a fresh read. The pre_tool
                                                // hooks already allowed this call.
                                                skip_pre_hooks = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let result: ToolResult = if let Some(result) = result {
                        result
                    } else {
                        // execute tool
                        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
                        // Holds the tool's result once the tool itself has
                        // finished, while the observational post_tool hooks
                        // are still running.
                        let completed: Arc<std::sync::Mutex<Option<ToolResult>>> =
                            Arc::new(std::sync::Mutex::new(None));
                        let tool_handle = Self::spawn_tool_exec(
                            tool,
                            call.clone(),
                            cancel_token.clone(),
                            tool_ctx.claims.clone(),
                            public_event_tx.clone(),
                            tool_ctx.internal_tx.subscribe(),
                            tool_ctx.hooks.clone(),
                            tool_cache.clone(),
                            compaction_config.clone(),
                            read_started,
                            skip_pre_hooks,
                            Some(finished_tx),
                            Some(completed.clone()),
                        );

                        // wait for result (or for cancellation)
                        // `finished` is published only after the observational
                        // post_tool hooks ran, so the tool phase does not end
                        // while they are still running. Post-tool hooks are
                        // observational, so cancelling while they run must not
                        // rewrite a completed call as cancelled: the completed
                        // result is kept in `completed`.
                        let exec_result = tokio::select! {
                            biased;
                            finished = finished_rx => {
                                match finished {
                                    Ok(tool_result) => tool_result,
                                    Err(_) => match tool_handle.await {
                                        Ok(tool_result) => tool_result,
                                        Err(join_error) => {
                                            debug!(target: "agent::tool_completed", "tool execution task failed: {}", join_error);
                                            ToolResult::error(format!("tool execution task failed: {}", join_error))
                                        }
                                    },
                                }
                            }
                            _ = cancel_token.cancelled() => {
                                let completed = completed
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                                    .clone();
                                match completed {
                                    Some(tool_result) => {
                                        // The tool finished and post_tool hooks
                                        // are running: they observe the
                                        // cancellation and stop, and the task is
                                        // awaited so none is left detached.
                                        let _ = tool_handle.await;
                                        tool_result
                                    }
                                    None => {
                                        debug!(target: "agent::tool_completed", "cancelled by user");
                                        ToolResult::error(
                                            "tool call was cancelled by the user".to_string(),
                                        )
                                    }
                                }
                            }
                        };

                        exec_result
                    };

                    // Compact and push result to trace
                    let raw_output = result.to_string();
                    let compacted_output = compact_tool_result(
                        &call.tool_name,
                        result.metadata(),
                        &raw_output,
                        compaction_config,
                    );
                    {
                        let mut metadata = tool_cache.tool_call_metadata.write().await;
                        metadata.insert(
                            call.tool_call_id.clone(),
                            crate::agent::agent::ToolCallInfo {
                                tool_name: call.tool_name.clone(),
                                primary_param: crate::agent::output::pretty::PrettyFormatter::extract_primary_param(&call.parameters, &call.tool_name).map(|(_, path)| path),
                            },
                        );
                    }
                    {
                        trace.write().await.push(ChatMessage::Tool {
                            tool_call_id: call.tool_call_id.clone(),
                            content: ChatMessageContent::Text(compacted_output.clone()),
                        });
                    };

                    // Only built-in tools count towards a prewalk handoff: an
                    // MCP tool may happen to share a name with one.
                    if is_builtin {
                        tool_ctx.prewalk_signals.observe(&call.tool_name, &result);
                    }

                    // Emit tool call finish event
                    let tool_was_denied = result.is_denied()
                        || (tool_ctx.stop_on_headless_denial && result.is_headless_denial());
                    info!(target: "agent::tool_completed", call = ?tc_for_error.function.name.clone(), result = ?result);
                    // Capture the resolved name before `call` moves into ToolCallCompleted.
                    let resolved_tool_name = call.tool_name.clone();
                    if let Some(tx) = public_event_tx.clone() {
                        let _ = tx.send(AgentEvent::ToolCallCompleted {
                            duration: Utc::now() - start,
                            call,
                            result,
                            original_bytes: raw_output.len(),
                            compacted_bytes: compacted_output.len(),
                        });
                    }

                    // Emit TodoUpdated after todo_write executes. Use the resolved
                    // tool_name (not the raw LLM function name) so namespaced /
                    // harmony-suffixed aliases still refresh the TUI.
                    if resolved_tool_name == "todo_write" {
                        let todos = todo_storage.get_all().await;
                        if let Some(tx) = public_event_tx.clone() {
                            let _ = tx.send(AgentEvent::TodoUpdated { todos });
                        }
                    }

                    tool_was_denied
                }
            }
        })
    }

    /// Update the caches once a tool call has finished: store successful
    /// bash and read results, and drop cached reads of edited files.
    ///
    /// Called as soon as the tool finishes, before observational post_tool
    /// hooks run, so a slow hook cannot leave stale reads cached.
    async fn update_caches_after_exec(
        tool_cache: &crate::agent::agent::ToolCache,
        call: &ToolCall,
        result: &ToolResult,
        compaction_config: &crate::config::agent::CompactionConfig,
        read_started: u64,
    ) {
        let normalized_command = if call.tool_name == "bash" {
            call.parameters
                .get("command")
                .and_then(|v| v.as_str())
                .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        } else {
            None
        };
        let read_cache_key = if call.tool_name == "read" {
            call.parameters
                .get("files")
                .and_then(|v| v.as_array())
                .map(|files| {
                    files
                        .iter()
                        .map(|f| {
                            let path = f.get("path").and_then(|v| v.as_str()).unwrap_or("");
                            let offset = f.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                            let limit = f.get("limit").and_then(|v| v.as_u64()).unwrap_or(0);
                            let outline =
                                f.get("outline").and_then(|v| v.as_bool()).unwrap_or(false);
                            format!("{}:{}:{}:{}", path, offset, limit, outline)
                        })
                        .collect::<Vec<_>>()
                        .join("|")
                })
        } else {
            None
        };
        // Cache the result if it was a bash command that succeeded:
        // cache hits are replayed as success, so a denied or failed
        // command must never be stored
        if let (Some(ref cmd), true) = (&normalized_command, result.is_success()) {
            let compacted = compact_tool_result(
                &call.tool_name,
                result.metadata(),
                &result.to_string(),
                compaction_config,
            );
            let mut cache = tool_cache.command_cache.write().await;
            cache.push((cmd.clone(), compacted));
            if cache.len() > tool_cache.max_cached_commands {
                cache.remove(0);
            }
        }

        // Cache the result if it was a read command and was successful
        if let Some(ref key) = read_cache_key {
            if result.is_success() {
                let compacted = compact_tool_result(
                    &call.tool_name,
                    result.metadata(),
                    &result.to_string(),
                    compaction_config,
                );
                tool_cache
                    .store_read(key.clone(), compacted, read_started)
                    .await;
            }
        }

        // Invalidate read cache entries for edited files
        if call.tool_name == "edit" || call.tool_name == "write" {
            let edited_paths: Vec<String> = if call.tool_name == "edit" {
                // edit tool uses files: [{path, edits: [...]}]
                call.parameters
                    .get("files")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|f| {
                                f.get("path").and_then(|p| p.as_str()).map(String::from)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                // write tool uses files: [{path, content}]
                call.parameters
                    .get("files")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|f| {
                                f.get("path").and_then(|p| p.as_str()).map(String::from)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            };
            if !edited_paths.is_empty() {
                let mut cache = tool_cache.read_cache.write().await;
                cache.retain(|(key, _)| {
                    !edited_paths
                        .iter()
                        .any(|p| key.starts_with(&format!("{}:", p)) || key == p)
                });
            }
        }
    }

    /// Permission check for a call served from the cache, the same rules as
    /// spawn_tool_exec: read-only tools and sudo are allowed,
    /// non-interactive sessions refuse at once, otherwise the user is asked.
    ///
    /// Returns Ok(true) if allowed, Ok(false) if denied, and Err with
    /// the refusal for a headless session or a failed preview.
    async fn cached_call_permitted(
        tool: &Arc<dyn AnyTool>,
        call: &ToolCall,
        claims: &Arc<RwLock<ClaimManager>>,
        public_event_tx: &Option<broadcast::Sender<AgentEvent>>,
        internal_tx: &broadcast::Sender<InternalAgentEvent>,
        cancel_token: &CancellationToken,
    ) -> Result<bool, ToolResult> {
        let can_run = tool.capabilities().is_empty()
            || tool.capabilities() == [ToolCapability::Read]
            || claims.read().await.is_sudo();
        if can_run {
            return Ok(true);
        }
        if claims.read().await.is_non_interactive() {
            return Err(ToolResult::error(headless_denial(
                &call.tool_name,
                tool.capabilities(),
            )));
        }
        let mut internal_rx = internal_tx.subscribe();
        match Self::request_permission_if_needed(
            call,
            tool,
            public_event_tx,
            &mut internal_rx,
            cancel_token,
        )
        .await
        {
            Ok(false) if cancel_token.is_cancelled() => Err(ToolResult::error(
                "tool call was cancelled by the user".to_string(),
            )),
            other => other,
        }
    }

    /// execute a single tool call
    /// checking for permission, requesting it, executing the tool
    #[allow(clippy::too_many_arguments)]
    fn spawn_tool_exec(
        tool: Arc<dyn AnyTool>,
        call: ToolCall,
        cancel_token: CancellationToken,
        claims: Arc<RwLock<ClaimManager>>,
        public_event_tx: Option<broadcast::Sender<AgentEvent>>,
        mut internal_rx: broadcast::Receiver<InternalAgentEvent>,
        hooks: crate::hooks::HookRunner,
        tool_cache: crate::agent::agent::ToolCache,
        compaction_config: crate::config::agent::CompactionConfig,
        read_started: u64,
        skip_pre_hooks: bool,
        finished: Option<tokio::sync::oneshot::Sender<ToolResult>>,
        completed: Option<Arc<std::sync::Mutex<Option<ToolResult>>>>,
    ) -> JoinHandle<ToolResult> {
        tokio::spawn(async move {
            let mut finished = finished;
            let mut deliver = |result: ToolResult| {
                if let Some(tx) = finished.take() {
                    let _ = tx.send(result.clone());
                }
                result
            };
            // Read-only tools are always allowed without permission
            // Sudo mode allows all tools without asking
            // Plan mode is read-only: write-capable tools fall through to the
            // permission prompt instead of being auto-allowed
            let can_run = tool.capabilities().is_empty()
                || tool.capabilities() == [ToolCapability::Read]
                || claims.read().await.is_sudo();

            // Non-interactive sessions (headless CLI, HTTP server) have nobody
            // to answer a prompt: deny at once instead of waiting forever
            if !can_run && claims.read().await.is_non_interactive() {
                return deliver(ToolResult::error(headless_denial(
                    &call.tool_name,
                    tool.capabilities(),
                )));
            }

            // request permission if needed (|| is short-circuiting, so won't call if can_run is true)
            let can_run = can_run
                || match Self::request_permission_if_needed(
                    &call,
                    &tool,
                    &public_event_tx,
                    &mut internal_rx,
                    &cancel_token,
                )
                .await
                {
                    Ok(permission_granted) => permission_granted,
                    Err(preview_error) => return deliver(preview_error),
                };

            if !can_run {
                return deliver(ToolResult::denied());
            }

            let cancelled = || ToolResult::error("tool call was cancelled by the user".to_string());
            if cancel_token.is_cancelled() {
                return deliver(cancelled());
            }

            // pre_tool hooks run after the permission checks, so they can
            // only further deny a call, never allow one that was refused.
            // Cancelling the call drops the hook future, which kills the
            // hook's process group.
            if !skip_pre_hooks {
                let pre = tokio::select! {
                    biased;
                    _ = cancel_token.cancelled() => return cancelled(),
                    pre = hooks.run_pre_tool(&call.tool_name, &call.parameters, &cancel_token) => pre,
                };
                if let Err(reason) = pre {
                    return deliver(ToolResult::error(reason));
                }
            }
            // Do not start the tool if the call was cancelled meanwhile.
            if cancel_token.is_cancelled() {
                return deliver(cancelled());
            }

            // Execute tool with cancellation support
            let result = tokio::select! {
                biased;
                _ = cancel_token.cancelled() => cancelled(),
                result = tool.execute_json(call.parameters.clone(), Some(cancel_token.clone())) => result,
            };

            // Keep the finished result where the caller can find it if the
            // call is cancelled during cache maintenance or while the
            // observational post_tool hooks run. It is published to the
            // caller only after those hooks finish.
            if let Some(completed) = &completed {
                *completed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(result.clone());
            }

            // The tool has finished: update the caches now, before the
            // observational post_tool hooks, which may be slow.
            Self::update_caches_after_exec(
                &tool_cache,
                &call,
                &result,
                &compaction_config,
                read_started,
            )
            .await;

            // post_tool hooks only observe the finished call.
            let result_text = result.to_string();
            tokio::select! {
                biased;
                _ = cancel_token.cancelled() => {}
                _ = hooks.run_post_tool(
                    &call.tool_name,
                    &call.parameters,
                    !result.is_success(),
                    &result_text,
                    &cancel_token,
                ) => {}
            }
            deliver(result)
        })
    }

    /// send a permission request (if necessary) and wait for the answer
    /// Returns Ok(true) if permission granted, Ok(false) if denied, Err(ToolResult) if preview failed
    async fn request_permission_if_needed(
        call: &ToolCall,
        tool: &Arc<dyn AnyTool>,
        public_event_tx: &Option<broadcast::Sender<AgentEvent>>,
        internal_rx: &mut broadcast::Receiver<InternalAgentEvent>,
        cancel_token: &CancellationToken,
    ) -> Result<bool, ToolResult> {
        // Session is not interactive so we cannot ask for permission
        let Some(tx) = public_event_tx.as_ref() else {
            return Ok(false);
        };

        // Try to get preview from tool
        let preview = tool.execute_preview_json(call.parameters.clone()).await;

        // If preview returned an error, return that error immediately
        if let Some(error_result) = &preview {
            if let ToolResult::Error { .. } = error_result {
                return Err(error_result.clone());
            }
        }

        // Send permission request
        let req_id = Uuid::new_v4().to_string();
        let _ = tx.send(AgentEvent::PermissionRequired {
            request_id: req_id.clone(),
            request: PermissionRequest {
                tool_name: call.tool_name.clone(),
                operation: "do you want to run this tool?".to_string(),
                call: call.clone(),
                preview,
            },
        });

        // Wait for permission response
        loop {
            tokio::select! {
                recv_result = internal_rx.recv() => {
                    match recv_result {
                        Ok(InternalAgentEvent::PermissionResponseReceived { request_id, response }) if request_id == req_id => {
                            return Ok(matches!(response, PermissionResponse::Allow | PermissionResponse::AllowAlways));
                        }
                        Ok(_) => continue,
                        Err(_) => return Ok(false), // Channel closed
                    }
                }
                _ = cancel_token.cancelled() => {
                    return Ok(false); // Cancelled during permission wait
                }
            }
        }
    }

    // utility method
    fn tool_exist(
        tools: Vec<Arc<dyn AnyTool>>,
        tc: LlmToolCall,
    ) -> Result<(Arc<dyn AnyTool>, ToolCall), ToolResult> {
        from_str(&tc.function.arguments)
            .map_err(|_e| ToolResult::error("failed to parse tool parameters".to_string()))
            .and_then(|mut params| {
                // Unwrap string-encoded JSON parameters (e.g. when the LLM
                // returns tool parameters as a JSON string instead of an object)
                if let serde_json::Value::String(ref s) = params {
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                        params = parsed;
                    }
                }
                let available: Vec<String> = tools.iter().map(|t| t.name()).collect();
                let tool_name = match resolve_tool_name(&tc.function.name, &available) {
                    Some(resolved) => {
                        if resolved != tc.function.name {
                            debug!(target: "agent::tool", requested = %tc.function.name, resolved = %resolved, "resolved tool alias");
                            if resolved == "find" {
                                adapt_find_alias_params(&mut params);
                            }
                        }
                        resolved
                    }
                    None => tc.function.name.clone(),
                };
                let tool_call = ToolCall {
                    tool_call_id: tc.id.clone(),
                    tool_name,
                    parameters: params,
                };

                // Find the tool
                tools
                    .iter()
                    .find(|t| t.name() == tool_call.tool_name)
                    .cloned()
                    .ok_or_else(|| {
                        ToolResult::error(format!(
                            "tool not found: '{}'. Available tools: {}",
                            tool_call.tool_name,
                            available.join(", ")
                        ))
                    })
                    .map(|tool| (tool, tool_call))
            })
    }
}

/// Tool result for a call refused in a non-interactive session.
fn headless_denial(tool_name: &str, capabilities: &[ToolCapability]) -> String {
    let needs: Vec<&str> = capabilities
        .iter()
        .filter_map(|c| match c {
            ToolCapability::Read => None,
            ToolCapability::Write => Some("write"),
            ToolCapability::Network => Some("network"),
        })
        .collect();
    format!(
        "{}; pass --yes to allow): tool '{}' needs {} access, \
         and this non-interactive session only runs read-only tools. \
         Do not retry this tool; tell the user it needs --yes.",
        crate::tools::types::HEADLESS_DENIAL_PREFIX,
        tool_name,
        if needs.is_empty() {
            "elevated".to_string()
        } else {
            needs.join(" and ")
        }
    )
}

/// Map a tool name emitted by the LLM onto an available tool.
///
/// Exact names always win. Otherwise this tolerates artifacts that some models
/// (notably gpt-oss, trained on the harmony format with built-in `browser.search`
/// style tools) emit: a namespace prefix (`functions.find`), trailing harmony
/// control tokens (`find<|channel|>commentary`), and the generic `search`/`grep`
/// names for the `find` tool.
fn resolve_tool_name(requested: &str, available: &[String]) -> Option<String> {
    let has = |name: &str| available.iter().any(|a| a == name);

    if has(requested) {
        return Some(requested.to_string());
    }

    let mut name = requested.trim();
    if let Some(idx) = name.find("<|") {
        name = &name[..idx];
    }
    let base = name.rsplit('.').next().unwrap_or(name).trim();
    if !base.is_empty() && has(base) {
        return Some(base.to_string());
    }

    match base {
        "search" | "grep" if has("find") => Some("find".to_string()),
        _ => None,
    }
}

/// When a `search`/`grep` call is redirected to `find`, accept `query` as the
/// search pattern if `pattern` is missing.
fn adapt_find_alias_params(params: &mut serde_json::Value) {
    if let Some(obj) = params.as_object_mut() {
        if !obj.contains_key("pattern") {
            if let Some(query) = obj.remove("query") {
                obj.insert("pattern".to_string(), query);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{create_tool, FsOperationLog, TodoStorage};

    fn make_tool(name: &str) -> Arc<dyn AnyTool> {
        let fs_log = Arc::new(FsOperationLog::new());
        let todo_storage = Arc::new(TodoStorage::new());
        Arc::from(
            create_tool(
                name,
                fs_log,
                todo_storage,
                &[],
                &crate::tools::BashToolConfig::default(),
            )
            .unwrap_or_else(|| panic!("create_tool returned None for '{}'", name)),
        )
    }

    fn make_call(tool_name: &str, parameters: serde_json::Value) -> ToolCall {
        ToolCall {
            tool_call_id: Uuid::new_v4().to_string(),
            tool_name: tool_name.to_string(),
            parameters,
        }
    }

    async fn exec_non_interactive(
        tool: Arc<dyn AnyTool>,
        call: ToolCall,
        claims: ClaimManager,
    ) -> ToolResult {
        let (_internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            tool,
            call,
            CancellationToken::new(),
            Arc::new(RwLock::new(claims)),
            None,
            internal_rx,
            crate::hooks::HookRunner::disabled(),
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );
        handle.await.expect("tool execution task panicked")
    }

    fn plan_mode_claims() -> ClaimManager {
        let mut claims = ClaimManager::new();
        claims.plan_mode();
        claims
    }

    async fn respond_to_permission_request(
        event_rx: &mut broadcast::Receiver<AgentEvent>,
        internal_tx: &broadcast::Sender<InternalAgentEvent>,
        response: PermissionResponse,
    ) {
        let request_id = loop {
            match event_rx.recv().await.expect("event channel closed") {
                AgentEvent::PermissionRequired { request_id, .. } => break request_id,
                _ => continue,
            }
        };
        internal_tx
            .send(InternalAgentEvent::PermissionResponseReceived {
                request_id,
                response,
            })
            .expect("internal channel closed");
    }

    #[cfg(unix)]
    async fn spawn_sleeping_bash(
        dir: &std::path::Path,
        token: CancellationToken,
    ) -> (JoinHandle<ToolResult>, Vec<i32>) {
        // bash -> sleep, and bash -> sh -> sleep; PIDs recorded in files.
        let command = "echo $$ > leader.pid; \
             sh -c 'sleep 60 & echo $! > grandchild.pid; wait' & \
             sleep 60 & echo $! > sibling.pid; \
             wait";
        let mut claims = ClaimManager::new();
        claims.sudo();
        let (_internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            make_tool("bash"),
            make_call(
                "bash",
                serde_json::json!({
                    "command": command,
                    "timeout": 90,
                    "working_dir": dir.to_string_lossy(),
                }),
            ),
            token,
            Arc::new(RwLock::new(claims)),
            None,
            internal_rx,
            crate::hooks::HookRunner::disabled(),
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let pids = loop {
            let pids: Vec<i32> = ["leader.pid", "grandchild.pid", "sibling.pid"]
                .iter()
                .filter_map(|f| std::fs::read_to_string(dir.join(f)).ok())
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            if pids.len() == 3 {
                break pids;
            }
            assert!(std::time::Instant::now() < deadline, "bash never started");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        (handle, pids)
    }

    #[cfg(unix)]
    async fn assert_processes_gone(pids: &[i32]) {
        // Zombie-aware and portable: see `test_proc::process_is_alive`.
        let is_alive = crate::tools::test_proc::process_is_alive;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let alive: Vec<i32> = pids.iter().copied().filter(|p| is_alive(*p)).collect();
            if alive.is_empty() {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "processes survived cancellation: {alive:?}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    /// The outer `select!` in `spawn_tool_exec` can win the race against the
    /// tool's own cancel handling and drop the bash future mid-flight.
    #[cfg(unix)]
    #[tokio::test]
    async fn cancelling_a_bash_call_kills_its_whole_process_group() {
        let dir = tempfile::TempDir::new().unwrap();
        let token = CancellationToken::new();
        let (handle, pids) = spawn_sleeping_bash(dir.path(), token.clone()).await;
        let _cleanup = crate::tools::test_proc::KillRecorded(pids.clone());
        token.cancel();
        let result = handle.await.expect("tool execution task panicked");
        assert!(matches!(result, ToolResult::Error { .. }), "{result:?}");
        assert_processes_gone(&pids).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn aborting_a_bash_call_kills_its_whole_process_group() {
        let dir = tempfile::TempDir::new().unwrap();
        let (handle, pids) = spawn_sleeping_bash(dir.path(), CancellationToken::new()).await;
        let _cleanup = crate::tools::test_proc::KillRecorded(pids.clone());
        handle.abort();
        assert!(handle.await.unwrap_err().is_cancelled());
        assert_processes_gone(&pids).await;
    }

    #[tokio::test]
    async fn plan_mode_denies_write_tool_when_non_interactive() {
        let result = exec_non_interactive(
            make_tool("memory_write"),
            make_call(
                "memory_write",
                serde_json::json!({"path": "topic.md", "content": "x"}),
            ),
            plan_mode_claims(),
        )
        .await;
        assert!(result.is_denied());
    }

    #[tokio::test]
    async fn plan_mode_denies_bash_when_non_interactive() {
        let result = exec_non_interactive(
            make_tool("bash"),
            make_call(
                "bash",
                serde_json::json!({"command": "echo plan-mode-test"}),
            ),
            plan_mode_claims(),
        )
        .await;
        assert!(result.is_denied());
    }

    #[tokio::test]
    async fn plan_mode_prompts_for_bash_and_respects_denial() {
        let (event_tx, mut event_rx) = broadcast::channel(16);
        let (internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            make_tool("bash"),
            make_call(
                "bash",
                serde_json::json!({"command": "echo plan-mode-test"}),
            ),
            CancellationToken::new(),
            Arc::new(RwLock::new(plan_mode_claims())),
            Some(event_tx),
            internal_rx,
            crate::hooks::HookRunner::disabled(),
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );

        respond_to_permission_request(&mut event_rx, &internal_tx, PermissionResponse::Deny).await;

        let result = handle.await.expect("tool execution task panicked");
        assert!(result.is_denied());
    }

    #[tokio::test]
    async fn plan_mode_runs_bash_after_user_approval() {
        let (event_tx, mut event_rx) = broadcast::channel(16);
        let (internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            make_tool("bash"),
            make_call(
                "bash",
                serde_json::json!({"command": "echo plan-mode-test"}),
            ),
            CancellationToken::new(),
            Arc::new(RwLock::new(plan_mode_claims())),
            Some(event_tx),
            internal_rx,
            crate::hooks::HookRunner::disabled(),
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );

        respond_to_permission_request(&mut event_rx, &internal_tx, PermissionResponse::Allow).await;

        let result = handle.await.expect("tool execution task panicked");
        assert!(result.is_success());
        assert!(result.to_string().contains("plan-mode-test"));
    }

    #[tokio::test]
    async fn plan_mode_auto_allows_read_only_tools() {
        let dir = tempfile::tempdir().expect("failed to create tempdir");
        std::fs::File::create(dir.path().join("file.txt")).expect("failed to create file");

        let result = exec_non_interactive(
            make_tool("ls"),
            make_call(
                "ls",
                serde_json::json!({"directory": dir.path().to_string_lossy()}),
            ),
            plan_mode_claims(),
        )
        .await;
        assert!(result.is_success());
        assert!(result.to_string().contains("file.txt"));
    }

    #[tokio::test]
    async fn sudo_bypasses_plan_mode_restriction() {
        let mut claims = plan_mode_claims();
        claims.sudo();

        let result = exec_non_interactive(
            make_tool("bash"),
            make_call(
                "bash",
                serde_json::json!({"command": "echo plan-mode-test"}),
            ),
            claims,
        )
        .await;
        assert!(result.is_success());
    }

    fn headless_claims() -> ClaimManager {
        let mut claims = ClaimManager::new();
        claims.non_interactive();
        claims
    }

    /// Run a tool the way headless / HTTP sessions do: an event channel exists
    /// (stdout printer or SSE stream) but nobody answers permission prompts.
    /// Returns None if the call blocked instead of answering immediately.
    async fn exec_headless(
        tool: Arc<dyn AnyTool>,
        call: ToolCall,
        claims: ClaimManager,
    ) -> (Option<ToolResult>, bool) {
        let (event_tx, mut event_rx) = broadcast::channel(16);
        let (_internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            tool,
            call,
            CancellationToken::new(),
            Arc::new(RwLock::new(claims)),
            Some(event_tx),
            internal_rx,
            crate::hooks::HookRunner::disabled(),
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .ok()
            .map(|r| r.expect("tool execution task panicked"));
        let mut prompted = false;
        while let Ok(event) = event_rx.try_recv() {
            if matches!(event, AgentEvent::PermissionRequired { .. }) {
                prompted = true;
            }
        }
        (result, prompted)
    }

    fn assert_headless_denied(result: Option<ToolResult>, prompted: bool, tool: &str) {
        assert!(
            !prompted,
            "headless must not emit a permission prompt for {tool}"
        );
        let result = result.unwrap_or_else(|| panic!("headless {tool} call blocked"));
        assert!(
            result.is_error(),
            "headless {tool} should be refused: {result:?}"
        );
        let text = result.to_string();
        assert!(
            text.contains("permission denied") && text.contains("--yes"),
            "unclear denial for {tool}: {text}"
        );
    }

    #[tokio::test]
    async fn headless_denies_bash_immediately() {
        let dir = tempfile::tempdir().expect("failed to create tempdir");
        let marker = dir.path().join("ran");
        let (result, prompted) = exec_headless(
            make_tool("bash"),
            make_call(
                "bash",
                serde_json::json!({"command": format!("touch {}", marker.display())}),
            ),
            headless_claims(),
        )
        .await;
        assert_headless_denied(result, prompted, "bash");
        assert!(!marker.exists(), "denied bash call must not run");
    }

    #[tokio::test]
    async fn headless_denies_write_tool_immediately() {
        let dir = tempfile::tempdir().expect("failed to create tempdir");
        let target = dir.path().join("out.txt");
        let (result, prompted) = exec_headless(
            make_tool("write"),
            make_call(
                "write",
                serde_json::json!({"files": [{"path": target.to_string_lossy(), "content": "x"}]}),
            ),
            headless_claims(),
        )
        .await;
        assert_headless_denied(result, prompted, "write");
        assert!(!target.exists(), "denied write call must not write");
    }

    #[tokio::test]
    async fn headless_denies_network_tool_immediately() {
        let (result, prompted) = exec_headless(
            make_tool("fetch"),
            make_call("fetch", serde_json::json!({"url": "http://127.0.0.1:9/"})),
            headless_claims(),
        )
        .await;
        assert_headless_denied(result, prompted, "fetch");
    }

    #[tokio::test]
    async fn headless_allows_read_only_tools() {
        let dir = tempfile::tempdir().expect("failed to create tempdir");
        std::fs::File::create(dir.path().join("file.txt")).expect("failed to create file");
        let (result, prompted) = exec_headless(
            make_tool("ls"),
            make_call(
                "ls",
                serde_json::json!({"directory": dir.path().to_string_lossy()}),
            ),
            headless_claims(),
        )
        .await;
        assert!(!prompted);
        let result = result.expect("headless ls blocked");
        assert!(result.is_success(), "{result:?}");
        assert!(result.to_string().contains("file.txt"));
    }

    #[tokio::test]
    async fn headless_with_yes_runs_bash() {
        let mut claims = headless_claims();
        claims.sudo();
        let (result, prompted) = exec_headless(
            make_tool("bash"),
            make_call("bash", serde_json::json!({"command": "echo headless-yes"})),
            claims,
        )
        .await;
        assert!(!prompted);
        let result = result.expect("headless --yes bash blocked");
        assert!(result.is_success(), "{result:?}");
        assert!(result.to_string().contains("headless-yes"));
    }

    struct IdleBrain;

    #[async_trait::async_trait]
    impl crate::agent::Brain for IdleBrain {
        async fn next_step(
            &mut self,
            _: crate::agent::ThinkerContext,
            _: crate::agent::ToolBudgetRef,
        ) -> Result<crate::agent::ThinkerDecision, crate::agent::AgentError> {
            unreachable!("tool cache tests never think")
        }
    }

    /// Run the same bash command twice through the full tool path
    /// (cache included) and return both results.
    async fn run_bash_twice(command: &str, allow_all: bool) -> (ToolResult, ToolResult) {
        let mut agent = crate::agent::AgentBuilder::with_brain(Box::new(IdleBrain))
            .tools(vec![create_tool(
                "bash",
                Arc::new(FsOperationLog::new()),
                Arc::new(TodoStorage::new()),
                &[],
                &crate::tools::BashToolConfig::default(),
            )
            .expect("bash tool")])
            .headless_permissions(allow_all)
            .hooks(crate::hooks::HookRunner::disabled())
            .build();
        let mut events = agent.watch();
        let ctx = agent.tool_ctx.clone();
        let mut results = Vec::new();
        for _ in 0..2 {
            AgentCore::spawn_tool_static(
                llm_call("bash", serde_json::json!({ "command": command })),
                CancellationToken::new(),
                ctx.clone(),
            )
            .await
            .expect("tool task panicked");
            let result = loop {
                if let AgentEvent::ToolCallCompleted { result, .. } =
                    events.recv().await.expect("event channel closed")
                {
                    break result;
                }
            };
            results.push(result);
        }
        let second = results.pop().unwrap();
        (results.pop().unwrap(), second)
    }

    #[tokio::test]
    async fn denied_bash_is_not_replayed_as_success() {
        let (first, second) = run_bash_twice("echo cache-denied", false).await;
        assert!(first.is_error(), "{first:?}");
        assert!(
            second.is_error(),
            "denied bash was replayed from cache as success: {second:?}"
        );
    }

    #[tokio::test]
    async fn failed_bash_is_not_replayed_as_success() {
        let dir = tempfile::tempdir().expect("failed to create tempdir");
        let marker = dir.path().join("runs");
        let command = format!("echo x >> {} && exit 3", marker.display());
        let (first, second) = run_bash_twice(&command, true).await;
        assert!(first.is_error(), "{first:?}");
        assert!(
            second.is_error(),
            "failed bash was replayed from cache as success: {second:?}"
        );
        let runs = std::fs::read_to_string(&marker).unwrap_or_default();
        assert_eq!(runs.lines().count(), 2, "failed bash should run again");
    }

    #[tokio::test]
    async fn successful_bash_is_still_cached() {
        let dir = tempfile::tempdir().expect("failed to create tempdir");
        let marker = dir.path().join("runs");
        let command = format!("echo x >> {}", marker.display());
        let (first, second) = run_bash_twice(&command, true).await;
        assert!(first.is_success(), "{first:?}");
        assert!(second.is_success(), "{second:?}");
        let runs = std::fs::read_to_string(&marker).unwrap();
        assert_eq!(
            runs.lines().count(),
            1,
            "successful bash should come from cache"
        );
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn llm_call(name: &str, args: serde_json::Value) -> LlmToolCall {
        serde_json::from_value(serde_json::json!({
            "id": "call_1",
            "type": "function",
            "function": { "name": name, "arguments": args.to_string() }
        }))
        .expect("valid tool call")
    }

    #[test]
    fn resolve_tool_name_exact_match_wins() {
        let available = names(&["find", "search", "read"]);
        assert_eq!(
            resolve_tool_name("search", &available).as_deref(),
            Some("search")
        );
        assert_eq!(
            resolve_tool_name("find", &available).as_deref(),
            Some("find")
        );
    }

    #[test]
    fn resolve_tool_name_handles_gpt_oss_artifacts() {
        let available = names(&["find", "read", "ls"]);
        assert_eq!(
            resolve_tool_name("search", &available).as_deref(),
            Some("find")
        );
        assert_eq!(
            resolve_tool_name("grep", &available).as_deref(),
            Some("find")
        );
        assert_eq!(
            resolve_tool_name("functions.read", &available).as_deref(),
            Some("read")
        );
        assert_eq!(
            resolve_tool_name("repo_browser.search", &available).as_deref(),
            Some("find")
        );
        assert_eq!(
            resolve_tool_name("ls<|channel|>commentary", &available).as_deref(),
            Some("ls")
        );
    }

    #[test]
    fn resolve_tool_name_unknown_stays_unknown() {
        assert_eq!(resolve_tool_name("search", &names(&["read", "ls"])), None);
        assert_eq!(
            resolve_tool_name("browser.open", &names(&["find", "read"])),
            None
        );
        assert_eq!(resolve_tool_name("", &names(&["find"])), None);
    }

    #[test]
    fn tool_exist_redirects_search_to_find() {
        let tools = vec![make_tool("find"), make_tool("read")];
        let (tool, call) = AgentCore::tool_exist(
            tools,
            llm_call("search", serde_json::json!({"query": "fn main"})),
        )
        .unwrap_or_else(|_| panic!("search should resolve to find"));
        assert_eq!(tool.name(), "find");
        assert_eq!(call.tool_name, "find");
        assert_eq!(call.parameters["pattern"], "fn main");
        assert!(call.parameters.get("query").is_none());
    }

    #[test]
    fn tool_exist_keeps_explicit_pattern() {
        let tools = vec![make_tool("find")];
        let (_, call) = AgentCore::tool_exist(
            tools,
            llm_call(
                "grep",
                serde_json::json!({"pattern": "foo", "query": "bar"}),
            ),
        )
        .unwrap_or_else(|_| panic!("grep should resolve to find"));
        assert_eq!(call.parameters["pattern"], "foo");
    }

    #[test]
    fn tool_exist_unknown_tool_lists_available_tools() {
        let tools = vec![make_tool("read"), make_tool("ls")];
        let err = match AgentCore::tool_exist(tools, llm_call("search", serde_json::json!({}))) {
            Ok(_) => panic!("search must not resolve without find"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("tool not found: 'search'"), "{}", err);
        assert!(err.contains("read") && err.contains("ls"), "{}", err);
    }

    // ---- a read in flight while the read cache is invalidated ----

    #[derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
    struct GatedReadParams {
        #[allow(dead_code)]
        files: Vec<serde_json::Value>,
    }

    /// A `read` that returns only once its gate opens.
    struct GatedRead {
        started: Arc<tokio::sync::Notify>,
        gate: Arc<tokio::sync::Notify>,
    }

    #[crate::tools::tool(name = "read", description = "A read that waits for a gate")]
    impl GatedRead {
        async fn execute(&self, _params: GatedReadParams) -> ToolResult {
            self.started.notify_one();
            self.gate.notified().await;
            ToolResult::success("the file as it was before the edit".to_string())
        }
    }

    /// Start a parent `read` that stays in flight; the caller then
    /// invalidates the cache, opens the gate and looks at what was stored.
    async fn gated_read_in_flight() -> (
        crate::agent::agent::ToolCache,
        Arc<tokio::sync::Notify>,
        tokio::task::JoinHandle<bool>,
    ) {
        let started = Arc::new(tokio::sync::Notify::new());
        let gate = Arc::new(tokio::sync::Notify::new());
        let script = crate::agent::scripted_llm::Script::new(vec![]);
        let agent = crate::agent::AgentBuilder::with_brain(Box::new(
            crate::runners::coder::CoderBrain::new(script.client("parent"), "m".to_string()),
        ))
        .tools(vec![Box::new(GatedRead {
            started: started.clone(),
            gate: gate.clone(),
        })])
        .permissions(ClaimManager::with_sudo())
        .hooks(crate::hooks::HookRunner::disabled())
        .build();
        let cache = agent.tool_ctx.tool_cache.clone();
        let handle = AgentCore::spawn_tool_static(
            llm_call(
                "read",
                serde_json::json!({"files": [{"path": "/some/file"}]}),
            ),
            CancellationToken::new(),
            agent.tool_ctx.clone(),
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
            .await
            .expect("the read did not start");
        (cache, gate, handle)
    }

    async fn finish_the_read(
        gate: Arc<tokio::sync::Notify>,
        handle: tokio::task::JoinHandle<bool>,
    ) {
        gate.notify_one();
        tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("the read did not finish")
            .unwrap();
    }

    #[tokio::test]
    async fn a_finished_read_is_cached() {
        // The control: with no invalidation the result is stored, so the
        // tests below can tell a store from none.
        let (cache, gate, handle) = gated_read_in_flight().await;
        finish_the_read(gate, handle).await;
        assert_eq!(cache.read_cache.read().await.len(), 1);
    }

    #[tokio::test]
    async fn a_read_in_flight_does_not_store_after_an_awaited_invalidation() {
        let (cache, gate, handle) = gated_read_in_flight().await;
        cache.invalidate_reads().await;
        finish_the_read(gate, handle).await;
        assert!(
            cache.read_cache.read().await.is_empty(),
            "a read that started before the invalidation was cached"
        );
    }

    #[tokio::test]
    async fn a_read_in_flight_does_not_store_after_a_drop_path_invalidation() {
        let (cache, gate, handle) = gated_read_in_flight().await;
        cache.invalidate_reads_now();
        finish_the_read(gate, handle).await;
        assert!(
            cache.read_cache.read().await.is_empty(),
            "a read that started before the invalidation was cached"
        );
    }

    // ---- the cache's own rules ----

    fn fresh_cache() -> crate::agent::agent::ToolCache {
        crate::agent::agent::ToolCache::new(&Default::default())
    }

    async fn cache_with_one_entry() -> crate::agent::agent::ToolCache {
        let cache = fresh_cache();
        cache
            .store_read("k".to_string(), "old".to_string(), cache.read_started())
            .await;
        assert_eq!(cache.cached_read("k").await.as_deref(), Some("old"));
        cache
    }

    #[tokio::test]
    async fn a_hit_is_not_served_while_a_clear_is_pending() {
        // An invalidation has moved the generation but its clear has not
        // happened (it waits for the lock): the entry is still there, and
        // must not be returned.
        let cache = cache_with_one_entry().await;
        cache
            .read_generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(cache.read_cache.read().await.len(), 1);
        assert_eq!(cache.cached_read("k").await, None);
    }

    #[tokio::test]
    async fn an_invalidation_waiting_for_the_lock_already_hides_hits() {
        let cache = cache_with_one_entry().await;
        // A reader holds the lock, so the clear has to wait.
        let held = cache.read_cache.read().await;
        let waiting = {
            let cache = cache.clone();
            tokio::spawn(async move { cache.invalidate_reads().await })
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while cache.read_started() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the invalidation did not start");
        assert!(!waiting.is_finished());
        assert_eq!(held.len(), 1);
        // While it waits the entry is still there but is not served, and
        // asking does not wait behind the writer.
        let hit = tokio::time::timeout(std::time::Duration::from_secs(1), cache.cached_read("k"))
            .await
            .expect("a lookup waited behind the invalidation");
        assert_eq!(hit, None);
        drop(held);
        waiting.await.unwrap();
        assert_eq!(cache.cached_read("k").await, None);
    }

    #[tokio::test]
    async fn a_clear_that_could_not_be_scheduled_is_done_by_the_next_store() {
        let cache = cache_with_one_entry().await;
        // A reader holds the lock and the invalidation comes from a thread
        // with no runtime (a drop there): it cannot clear and cannot
        // schedule a clear, but it must move the generation.
        let held = cache.read_cache.clone().read_owned().await;
        let from_a_thread = cache.clone();
        std::thread::spawn(move || from_a_thread.invalidate_reads_now())
            .join()
            .unwrap();
        drop(held);
        assert_eq!(cache.read_started(), 1);
        assert_eq!(cache.read_cache.read().await.len(), 1, "nothing cleared it");
        assert_eq!(cache.cached_read("k").await, None);
        cache
            .store_read("k2".to_string(), "new".to_string(), cache.read_started())
            .await;
        // The old entry is gone, the new one is served.
        assert_eq!(cache.cached_read("k").await, None);
        assert_eq!(cache.cached_read("k2").await.as_deref(), Some("new"));
        // A read that started before still cannot store.
        cache
            .store_read("k3".to_string(), "late".to_string(), 0)
            .await;
        assert_eq!(cache.cached_read("k3").await, None);
    }

    #[tokio::test]
    async fn nothing_is_served_or_stored_while_reads_are_suspended() {
        let cache = cache_with_one_entry().await;
        cache.suspend_reads();
        assert_eq!(cache.cached_read("k").await, None);
        cache
            .store_read("k2".to_string(), "mid".to_string(), cache.read_started())
            .await;
        // Looked at before the cache is cleared again by resuming.
        assert!(cache.read_cache.read().await.is_empty());
        cache.resume_reads().await;
        assert!(cache.read_cache.read().await.is_empty());
        cache
            .store_read("k3".to_string(), "after".to_string(), cache.read_started())
            .await;
        assert_eq!(cache.cached_read("k3").await.as_deref(), Some("after"));
    }

    // ---- a subagent stops at a headless refusal ----

    /// Whether the batch of one `write` call in a non-interactive session
    /// counts as denied.
    async fn headless_write_counts_as_denied(stop_on_headless_denial: bool) -> bool {
        let dir = tempfile::TempDir::new().unwrap();
        let target = dir.path().join("out.txt");
        let script = crate::agent::scripted_llm::Script::new(vec![]);
        let mut claims = ClaimManager::new();
        claims.non_interactive();
        let mut agent = crate::agent::AgentBuilder::with_brain(Box::new(
            crate::runners::coder::CoderBrain::new(script.client("parent"), "m".to_string()),
        ))
        .tools(vec![crate::tools::create_tool(
            "write",
            Arc::new(FsOperationLog::new()),
            Arc::new(TodoStorage::new()),
            &[],
            &crate::tools::BashToolConfig::default(),
        )
        .unwrap()])
        .permissions(claims)
        .build();
        agent.tool_ctx.stop_on_headless_denial = stop_on_headless_denial;
        let handle = AgentCore::spawn_tool_static(
            llm_call(
                "write",
                serde_json::json!({"files": [{"path": target.to_str().unwrap(), "content": "x"}]}),
            ),
            CancellationToken::new(),
            agent.tool_ctx.clone(),
        );
        let denied = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("the call did not finish")
            .unwrap();
        assert!(!target.exists(), "a headless session must not write");
        denied
    }

    #[tokio::test]
    async fn a_headless_refusal_ends_the_turn_only_for_a_subagent() {
        // The top-level agent keeps going after a refusal (it is an ordinary
        // error it can recover from); a subagent's turn ends.
        assert!(!headless_write_counts_as_denied(false).await);
        assert!(headless_write_counts_as_denied(true).await);
    }

    // ---- hooks around tool calls -------------------------------------------

    #[cfg(unix)]
    fn hooks_from(section: serde_json::Value) -> crate::hooks::HookRunner {
        let config: crate::config::config::ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [],
            "selected_provider": 0,
            "hooks": section,
        }))
        .unwrap();
        crate::hooks::HookRunner::from_config(&config)
    }

    #[cfg(unix)]
    fn hook_script(dir: &std::path::Path, name: &str, body: &str) -> String {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[cfg(unix)]
    async fn exec_with_hooks(
        tool: Arc<dyn AnyTool>,
        call: ToolCall,
        claims: ClaimManager,
        hooks: crate::hooks::HookRunner,
    ) -> ToolResult {
        let (_internal_tx, internal_rx) = broadcast::channel(16);
        AgentCore::spawn_tool_exec(
            tool,
            call,
            CancellationToken::new(),
            Arc::new(RwLock::new(claims)),
            None,
            internal_rx,
            hooks,
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        )
        .await
        .expect("tool execution task panicked")
    }

    #[cfg(unix)]
    fn bash_touch(marker: &std::path::Path) -> ToolCall {
        make_call(
            "bash",
            serde_json::json!({"command": format!("touch '{}'", marker.display())}),
        )
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_tool_hook_denial_stops_the_tool_and_returns_its_reason() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let hook_ran = dir.path().join("hook-ran");
        let hook = hook_script(
            dir.path(),
            "deny.sh",
            &format!(
                "cat > /dev/null; touch '{}'; echo 'bash is blocked today' >&2; exit 1",
                hook_ran.display()
            ),
        );
        let result = exec_with_hooks(
            make_tool("bash"),
            bash_touch(&marker),
            ClaimManager::with_sudo(),
            hooks_from(serde_json::json!({"pre_tool": [{"command": [hook]}]})),
        )
        .await;
        assert!(result.is_error(), "{result:?}");
        let text = result.to_string();
        assert!(text.contains("denied by a pre_tool hook"), "{text}");
        assert!(text.contains("bash is blocked today"), "{text}");
        assert!(hook_ran.exists(), "hook should have run");
        assert!(!marker.exists(), "denied tool must not run");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_tool_hook_allow_lets_the_tool_run() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let hook = hook_script(dir.path(), "allow.sh", "cat > /dev/null; exit 0");
        let result = exec_with_hooks(
            make_tool("bash"),
            bash_touch(&marker),
            ClaimManager::with_sudo(),
            hooks_from(serde_json::json!({"pre_tool": [{"command": [hook]}]})),
        )
        .await;
        assert!(result.is_success(), "{result:?}");
        assert!(marker.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hooks_run_only_after_permission_and_cannot_grant_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let hook_ran = dir.path().join("hook-ran");
        let hook = hook_script(
            dir.path(),
            "allow.sh",
            &format!("cat > /dev/null; touch '{}'; exit 0", hook_ran.display()),
        );
        let hooks = hooks_from(serde_json::json!({
            "pre_tool": [{"command": [hook.clone()]}],
            "post_tool": [{"command": [hook]}],
        }));

        // Headless without --yes: refused before any hook runs.
        let mut claims = ClaimManager::new();
        claims.non_interactive();
        let result = exec_with_hooks(
            make_tool("bash"),
            bash_touch(&marker),
            claims,
            hooks.clone(),
        )
        .await;
        assert!(result.is_error(), "{result:?}");
        assert!(!hook_ran.exists(), "hooks must not run for a refused call");
        assert!(!marker.exists());

        // Plan mode, user denies the prompt: no hook, no tool.
        let agent_hooks = hooks;
        let (event_tx, mut event_rx) = broadcast::channel(16);
        let (internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            make_tool("bash"),
            bash_touch(&marker),
            CancellationToken::new(),
            Arc::new(RwLock::new(plan_mode_claims())),
            Some(event_tx),
            internal_rx,
            agent_hooks,
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );
        respond_to_permission_request(&mut event_rx, &internal_tx, PermissionResponse::Deny).await;
        let result = handle.await.expect("tool execution task panicked");
        assert!(result.is_denied(), "{result:?}");
        assert!(!hook_ran.exists(), "hooks must not run for a denied call");
        assert!(!marker.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn post_tool_hook_observes_the_result_without_changing_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let out = dir.path().join("post.json");
        let hook = hook_script(
            dir.path(),
            "post.sh",
            &format!("cat > '{}'; exit 9", out.display()),
        );
        let result = exec_with_hooks(
            make_tool("bash"),
            bash_touch(&marker),
            ClaimManager::with_sudo(),
            hooks_from(serde_json::json!({"post_tool": [{"command": [hook]}]})),
        )
        .await;
        assert!(result.is_success(), "{result:?}");
        assert!(marker.exists());
        let event: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(event["event"], "post_tool");
        assert_eq!(event["tool"], "bash");
        assert_eq!(event["is_error"], false);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_denied_pre_tool_hook_skips_post_tool_hooks() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let post_ran = dir.path().join("post-ran");
        let deny = hook_script(dir.path(), "deny.sh", "cat > /dev/null; exit 1");
        let post = hook_script(
            dir.path(),
            "post.sh",
            &format!("cat > /dev/null; touch '{}'", post_ran.display()),
        );
        let result = exec_with_hooks(
            make_tool("bash"),
            bash_touch(&marker),
            ClaimManager::with_sudo(),
            hooks_from(serde_json::json!({
                "pre_tool": [{"command": [deny]}],
                "post_tool": [{"command": [post]}],
            })),
        )
        .await;
        assert!(result.is_error(), "{result:?}");
        assert!(!marker.exists());
        assert!(
            !post_ran.exists(),
            "post_tool must not run for a call that never ran"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancelling_during_a_slow_pre_tool_hook_aborts_it_and_skips_the_tool() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let pidfile = dir.path().join("hook.pid");
        let hook = hook_script(
            dir.path(),
            "slow.sh",
            &format!("echo $$ > '{}'; sleep 60", pidfile.display()),
        );
        let cancel = CancellationToken::new();
        let (_internal_tx, internal_rx) = broadcast::channel(16);
        let handle = AgentCore::spawn_tool_exec(
            make_tool("bash"),
            bash_touch(&marker),
            cancel.clone(),
            Arc::new(RwLock::new(ClaimManager::with_sudo())),
            None,
            internal_rx,
            hooks_from(serde_json::json!({"pre_tool": [{"command": [hook], "timeout_ms": 30000}]})),
            crate::agent::agent::ToolCache::new(&crate::config::agent::CompactionConfig::default()),
            crate::config::agent::CompactionConfig::default(),
            0,
            false,
            None,
            None,
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let pid = loop {
            if let Ok(text) = std::fs::read_to_string(&pidfile) {
                if let Ok(pid) = text.trim().parse::<i32>() {
                    break pid;
                }
            }
            assert!(std::time::Instant::now() < deadline, "hook never started");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        let _cleanup = crate::tools::test_proc::KillRecorded(vec![pid]);
        let started = std::time::Instant::now();
        cancel.cancel();
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("cancelled hook did not stop promptly")
            .expect("tool execution task panicked");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "cancellation was not prompt"
        );
        assert!(result.is_error(), "{result:?}");
        assert!(
            result.to_string().contains("cancelled"),
            "{}",
            result.to_string()
        );
        assert!(!marker.exists(), "tool ran after cancellation");
        let gone_by = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while crate::tools::test_proc::process_is_alive(pid) {
            assert!(
                std::time::Instant::now() < gone_by,
                "hook process {pid} survived cancellation"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancelling_a_cached_call_during_its_pre_tool_hook_does_not_report_success() {
        let dir = tempfile::TempDir::new().unwrap();
        let pidfile = dir.path().join("hook.pid");
        let started_flag = dir.path().join("hook-started");
        let hook = hook_script(
            dir.path(),
            "slow.sh",
            &format!(
                "touch '{}'; echo $$ > '{}'; sleep 60",
                started_flag.display(),
                pidfile.display()
            ),
        );
        let mut agent = crate::agent::AgentBuilder::with_brain(Box::new(IdleBrain))
            .tools(vec![create_tool(
                "bash",
                Arc::new(FsOperationLog::new()),
                Arc::new(TodoStorage::new()),
                &[],
                &crate::tools::BashToolConfig::default(),
            )
            .expect("bash tool")])
            .headless_permissions(true)
            .hooks(hooks_from(serde_json::json!({
                "pre_tool": [{"command": [hook], "timeout_ms": 30000}]
            })))
            .build();
        let mut events = agent.watch();
        let ctx = agent.tool_ctx.clone();
        let command = "echo cached-cancel";

        // First call populates the cache. The slow hook would block it, so
        // seed the cache directly instead.
        ctx.tool_cache
            .command_cache
            .write()
            .await
            .push((command.to_string(), "cached-cancel\n".to_string()));

        let cancel = CancellationToken::new();
        let handle = AgentCore::spawn_tool_static(
            llm_call("bash", serde_json::json!({ "command": command })),
            cancel.clone(),
            ctx.clone(),
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let pid: i32 = loop {
            if let Ok(text) = std::fs::read_to_string(&pidfile) {
                if let Ok(pid) = text.trim().parse::<i32>() {
                    break pid;
                }
            }
            assert!(std::time::Instant::now() < deadline, "hook never started");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        let _ = &started_flag;
        let _cleanup = crate::tools::test_proc::KillRecorded(vec![pid]);
        cancel.cancel();
        let _ = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("cached call did not finish after cancellation");
        let result = loop {
            match tokio::time::timeout(std::time::Duration::from_secs(5), events.recv()).await {
                Ok(Ok(AgentEvent::ToolCallCompleted { result, .. })) => break result,
                Ok(Ok(_)) => continue,
                other => panic!("no completion event: {other:?}"),
            }
        };
        assert!(
            result.is_error(),
            "cached call reported success after cancellation: {result:?}"
        );
        assert!(
            result.to_string().contains("cancelled"),
            "{}",
            result.to_string()
        );
    }

    /// Build an agent whose bash tool runs under the given hooks.
    #[cfg(unix)]
    fn agent_with_hooks(hooks: crate::hooks::HookRunner) -> crate::agent::AgentCore {
        crate::agent::AgentBuilder::with_brain(Box::new(IdleBrain))
            .tools(vec![create_tool(
                "bash",
                Arc::new(FsOperationLog::new()),
                Arc::new(TodoStorage::new()),
                &[],
                &crate::tools::BashToolConfig::default(),
            )
            .expect("bash tool")])
            .headless_permissions(true)
            .hooks(hooks)
            .build()
    }

    #[cfg(unix)]
    async fn wait_for_pid(pidfile: &std::path::Path) -> i32 {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if let Ok(text) = std::fs::read_to_string(pidfile) {
                if let Ok(pid) = text.trim().parse::<i32>() {
                    return pid;
                }
            }
            assert!(std::time::Instant::now() < deadline, "hook never started");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tool_phase_waits_for_slow_post_tool_hooks() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let started = dir.path().join("post-started");
        let done = dir.path().join("post-done");
        let hook = hook_script(
            dir.path(),
            "slow-post.sh",
            &format!(
                "cat > /dev/null; touch '{}'; sleep 1; touch '{}'",
                started.display(),
                done.display()
            ),
        );
        let mut agent = agent_with_hooks(hooks_from(serde_json::json!({
            "post_tool": [{"command": [hook], "timeout_ms": 30000}]
        })));
        let mut events = agent.watch();
        let handle = AgentCore::spawn_tool_static(
            llm_call(
                "bash",
                serde_json::json!({"command": format!("touch '{}'", marker.display())}),
            ),
            CancellationToken::new(),
            agent.tool_ctx.clone(),
        );
        tokio::time::timeout(std::time::Duration::from_secs(20), handle)
            .await
            .expect("tool phase did not finish")
            .expect("tool phase panicked");
        assert!(marker.exists(), "tool did not run");
        assert!(started.exists(), "post_tool hook did not start");
        assert!(
            done.exists(),
            "tool phase returned before the slow post_tool hook finished"
        );
        let result = loop {
            match tokio::time::timeout(std::time::Duration::from_secs(5), events.recv()).await {
                Ok(Ok(AgentEvent::ToolCallCompleted { result, .. })) => break result,
                Ok(Ok(_)) => continue,
                other => panic!("no completion event: {other:?}"),
            }
        };
        assert!(result.is_success(), "{result:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancelling_during_post_tool_hooks_keeps_the_completed_result() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("tool-ran");
        let pidfile = dir.path().join("post.pid");
        let hook = hook_script(
            dir.path(),
            "slow-post.sh",
            &format!(
                "cat > /dev/null; echo $$ > '{}'; sleep 60",
                pidfile.display()
            ),
        );
        let mut agent = agent_with_hooks(hooks_from(serde_json::json!({
            "post_tool": [{"command": [hook], "timeout_ms": 60000}]
        })));
        let mut events = agent.watch();
        let cancel = CancellationToken::new();
        let handle = AgentCore::spawn_tool_static(
            llm_call(
                "bash",
                serde_json::json!({"command": format!("touch '{}'; echo tool-output-ok", marker.display())}),
            ),
            cancel.clone(),
            agent.tool_ctx.clone(),
        );
        let pid = wait_for_pid(&pidfile).await;
        let _cleanup = crate::tools::test_proc::KillRecorded(vec![pid]);
        assert!(
            marker.exists(),
            "tool did not run before its post_tool hook"
        );
        cancel.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("tool phase did not finish after cancellation")
            .expect("tool phase panicked");
        let result = loop {
            match tokio::time::timeout(std::time::Duration::from_secs(5), events.recv()).await {
                Ok(Ok(AgentEvent::ToolCallCompleted { result, .. })) => break result,
                Ok(Ok(_)) => continue,
                other => panic!("no completion event: {other:?}"),
            }
        };
        assert!(
            result.is_success(),
            "cancelling during post_tool hooks rewrote the completed result: {result:?}"
        );
        assert!(result.to_string().contains("tool-output-ok"), "{result:?}");
        let gone_by = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while crate::tools::test_proc::process_is_alive(pid) {
            assert!(
                std::time::Instant::now() < gone_by,
                "post_tool hook process {pid} survived cancellation"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
}
