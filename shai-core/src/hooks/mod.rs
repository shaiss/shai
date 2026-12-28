// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Shell hooks around tool calls (see [`crate::config::hooks`]).
//!
//! A hook is a program named by the user's own auth config. It is run
//! directly, never through a shell, and gets one JSON event on stdin:
//!
//! ```json
//! {"event":"pre_tool","tool":"bash","arguments":{"command":"ls"}}
//! ```
//!
//! `post_tool` events also carry `is_error` and a bounded, sanitized
//! `output_preview`. Tool arguments are never put in argv or the environment.
//!
//! A `pre_tool` hook allows the call by exiting 0 and denies it with any
//! other exit code. A hook that cannot start, times out, or is killed by a
//! signal is a failure, handled by its `on_error` policy. `post_tool` hooks
//! only observe: their outcome is logged and never changes the tool result.

use crate::config::config::ShaiConfig;
use crate::config::hooks::{hooks_from_section, Hook, HookErrorPolicy, HookEvent};
#[cfg(unix)]
use crate::tools::bash::bash::ProcessGroupGuard;
use crate::tools::env_scrub::secret_env_names;
use crate::tools::prompts::commands::sanitize_text;
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

/// Most stdout or stderr kept from one hook.
pub const MAX_HOOK_OUTPUT_BYTES: usize = 4 * 1024;
/// Longest reason from a hook shown in a denial.
const MAX_REASON_CHARS: usize = 500;
/// Longest `output_preview` sent to a `post_tool` hook.
const MAX_PREVIEW_CHARS: usize = 2000;

/// The hooks an agent runs around its tool calls.
#[derive(Debug, Clone, Default)]
pub struct HookRunner {
    inner: Arc<RunnerState>,
}

#[derive(Debug, Default)]
enum RunnerState {
    /// No hooks configured.
    #[default]
    Disabled,
    Active {
        pre_tool: Vec<Hook>,
        post_tool: Vec<Hook>,
    },
    /// The hooks section is present but not valid: every tool call is denied.
    Invalid(String),
}

impl HookRunner {
    /// A runner with no hooks.
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Build a runner from a loaded auth config.
    pub fn from_config(config: &ShaiConfig) -> Self {
        let inner = match hooks_from_section(&config.hooks) {
            Ok((pre_tool, post_tool)) if pre_tool.is_empty() && post_tool.is_empty() => {
                RunnerState::Disabled
            }
            Ok((pre_tool, post_tool)) => RunnerState::Active {
                pre_tool,
                post_tool,
            },
            Err(reason) => RunnerState::Invalid(reason),
        };
        Self {
            inner: Arc::new(inner),
        }
    }

    /// The hooks of the user's own auth config on disk.
    ///
    /// A missing file means no hooks. A file that is there but cannot be
    /// loaded denies tool calls only when it mentions hooks; otherwise no
    /// hooks run.
    pub fn from_user_config() -> Self {
        let (Ok(path), Ok(legacy)) = (ShaiConfig::config_path(), ShaiConfig::legacy_config_path())
        else {
            return Self::disabled();
        };
        if !path.exists() && !legacy.exists() {
            return Self::disabled();
        }
        match ShaiConfig::load_from_paths(&path, &legacy) {
            Ok(config) => Self::from_config(&config),
            // The file cannot be loaded, so no session runs on it as it is.
            // Deny only if it mentions hooks at all; otherwise there is
            // nothing to enforce and behavior stays as before.
            Err(_) => {
                let mentions_hooks = [&path, &legacy].iter().any(|p| {
                    std::fs::read(p)
                        .map(|bytes| String::from_utf8_lossy(&bytes).contains("hooks"))
                        .unwrap_or(false)
                });
                if mentions_hooks {
                    Self {
                        inner: Arc::new(RunnerState::Invalid(
                            "the auth config could not be loaded, so its hooks are unknown"
                                .to_string(),
                        )),
                    }
                } else {
                    tracing::warn!(
                        "the auth config could not be loaded and does not mention hooks; no hooks run"
                    );
                    Self::disabled()
                }
            }
        }
    }

    /// True when no hook is configured and the section is valid.
    pub fn is_disabled(&self) -> bool {
        matches!(*self.inner, RunnerState::Disabled)
    }

    /// Run the matching `pre_tool` hooks in order.
    ///
    /// `Ok(())` lets the call proceed. `Err(reason)` denies it; the reason
    /// is sanitized and safe to show.
    pub async fn run_pre_tool(&self, tool: &str, arguments: &Value) -> Result<(), String> {
        let hooks = match &*self.inner {
            RunnerState::Disabled => return Ok(()),
            RunnerState::Invalid(reason) => {
                return Err(format!(
                    "tool call denied: {} (fix or remove it)",
                    sanitize_text(reason, MAX_REASON_CHARS)
                ));
            }
            RunnerState::Active { pre_tool, .. } => pre_tool,
        };
        if !hooks.iter().any(|hook| hook.matches(tool)) {
            return Ok(());
        }
        let event = json!({
            "event": HookEvent::PreTool.as_str(),
            "tool": tool,
            "arguments": arguments,
        });
        let payload = serde_json::to_vec(&event).unwrap_or_default();
        for hook in hooks.iter().filter(|hook| hook.matches(tool)) {
            match run_hook(hook, &payload).await {
                HookOutcome::Exited { code: 0, .. } => {}
                HookOutcome::Exited {
                    code,
                    stdout,
                    stderr,
                } => {
                    let reason = hook_reason(&stderr, &stdout);
                    tracing::info!(target: "agent::hooks", tool, code, "pre_tool hook denied a tool call");
                    return Err(if reason.is_empty() {
                        format!("tool call denied by a pre_tool hook (exit code {code})")
                    } else {
                        format!("tool call denied by a pre_tool hook (exit code {code}): {reason}")
                    });
                }
                HookOutcome::Failed(failure) => {
                    let failure = sanitize_text(&failure, MAX_REASON_CHARS);
                    match hook.on_error {
                        HookErrorPolicy::FailClosed => {
                            tracing::warn!(target: "agent::hooks", tool, "pre_tool hook failed; denying the tool call");
                            return Err(format!(
                                "tool call denied: pre_tool hook failed: {failure}"
                            ));
                        }
                        HookErrorPolicy::FailOpen => {
                            tracing::warn!(target: "agent::hooks", tool, failure, "pre_tool hook failed; fail_open lets the tool call proceed");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Run the matching `post_tool` hooks in order. Never fails the call.
    pub async fn run_post_tool(&self, tool: &str, arguments: &Value, is_error: bool, output: &str) {
        let hooks = match &*self.inner {
            RunnerState::Active { post_tool, .. } => post_tool,
            RunnerState::Disabled | RunnerState::Invalid(_) => return,
        };
        if !hooks.iter().any(|hook| hook.matches(tool)) {
            return;
        }
        let event = json!({
            "event": HookEvent::PostTool.as_str(),
            "tool": tool,
            "arguments": arguments,
            "is_error": is_error,
            "output_preview": sanitize_text(output, MAX_PREVIEW_CHARS),
        });
        let payload = serde_json::to_vec(&event).unwrap_or_default();
        for hook in hooks.iter().filter(|hook| hook.matches(tool)) {
            match run_hook(hook, &payload).await {
                HookOutcome::Exited { code: 0, .. } => {}
                HookOutcome::Exited { code, .. } => {
                    tracing::warn!(target: "agent::hooks", tool, code, "post_tool hook exited non-zero");
                }
                HookOutcome::Failed(failure) => {
                    tracing::warn!(target: "agent::hooks", tool, failure, "post_tool hook failed");
                }
            }
        }
    }
}

/// The reason a denying hook gave: its stderr, or its stdout when stderr is
/// blank. Sanitized and bounded.
fn hook_reason(stderr: &[u8], stdout: &[u8]) -> String {
    let stderr = sanitize_text(&String::from_utf8_lossy(stderr), MAX_REASON_CHARS);
    if !stderr.is_empty() {
        return stderr;
    }
    sanitize_text(&String::from_utf8_lossy(stdout), MAX_REASON_CHARS)
}

enum HookOutcome {
    Exited {
        code: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    /// Could not start, timed out, or ended without an exit code.
    Failed(String),
}

/// Read a pipe to its end, keeping at most [`MAX_HOOK_OUTPUT_BYTES`].
async fn read_capped<R: AsyncRead + Unpin>(reader: Option<R>) -> Vec<u8> {
    let mut kept = Vec::new();
    let Some(mut reader) = reader else {
        return kept;
    };
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let room = MAX_HOOK_OUTPUT_BYTES.saturating_sub(kept.len());
                kept.extend_from_slice(&chunk[..n.min(room)]);
            }
        }
    }
    kept
}

async fn run_hook(hook: &Hook, payload: &[u8]) -> HookOutcome {
    let mut cmd = Command::new(&hook.command[0]);
    cmd.args(&hook.command[1..]);
    // A hook is a program of the user's choosing, but it has no business
    // with provider keys: scrub them as for the bash tool.
    for name in secret_env_names() {
        cmd.env_remove(name);
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Own process group on unix so a timeout reaches everything the hook
    // started. Elsewhere, kill the direct child if the future is dropped.
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(not(unix))]
    cmd.kill_on_drop(true);
    // Windows: start suspended so nothing runs before the Job Object holds it.
    #[cfg(windows)]
    cmd.creation_flags(crate::tools::bash::job::CREATE_SUSPENDED);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => return HookOutcome::Failed(format!("could not start the hook: {err}")),
    };
    // Declared after `child` so it drops first and tears the group down if
    // this future is dropped (for example when the tool call is cancelled).
    #[cfg(unix)]
    let mut group_guard = ProcessGroupGuard::new(child.id());
    #[cfg(windows)]
    let mut job_guard = match crate::tools::bash::job::WindowsJobGuard::attach(&child) {
        Ok(guard) => guard,
        Err(err) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return HookOutcome::Failed(err);
        }
    };
    #[cfg(windows)]
    {
        let resumed = child
            .id()
            .is_some_and(crate::tools::bash::job::resume_suspended_threads);
        if !resumed {
            job_guard.terminate();
            let _ = child.start_kill();
            let _ = child.wait().await;
            return HookOutcome::Failed("could not resume the hook process".to_string());
        }
    }

    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let payload = payload.to_vec();

    let run = async {
        let write_stdin = async {
            if let Some(mut stdin) = stdin.take() {
                // A hook may exit without reading stdin.
                let _ = stdin.write_all(&payload).await;
                let _ = stdin.shutdown().await;
            }
        };
        let (_, stdout, stderr, status) = tokio::join!(
            write_stdin,
            read_capped(stdout),
            read_capped(stderr),
            child.wait()
        );
        (stdout, stderr, status)
    };

    match tokio::time::timeout(Duration::from_millis(hook.timeout_ms), run).await {
        Ok((stdout, stderr, Ok(status))) => {
            // Exited on its own: leave anything it deliberately backgrounded.
            #[cfg(unix)]
            group_guard.disarm();
            #[cfg(windows)]
            job_guard.disarm();
            match status.code() {
                Some(code) => HookOutcome::Exited {
                    code,
                    stdout,
                    stderr,
                },
                None => HookOutcome::Failed("the hook was killed by a signal".to_string()),
            }
        }
        Ok((_, _, Err(err))) => HookOutcome::Failed(format!("could not wait for the hook: {err}")),
        Err(_) => {
            crate::tools::bash::bash::BashTool::kill_process_group(
                &mut child,
                #[cfg(windows)]
                &job_guard,
            )
            .await;
            #[cfg(unix)]
            group_guard.disarm();
            #[cfg(windows)]
            job_guard.disarm();
            HookOutcome::Failed(format!("the hook timed out after {} ms", hook.timeout_ms))
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Build a runner from a JSON `hooks` section.
    fn runner(section: serde_json::Value) -> HookRunner {
        let config: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [],
            "selected_provider": 0,
            "hooks": section,
        }))
        .expect("config parses");
        HookRunner::from_config(&config)
    }

    /// Write an executable shell script and return its path.
    fn script(dir: &Path, name: &str, body: &str) -> String {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn path_str(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn read(path: PathBuf) -> String {
        std::fs::read_to_string(path).unwrap_or_default()
    }

    #[tokio::test]
    async fn no_hooks_is_a_no_op() {
        let runner = HookRunner::disabled();
        assert!(runner.is_disabled());
        assert!(runner.run_pre_tool("bash", &json!({})).await.is_ok());
        runner.run_post_tool("bash", &json!({}), false, "ok").await;
        let empty = runner_from_section_absent();
        assert!(empty.is_disabled());
    }

    fn runner_from_section_absent() -> HookRunner {
        let config: ShaiConfig =
            serde_json::from_str(r#"{"providers":[],"selected_provider":0}"#).unwrap();
        HookRunner::from_config(&config)
    }

    #[tokio::test]
    async fn pre_tool_exit_zero_allows() {
        let dir = tempfile::TempDir::new().unwrap();
        let hook = script(dir.path(), "allow.sh", "cat > /dev/null; exit 0");
        let runner = runner(json!({"pre_tool": [{"command": [hook]}]}));
        assert!(runner
            .run_pre_tool("bash", &json!({"command": "ls"}))
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn pre_tool_non_zero_denies_with_sanitized_reason() {
        let dir = tempfile::TempDir::new().unwrap();
        let hook = script(
            dir.path(),
            "deny.sh",
            "cat > /dev/null; printf 'no\\033[31m writes\\033[0m \\342\\200\\256here\\007\\n' >&2; exit 3",
        );
        let runner = runner(json!({"pre_tool": [{"command": [hook]}]}));
        let reason = runner
            .run_pre_tool("write", &json!({}))
            .await
            .expect_err("denied");
        assert!(reason.contains("exit code 3"), "{reason}");
        assert!(reason.contains("no writes here"), "{reason}");
        assert!(!reason.contains('\u{1b}'), "{reason:?}");
        assert!(!reason.contains('\u{202e}'), "{reason:?}");
        assert!(!reason.contains('\u{7}'), "{reason:?}");
    }

    #[tokio::test]
    async fn tool_filter_is_case_insensitive() {
        let dir = tempfile::TempDir::new().unwrap();
        let marker = dir.path().join("ran");
        let hook = script(
            dir.path(),
            "deny.sh",
            &format!(
                "cat > /dev/null; echo ran >> '{}'; exit 1",
                path_str(&marker)
            ),
        );
        let runner = runner(json!({"pre_tool": [{"command": [hook], "tools": ["BASH"]}]}));
        assert!(runner.run_pre_tool("read", &json!({})).await.is_ok());
        assert!(!marker.exists(), "hook must not run for other tools");
        assert!(runner.run_pre_tool("bash", &json!({})).await.is_err());
        assert!(marker.exists());
    }

    #[tokio::test]
    async fn event_json_goes_to_stdin_without_shell_interpretation() {
        let dir = tempfile::TempDir::new().unwrap();
        let out = dir.path().join("stdin.json");
        let pwned = dir.path().join("pwned");
        let hook = script(
            dir.path(),
            "record.sh",
            &format!("cat > '{}'; exit 0", path_str(&out)),
        );
        let runner = runner(json!({"pre_tool": [{"command": [hook]}]}));
        let evil = format!(
            "echo hi; touch {0}; $(touch {0}) `touch {0}` && touch {0} | touch {0}",
            path_str(&pwned)
        );
        let args = json!({"command": evil, "nested": {"x": ["$(id)", "; rm -rf /"]}});
        assert!(runner.run_pre_tool("bash", &args).await.is_ok());
        let event: Value = serde_json::from_str(&read(out)).expect("stdin is JSON");
        assert_eq!(event["event"], "pre_tool");
        assert_eq!(event["tool"], "bash");
        assert_eq!(event["arguments"], args);
        assert!(!pwned.exists(), "tool arguments must never reach a shell");
    }

    #[tokio::test]
    async fn hook_arguments_are_not_shell_interpreted_either() {
        let dir = tempfile::TempDir::new().unwrap();
        let pwned = dir.path().join("pwned");
        let out = dir.path().join("argv");
        let hook = script(
            dir.path(),
            "argv.sh",
            &format!(
                "cat > /dev/null; printf '%s' \"$1\" > '{}'; exit 0",
                path_str(&out)
            ),
        );
        let arg = format!("$(touch {0}); touch {0}", path_str(&pwned));
        let runner = runner(json!({"pre_tool": [{"command": [hook, arg.clone()]}]}));
        assert!(runner.run_pre_tool("bash", &json!({})).await.is_ok());
        assert_eq!(read(out), arg);
        assert!(!pwned.exists());
    }

    #[tokio::test]
    async fn hook_child_does_not_inherit_secret_env() {
        let _guard = crate::config::test_env::ENV_TEST_LOCK.lock().await;
        let dir = tempfile::TempDir::new().unwrap();
        let out = dir.path().join("env");
        let hook = script(
            dir.path(),
            "env.sh",
            &format!("cat > /dev/null; env > '{}'; exit 0", path_str(&out)),
        );
        let previous = std::env::var_os("SHAI_HOOK_TEST_API_KEY");
        std::env::set_var("SHAI_HOOK_TEST_API_KEY", "hook-secret-value");
        std::env::set_var("SHAI_HOOK_TEST_PLAIN", "plain-value");
        let runner = runner(json!({"pre_tool": [{"command": [hook]}]}));
        let result = runner.run_pre_tool("bash", &json!({})).await;
        match previous {
            Some(value) => std::env::set_var("SHAI_HOOK_TEST_API_KEY", value),
            None => std::env::remove_var("SHAI_HOOK_TEST_API_KEY"),
        }
        std::env::remove_var("SHAI_HOOK_TEST_PLAIN");
        assert!(result.is_ok());
        let env = read(out);
        assert!(env.contains("SHAI_HOOK_TEST_PLAIN=plain-value"), "{env}");
        assert!(!env.contains("SHAI_HOOK_TEST_API_KEY"), "{env}");
        assert!(!env.contains("hook-secret-value"), "{env}");
    }

    async fn wait_for_file(path: &Path) -> i32 {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(Ok(pid)) = std::fs::read_to_string(path).map(|s| s.trim().parse::<i32>()) {
                return pid;
            }
            assert!(std::time::Instant::now() < deadline, "hook never started");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn assert_gone(pid: i32) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while crate::tools::test_proc::process_is_alive(pid) {
            assert!(
                std::time::Instant::now() < deadline,
                "orphan {pid} survived"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn timeout_kills_the_hook_and_its_children_and_fails_closed() {
        let dir = tempfile::TempDir::new().unwrap();
        let pidfile = dir.path().join("child.pid");
        let hook = script(
            dir.path(),
            "hang.sh",
            &format!(
                "cat > /dev/null; sleep 60 & echo $! > '{}'; wait",
                path_str(&pidfile)
            ),
        );
        let runner = runner(json!({"pre_tool": [{"command": [hook], "timeout_ms": 500}]}));
        let started = std::time::Instant::now();
        let reason = runner
            .run_pre_tool("bash", &json!({}))
            .await
            .expect_err("fail_closed denies on timeout");
        assert!(reason.contains("timed out"), "{reason}");
        assert!(started.elapsed() < Duration::from_secs(10));
        let pid = wait_for_file(&pidfile).await;
        let _cleanup = crate::tools::test_proc::KillRecorded(vec![pid]);
        assert_gone(pid).await;
    }

    #[tokio::test]
    async fn timeout_with_fail_open_lets_the_call_proceed() {
        let dir = tempfile::TempDir::new().unwrap();
        let hook = script(dir.path(), "hang.sh", "cat > /dev/null; sleep 60");
        let runner = runner(
            json!({"pre_tool": [{"command": [hook], "timeout_ms": 300, "on_error": "fail_open"}]}),
        );
        assert!(runner.run_pre_tool("bash", &json!({})).await.is_ok());
    }

    #[tokio::test]
    async fn spawn_error_follows_on_error_policy() {
        let missing = "/nonexistent/shai-hook-program";
        let closed = runner(json!({"pre_tool": [{"command": [missing]}]}));
        let reason = closed.run_pre_tool("bash", &json!({})).await.unwrap_err();
        assert!(reason.contains("could not start"), "{reason}");
        let open = runner(json!({"pre_tool": [{"command": [missing], "on_error": "fail_open"}]}));
        assert!(open.run_pre_tool("bash", &json!({})).await.is_ok());
    }

    #[tokio::test]
    async fn pre_tool_hooks_run_in_order_and_stop_at_the_first_denial() {
        let dir = tempfile::TempDir::new().unwrap();
        let log = dir.path().join("order");
        let first = script(
            dir.path(),
            "first.sh",
            &format!(
                "cat > /dev/null; echo first >> '{}'; exit 0",
                path_str(&log)
            ),
        );
        let second = script(
            dir.path(),
            "second.sh",
            &format!(
                "cat > /dev/null; echo second >> '{}'; exit 2",
                path_str(&log)
            ),
        );
        let third = script(
            dir.path(),
            "third.sh",
            &format!(
                "cat > /dev/null; echo third >> '{}'; exit 0",
                path_str(&log)
            ),
        );
        let runner = runner(json!({"pre_tool": [
            {"command": [first]}, {"command": [second]}, {"command": [third]}
        ]}));
        assert!(runner.run_pre_tool("bash", &json!({})).await.is_err());
        assert_eq!(read(log), "first\nsecond\n");
    }

    #[tokio::test]
    async fn post_tool_receives_result_and_non_zero_exit_is_ignored() {
        let dir = tempfile::TempDir::new().unwrap();
        let out = dir.path().join("stdin.json");
        let hook = script(
            dir.path(),
            "post.sh",
            &format!("cat > '{}'; exit 7", path_str(&out)),
        );
        let runner = runner(json!({"post_tool": [{"command": [hook]}]}));
        runner
            .run_post_tool(
                "bash",
                &json!({"command": "false"}),
                true,
                "boom \u{1b}[31m",
            )
            .await;
        let event: Value = serde_json::from_str(&read(out)).expect("stdin is JSON");
        assert_eq!(event["event"], "post_tool");
        assert_eq!(event["tool"], "bash");
        assert_eq!(event["arguments"], json!({"command": "false"}));
        assert_eq!(event["is_error"], true);
        assert_eq!(event["output_preview"], "boom");
    }

    #[tokio::test]
    async fn captured_output_is_capped() {
        let dir = tempfile::TempDir::new().unwrap();
        let hook = script(
            dir.path(),
            "flood.sh",
            "cat > /dev/null; i=0; while [ $i -lt 2000 ]; do echo 0123456789012345678901234567890123456789; i=$((i+1)); done; exit 1",
        );
        let runner = runner(json!({"pre_tool": [{"command": [hook]}]}));
        let reason = runner.run_pre_tool("bash", &json!({})).await.unwrap_err();
        assert!(
            reason.chars().count() < MAX_REASON_CHARS + 100,
            "{}",
            reason.len()
        );
    }

    #[test]
    fn invalid_section_denies_every_tool_call() {
        let runner = runner(json!({"pre_tool": [{"command": []}]}));
        assert!(!runner.is_disabled());
        let rt = tokio::runtime::Runtime::new().unwrap();
        let reason = rt
            .block_on(runner.run_pre_tool("read", &json!({})))
            .unwrap_err();
        assert!(reason.contains("must not be empty"), "{reason}");
    }
}
