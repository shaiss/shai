use crate::config::agent::VerificationConfig;
#[cfg(unix)]
use crate::tools::bash::bash::ProcessGroupGuard;
#[cfg(not(windows))]
use crate::tools::bash::BashTool;
use crate::tools::env_scrub::secret_env_names;
use std::path::Path;
use std::process::Output;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;
use tracing::warn;

/// Placeholder in configured commands, replaced with each edited file.
const FILES_PLACEHOLDER: &str = "{files}";

/// Cap on per-file verification runs for a single language.
const MAX_FILES_PER_LANGUAGE: usize = 10;

/// Maps file extensions to language identifiers used in `VerificationConfig.commands`.
fn language_for_extension(ext: &str) -> Option<&'static str> {
    match ext {
        "rs" => Some("rust"),
        "go" => Some("go"),
        "py" => Some("python"),
        "ts" | "tsx" => Some("typescript"),
        "js" | "mjs" | "cjs" => Some("javascript"),
        "pl" => Some("perl"),
        "rb" => Some("ruby"),
        "sh" | "bash" => Some("bash"),
        "php" => Some("php"),
        "lua" => Some("lua"),
        _ => None,
    }
}

fn language_for_file(path: &str) -> Option<&'static str> {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .and_then(language_for_extension)
}

/// How a verification run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationOutcome {
    /// Nothing to report: every check passed, or there was nothing to check.
    Clean,
    /// Combined output of the checks that printed something, exited with a
    /// nonzero status or timed out.
    Diagnostics(String),
    /// The run was cancelled before it finished. Neither a pass nor a fail:
    /// the check in progress was killed and the remaining ones were not
    /// started, so nothing is known about the edited files.
    Cancelled,
}

/// A check, or the run it is part of, was stopped by a cancel.
struct Cancelled;

/// How long a kill waits for the killed check to be gone.
pub(crate) const KILL_WAIT: Duration = Duration::from_secs(1);

/// A spawned check, with what it takes to stop everything it started.
struct Check {
    /// Kills the check's process group if the check is dropped while it is
    /// still waited for. Declared first so it drops first.
    #[cfg(unix)]
    group_guard: ProcessGroupGuard,
    child: Child,
}

impl Check {
    /// Kills a check nobody waits for any longer, the way a cancelled bash
    /// call is killed: on unix its whole process group gets SIGTERM, then
    /// SIGKILL after a short grace period.
    async fn kill(&mut self) {
        // The signals go out within the grace period. The wait that follows
        // is for the check to be gone, and a check that cannot be killed (it
        // runs as another user) must not hold a cancel or a timeout back.
        #[cfg(not(windows))]
        let killed = BashTool::kill_process_group(&mut self.child);
        // On Windows the bash tool's kill also ends the Job Object it put its
        // shell in. A check is not in one: it is killed, and reaped, directly,
        // as before, and kill_on_drop covers a check that is dropped.
        #[cfg(windows)]
        let killed = async {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        };
        let _ = tokio::time::timeout(KILL_WAIT, killed).await;
        #[cfg(unix)]
        self.group_guard.disarm();
    }
}

/// `Child::wait_with_output` on a borrowed child, so that the caller can
/// still kill the process when it stops waiting.
///
/// The pipes are read where they are and stay open in the child when this
/// stops waiting. A check that is killed then can still print while it acts
/// on SIGTERM, as `make` does before it removes a target it was building:
/// with nobody left to print to, it would die of SIGPIPE at that point.
/// Nobody reads what it prints then, so a check that prints more than a pipe
/// holds blocks there until SIGKILL. And the pipes outlive SIGTERM only when
/// the check is killed with [`Check::kill`]: a run that is dropped closes
/// them as soon as its guard has sent the signal.
///
/// The check is reaped last, once its output has ended. As long as it is not
/// reaped its process ID, which is also the ID of its group, cannot go to
/// another process, so a kill that comes while this waits signals no stranger.
async fn wait_with_output(child: &mut Child) -> std::io::Result<Output> {
    async fn read_to_end<A: AsyncRead + Unpin>(io: &mut Option<A>) -> std::io::Result<Vec<u8>> {
        let mut vec = Vec::new();
        if let Some(io) = io.as_mut() {
            io.read_to_end(&mut vec).await?;
        }
        Ok(vec)
    }

    let (stdout, stderr) = tokio::try_join!(
        read_to_end(&mut child.stdout),
        read_to_end(&mut child.stderr)
    )?;
    let status = child.wait().await?;

    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Run a single verification command and return diagnostic text if any.
///
/// A nonzero exit status is always reported, even when the command produced
/// no output. Spawn failures (binary not found, permission errors) are logged
/// as warnings and treated as "no diagnostics".
///
/// The command is not started once `cancel` has fired. If `cancel` fires, or
/// the timeout passes, while it runs, the command is killed, on unix with its
/// whole process group.
async fn run_command(
    args: &[String],
    label: &str,
    working_dir: &Option<String>,
    timeout_secs: u64,
    cancel: &CancellationToken,
) -> Result<Option<String>, Cancelled> {
    if cancel.is_cancelled() {
        return Err(Cancelled);
    }

    let mut cmd = Command::new(&args[0]);
    cmd.args(&args[1..]);
    // Checks run code the model just wrote (build scripts, tests): no keys.
    for name in secret_env_names() {
        cmd.env_remove(name);
    }

    if let Some(dir) = working_dir {
        cmd.current_dir(dir);
    }

    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    // The check gets a process group of its own below, and a background
    // group that reads the terminal is stopped: give it no input at all.
    cmd.stdin(std::process::Stdio::null());

    // Same cleanup as the bash tool. On unix the check leads its own process
    // group, so that killing it reaches everything it started; elsewhere
    // killing the check when its handle is dropped is the only cleanup.
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(not(unix))]
    cmd.kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            warn!("Verification command '{}' failed: {}", args.join(" "), e);
            return Ok(None);
        }
    };
    let mut check = Check {
        #[cfg(unix)]
        group_guard: ProcessGroupGuard::new(child.id()),
        child,
    };

    let finished = tokio::select! {
        finished = tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            wait_with_output(&mut check.child),
        ) => finished,
        _ = cancel.cancelled() => {
            check.kill().await;
            return Err(Cancelled);
        }
    };

    Ok(match finished {
        Ok(Ok(output)) => {
            // Normal exit: leave any intentionally backgrounded children alone.
            #[cfg(unix)]
            check.group_guard.disarm();

            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let combined = format!("{}{}", stdout, stderr);

            let header = if output.status.success() {
                format!("=== Verification ({}) ===", label)
            } else {
                format!(
                    "=== Verification ({}) exited with code {} ===",
                    label,
                    output.status.code().unwrap_or(-1)
                )
            };

            if !combined.trim().is_empty() {
                Some(format!("{}\n{}", header, combined.trim()))
            } else if !output.status.success() {
                Some(format!("{} (no output)", header))
            } else {
                None
            }
        }
        Ok(Err(e)) => {
            warn!("Verification command '{}' failed: {}", args.join(" "), e);
            None
        }
        Err(_) => {
            check.kill().await;
            warn!(
                "Verification command '{}' timed out after {}s",
                args.join(" "),
                timeout_secs
            );
            Some(format!(
                "=== Verification ({}) timed out after {}s ===",
                label, timeout_secs
            ))
        }
    })
}

/// Runs configured verification commands for the languages present among `edited_files`.
///
/// Commands containing the `{files}` placeholder run once per edited file of
/// that language (several verifiers — `bash -n`, `ruby -c`, `perl -c`, `php -l` —
/// only check the *first* file argument, so batching files would silently skip
/// the rest). Commands without the placeholder run once, unchanged — suited to
/// project-scoped verifiers like `cargo check` or `go build ./...`.
///
/// Returns [`VerificationOutcome::Clean`] when there are no diagnostics, or
/// [`VerificationOutcome::Diagnostics`] with the combined output when a verifier
/// produced output or a nonzero exit status.
///
/// When `cancel` fires the run stops promptly: the command in progress is killed
/// (on unix with its whole process group), no further command is started, and the
/// result is [`VerificationOutcome::Cancelled`] whatever the commands had reported
/// so far.
pub async fn run_verification(
    edited_files: &[String],
    working_dir: &Option<String>,
    config: &VerificationConfig,
    cancel: &CancellationToken,
) -> VerificationOutcome {
    match run_checks(edited_files, working_dir, config, cancel).await {
        Ok(None) => VerificationOutcome::Clean,
        Ok(Some(diagnostics)) => VerificationOutcome::Diagnostics(diagnostics),
        Err(Cancelled) => VerificationOutcome::Cancelled,
    }
}

/// The commands of [`run_verification`], one after the other, until one of
/// them is stopped by `cancel`.
async fn run_checks(
    edited_files: &[String],
    working_dir: &Option<String>,
    config: &VerificationConfig,
    cancel: &CancellationToken,
) -> Result<Option<String>, Cancelled> {
    if !config.enabled || edited_files.is_empty() {
        return Ok(None);
    }

    // Collect unique languages from file extensions
    let mut languages = std::collections::HashSet::new();
    for file_path in edited_files {
        if let Some(lang) = language_for_file(file_path) {
            languages.insert(lang);
        }
    }

    if languages.is_empty() {
        return Ok(None);
    }

    let mut diagnostics = Vec::new();

    for lang in &languages {
        let Some(command) = config.commands.get(*lang) else {
            continue;
        };
        if command.is_empty() {
            continue;
        }

        if command.iter().any(|arg| arg == FILES_PLACEHOLDER) {
            let lang_files: Vec<&String> = edited_files
                .iter()
                .filter(|f| language_for_file(f) == Some(*lang))
                .collect();

            for file in lang_files.iter().take(MAX_FILES_PER_LANGUAGE) {
                let args: Vec<String> = command
                    .iter()
                    .flat_map(|arg| {
                        if arg == FILES_PLACEHOLDER {
                            vec![file.to_string()]
                        } else {
                            vec![arg.clone()]
                        }
                    })
                    .collect();
                let label = format!("{}: {}", lang, file);
                if let Some(diag) =
                    run_command(&args, &label, working_dir, config.timeout_secs, cancel).await?
                {
                    diagnostics.push(diag);
                }
            }

            if lang_files.len() > MAX_FILES_PER_LANGUAGE {
                diagnostics.push(format!(
                    "=== Verification ({}): {} more file(s) not verified ===",
                    lang,
                    lang_files.len() - MAX_FILES_PER_LANGUAGE
                ));
            }
        } else if let Some(diag) =
            run_command(command, lang, working_dir, config.timeout_secs, cancel).await?
        {
            diagnostics.push(diag);
        }
    }

    if diagnostics.is_empty() {
        Ok(None)
    } else {
        Ok(Some(diagnostics.join("\n\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config_with(commands: &[(&str, &[&str])]) -> VerificationConfig {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for (lang, cmd) in commands {
            map.insert(
                lang.to_string(),
                cmd.iter().map(|s| s.to_string()).collect(),
            );
        }
        VerificationConfig {
            enabled: true,
            timeout_secs: 10,
            commands: map,
        }
    }

    /// A run that nothing cancels, and the diagnostics it ends with.
    async fn verify(
        edited_files: &[String],
        working_dir: &Option<String>,
        config: &VerificationConfig,
    ) -> Option<String> {
        let never = CancellationToken::new();
        match run_verification(edited_files, working_dir, config, &never).await {
            VerificationOutcome::Clean => None,
            VerificationOutcome::Diagnostics(text) => Some(text),
            VerificationOutcome::Cancelled => panic!("nothing cancelled this run"),
        }
    }

    #[tokio::test]
    async fn test_nonzero_exit_reported_without_output() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("a.py");
        std::fs::write(&file, "x = 1\n").unwrap();

        let config = config_with(&[("python", &["false"])]);
        let result = verify(
            &[file.to_string_lossy().to_string()],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        let text = result.expect("nonzero exit must produce diagnostics");
        assert!(text.contains("exited with code"), "{}", text);
    }

    /// What a check prints on stderr is reported too, after its stdout.
    #[cfg(unix)]
    #[tokio::test]
    async fn test_failing_check_reports_stdout_then_stderr() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("a.py");

        let config = config_with(&[("python", &["sh", "-c", "echo out; echo err >&2; exit 3"])]);
        let result = verify(
            &[file.to_string_lossy().to_string()],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        assert_eq!(
            result.as_deref(),
            Some("=== Verification (python) exited with code 3 ===\nout\nerr")
        );
    }

    /// Both outputs of a check are read at once: a check that fills one of
    /// them before it closes the other is not left blocked until its timeout.
    #[cfg(unix)]
    #[tokio::test]
    async fn test_output_larger_than_a_pipe_is_read_from_both_streams() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("a.py");

        // 200 kB on stderr, then as much on stdout: neither fits in a pipe.
        let script = "head -c 200000 /dev/zero | tr '\\0' e >&2; \
                      head -c 200000 /dev/zero | tr '\\0' o";
        let config = config_with(&[("python", &["sh", "-c", script])]);
        let result = verify(
            &[file.to_string_lossy().to_string()],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        let text = result.expect("what a check prints is a diagnostic");
        let (header, output) = text.split_once('\n').expect("a header, then the output");
        assert_eq!(header, "=== Verification (python) ===");
        assert_eq!(output.len(), 400_000);
        assert!(output[..200_000].bytes().all(|byte| byte == b'o'));
        assert!(output[200_000..].bytes().all(|byte| byte == b'e'));
    }

    #[tokio::test]
    async fn test_zero_exit_no_output_is_clean() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("a.py");
        std::fs::write(&file, "x = 1\n").unwrap();

        let config = config_with(&[("python", &["true"])]);
        let result = verify(
            &[file.to_string_lossy().to_string()],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_files_placeholder_runs_per_edited_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let a = dir.path().join("a.py");
        let b = dir.path().join("b.py");
        std::fs::write(&a, "alpha_content\n").unwrap();
        std::fs::write(&b, "beta_content\n").unwrap();

        let config = config_with(&[("python", &["cat", "{files}"])]);
        let result = verify(
            &[
                a.to_string_lossy().to_string(),
                b.to_string_lossy().to_string(),
            ],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        let text = result.expect("cat output must produce diagnostics");
        assert!(text.contains("alpha_content"), "{}", text);
        assert!(text.contains("beta_content"), "{}", text);
    }

    #[tokio::test]
    async fn test_placeholder_only_receives_matching_language_files() {
        let dir = tempfile::TempDir::new().unwrap();
        let py = dir.path().join("a.py");
        let rb = dir.path().join("b.rb");
        std::fs::write(&py, "python_marker\n").unwrap();
        std::fs::write(&rb, "ruby_marker\n").unwrap();

        // Only python has a command; the ruby file must not leak into it
        let config = config_with(&[("python", &["cat", "{files}"])]);
        let result = verify(
            &[
                py.to_string_lossy().to_string(),
                rb.to_string_lossy().to_string(),
            ],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        let text = result.expect("diagnostics expected");
        assert!(text.contains("python_marker"), "{}", text);
        assert!(!text.contains("ruby_marker"), "{}", text);
    }

    #[tokio::test]
    async fn test_no_placeholder_gets_no_file_args() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("a.py");
        std::fs::write(&file, "some_content\n").unwrap();

        let config = config_with(&[("python", &["echo", "hello"])]);
        let result = verify(
            &[file.to_string_lossy().to_string()],
            &Some(dir.path().to_string_lossy().to_string()),
            &config,
        )
        .await;

        let text = result.expect("echo output must produce diagnostics");
        assert!(text.contains("hello"), "{}", text);
        assert!(!text.contains("some_content"), "{}", text);
    }

    #[tokio::test]
    async fn test_disabled_or_no_files_returns_none() {
        let mut config = config_with(&[("python", &["false"])]);
        config.enabled = false;
        assert!(verify(&["a.py".to_string()], &None, &config)
            .await
            .is_none());

        let config = config_with(&[("python", &["false"])]);
        assert!(verify(&[], &None, &config).await.is_none());
    }

    #[tokio::test]
    async fn test_verification_command_does_not_inherit_secrets() {
        const SECRET: &str = "SHAI_TEST_VERIFY_FOO_API_KEY";
        std::env::set_var(SECRET, "sk-should-not-leak");
        let args = vec!["env".to_string()];
        let out = run_command(&args, "env", &None, 10, &CancellationToken::new()).await;
        std::env::remove_var(SECRET);
        let out = out.ok().flatten().expect("env prints its environment");
        assert!(!out.contains(SECRET), "secret var leaked: {out}");
        assert!(out.lines().any(|l| l.starts_with("PATH=")), "{out}");
    }

    #[tokio::test]
    async fn test_cancelled_run_starts_no_command() {
        let dir = tempfile::TempDir::new().unwrap();
        let files = [dir.path().join("a.py").to_string_lossy().to_string()];
        let working_dir = Some(dir.path().to_string_lossy().to_string());
        // A command that cannot be started is passed over. A run that tries
        // to start this one is therefore clean, and only a run that does not
        // try is cancelled.
        let missing = dir.path().join("no-such-check");
        let config = config_with(&[("python", &[&*missing.to_string_lossy()])]);
        let cancel = CancellationToken::new();
        assert_eq!(
            run_verification(&files, &working_dir, &config, &cancel).await,
            VerificationOutcome::Clean
        );

        cancel.cancel();
        assert_eq!(
            run_verification(&files, &working_dir, &config, &cancel).await,
            VerificationOutcome::Cancelled
        );
    }

    /// Checks that run until something stops them.
    #[cfg(unix)]
    mod stopped {
        use super::*;
        use crate::tools::test_proc::{
            assert_all_dead, process_is_alive, recorded_pids, KillRecorded,
        };
        use std::path::Path;
        use std::time::Instant;
        use tokio::task::JoinHandle;

        /// A check that outlasts every test: it records its PID and the PID
        /// of a child, then waits for that child.
        const SLOW_CHECK: &str = "echo $$ > check.pid; sleep 60 & echo $! > child.pid; wait";
        /// The same, deaf to SIGTERM: only SIGKILL ends it.
        const SLOW_CHECK_IGNORING_TERM: &str =
            "trap '' TERM; echo $$ > check.pid; sleep 60 & echo $! > child.pid; wait";
        const PID_FILES: [&str; 2] = ["check.pid", "child.pid"];

        /// What `timeout_secs` allows the slow checks: more than they take,
        /// and far more than a test waits.
        const CHECK_TIMEOUT_SECS: u64 = 90;
        /// How long a cancelled run may take to return.
        const PROMPT: Duration = Duration::from_secs(5);
        /// How long a run that nothing cancels may take: its check is quick,
        /// or it times out after two seconds.
        const UNHURRIED: Duration = Duration::from_secs(30);

        fn shell_check(script: &str, timeout_secs: u64) -> VerificationConfig {
            let mut config = config_with(&[("python", &["sh", "-c", script])]);
            config.timeout_secs = timeout_secs;
            config
        }

        /// Verifies `files` in `dir`, where the checks leave their PID files.
        fn spawn_run(
            dir: &Path,
            files: &[&str],
            config: VerificationConfig,
            cancel: CancellationToken,
        ) -> JoinHandle<VerificationOutcome> {
            let working_dir = Some(dir.to_string_lossy().to_string());
            let files: Vec<String> = files
                .iter()
                .map(|f| dir.join(f).to_string_lossy().to_string())
                .collect();
            tokio::spawn(
                async move { run_verification(&files, &working_dir, &config, &cancel).await },
            )
        }

        /// The outcome of `run`, which has to be over within `limit`: a run
        /// that goes on fails its test at once, not when its check ends.
        async fn outcome_within(
            limit: Duration,
            run: JoinHandle<VerificationOutcome>,
        ) -> VerificationOutcome {
            tokio::time::timeout(limit, run)
                .await
                .unwrap_or_else(|_| panic!("the run was not over after {limit:?}"))
                .unwrap()
        }

        #[tokio::test]
        async fn test_cancel_stops_a_running_check_and_kills_its_group() {
            let dir = tempfile::TempDir::new().unwrap();
            let cancel = CancellationToken::new();
            let config = shell_check(SLOW_CHECK, CHECK_TIMEOUT_SECS);
            let run = spawn_run(dir.path(), &["a.py"], config, cancel.clone());
            let pids = recorded_pids(dir.path(), &PID_FILES).await;
            let _cleanup = KillRecorded(pids.clone());

            cancel.cancel();
            assert_eq!(
                outcome_within(PROMPT, run).await,
                VerificationOutcome::Cancelled
            );
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_cancel_kills_a_check_that_ignores_sigterm() {
            let dir = tempfile::TempDir::new().unwrap();
            let cancel = CancellationToken::new();
            let config = shell_check(SLOW_CHECK_IGNORING_TERM, CHECK_TIMEOUT_SECS);
            let run = spawn_run(dir.path(), &["a.py"], config, cancel.clone());
            let pids = recorded_pids(dir.path(), &PID_FILES).await;
            let _cleanup = KillRecorded(pids.clone());
            // Sanity: the check really ignores SIGTERM, so that its death
            // proves the SIGKILL fallback ran.
            unsafe { libc::kill(pids[1], libc::SIGTERM) };
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert!(process_is_alive(pids[1]), "sleep did not ignore SIGTERM");

            cancel.cancel();
            assert_eq!(
                outcome_within(PROMPT, run).await,
                VerificationOutcome::Cancelled
            );
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_cancelled_check_gets_sigterm_and_a_grace_period() {
            // The check must get SIGTERM and time to act on it, not an
            // immediate SIGKILL: its TERM trap, which takes 25 ms, writes
            // the marker. The trap prints first, on both of its outputs, as
            // a tool does that says what it is cleaning up: it must still
            // have somewhere to print to, or it would die of SIGPIPE before
            // it gets to the marker.
            //
            // The run goes on only when this test polls it. One poll after
            // the cancel takes it into the grace period, and the SIGKILL
            // that ends the grace period waits for the next poll: the result
            // does not depend on the check being scheduled within the grace
            // period.
            let dir = tempfile::TempDir::new().unwrap();
            let cancel = CancellationToken::new();
            let config = shell_check(
                "trap 'echo stopping; echo stopping >&2; sleep 0.025; echo done > term.marker' \
                 TERM; echo $$ > check.pid; sleep 60 & echo $! > child.pid; wait",
                CHECK_TIMEOUT_SECS,
            );
            let working_dir = Some(dir.path().to_string_lossy().to_string());
            let files = [dir.path().join("a.py").to_string_lossy().to_string()];
            let mut run = Box::pin(run_verification(&files, &working_dir, &config, &cancel));
            let pids = tokio::select! {
                outcome = &mut run => panic!("the check should still be running: {outcome:?}"),
                pids = recorded_pids(dir.path(), &PID_FILES) => pids,
            };
            let _cleanup = KillRecorded(pids.clone());

            cancel.cancel();
            tokio::select! {
                biased;
                outcome = &mut run => panic!("the check got no grace period: {outcome:?}"),
                _ = std::future::ready(()) => {}
            }
            let marker = dir.path().join("term.marker");
            let deadline = Instant::now() + PROMPT;
            while !marker.exists() {
                assert!(
                    Instant::now() < deadline,
                    "the check did not run its TERM trap"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }

            let outcome = tokio::time::timeout(PROMPT, run)
                .await
                .expect("the run did not end after its grace period");
            assert_eq!(outcome, VerificationOutcome::Cancelled);
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_cancel_skips_the_remaining_files() {
            let dir = tempfile::TempDir::new().unwrap();
            let cancel = CancellationToken::new();
            let mut config = config_with(&[(
                "python",
                &[
                    "sh",
                    "-c",
                    "printf '%s\\n' \"$1\" >> checked.log; echo $$ > check.pid; exec sleep 60",
                    "sh",
                    "{files}",
                ],
            )]);
            config.timeout_secs = CHECK_TIMEOUT_SECS;
            let run = spawn_run(
                dir.path(),
                &["a.py", "b.py", "c.py"],
                config,
                cancel.clone(),
            );
            let pids = recorded_pids(dir.path(), &["check.pid"]).await;
            let _cleanup = KillRecorded(pids.clone());

            cancel.cancel();
            assert_eq!(
                outcome_within(PROMPT, run).await,
                VerificationOutcome::Cancelled
            );

            // The run is over: only the file whose check was running when
            // the cancel came has ever been given to a check.
            let checked = std::fs::read_to_string(dir.path().join("checked.log")).unwrap();
            let first = dir.path().join("a.py").to_string_lossy().to_string();
            assert_eq!(checked.lines().collect::<Vec<_>>(), vec![first.as_str()]);
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_dropped_run_kills_its_check() {
            let dir = tempfile::TempDir::new().unwrap();
            let config = shell_check(SLOW_CHECK, CHECK_TIMEOUT_SECS);
            let run = spawn_run(dir.path(), &["a.py"], config, CancellationToken::new());
            let pids = recorded_pids(dir.path(), &PID_FILES).await;
            let _cleanup = KillRecorded(pids.clone());

            run.abort();
            assert!(run.await.unwrap_err().is_cancelled());
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_timed_out_check_is_reported_and_killed() {
            let dir = tempfile::TempDir::new().unwrap();
            let config = shell_check(SLOW_CHECK, 2);
            let run = spawn_run(dir.path(), &["a.py"], config, CancellationToken::new());
            let pids = recorded_pids(dir.path(), &PID_FILES).await;
            let _cleanup = KillRecorded(pids.clone());

            let VerificationOutcome::Diagnostics(text) = outcome_within(UNHURRIED, run).await
            else {
                panic!("a timeout is a diagnostic");
            };
            assert_eq!(text, "=== Verification (python) timed out after 2s ===");
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_timed_out_check_takes_what_holds_its_output_with_it() {
            let dir = tempfile::TempDir::new().unwrap();
            // The check itself exits at once; the child it leaves behind
            // keeps its output open, so the run waits until the timeout.
            let config = shell_check("sleep 60 & echo $! > child.pid", 2);
            let run = spawn_run(dir.path(), &["a.py"], config, CancellationToken::new());
            let pids = recorded_pids(dir.path(), &["child.pid"]).await;
            let _cleanup = KillRecorded(pids.clone());

            let VerificationOutcome::Diagnostics(text) = outcome_within(UNHURRIED, run).await
            else {
                panic!("a timeout is a diagnostic");
            };
            assert_eq!(text, "=== Verification (python) timed out after 2s ===");
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_exited_check_is_not_reaped_while_its_output_is_awaited() {
            let dir = tempfile::TempDir::new().unwrap();
            let cancel = CancellationToken::new();
            // The check itself exits at once; the child it leaves behind
            // keeps its output open, so the run goes on waiting.
            let config = shell_check(
                "echo $$ > check.pid; sleep 60 & echo $! > child.pid",
                CHECK_TIMEOUT_SECS,
            );
            let run = spawn_run(dir.path(), &["a.py"], config, cancel.clone());
            let pids = recorded_pids(dir.path(), &PID_FILES).await;
            let _cleanup = KillRecorded(pids.clone());
            let exited_by = Instant::now() + Duration::from_secs(10);
            while process_is_alive(pids[0]) {
                assert!(Instant::now() < exited_by, "the check never exited");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            // Long enough for a reaping of the check to have happened.
            tokio::time::sleep(Duration::from_millis(300)).await;

            // The check is over but still there: its ID, which a kill signals
            // as a group, cannot have gone to another process meanwhile.
            assert_eq!(unsafe { libc::kill(pids[0], 0) }, 0, "check was reaped");

            cancel.cancel();
            assert_eq!(
                outcome_within(PROMPT, run).await,
                VerificationOutcome::Cancelled
            );
            assert_all_dead(&pids).await;
        }

        #[tokio::test]
        async fn test_finished_check_leaves_its_background_process_alone() {
            let dir = tempfile::TempDir::new().unwrap();
            // What the check leaves running has let go of its output: the
            // check is over as soon as it exits, as before.
            let config = shell_check(
                "sleep 60 > /dev/null 2>&1 & echo $! > background.pid",
                CHECK_TIMEOUT_SECS,
            );
            let run = spawn_run(dir.path(), &["a.py"], config, CancellationToken::new());
            let pids = recorded_pids(dir.path(), &["background.pid"]).await;
            let _cleanup = KillRecorded(pids.clone());

            assert_eq!(
                outcome_within(UNHURRIED, run).await,
                VerificationOutcome::Clean
            );
            // Long enough for a kill of the group to have landed.
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert!(process_is_alive(pids[0]), "the background process died");
        }
    }
}
