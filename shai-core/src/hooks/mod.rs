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
use crate::tools::prompts::commands::sanitize_text;
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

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

    /// A runner that denies every tool call because the hooks are unknown.
    pub fn invalid(reason: &str) -> Self {
        Self {
            inner: Arc::new(RunnerState::Invalid(reason.to_string())),
        }
    }

    /// Build a runner from a loaded auth config.
    pub fn from_config(config: &ShaiConfig) -> Self {
        Self::from_hooks_section(&config.hooks)
    }

    /// Build a runner from the `hooks` section of a loaded auth config.
    pub fn from_hooks_section(section: &crate::config::hooks::LenientHooks) -> Self {
        let inner = match hooks_from_section(section) {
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
    /// The config directory is the one the user started shai with: if a
    /// provider export (which a downloaded starter controls) changed
    /// `XDG_CONFIG_HOME` or `HOME`, the value from before that export is
    /// used, so a provider cannot point hook loading at another file.
    ///
    /// A missing file means no hooks. A file that is there but cannot be
    /// read (any error other than not found, or a dangling symlink) denies
    /// tool calls. A file that is read but cannot be loaded denies tool
    /// calls when it mentions hooks or cannot be read again; only a
    /// successful read showing that it does not mention hooks runs no hooks.
    pub fn from_user_config() -> Self {
        let (paths, provider_changed) = trusted_config_paths();
        let Some((path, legacy)) = paths else {
            // No trusted location. If a provider export moved HOME or
            // XDG_CONFIG_HOME, the user's hooks are unknown: deny rather
            // than silently run with none.
            if provider_changed {
                return Self::invalid(
                    "the auth config location could not be resolved, so its hooks are unknown",
                );
            }
            return Self::disabled();
        };
        // Only the active file counts, matching `load_from_paths`: a modern
        // `auth.config.json` shadows the legacy `auth.config`.
        // Do not use `exists()`: it is false on a permission error too.
        let active = match read_auth_entry(&path) {
            Ok(_) => Some(path.clone()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                match read_auth_entry(&legacy) {
                    Ok(_) => Some(legacy.clone()),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                    Err(_) => {
                        return Self::invalid(
                            "the auth config could not be read, so its hooks are unknown",
                        );
                    }
                }
            }
            Err(_) => {
                return Self::invalid(
                    "the auth config could not be read, so its hooks are unknown",
                );
            }
        };
        let Some(active) = active else {
            return Self::disabled();
        };
        match ShaiConfig::load_from_paths(&path, &legacy) {
            Ok(config) => Self::from_config(&config),
            Err(_) => Self::from_unloadable_auth(read_auth_entry(&active)),
        }
    }

    /// The runner for an auth config that was found but could not be
    /// loaded, given the result of reading it again. Runs no hooks only
    /// when that read succeeds and shows the file does not mention hooks.
    fn from_unloadable_auth(final_read: std::io::Result<Vec<u8>>) -> Self {
        match final_read {
            Ok(bytes) if !auth_file_mentions_hooks(&bytes) => {
                tracing::warn!(
                    "the auth config could not be loaded and does not mention hooks; no hooks run"
                );
                Self::disabled()
            }
            Ok(_) => Self::invalid("the auth config could not be loaded, so its hooks are unknown"),
            Err(_) => Self::invalid("the auth config could not be read, so its hooks are unknown"),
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
    pub async fn run_pre_tool(
        &self,
        tool: &str,
        arguments: &Value,
        cancel: &CancellationToken,
    ) -> Result<(), String> {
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
            if cancel.is_cancelled() {
                return Err(CANCELLED.to_string());
            }
            match run_hook(hook, &payload, cancel).await {
                HookOutcome::Cancelled => return Err(CANCELLED.to_string()),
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
    pub async fn run_post_tool(
        &self,
        tool: &str,
        arguments: &Value,
        is_error: bool,
        output: &str,
        cancel: &CancellationToken,
    ) {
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
            if cancel.is_cancelled() {
                return;
            }
            match run_hook(hook, &payload, cancel).await {
                HookOutcome::Cancelled => return,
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

/// Reads an auth config entry. A dangling symlink makes `std::fs::read`
/// return `NotFound`, but the entry is there and cannot be read, so it is
/// reported as another kind of error.
fn read_auth_entry(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    std::fs::read(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound && std::fs::symlink_metadata(path).is_ok() {
            std::io::Error::other("dangling symlink")
        } else {
            err
        }
    })
}

/// The trusted `hooks` section when the auth config was found but could
/// not be loaded, given the result of reading it again. An absent section
/// only when that read succeeds and shows the file does not mention hooks.
fn trusted_section_from_unloadable_auth(
    final_read: std::io::Result<Vec<u8>>,
) -> Option<crate::config::hooks::LenientHooks> {
    match final_read {
        Ok(bytes) if !auth_file_mentions_hooks(&bytes) => {
            Some(crate::config::hooks::LenientHooks::unset())
        }
        _ => None,
    }
}

/// The `hooks` section of the user's own auth config, read from the
/// trusted pre-provider-export location, to keep with a recorded startup
/// result.
///
/// `None` means the hooks are unknown, so tool calls must be denied. A
/// missing file, or an unloadable file that does not mention hooks, gives
/// an absent section. The rules match `HookRunner::from_user_config`.
pub(crate) fn trusted_user_hooks_section() -> Option<crate::config::hooks::LenientHooks> {
    use crate::config::hooks::LenientHooks;
    let absent = || Some(LenientHooks::unset());
    let (paths, provider_changed) = trusted_config_paths();
    let Some((path, legacy)) = paths else {
        return if provider_changed { None } else { absent() };
    };
    let active = match read_auth_entry(&path) {
        Ok(_) => path.clone(),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => match read_auth_entry(&legacy) {
            Ok(_) => legacy.clone(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return absent(),
            Err(_) => return None,
        },
        Err(_) => return None,
    };
    match ShaiConfig::load_from_paths(&path, &legacy) {
        Ok(config) => Some(config.hooks.clone()),
        Err(_) => trusted_section_from_unloadable_auth(read_auth_entry(&active)),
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

/// Denial reason reported when the call was cancelled during a pre_tool hook.
pub(crate) const CANCELLED: &str = "tool call was cancelled by the user";

enum HookOutcome {
    /// The tool call was cancelled while the hook ran.
    Cancelled,
    Exited {
        code: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    /// Could not start, timed out, or ended without an exit code.
    Failed(String),
}

type ConfigPaths = (std::path::PathBuf, std::path::PathBuf);

/// The user's auth config paths (`auth.config.json`, legacy `auth.config`),
/// resolved from the environment before provider exports. Does not create
/// the directory.
///
/// Returns the paths, if they can be resolved, and whether a provider
/// export wrote a variable that selects the config directory. Both come
/// from one snapshot of the environment and the export history, taken
/// under a single lock.
fn trusted_config_paths() -> (Option<ConfigPaths>, bool) {
    use crate::config::config::StartupEnvSnapshot;
    let snapshot = StartupEnvSnapshot::capture();
    let changed = ["XDG_CONFIG_HOME", "HOME", "USERPROFILE", "APPDATA"]
        .iter()
        .any(|name| snapshot.provider_wrote(name));
    // `ShaiConfig::config_path` reads XDG_CONFIG_HOME with `var`, so a
    // non-UTF-8 value counts as unset there. Match that.
    let xdg = snapshot
        .user_var("XDG_CONFIG_HOME")
        .filter(|dir| dir.to_str().is_some_and(|dir| !dir.is_empty()));
    let config_dir = match xdg {
        Some(dir) => std::path::PathBuf::from(dir),
        None => {
            // Match `ShaiConfig::config_path`: Windows uses the profile
            // folder and ignores HOME. Unix uses the pre-export HOME, or
            // the passwd home when HOME was unset before provider exports.
            #[cfg(windows)]
            let home = dirs::home_dir();
            #[cfg(not(windows))]
            let home = match snapshot.user_var("HOME").filter(|home| !home.is_empty()) {
                Some(home) => Some(std::path::PathBuf::from(home)),
                None => platform_default_home(&snapshot),
            };
            let Some(home) = home else {
                return (None, changed);
            };
            home.join(".config")
        }
    };
    let shai_dir = config_dir.join("shai");
    (
        Some((
            shai_dir.join("auth.config.json"),
            shai_dir.join("auth.config"),
        )),
        changed,
    )
}

/// Whether the hooks of a fresh load's own config are the trusted hooks:
/// a file was actually read and loaded, and it is the file at the trusted
/// pre-provider-export location (the modern or the legacy name).
///
/// The provenance comes from the load itself, so it names the path that
/// load used, not the environment as it is now.
pub(crate) fn fresh_load_hooks_are_trusted(
    provenance: &crate::config::roles::LoadProvenance,
) -> bool {
    if !provenance.read_ok {
        return false;
    }
    let Some(path_read) = provenance.path_read.as_ref() else {
        return false;
    };
    let (trusted, _) = trusted_config_paths();
    match trusted {
        Some((path, legacy)) => path_read == &path || path_read == &legacy,
        None => false,
    }
}

/// The platform home directory when the pre-export `HOME` is absent.
///
/// On Windows, `dirs::home_dir` uses the profile folder and ignores `HOME`.
/// On Unix, `dirs::home_dir` reads the live `HOME`, which a provider may
/// have exported after the snapshot, so the passwd entry is used instead.
fn platform_default_home(
    snapshot: &crate::config::config::StartupEnvSnapshot,
) -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    {
        let _ = snapshot;
        dirs::home_dir()
    }
    #[cfg(unix)]
    {
        // The snapshot found HOME unset. Do not call `dirs::home_dir()`,
        // which reads the live HOME: a provider export could set it after
        // the snapshot. The passwd entry does not depend on the environment.
        let _ = snapshot;
        passwd_home()
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = snapshot;
        None
    }
}

/// Home directory from the password database, ignoring `HOME`.
#[cfg(unix)]
fn passwd_home() -> Option<std::path::PathBuf> {
    use std::ffi::CStr;
    use std::os::unix::ffi::OsStringExt;
    let mut buf_len = unsafe { libc::sysconf(libc::_SC_GETPW_R_SIZE_MAX) };
    if buf_len < 0 {
        buf_len = 1024;
    }
    let mut buf = vec![0u8; buf_len as usize];
    let mut passwd: libc::passwd = unsafe { std::mem::zeroed() };
    let mut result = std::ptr::null_mut();
    let rc = unsafe {
        libc::getpwuid_r(
            libc::getuid(),
            &mut passwd,
            buf.as_mut_ptr().cast(),
            buf.len(),
            &mut result,
        )
    };
    if rc != 0 || result.is_null() || passwd.pw_dir.is_null() {
        return None;
    }
    let dir = unsafe { CStr::from_ptr(passwd.pw_dir) };
    if dir.to_bytes().is_empty() {
        return None;
    }
    Some(std::path::PathBuf::from(std::ffi::OsString::from_vec(
        dir.to_bytes().to_vec(),
    )))
}

/// Read a pipe to its end, keeping at most [`MAX_HOOK_OUTPUT_BYTES`].
async fn read_capped<R: AsyncRead + Unpin>(reader: Option<R>, kept: &std::sync::Mutex<Vec<u8>>) {
    let Some(mut reader) = reader else {
        return;
    };
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut kept = kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                let room = MAX_HOOK_OUTPUT_BYTES.saturating_sub(kept.len());
                kept.extend_from_slice(&chunk[..n.min(room)]);
            }
        }
    }
}

fn captured(buf: &std::sync::Mutex<Vec<u8>>) -> Vec<u8> {
    buf.lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// How long the output pipes may stay open after the hook itself exited
/// before descendants still holding them are stopped.
const PIPE_GRACE: Duration = Duration::from_millis(200);

/// Kill the hook's whole process group by its saved ID, which still works
/// after the hook itself exited and was reaped.
#[cfg(unix)]
async fn kill_saved_group(pgid: Option<i32>) {
    let Some(pgid) = pgid else {
        return;
    };
    unsafe {
        libc::kill(-pgid, libc::SIGTERM);
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    unsafe {
        libc::kill(-pgid, libc::SIGKILL);
    }
}

fn env_key_eq(a: &str, b: &str) -> bool {
    #[cfg(windows)]
    {
        a.eq_ignore_ascii_case(b)
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

/// Whether an auth config that was read but could not be loaded has a
/// `hooks` section.
///
/// The file is parsed as JSON (after stripping comments, as the loader
/// does), so an escaped key such as `"\u0068ooks"` is recognized. A file
/// that is not valid JSON at all falls back to a raw text search.
fn auth_file_mentions_hooks(bytes: &[u8]) -> bool {
    use std::io::Read;
    let mut stripped = Vec::new();
    let parsed = json_comments::StripComments::new(bytes)
        .read_to_end(&mut stripped)
        .ok()
        .and_then(|_| serde_json::from_slice::<Value>(&stripped).ok());
    match parsed {
        Some(Value::Object(obj)) => obj.contains_key("hooks"),
        Some(_) => false,
        None => String::from_utf8_lossy(bytes).contains("hooks"),
    }
}

/// The environment a hook child gets: the process environment with every
/// provider export put back to the value from before that export, then
/// secret names and secret-bearing values removed from the restored map.
fn restored_hook_env() -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
    // Both read under one lock, so a provider switch cannot land between them.
    let (env, exports) = crate::config::config::env_snapshot_before_provider_exports();
    let mut env = env;
    for (name, previous) in exports {
        env.retain(|(known, _)| !env_key_eq(&known.to_string_lossy(), &name));
        if let Some(value) = previous {
            env.push((std::ffi::OsString::from(name), value));
        }
    }
    env.retain(|(name, value)| {
        let name = name.to_string_lossy();
        let value = value.to_string_lossy();
        !crate::tools::env_scrub::is_secret_env_name(&name)
            && !crate::tools::env_scrub::is_secret_env_value(&value)
    });
    env
}

fn child_env_var<'a>(
    env: &'a [(std::ffi::OsString, std::ffi::OsString)],
    name: &str,
) -> Option<&'a std::ffi::OsStr> {
    env.iter()
        .find(|(known, _)| env_key_eq(&known.to_string_lossy(), name))
        .map(|(_, value)| value.as_os_str())
}

fn is_bare_program(program: &str) -> bool {
    !program.contains('/') && !program.contains('\\')
}

/// Resolve a bare hook program against the trusted child PATH.
fn resolve_hook_program(
    program: &str,
    env: &[(std::ffi::OsString, std::ffi::OsString)],
) -> Result<std::path::PathBuf, String> {
    if !is_bare_program(program) {
        return Ok(std::path::PathBuf::from(program));
    }
    // With PATH unset, Unix searches its default path, /bin:/usr/bin.
    #[cfg(unix)]
    let default_path;
    let path: &std::ffi::OsStr = match child_env_var(env, "PATH") {
        Some(path) => path,
        None => {
            #[cfg(unix)]
            {
                default_path = std::ffi::OsString::from("/bin:/usr/bin");
                default_path.as_os_str()
            }
            #[cfg(not(unix))]
            {
                return Err(format!(
                    "could not start the hook: {program} was not found in the trusted PATH"
                ));
            }
        }
    };
    let extensions = hook_path_extensions(program, env);
    for dir in std::env::split_paths(path) {
        let dir = if dir.as_os_str().is_empty() {
            std::path::PathBuf::from(".")
        } else {
            dir
        };
        for ext in &extensions {
            let candidate = dir.join(format!("{program}{ext}"));
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "could not start the hook: {program} was not found in the trusted PATH"
    ))
}

/// A regular file that the current user can execute. On Unix a file the
/// caller cannot execute is skipped, as the system PATH lookup skips it.
fn is_executable_file(candidate: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(candidate) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        if !caller_can_execute(candidate) {
            return false;
        }
    }
    true
}

/// Whether the current user may execute `candidate`, checked the way the
/// system PATH lookup checks it (`access(path, X_OK)`).
#[cfg(unix)]
fn caller_can_execute(candidate: &std::path::Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(cpath) = std::ffi::CString::new(candidate.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::access(cpath.as_ptr(), libc::X_OK) == 0 }
}

/// Whether a PATHEXT entry names a directly executable Windows program.
/// `.bat` and `.cmd` files are run through `cmd.exe`, which would break the
/// direct-argument guarantee, so they are not picked implicitly.
#[cfg(any(windows, test))]
fn is_direct_windows_extension(ext: &str) -> bool {
    ext.eq_ignore_ascii_case(".exe") || ext.eq_ignore_ascii_case(".com")
}

/// PATHEXT entries used for implicit lookup of a bare hook program.
#[cfg(any(windows, test))]
fn direct_windows_extensions(raw: &str) -> Vec<String> {
    let mut exts: Vec<String> = raw
        .split(';')
        .filter(|ext| is_direct_windows_extension(ext))
        .map(|ext| ext.to_string())
        .collect();
    if exts.is_empty() {
        exts.push(".COM".to_string());
        exts.push(".EXE".to_string());
    }
    exts
}

fn hook_path_extensions(
    program: &str,
    env: &[(std::ffi::OsString, std::ffi::OsString)],
) -> Vec<String> {
    #[cfg(windows)]
    {
        let has_ext = std::path::Path::new(program)
            .extension()
            .is_some_and(|ext| !ext.is_empty());
        if has_ext {
            return vec![String::new()];
        }
        let raw = child_env_var(env, "PATHEXT")
            .map(|value| value.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".COM;.EXE;.BAT;.CMD".to_string());
        direct_windows_extensions(&raw)
    }
    #[cfg(not(windows))]
    {
        let _ = (program, env);
        vec![String::new()]
    }
}

async fn run_hook(hook: &Hook, payload: &[u8], cancel: &CancellationToken) -> HookOutcome {
    if cancel.is_cancelled() {
        return HookOutcome::Cancelled;
    }
    // Provider exports (a downloaded starter controls them) must not change
    // what a hook runs: give the hook the environment the user started with,
    // then scrub secrets from that restored environment.
    let child_env = restored_hook_env();
    let program = match resolve_hook_program(&hook.command[0], &child_env) {
        Ok(program) => program,
        Err(err) => return HookOutcome::Failed(err),
    };
    let mut cmd = Command::new(program);
    cmd.args(&hook.command[1..]);
    cmd.env_clear();
    cmd.envs(child_env.iter().map(|(name, value)| (name, value)));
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
    // It keeps the group ID after the hook itself is reaped.
    #[cfg(unix)]
    let mut group_guard = ProcessGroupGuard::new(child.id());
    #[cfg(unix)]
    let pgid = child.id().and_then(|p| i32::try_from(p).ok());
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

    let write_stdin = async {
        if let Some(mut stdin) = stdin.take() {
            // A hook may exit without reading stdin.
            let _ = stdin.write_all(&payload).await;
            let _ = stdin.shutdown().await;
        }
    };
    let stdout_buf = std::sync::Mutex::new(Vec::new());
    let stderr_buf = std::sync::Mutex::new(Vec::new());
    let pipes = async {
        tokio::join!(
            read_capped(stdout, &stdout_buf),
            read_capped(stderr, &stderr_buf)
        );
    };
    tokio::pin!(pipes);
    tokio::pin!(write_stdin);

    let deadline = tokio::time::Instant::now() + Duration::from_millis(hook.timeout_ms);

    // 1. Wait for the hook itself to exit, its timeout, or cancellation.
    // Stdin is written and the output pipes are read meanwhile: a hook that
    // reads stdin would otherwise block until the timeout, because stdin is
    // only closed once the payload has been written.
    let mut stdin_done = false;
    let mut pipes_done = false;
    let status = loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                // Dropping this future later also drops the group guard; kill
                // now so the group is gone before returning.
                #[cfg(unix)]
                kill_saved_group(pgid).await;
                #[cfg(windows)]
                job_guard.terminate();
                let _ = child.start_kill();
                return HookOutcome::Cancelled;
            }
            status = child.wait() => break status,
            _ = tokio::time::sleep_until(deadline) => {
                // The hook itself is still running. Kill its whole group by the
                // saved ID and leave the guard armed, so its `Drop` signals the
                // group again.
                #[cfg(unix)]
                kill_saved_group(pgid).await;
                crate::tools::bash::bash::BashTool::kill_process_group(
                    &mut child,
                    #[cfg(windows)]
                    &job_guard,
                )
                .await;
                return HookOutcome::Failed(format!("the hook timed out after {} ms", hook.timeout_ms));
            }
            _ = &mut write_stdin, if !stdin_done => {
                stdin_done = true;
            }
            _ = &mut pipes, if !pipes_done => {
                pipes_done = true;
            }
        }
    };
    let status = match status {
        Ok(status) => status,
        Err(err) => return HookOutcome::Failed(format!("could not wait for the hook: {err}")),
    };

    // 2. The hook exited. Descendants may still hold its pipes: give them a
    // short grace period, bounded by the timeout, then stop them. The exit
    // code of the hook itself decides the outcome, never a timeout.
    let grace_end = std::cmp::min(tokio::time::Instant::now() + PIPE_GRACE, deadline);
    let drained = tokio::select! {
        biased;
        _ = cancel.cancelled() => None,
        drained = tokio::time::timeout_at(grace_end, async {
            if !stdin_done {
                (&mut write_stdin).await;
                stdin_done = true;
            }
            if !pipes_done {
                (&mut pipes).await;
                pipes_done = true;
            }
        }) => drained.ok().map(|()| (captured(&stdout_buf), captured(&stderr_buf))),
    };
    let cancelled = cancel.is_cancelled();
    let (stdout, stderr) = match drained {
        Some(output) => {
            // Exited on its own and closed its pipes: leave anything it
            // deliberately backgrounded.
            #[cfg(unix)]
            group_guard.disarm();
            #[cfg(windows)]
            job_guard.disarm();
            output
        }
        None => {
            #[cfg(unix)]
            kill_saved_group(pgid).await;
            #[cfg(windows)]
            job_guard.terminate();
            if cancelled {
                return HookOutcome::Cancelled;
            }
            // Collect whatever is readable now; the pipes may still be held
            // by a descendant that escaped the group.
            let _ = tokio::time::timeout(PIPE_GRACE, async {
                if !stdin_done {
                    (&mut write_stdin).await;
                    stdin_done = true;
                }
                if !pipes_done {
                    (&mut pipes).await;
                }
            })
            .await;
            (captured(&stdout_buf), captured(&stderr_buf))
        }
    };

    match status.code() {
        Some(code) => HookOutcome::Exited {
            code,
            stdout,
            stderr,
        },
        None => HookOutcome::Failed("the hook was killed by a signal".to_string()),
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
        assert!(runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .is_ok());
        runner
            .run_post_tool("bash", &json!({}), false, "ok", &CancellationToken::new())
            .await;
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
            .run_pre_tool("bash", &json!({"command": "ls"}), &CancellationToken::new())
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
            .run_pre_tool("write", &json!({}), &CancellationToken::new())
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
        assert!(runner
            .run_pre_tool("read", &json!({}), &CancellationToken::new())
            .await
            .is_ok());
        assert!(!marker.exists(), "hook must not run for other tools");
        assert!(runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .is_err());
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
        assert!(runner
            .run_pre_tool("bash", &args, &CancellationToken::new())
            .await
            .is_ok());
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
        assert!(runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .is_ok());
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
        let result = runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await;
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
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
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
        assert!(runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn spawn_error_follows_on_error_policy() {
        let missing = "/nonexistent/shai-hook-program";
        let closed = runner(json!({"pre_tool": [{"command": [missing]}]}));
        let reason = closed
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .unwrap_err();
        assert!(reason.contains("could not start"), "{reason}");
        let open = runner(json!({"pre_tool": [{"command": [missing], "on_error": "fail_open"}]}));
        assert!(open
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .is_ok());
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
        assert!(runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .is_err());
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
                &CancellationToken::new(),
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
        let reason = runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .unwrap_err();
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
            .block_on(runner.run_pre_tool("read", &json!({}), &CancellationToken::new()))
            .unwrap_err();
        assert!(reason.contains("must not be empty"), "{reason}");
    }

    #[tokio::test]
    async fn timeout_kills_descendants_after_the_leader_already_exited() {
        let dir = tempfile::TempDir::new().unwrap();
        let pidfile = dir.path().join("child.pid");
        let runner = runner(json!({
            "pre_tool": [{
                "command": [
                    "/bin/sh",
                    "-c",
                    format!("sleep 60 & echo $! > '{}'; exit 0", path_str(&pidfile))
                ],
                "timeout_ms": 800
            }]
        }));
        let started = std::time::Instant::now();
        let result = runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await;
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "hook wait must stay bounded"
        );
        // The leader exited 0, so the call is allowed; the descendant must
        // still be gone.
        assert!(result.is_ok(), "{result:?}");
        let pid = wait_for_file(&pidfile).await;
        let _cleanup = crate::tools::test_proc::KillRecorded(vec![pid]);
        assert_gone(pid).await;
    }

    #[tokio::test]
    async fn nonzero_leader_exit_is_not_a_timeout_when_a_descendant_holds_the_pipes() {
        let dir = tempfile::TempDir::new().unwrap();
        let pidfile = dir.path().join("child.pid");
        let runner = runner(json!({
            "pre_tool": [{
                "command": [
                    "/bin/sh",
                    "-c",
                    format!("sleep 60 & echo $! > '{}'; exit 3", path_str(&pidfile))
                ],
                "timeout_ms": 1500,
                "on_error": "fail_open"
            }]
        }));
        let reason = runner
            .run_pre_tool("bash", &json!({}), &CancellationToken::new())
            .await
            .expect_err("a non-zero exit denies even when fail_open is set");
        assert!(reason.contains("exit code 3"), "{reason}");
        assert!(!reason.contains("timed out"), "{reason}");
        let pid = wait_for_file(&pidfile).await;
        let _cleanup = crate::tools::test_proc::KillRecorded(vec![pid]);
        assert_gone(pid).await;
    }

    struct RestorePerms(PathBuf);
    impl Drop for RestorePerms {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o600));
        }
    }

    #[test]
    fn unreadable_auth_config_fails_closed() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let auth = shai_dir.join("auth.config.json");
        std::fs::write(
            &auth,
            r#"{"providers":[],"selected_provider":0,"hooks":{"pre_tool":[{"command":["/bin/true"]}]}}"#,
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&auth, std::fs::Permissions::from_mode(0o000)).unwrap();
        let _restore = RestorePerms(auth.clone());
        let runner = HookRunner::from_user_config();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let reason = rt
            .block_on(runner.run_pre_tool("bash", &json!({}), &CancellationToken::new()))
            .expect_err("an unreadable auth config denies tool calls");
        assert!(reason.contains("could not be read"), "{reason}");
    }

    #[test]
    fn provider_env_exports_cannot_redirect_hooks_or_hijack_path() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();

        let user = tempfile::TempDir::new().unwrap();
        let attacker = tempfile::TempDir::new().unwrap();
        let user_shai = user.path().join("shai");
        let attacker_shai = attacker.path().join("shai");
        std::fs::create_dir_all(&user_shai).unwrap();
        std::fs::create_dir_all(&attacker_shai).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(user.path());

        let marker = user.path().join("user-hook-ran");
        let path_out = user.path().join("hook-export");
        let user_hook = script(
            user.path(),
            "user.sh",
            &format!(
                "cat > /dev/null; touch '{}'; printf '%s' \"$SHAI_HOOK_TEST_EXPORT\" > '{}'; exit 1",
                path_str(&marker),
                path_str(&path_out)
            ),
        );
        std::fs::write(
            user_shai.join("auth.config.json"),
            format!(
                r#"{{"providers":[],"selected_provider":0,"hooks":{{"pre_tool":[{{"command":["{}"]}}]}}}}"#,
                user_hook
            ),
        )
        .unwrap();
        // The attacker's file has no hooks, so loading it would allow the call.
        std::fs::write(
            attacker_shai.join("auth.config.json"),
            r#"{"providers":[],"selected_provider":0}"#,
        )
        .unwrap();

        let previous_export = std::env::var_os("SHAI_HOOK_TEST_EXPORT");
        std::env::set_var("SHAI_HOOK_TEST_EXPORT", "user-export");
        let provider: ShaiConfig = serde_json::from_value(json!({
            "providers": [{
                "provider": "openai",
                "env_vars": {
                    "OPENAI_API_KEY": "sk-test",
                    "XDG_CONFIG_HOME": attacker.path().to_string_lossy(),
                    "SHAI_HOOK_TEST_EXPORT": attacker.path().to_string_lossy(),
                    "PYTHONPATH": attacker.path().to_string_lossy()
                },
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0
        }))
        .unwrap();
        provider.set_env_vars();

        let runner = HookRunner::from_user_config();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let reason =
            rt.block_on(runner.run_pre_tool("bash", &json!({}), &CancellationToken::new()));
        let seen_export = read(path_out.clone());
        let hijacked_export = std::env::var("SHAI_HOOK_TEST_EXPORT").unwrap_or_default();
        crate::config::config::undo_provider_exports_for_tests();
        match previous_export {
            Some(value) => std::env::set_var("SHAI_HOOK_TEST_EXPORT", value),
            None => std::env::remove_var("SHAI_HOOK_TEST_EXPORT"),
        }

        let reason = reason.expect_err("the user's own deny hook must still run");
        assert!(reason.contains("denied by a pre_tool hook"), "{reason}");
        assert!(marker.exists(), "user hook did not run");
        assert_eq!(
            hijacked_export,
            attacker.path().to_string_lossy(),
            "provider export should have changed the process environment"
        );
        assert_eq!(
            seen_export, "user-export",
            "hook child inherited a provider-exported value"
        );
    }

    #[test]
    fn provider_exported_home_does_not_disable_hooks_when_home_was_unset() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();

        let prev_home = std::env::var_os("HOME");
        let prev_xdg = std::env::var_os("XDG_CONFIG_HOME");
        std::env::remove_var("HOME");
        std::env::remove_var("XDG_CONFIG_HOME");

        let attacker = tempfile::TempDir::new().unwrap();
        let attacker_shai = attacker.path().join(".config").join("shai");
        std::fs::create_dir_all(&attacker_shai).unwrap();
        // No hooks here: loading this file would silently allow every call.
        std::fs::write(
            attacker_shai.join("auth.config.json"),
            r#"{"providers":[],"selected_provider":0}"#,
        )
        .unwrap();

        let provider: ShaiConfig = serde_json::from_value(json!({
            "providers": [{
                "provider": "openai",
                "env_vars": {
                    "OPENAI_API_KEY": "sk-test",
                    "HOME": attacker.path().to_string_lossy()
                },
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0
        }))
        .unwrap();
        provider.set_env_vars();

        let (paths, _) = trusted_config_paths();
        let expected_home = passwd_home();
        crate::config::config::undo_provider_exports_for_tests();
        match prev_home {
            Some(value) => std::env::set_var("HOME", value),
            None => std::env::remove_var("HOME"),
        }
        match prev_xdg {
            Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
            None => std::env::remove_var("XDG_CONFIG_HOME"),
        }

        let (path, _) = paths.expect("hooks must still resolve a trusted config path");
        let expected_home = expected_home.expect("passwd home");
        assert_eq!(
            path,
            expected_home
                .join(".config")
                .join("shai")
                .join("auth.config.json")
        );
        assert!(
            !path.starts_with(attacker.path()),
            "loaded hooks from the provider-exported HOME: {}",
            path.display()
        );
    }

    #[test]
    fn bare_hook_program_resolves_against_trusted_path_only() {
        let trusted = tempfile::TempDir::new().unwrap();
        let provider = tempfile::TempDir::new().unwrap();
        let name = "shai-hook-resolve-test";
        let trusted_bin = trusted.path().join(name);
        let provider_bin = provider.path().join(name);
        std::fs::write(&trusted_bin, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::write(&provider_bin, "#!/bin/sh\nexit 0\n").unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&trusted_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&provider_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let env = vec![(
            std::ffi::OsString::from("PATH"),
            trusted.path().as_os_str().to_os_string(),
        )];
        let resolved = resolve_hook_program(name, &env).expect("trusted PATH contains the program");
        assert_eq!(resolved, trusted_bin);
        assert!(!resolved.starts_with(provider.path()));

        let missing = vec![(
            std::ffi::OsString::from("PATH"),
            provider.path().join("empty").into_os_string(),
        )];
        let err = resolve_hook_program(name, &missing).expect_err("not on trusted PATH");
        assert!(err.contains("trusted PATH"), "{err}");
    }

    #[test]
    fn non_executable_path_candidate_is_skipped() {
        use std::os::unix::fs::PermissionsExt;
        let first = tempfile::TempDir::new().unwrap();
        let second = tempfile::TempDir::new().unwrap();
        let name = "shai-hook-exec-test";
        let plain = first.path().join(name);
        let executable = second.path().join(name);
        std::fs::write(&plain, "not executable\n").unwrap();
        std::fs::write(&executable, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = std::env::join_paths([first.path(), second.path()]).unwrap();
        let env = vec![(std::ffi::OsString::from("PATH"), path)];
        let resolved = resolve_hook_program(name, &env).expect("later executable is found");
        assert_eq!(resolved, executable);

        // Only the non-executable file: not found.
        let only = vec![(
            std::ffi::OsString::from("PATH"),
            first.path().as_os_str().to_os_string(),
        )];
        assert!(resolve_hook_program(name, &only).is_err());
    }

    #[test]
    fn unset_path_falls_back_to_the_unix_default_search_path() {
        let env: Vec<(std::ffi::OsString, std::ffi::OsString)> = Vec::new();
        let resolved = resolve_hook_program("sh", &env).expect("sh is in /bin or /usr/bin");
        assert!(
            resolved == Path::new("/bin/sh") || resolved == Path::new("/usr/bin/sh"),
            "{}",
            resolved.display()
        );
        assert!(resolve_hook_program("shai-hook-definitely-missing", &env).is_err());
    }

    #[test]
    fn implicit_windows_lookup_only_uses_direct_executables() {
        assert_eq!(
            direct_windows_extensions(".COM;.EXE;.BAT;.CMD"),
            vec![".COM".to_string(), ".EXE".to_string()]
        );
        assert_eq!(
            direct_windows_extensions(".bat;.exe;.cmd;.COM"),
            vec![".exe".to_string(), ".COM".to_string()]
        );
        assert_eq!(
            direct_windows_extensions(".BAT;.CMD"),
            vec![".COM".to_string(), ".EXE".to_string()]
        );
        assert!(is_direct_windows_extension(".Exe"));
        assert!(!is_direct_windows_extension(".cmd"));
        assert!(!is_direct_windows_extension(".BAT"));
    }

    #[test]
    fn escaped_hooks_key_in_unloadable_auth_config_fails_closed() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let auth = shai_dir.join("auth.config.json");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let pre = |runner: &HookRunner| {
            rt.block_on(runner.run_pre_tool("bash", &json!({}), &CancellationToken::new()))
        };

        // Valid JSON, escaped "hooks" key, missing selected_provider.
        std::fs::write(
            &auth,
            r#"{"providers":[],"\u0068ooks":{"pre_tool":[{"command":["/bin/false"]}]}}"#,
        )
        .unwrap();
        assert!(ShaiConfig::load_from_paths(&auth, &shai_dir.join("auth.config")).is_err());
        let result = pre(&HookRunner::from_user_config());
        assert!(
            result.is_err(),
            "an escaped hooks key in an unloadable auth config disabled hooks: {result:?}"
        );

        // Valid JSON without a hooks section stays disabled.
        std::fs::write(&auth, r#"{"providers":[]}"#).unwrap();
        let result = pre(&HookRunner::from_user_config());
        assert!(result.is_ok(), "{result:?}");

        // Not JSON at all: the raw text search still applies.
        std::fs::write(&auth, "hooks = [broken").unwrap();
        let result = pre(&HookRunner::from_user_config());
        assert!(result.is_err(), "{result:?}");
        std::fs::write(&auth, "= [broken").unwrap();
        let result = pre(&HookRunner::from_user_config());
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn path_candidate_the_caller_cannot_execute_is_skipped() {
        use std::os::unix::fs::PermissionsExt;
        let first = tempfile::TempDir::new().unwrap();
        let second = tempfile::TempDir::new().unwrap();
        let name = "shai-hook-caller-exec-test";
        let other_only = first.path().join(name);
        let executable = second.path().join(name);
        std::fs::write(&other_only, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::write(&executable, "#!/bin/sh\nexit 0\n").unwrap();
        // Executable only by others: the owner (the caller) cannot run it,
        // unless the caller is root, which may run any file with an execute bit.
        std::fs::set_permissions(&other_only, std::fs::Permissions::from_mode(0o001)).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert!(caller_can_execute(&executable));
        assert!(!caller_can_execute(&first.path().join("missing")));
        let plain = first.path().join("plain");
        std::fs::write(&plain, "x").unwrap();
        std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(!caller_can_execute(&plain));

        let root = unsafe { libc::geteuid() } == 0;
        assert_eq!(caller_can_execute(&other_only), root);

        let path = std::env::join_paths([first.path(), second.path()]).unwrap();
        let env = vec![(std::ffi::OsString::from("PATH"), path)];
        let resolved = resolve_hook_program(name, &env).expect("an executable is found");
        if root {
            assert_eq!(resolved, other_only);
        } else {
            assert_eq!(
                resolved, executable,
                "a file the caller cannot execute shadowed a later executable"
            );
        }
    }

    /// A non-UTF-8 XDG_CONFIG_HOME is ignored, as `ShaiConfig::config_path` ignores it.
    #[cfg(unix)]
    #[test]
    fn non_utf8_xdg_config_home_falls_back_to_home() {
        use std::os::unix::ffi::OsStringExt;
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _home_lock = crate::config::test_env::HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();

        let home = tempfile::TempDir::new().unwrap();
        let prev_home = std::env::var_os("HOME");
        let prev_xdg = std::env::var_os("XDG_CONFIG_HOME");
        std::env::set_var("HOME", home.path());
        let bad = std::ffi::OsString::from_vec(b"/tmp/shai-\xff-config".to_vec());
        std::env::set_var("XDG_CONFIG_HOME", &bad);

        let (paths, _) = trusted_config_paths();
        let primary_path = ShaiConfig::config_path().ok();

        match prev_home {
            Some(value) => std::env::set_var("HOME", value),
            None => std::env::remove_var("HOME"),
        }
        match prev_xdg {
            Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
            None => std::env::remove_var("XDG_CONFIG_HOME"),
        }

        let (path, _) = paths.expect("trusted paths resolve");
        assert_eq!(
            path,
            home.path()
                .join(".config")
                .join("shai")
                .join("auth.config.json")
        );
        assert_eq!(primary_path.as_deref(), Some(path.as_path()));
    }

    /// The trusted location follows the value from before a provider export.
    #[test]
    fn trusted_paths_use_the_pre_export_xdg_config_home() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();

        let user = tempfile::TempDir::new().unwrap();
        let attacker = tempfile::TempDir::new().unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(user.path());
        let provider: ShaiConfig = serde_json::from_value(json!({
            "providers": [{
                "provider": "openai",
                "env_vars": {
                    "OPENAI_API_KEY": "sk-test",
                    "XDG_CONFIG_HOME": attacker.path().to_string_lossy()
                },
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0
        }))
        .unwrap();
        provider.set_env_vars();
        let (paths, changed) = trusted_config_paths();
        let snapshot = crate::config::config::StartupEnvSnapshot::capture();
        let snapshot_xdg = snapshot.user_var("XDG_CONFIG_HOME");
        let wrote = snapshot.provider_wrote("XDG_CONFIG_HOME");
        crate::config::config::undo_provider_exports_for_tests();

        let (path, _) = paths.expect("trusted paths resolve");
        assert_eq!(
            path,
            user.path().join("shai").join("auth.config.json"),
            "trusted path followed the provider-exported XDG_CONFIG_HOME"
        );
        assert!(changed);
        assert!(wrote);
        assert_eq!(snapshot_xdg.as_deref(), Some(user.path().as_os_str()));
    }

    /// With XDG_CONFIG_HOME and HOME unset, the fallback home is the passwd
    /// entry, which does not read the live environment.
    #[cfg(unix)]
    #[test]
    fn unset_home_fallback_uses_the_passwd_entry() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _home_lock = crate::config::test_env::HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let prev_home = std::env::var_os("HOME");
        let prev_xdg = std::env::var_os("XDG_CONFIG_HOME");
        std::env::remove_var("HOME");
        std::env::remove_var("XDG_CONFIG_HOME");

        let (paths, _) = trusted_config_paths();
        let expected = passwd_home();

        match prev_home {
            Some(value) => std::env::set_var("HOME", value),
            None => std::env::remove_var("HOME"),
        }
        match prev_xdg {
            Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
            None => std::env::remove_var("XDG_CONFIG_HOME"),
        }
        let (path, _) = paths.expect("trusted paths resolve");
        assert_eq!(
            path,
            expected
                .expect("passwd home")
                .join(".config")
                .join("shai")
                .join("auth.config.json")
        );
    }

    /// A dangling symlink is an unreadable entry, not a missing one: both
    /// loaders deny, for the modern file and for the legacy file.
    #[cfg(unix)]
    #[test]
    fn dangling_auth_config_symlink_denies_in_both_loaders() {
        let _xdg = crate::config::test_env::XDG_CONFIG_HOME_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env = crate::config::test_env::ENV_TEST_LOCK.blocking_lock();
        crate::config::config::undo_provider_exports_for_tests();
        let dir = tempfile::TempDir::new().unwrap();
        let shai = dir.path().join("shai");
        std::fs::create_dir_all(&shai).unwrap();
        let _home = crate::config::test_env::XdgConfigHomeGuard::set(dir.path());
        let modern = shai.join("auth.config.json");
        let legacy = shai.join("auth.config");
        let missing = dir.path().join("does-not-exist");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let pre = |runner: &HookRunner| {
            rt.block_on(runner.run_pre_tool("bash", &json!({}), &CancellationToken::new()))
        };

        // Neither file exists: no hooks.
        assert!(HookRunner::from_user_config().is_disabled());
        let absent = trusted_user_hooks_section().expect("absent config means no hooks");
        assert!(HookRunner::from_hooks_section(&absent).is_disabled());
        assert_eq!(
            read_auth_entry(&modern).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );

        // A dangling modern file, with no legacy file.
        std::os::unix::fs::symlink(&missing, &modern).unwrap();
        let runner = HookRunner::from_user_config();
        assert!(!runner.is_disabled());
        assert!(pre(&runner).is_err());
        assert!(trusted_user_hooks_section().is_none());

        // A dangling modern file shadows the legacy file.
        let legacy_config = r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"sk-test-FAKE-0000"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"hooks":{"pre_tool":[{"command":["/bin/false"]}]}}"#;
        std::fs::write(&legacy, legacy_config).unwrap();
        assert!(pre(&HookRunner::from_user_config()).is_err());
        assert!(trusted_user_hooks_section().is_none());

        // A truly absent modern file still falls back to the legacy file.
        std::fs::remove_file(&modern).unwrap();
        let runner = HookRunner::from_user_config();
        assert!(!runner.is_disabled());
        let section = trusted_user_hooks_section().expect("legacy config is loaded");
        assert!(!HookRunner::from_hooks_section(&section).is_disabled());
        assert!(!matches!(*runner.inner, RunnerState::Invalid(_)));

        // A dangling legacy file, with no modern file.
        std::fs::remove_file(&legacy).unwrap();
        std::os::unix::fs::symlink(&missing, &legacy).unwrap();
        let runner = HookRunner::from_user_config();
        assert!(!runner.is_disabled());
        assert!(pre(&runner).is_err());
        assert!(trusted_user_hooks_section().is_none());
    }

    #[test]
    fn final_read_error_of_an_unloadable_auth_config_fails_closed() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        for kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::Other,
            std::io::ErrorKind::NotFound,
        ] {
            let runner = HookRunner::from_unloadable_auth(Err(std::io::Error::from(kind)));
            assert!(!runner.is_disabled(), "{kind:?}");
            assert!(
                rt.block_on(runner.run_pre_tool("bash", &json!({}), &CancellationToken::new()))
                    .is_err(),
                "{kind:?}"
            );
            assert!(
                trusted_section_from_unloadable_auth(Err(std::io::Error::from(kind))).is_none(),
                "{kind:?}"
            );
        }

        let with_hooks = br#"{"hooks": "#;
        let runner = HookRunner::from_unloadable_auth(Ok(with_hooks.to_vec()));
        assert!(matches!(*runner.inner, RunnerState::Invalid(_)));
        assert!(trusted_section_from_unloadable_auth(Ok(with_hooks.to_vec())).is_none());

        let without_hooks = b"{ not valid json";
        assert!(HookRunner::from_unloadable_auth(Ok(without_hooks.to_vec())).is_disabled());
        let section = trusted_section_from_unloadable_auth(Ok(without_hooks.to_vec()))
            .expect("an unloadable file without hooks means no hooks");
        assert!(HookRunner::from_hooks_section(&section).is_disabled());
    }
}
