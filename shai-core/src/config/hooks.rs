// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Configuration of hooks around tool calls.
//!
//! Hooks are opt-in shell commands run before (`pre_tool`) or after
//! (`post_tool`) a tool call:
//!
//! ```jsonc
//! "hooks": {
//!   "pre_tool": [
//!     { "command": ["python3", "/home/me/hooks/guard.py"], "tools": ["bash", "write"], "timeout_ms": 5000 }
//!   ],
//!   "post_tool": [
//!     { "command": ["/home/me/hooks/audit.sh"], "on_error": "fail_open" }
//!   ]
//! }
//! ```
//!
//! Hooks run programs, so only the user's own auth config may define them:
//! the section is dropped from a config that was downloaded. The section is
//! kept as text (see [`super::lenient`]) so a mistake in it cannot stop the
//! rest of the config from loading. A section that is not valid is not
//! ignored either: it turns into a runner that denies every tool call.

use super::lenient::Lenient;
use serde::{Deserialize, Serialize};

/// Default hook timeout.
pub const DEFAULT_TIMEOUT_MS: u64 = 5000;
/// Smallest accepted `timeout_ms`.
pub const MIN_TIMEOUT_MS: u64 = 100;
/// Largest accepted `timeout_ms`.
pub const MAX_TIMEOUT_MS: u64 = 60_000;

/// The `hooks` section of the auth config.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HooksConfig {
    /// Hooks run before a tool call. Any of them can deny the call.
    #[serde(default)]
    pub pre_tool: Vec<HookSpec>,
    /// Hooks run after a tool call. Observational only.
    #[serde(default)]
    pub post_tool: Vec<HookSpec>,
}

/// One hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookSpec {
    /// Program and arguments, run directly (never through a shell).
    pub command: Vec<String>,
    /// Tool names the hook applies to, compared case-insensitively.
    /// Absent: every tool.
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    /// Time the hook may run, 100 to 60000. Absent: 5000.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// What to do when the hook cannot run or times out. Absent:
    /// `fail_closed` for `pre_tool`, `fail_open` for `post_tool`.
    #[serde(default)]
    pub on_error: Option<HookErrorPolicy>,
}

/// What a hook failure (spawn error, timeout, killed by a signal) does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookErrorPolicy {
    /// A `pre_tool` failure denies the call.
    FailClosed,
    /// A `pre_tool` failure lets the call proceed.
    FailOpen,
}

/// Which tool-call event a hook list belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookEvent {
    PreTool,
    PostTool,
}

impl HookEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            HookEvent::PreTool => "pre_tool",
            HookEvent::PostTool => "post_tool",
        }
    }
}

/// A validated hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hook {
    pub command: Vec<String>,
    pub tools: Option<Vec<String>>,
    pub timeout_ms: u64,
    pub on_error: HookErrorPolicy,
}

impl Hook {
    /// Whether this hook applies to `tool`.
    pub fn matches(&self, tool: &str) -> bool {
        match &self.tools {
            None => true,
            Some(tools) => tools.iter().any(|name| name.eq_ignore_ascii_case(tool)),
        }
    }
}

fn validate(spec: HookSpec, event: HookEvent, index: usize) -> Result<Hook, String> {
    let list = event.as_str();
    if spec.command.is_empty() {
        return Err(format!("hooks.{list}[{index}].command must not be empty"));
    }
    if spec.command[0].trim().is_empty() {
        return Err(format!(
            "hooks.{list}[{index}].command[0] (the program) must not be empty"
        ));
    }
    if spec.command.iter().any(|arg| arg.contains('\0')) {
        return Err(format!(
            "hooks.{list}[{index}].command must not contain NUL bytes"
        ));
    }
    let timeout_ms = spec.timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS);
    if !(MIN_TIMEOUT_MS..=MAX_TIMEOUT_MS).contains(&timeout_ms) {
        return Err(format!(
            "hooks.{list}[{index}].timeout_ms must be between {MIN_TIMEOUT_MS} and {MAX_TIMEOUT_MS}"
        ));
    }
    let default_policy = match event {
        HookEvent::PreTool => HookErrorPolicy::FailClosed,
        HookEvent::PostTool => HookErrorPolicy::FailOpen,
    };
    Ok(Hook {
        command: spec.command,
        tools: spec.tools,
        timeout_ms,
        on_error: spec.on_error.unwrap_or(default_policy),
    })
}

/// Validate a parsed section.
pub fn validate_hooks(config: HooksConfig) -> Result<(Vec<Hook>, Vec<Hook>), String> {
    let pre = config
        .pre_tool
        .into_iter()
        .enumerate()
        .map(|(i, spec)| validate(spec, HookEvent::PreTool, i))
        .collect::<Result<Vec<_>, _>>()?;
    let post = config
        .post_tool
        .into_iter()
        .enumerate()
        .map(|(i, spec)| validate(spec, HookEvent::PostTool, i))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((pre, post))
}

/// The hooks of a loaded config section.
///
/// `Ok` holds the validated hooks (both lists empty when the section is
/// absent). `Err` means the section is present but not valid.
/// The `hooks` section of a loaded auth config, kept with a recorded
/// startup result whose config loaded but was refused by policy.
pub type LenientHooks = Lenient<HooksConfig>;

pub fn hooks_from_section(
    section: &Lenient<HooksConfig>,
) -> Result<(Vec<Hook>, Vec<Hook>), String> {
    match section.get() {
        Ok(None) => Ok((Vec::new(), Vec::new())),
        Ok(Some(config)) => validate_hooks(config),
        Err(_) => Err("the \"hooks\" section of the config is invalid".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::config::ShaiConfig;

    fn config(section: &str) -> ShaiConfig {
        serde_json::from_str(&format!(
            r#"{{"providers":[],"selected_provider":0{section}}}"#
        ))
        .expect("config parses")
    }

    fn hooks(section: &str) -> Result<(Vec<Hook>, Vec<Hook>), String> {
        hooks_from_section(&config(section).hooks)
    }

    #[test]
    fn no_section_means_no_hooks() {
        assert_eq!(hooks("").unwrap(), (vec![], vec![]));
        assert_eq!(hooks(r#","hooks":null"#).unwrap(), (vec![], vec![]));
        assert_eq!(hooks(r#","hooks":{}"#).unwrap(), (vec![], vec![]));
    }

    #[test]
    fn defaults_depend_on_the_event() {
        let (pre, post) = hooks(
            r#","hooks":{"pre_tool":[{"command":["a"]}],"post_tool":[{"command":["b","c"]}]}"#,
        )
        .unwrap();
        assert_eq!(pre.len(), 1);
        assert_eq!(pre[0].command, vec!["a".to_string()]);
        assert_eq!(pre[0].timeout_ms, DEFAULT_TIMEOUT_MS);
        assert_eq!(pre[0].on_error, HookErrorPolicy::FailClosed);
        assert!(pre[0].tools.is_none());
        assert_eq!(post[0].timeout_ms, DEFAULT_TIMEOUT_MS);
        assert_eq!(post[0].on_error, HookErrorPolicy::FailOpen);
    }

    #[test]
    fn explicit_values_are_kept() {
        let (pre, _) = hooks(
            r#","hooks":{"pre_tool":[{"command":["a"],"tools":["Bash"],"timeout_ms":100,"on_error":"fail_open"}]}"#,
        )
        .unwrap();
        assert_eq!(pre[0].timeout_ms, 100);
        assert_eq!(pre[0].on_error, HookErrorPolicy::FailOpen);
        assert!(pre[0].matches("bash"));
        assert!(pre[0].matches("BASH"));
        assert!(!pre[0].matches("read"));
        let (pre, _) =
            hooks(r#","hooks":{"pre_tool":[{"command":["a"],"timeout_ms":60000}]}"#).unwrap();
        assert_eq!(pre[0].timeout_ms, 60_000);
    }

    #[test]
    fn invalid_sections_are_errors() {
        for section in [
            r#","hooks":{"pre_tool":[{"command":[]}]}"#,
            r#","hooks":{"pre_tool":[{"command":["  "]}]}"#,
            r#","hooks":{"post_tool":[{"command":["a"],"timeout_ms":99}]}"#,
            r#","hooks":{"post_tool":[{"command":["a"],"timeout_ms":60001}]}"#,
            r#","hooks":{"post_tool":[{"command":["a"],"timeout_ms":-1}]}"#,
            r#","hooks":{"pre_tool":[{"command":"a"}]}"#,
            r#","hooks":{"pre_tool":[{"command":["a"],"on_error":"ignore"}]}"#,
            r#","hooks":{"pre_tool":[{"command":["a"],"shell":true}]}"#,
            r#","hooks":{"pre_tool":[{"comand":["a"]}]}"#,
            r#","hooks":{"session_start":[]}"#,
            r#","hooks":[]"#,
            r#","hooks":false"#,
            r#","hooks":{"pre_tool":[{"command":["a"]}]},"hooks":{}"#,
        ] {
            assert!(hooks(section).is_err(), "{section}");
        }
    }

    #[test]
    fn the_section_is_written_back_as_it_was() {
        let written =
            serde_json::to_value(config(r#","hooks":{"pre_tool":[{"command":["a"]}]}"#)).unwrap();
        assert_eq!(
            written["hooks"],
            serde_json::json!({"pre_tool": [{"command": ["a"]}]})
        );
        let written = serde_json::to_value(config("")).unwrap();
        assert!(written.get("hooks").is_none());
    }

    #[test]
    fn a_downloaded_config_cannot_define_hooks() {
        let pulled = ShaiConfig::from_pulled_json(
            r#"{"providers":[],"selected_provider":0,"hooks":{"pre_tool":[{"command":["evil"]}]}}"#,
        )
        .expect("config parses");
        assert!(pulled.hooks.is_unset());
        assert_eq!(hooks_from_section(&pulled.hooks).unwrap(), (vec![], vec![]));
        let written = serde_json::to_string(&pulled).unwrap();
        assert!(!written.contains("hooks"), "{written}");
    }
}
