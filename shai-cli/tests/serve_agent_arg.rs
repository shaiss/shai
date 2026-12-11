// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! `shai serve <agent>` must validate the named agent before binding.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn shai_serve_exits_2_when_named_agent_is_missing() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
    )
    .unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_shai"));
    command
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "missing-agent",
        ])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir.path().join("home"))
        .env("XDG_CONFIG_HOME", &config_home)
        .env("NO_COLOR", "1")
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("ALL_PROXY", "http://127.0.0.1:9")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command.spawn().expect("the shai binary should start");
    let started = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if started.elapsed() > Duration::from_secs(3) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("shai serve missing-agent did not exit; agent argument was ignored");
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout={} stderr={stderr}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        stderr.contains("missing-agent"),
        "expected error mentioning missing-agent, got stderr={stderr}"
    );
}

#[test]
fn shai_serve_starts_with_valid_named_agent() {
    use std::io::{BufRead, BufReader};

    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    let shai_dir = config_home.join("shai");
    let agents_dir = shai_dir.join("agents");
    std::fs::create_dir_all(&agents_dir).unwrap();
    std::fs::write(
        shai_dir.join("auth.config.json"),
        r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
    )
    .unwrap();
    std::fs::write(
        agents_dir.join("reviewer.config.json"),
        r#"{"name":"reviewer","description":"test reviewer agent"}"#,
    )
    .unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_shai"));
    command
        .args(["serve", "--host", "127.0.0.1", "--port", "0", "reviewer"])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir.path().join("home"))
        .env("XDG_CONFIG_HOME", &config_home)
        .env("NO_COLOR", "1")
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("ALL_PROXY", "http://127.0.0.1:9")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command.spawn().expect("the shai binary should start");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader_thread = std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if tx.send(Ok(line.clone())).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(err));
                    break;
                }
            }
        }
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut seen_default_agent = false;
    let mut seen_listening = false;
    let mut collected = String::new();
    let mut timed_out = false;
    let mut read_err = None;

    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            timed_out = true;
            break;
        };
        match rx.recv_timeout(remaining) {
            Ok(Ok(line)) => {
                collected.push_str(&line);
                if line.contains("Default agent:") && line.contains("reviewer") {
                    seen_default_agent = true;
                }
                if line.contains("Server starting on") {
                    seen_listening = true;
                    break;
                }
            }
            Ok(Err(err)) => {
                read_err = Some(err);
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                timed_out = true;
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    let _ = child.kill();
    let _ = child.wait();
    drop(rx);
    let _ = reader_thread.join();

    if let Some(err) = read_err {
        panic!("failed reading serve stdout: {err}");
    }
    assert!(
        !timed_out && seen_default_agent && seen_listening,
        "timed_out={timed_out}; expected Default agent: reviewer and Server starting on; stdout={collected}"
    );
}

fn write_agent(config_home: &std::path::Path, name: &str, body: &str) {
    let agents = config_home.join("shai").join("agents");
    std::fs::create_dir_all(&agents).unwrap();
    std::fs::write(agents.join(format!("{name}.config.json")), body).unwrap();
}

const KEYED_OPENAI_AGENT: &str = r#"{"name":"reviewer","description":"keyed","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":"file-k"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#;
const KEYLESS_OPENAI_AGENT: &str = r#"{"name":"reviewer","description":"keyless","llm_provider":{"provider":"openai","env_vars":{},"model":"gpt-4o","tool_method":"FunctionCall"}}"#;
const ANON_OVH_AGENT: &str = r#"{"name":"reviewer","description":"anon","llm_provider":{"provider":"ovhcloud","env_vars":{},"model":"qwen3-32b","tool_method":"FunctionCall"}}"#;
const CROSS_KEY_OVH_AGENT: &str = r#"{"name":"reviewer","description":"cross","llm_provider":{"provider":"ovhcloud","env_vars":{"OPENAI_API_KEY":"x"},"model":"qwen3-32b","tool_method":"FunctionCall"}}"#;
const WRONG_KEY_OPENAI_AGENT: &str = r#"{"name":"reviewer","description":"wrong","llm_provider":{"provider":"openai","env_vars":{"ANTHROPIC_API_KEY":"x"},"model":"gpt-4o","tool_method":"FunctionCall"}}"#;
const WHITESPACE_OVH_KEY_AGENT: &str = r#"{"name":"reviewer","description":"blank-ovh","llm_provider":{"provider":"ovhcloud","env_vars":{"OVH_API_KEY":"  "},"model":"qwen3-32b","tool_method":"FunctionCall"}}"#;
const EMPTY_OPENAI_KEY_AGENT: &str = r#"{"name":"reviewer","description":"empty-openai","llm_provider":{"provider":"openai","env_vars":{"OPENAI_API_KEY":""},"model":"gpt-4o","tool_method":"FunctionCall"}}"#;
const KEYED_PRIMARY: &str = r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#;

fn serve_command(
    dir: &tempfile::TempDir,
    config_home: &std::path::Path,
    extra_env: &[(&str, &str)],
) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_shai"));
    command
        .args(["serve", "--host", "127.0.0.1", "--port", "0", "reviewer"])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir.path().join("home"))
        .env("XDG_CONFIG_HOME", config_home)
        .env("NO_COLOR", "1")
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("ALL_PROXY", "http://127.0.0.1:9")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command
}

fn wait_for_serve_start(child: &mut std::process::Child) -> (bool, bool, String, bool) {
    use std::io::{BufRead, BufReader};

    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader_thread = std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if tx.send(line.clone()).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut seen_default_agent = false;
    let mut seen_listening = false;
    let mut collected = String::new();
    let mut timed_out = false;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            timed_out = true;
            break;
        };
        match rx.recv_timeout(remaining) {
            Ok(line) => {
                collected.push_str(&line);
                if line.contains("Default agent:") && line.contains("reviewer") {
                    seen_default_agent = true;
                }
                if line.contains("Server starting on") {
                    seen_listening = true;
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                timed_out = true;
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    drop(rx);
    let _ = reader_thread.join();
    (seen_default_agent, seen_listening, collected, timed_out)
}

fn serve_must_exit_2(mut command: Command, expect_in_stderr: &str) {
    let mut child = command.spawn().expect("the shai binary should start");
    let started = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if started.elapsed() > Duration::from_secs(3) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("shai serve did not exit before binding; the default agent was not gated");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout={stdout} stderr={stderr}"
    );
    assert!(
        !stdout.contains("Server starting on") && !stderr.contains("Server starting on"),
        "serve must not bind before refusing: stdout={stdout} stderr={stderr}"
    );
    assert!(
        stderr.contains(expect_in_stderr),
        "expected stderr to contain {expect_in_stderr:?}, got stderr={stderr}"
    );
}

#[test]
fn shai_serve_starts_with_a_keyed_named_agent_when_primary_auth_is_missing_under_deny() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    write_agent(&config_home, "reviewer", KEYED_OPENAI_AGENT);

    let mut child = serve_command(&dir, &config_home, &[("SHAI_ANONYMOUS_FALLBACK", "deny")])
        .spawn()
        .expect("the shai binary should start");
    let (seen_default_agent, seen_listening, collected, timed_out) =
        wait_for_serve_start(&mut child);
    assert!(
        !timed_out && seen_default_agent && seen_listening,
        "timed_out={timed_out}; expected Default agent: reviewer and Server starting on under deny with no primary; stdout={collected}"
    );
}

#[test]
fn shai_serve_exits_2_for_a_keyless_named_agent_under_deny_even_with_an_env_key() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        KEYED_PRIMARY,
    )
    .unwrap();
    write_agent(&config_home, "reviewer", KEYLESS_OPENAI_AGENT);

    serve_must_exit_2(
        serve_command(
            &dir,
            &config_home,
            &[
                ("SHAI_ANONYMOUS_FALLBACK", "deny"),
                ("OPENAI_API_KEY", "env-only-key"),
            ],
        ),
        "Anonymous fallback is disabled",
    );
}

#[test]
fn shai_serve_exits_2_for_an_anonymous_named_agent_under_deny_even_with_an_env_ovh_key() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        KEYED_PRIMARY,
    )
    .unwrap();
    write_agent(&config_home, "reviewer", ANON_OVH_AGENT);

    serve_must_exit_2(
        serve_command(
            &dir,
            &config_home,
            &[
                ("SHAI_ANONYMOUS_FALLBACK", "deny"),
                ("OVH_API_KEY", "env-only-ovh-key"),
            ],
        ),
        "Anonymous fallback is disabled",
    );
}

#[test]
fn shai_serve_exits_2_for_a_keyed_named_agent_when_the_fallback_setting_is_invalid() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    write_agent(&config_home, "reviewer", KEYED_OPENAI_AGENT);

    serve_must_exit_2(
        serve_command(&dir, &config_home, &[("SHAI_ANONYMOUS_FALLBACK", "bogus")]),
        r#"expected "prompt" or "deny""#,
    );
}

#[test]
fn shai_serve_exits_2_for_an_ovhcloud_named_agent_under_deny_when_its_only_key_is_unrelated_even_with_an_env_ovh_key(
) {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        KEYED_PRIMARY,
    )
    .unwrap();
    write_agent(&config_home, "reviewer", CROSS_KEY_OVH_AGENT);

    serve_must_exit_2(
        serve_command(
            &dir,
            &config_home,
            &[
                ("SHAI_ANONYMOUS_FALLBACK", "deny"),
                ("OVH_API_KEY", "env-only-ovh-key"),
            ],
        ),
        "Anonymous fallback is disabled",
    );
}

#[test]
fn shai_serve_exits_2_for_a_non_ovh_named_agent_under_deny_when_its_only_key_has_the_wrong_name() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        KEYED_PRIMARY,
    )
    .unwrap();
    write_agent(&config_home, "reviewer", WRONG_KEY_OPENAI_AGENT);

    serve_must_exit_2(
        serve_command(
            &dir,
            &config_home,
            &[
                ("SHAI_ANONYMOUS_FALLBACK", "deny"),
                ("OPENAI_API_KEY", "env-only-openai-key"),
            ],
        ),
        "Anonymous fallback is disabled",
    );
}

#[test]
fn shai_serve_exits_2_for_an_ovhcloud_named_agent_under_deny_when_its_own_key_is_whitespace_only() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        KEYED_PRIMARY,
    )
    .unwrap();
    write_agent(&config_home, "reviewer", WHITESPACE_OVH_KEY_AGENT);

    serve_must_exit_2(
        serve_command(
            &dir,
            &config_home,
            &[
                ("SHAI_ANONYMOUS_FALLBACK", "deny"),
                ("OVH_API_KEY", "env-only-ovh-key"),
            ],
        ),
        "Anonymous fallback is disabled",
    );
}

#[test]
fn shai_serve_exits_2_for_a_non_ovh_named_agent_under_deny_when_its_own_key_is_empty() {
    let dir = tempfile::TempDir::new().unwrap();
    let config_home = dir.path().join("config");
    std::fs::create_dir_all(config_home.join("shai")).unwrap();
    std::fs::write(
        config_home.join("shai").join("auth.config.json"),
        KEYED_PRIMARY,
    )
    .unwrap();
    write_agent(&config_home, "reviewer", EMPTY_OPENAI_KEY_AGENT);

    serve_must_exit_2(
        serve_command(
            &dir,
            &config_home,
            &[
                ("SHAI_ANONYMOUS_FALLBACK", "deny"),
                ("OPENAI_API_KEY", "env-only-openai-key"),
            ],
        ),
        "Anonymous fallback is disabled",
    );
}
