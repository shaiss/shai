#![allow(clippy::module_inception)]
// async_trait-generated futures trip double_must_use on methods returning Result
#![allow(clippy::double_must_use)]
use clap::{Parser, Subcommand};
use crossterm::{
    cursor,
    event::{self, Event, EventStream, KeyCode, KeyEvent, KeyModifiers},
    terminal::{disable_raw_mode, enable_raw_mode},
    ExecutableCommand,
};
use headless::app::AppHeadless;
use session_options::{SessionOptions, SessionStartError};

use console::strip_ansi_codes;
use futures::StreamExt;
use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};
use ringbuffer::RingBuffer;
use shai_core::agent::builder::AgentBuilder;
use shai_core::agent::LoggingConfig;
use shai_core::config::agent::{deny_situation_for_agent, AgentConfig, NamedAgentOwnAuth};
use shai_core::config::anonymous_fallback::{
    confirm_anonymous_fallback, env_anonymous_fallback, evaluate_anonymous_fallback_gate,
    resolve_anonymous_fallback, AnonymousFallbackMode, FallbackGate, FallbackInteraction,
    FallbackSituation, CANCEL_MESSAGE,
};
use shai_core::config::config::ShaiConfig;
use shai_core::config::roles::{PrimaryConfigError, RoleError};
use shai_core::runners::clifixer::fix::clifix;
use shai_llm::LlmClient;
use std::env;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::{interval, sleep};
use tui::auth::AppAuth;
use tui::theme::logo_cyan;
use tui::App;

#[cfg(unix)]
mod fc;
mod headless;
mod import;
mod session_options;
#[cfg(unix)]
mod shell;

#[cfg(unix)]
use fc::history::CommandHistoryExt;
mod tui;

#[cfg(unix)]
use fc::client::ShaiSessionClient;
#[cfg(unix)]
use shell::pty::ShaiPtyManager;
#[cfg(unix)]
use shell::rc::{get_shell, ShellType};

use crate::headless::tools::list_all_tools;

/// Sentinel value for `--restore` used without a session ID (opens the picker).
const RESTORE_PICKER_SENTINEL: &str = "@picker";

/// Parsed `--effort` value. The inner `None` is `auto`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EffortArg(Option<shai_core::tools::task::ThinkingLevel>);

fn parse_effort_arg(value: &str) -> Result<EffortArg, String> {
    shai_core::tools::task::ThinkingLevel::parse(value).map(EffortArg)
}

fn cli_session_effort(cli: &Cli) -> Option<shai_core::tools::task::ThinkingLevel> {
    cli.effort.as_ref().and_then(|effort| effort.0)
}

#[derive(Parser)]
#[command(name = "shai")]
#[command(about = "SHAI - Smart terminal wrapper with advanced features")]
#[command(subcommand_required = false)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
    /// Dump entire trace upon completion (headless mode only)
    #[arg(long, global = true)]
    trace: bool,
    /// the url to pull the default shai config
    #[arg(long)]
    default_shai_config_url: Option<String>,
    /// List all available tools
    #[arg(long)]
    list_tools: bool,
    /// Only allow these tools (comma-separated). With --agent, restricts the agent's tools; its MCP tools are listed as <server>:<tool>
    #[arg(long)]
    tools: Option<String>,
    /// Remove specific tools (comma-separated), also from the --agent's tools (MCP tools as <server>:<tool>)
    #[arg(long)]
    remove: Option<String>,
    /// Headless mode only: allow tools that write files, run bash or use the
    /// network. Without it, headless runs only read-only tools and deny the rest
    #[arg(long)]
    yes: bool,
    /// Set the LLM sampling temperature (default: 0.0)
    #[arg(long)]
    temperature: Option<f32>,
    /// Set the model reasoning effort: auto, off, none, minimal, low, medium, high
    #[arg(long, value_name = "LEVEL", value_parser = parse_effort_arg)]
    effort: Option<EffortArg>,
    /// Show version information
    #[arg(short, long)]
    version: bool,
    /// Restore a previous session by session ID.
    /// Without an ID, opens the session picker (TUI only).
    #[arg(short, long, num_args = 0..=1, default_missing_value = "@picker")]
    restore: Option<String>,
    /// Restore the most recent session automatically
    #[arg(long)]
    latest: bool,
    /// Headless mode with prompt
    #[arg(short, long)]
    prompt: Option<String>,
    /// Use specific agent
    #[arg(short, long)]
    agent: Option<String>,
    /// Interactive mode: pipe input then show TUI with context
    #[arg(short, long)]
    interactive: bool,
    /// Hand the session off to another model after the first edit:
    /// a role name or <provider>/<model> (overrides prewalk.into)
    #[arg(long, value_name = "ROLE_OR_MODEL")]
    prewalk_into: Option<String>,
    /// Have a second model (the "advisor" role) review the agent's steps, read-only
    #[arg(long)]
    advisor: bool,
}

#[derive(Subcommand)]
enum Commands {
    #[cfg(unix)]
    /// Start a PTY session with the specified shell
    On {
        /// Shell to run (defaults to $SHELL or /bin/sh)
        #[arg(short, long)]
        shell: Option<ShellType>,
        /// Suppress shell session restoration messages
        #[arg(long, default_value_t = true)]
        quiet: bool,
    },
    #[cfg(unix)]
    /// Exit the current PTY session
    Off,
    #[cfg(unix)]
    /// Is the session on or not
    Status,
    /// Configure SHAI with your AI provider
    Auth,
    /// Agent management commands
    Agent {
        /// Agent name or "list" to list agents
        name: Option<String>,
    },
    /// Session management commands
    Session {
        /// Session ID or "latest" to restore the most recent session
        id: Option<String>,
    },
    /// List agents, sessions, or skills
    List {
        #[command(subcommand)]
        what: Option<ListTarget>,
    },
    #[cfg(unix)]
    /// Send pre-command hook (before command execution)
    #[command(hide = true)]
    Precmd {
        /// The command that is about to be executed
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    #[cfg(unix)]
    /// Send post-command hook (analyze last command)
    #[command(hide = true)]
    Postcmd {
        /// Exit code of the last command
        exit_code: i32,
        /// The command that was executed (optional)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// Start HTTP server with SSE streaming
    Serve {
        /// Host to bind to (0.0.0.0 for all interfaces, 127.0.0.1 for localhost only)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to bind to
        #[arg(short, long, default_value = "3000")]
        port: u16,
        /// Agent name to serve (optional)
        agent: Option<String>,
        /// Use ephemeral mode (spawn new agent per request)
        #[arg(long)]
        ephemeral: bool,
        /// Maximum number of concurrent sessions (None = unlimited)
        #[arg(long)]
        max_sessions: Option<usize>,
        /// Allow tools that write files, run bash or use the network in every
        /// session. Without it, sessions run only read-only tools and deny the rest
        #[arg(long)]
        yes: bool,
    },
    /// Import configuration from .claude or .cursor into AGENTS.md
    Import {
        /// Overwrite existing AGENTS.md instead of appending
        #[arg(long)]
        overwrite: bool,
    },
}

#[derive(Subcommand)]
enum ListTarget {
    /// List available agents
    Agent,
    /// List saved sessions
    Session,
    /// List available skills
    Skills,
}

/// Whether this invocation starts an agent session, in the TUI or headless.
fn starts_session(cli: &Cli) -> bool {
    match &cli.command {
        None => !cli.list_tools && !cli.version,
        Some(Commands::Agent { name }) => name.as_deref() != Some("list"),
        Some(Commands::Session { .. }) => true,
        Some(_) => false,
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if !matches!(cli.command, Some(Commands::Serve { .. }))
        && (env::var_os("SHAI_LOG_LEVEL").is_some() || env::var_os("SHAI_LOG_FILE").is_some())
    {
        let _ = LoggingConfig::from_env().init();
    }

    let session_starts = starts_session(&cli);
    let default_url = cli.default_shai_config_url.clone();
    let session_effort = cli_session_effort(&cli);

    // Asking for session options where they cannot apply is an error.
    // Resolution itself waits until after the fallback gate (and any
    // allowed starter config), so `--prewalk-into` and `--advisor` can see
    // a just-provisioned config on a fresh profile.
    if !session_starts {
        for (given, flag) in [
            (cli.prewalk_into.is_some(), "--prewalk-into"),
            (cli.advisor, "--advisor"),
        ] {
            if given {
                eprintln!(
                    "error: {} only applies to commands that start an agent session",
                    flag
                );
                std::process::exit(2);
            }
        }
    }

    match cli.command {
        #[cfg(unix)]
        Some(Commands::On { shell, quiet }) => {
            default_config(default_url).await;
            run_pty(shell, quiet)?;
        }
        #[cfg(unix)]
        Some(Commands::Off) => {
            default_config(default_url).await;
            kill_pty()?;
        }
        #[cfg(unix)]
        Some(Commands::Status) => {
            default_config(default_url).await;
            pty_status()?;
        }
        Some(Commands::Auth) => {
            default_config(default_url).await;
            handle_config().await?;
        }
        Some(Commands::Agent { name }) => match name.as_deref() {
            Some("list") => {
                default_config(default_url).await;
                list_agents();
            }
            Some(name) => {
                let session_options = prepare_and_resolve_or_exit(
                    interactive_session_interaction(),
                    Some(name),
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                handle_main(
                    Some(name.to_string()),
                    None,
                    None,
                    session_options,
                    session_effort,
                )
                .await?;
            }
            None => {
                let session_options = prepare_and_resolve_or_exit(
                    interactive_session_interaction(),
                    None,
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                handle_main(
                    None,
                    None,
                    Some(tui::app::InitialModal::AgentPicker),
                    session_options,
                    session_effort,
                )
                .await?;
            }
        },
        Some(Commands::Session { id }) => match id.as_deref() {
            Some("latest") => {
                let restore_id = match shai_core::session::SessionPersist::list_sessions() {
                    Ok(sessions) if !sessions.is_empty() => Some(sessions[0].session_id.clone()),
                    _ => {
                        eprintln!("No previous session found.");
                        return Ok(());
                    }
                };
                let session_options = prepare_and_resolve_or_exit(
                    interactive_session_interaction(),
                    None,
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                handle_main(None, restore_id, None, session_options, session_effort).await?;
            }
            Some(id) => {
                let session_options = prepare_and_resolve_or_exit(
                    interactive_session_interaction(),
                    None,
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                handle_main(
                    None,
                    Some(id.to_string()),
                    None,
                    session_options,
                    session_effort,
                )
                .await?;
            }
            None => {
                let session_options = prepare_and_resolve_or_exit(
                    interactive_session_interaction(),
                    None,
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                handle_main(
                    None,
                    None,
                    Some(tui::app::InitialModal::SessionPicker),
                    session_options,
                    session_effort,
                )
                .await?;
            }
        },
        Some(Commands::List { what }) => {
            default_config(default_url).await;
            match what {
                Some(ListTarget::Agent) => list_agents(),
                Some(ListTarget::Session) => list_sessions(),
                Some(ListTarget::Skills) => list_skills(),
                None => {
                    list_agents();
                    println!();
                    list_sessions();
                    println!();
                    list_skills();
                }
            }
        }
        #[cfg(unix)]
        Some(Commands::Precmd { command }) => {
            default_config(default_url).await;
            let command_str = command.join(" ");
            handle_precmd(command_str)?;
        }
        #[cfg(unix)]
        Some(Commands::Postcmd { exit_code, command }) => {
            let command_str = command.join(" ");
            handle_postcmd(exit_code, command_str, default_url).await?;
        }
        Some(Commands::Serve {
            host,
            port,
            agent,
            ephemeral,
            max_sessions,
            yes,
        }) => {
            // Gate on the default agent serve will actually run (#79), before
            // handle_serve binds the port.
            let startup_primary = prepare_session_or_exit(
                FallbackInteraction::NonInteractive,
                agent.as_deref(),
                default_url,
            )
            .await;
            handle_serve(
                host,
                port,
                agent,
                ephemeral,
                max_sessions,
                yes,
                startup_primary,
            )
            .await?;
        }
        Some(Commands::Import { overwrite }) => {
            default_config(default_url).await;
            handle_import(overwrite)?;
        }
        None => {
            // Check for stdin input
            let stdin_input = if !io::stdin().is_terminal() {
                let mut buffer = String::new();
                io::stdin().read_to_string(&mut buffer)?;
                Some(buffer.trim().to_string()).filter(|s| !s.is_empty())
            } else {
                None
            };

            // Handle --list-tools flag
            if cli.list_tools {
                default_config(default_url).await;
                list_all_tools();
                return Ok(());
            }

            // Handle --version flag
            if cli.version {
                default_config(default_url).await;
                show_version()?;
                return Ok(());
            }

            // Handle --prompt flag (headless mode)
            if let Some(prompt) = cli.prompt {
                if cli.restore.as_deref() == Some(RESTORE_PICKER_SENTINEL) {
                    eprintln!(
                        "--restore without a session ID requires the TUI. \
                         Use --restore <id>, --latest, or `shai session`."
                    );
                    return Ok(());
                }
                let mut messages = vec![prompt];
                if let Some(ref stdin_content) = stdin_input {
                    messages.push(stdin_content.clone());
                }
                let session_options = prepare_and_resolve_or_exit(
                    FallbackInteraction::NonInteractive,
                    cli.agent.as_deref(),
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                if let Err(err) = handle_fix(HeadlessRun {
                    prompt: messages,
                    tools: cli.tools,
                    remove: cli.remove,
                    trace: cli.trace,
                    agent_name: cli.agent,
                    temperature: cli.temperature,
                    effort: session_effort,
                    yes: cli.yes,
                    session_options,
                })
                .await
                {
                    exit_session_error(err);
                }
                return Ok(());
            }

            // Handle piped stdin without --prompt
            if let Some(stdin_content) = stdin_input {
                if cli.restore.as_deref() == Some(RESTORE_PICKER_SENTINEL) {
                    eprintln!(
                        "--restore without a session ID requires the TUI. \
                         Use --restore <id>, --latest, or `shai session`."
                    );
                    return Ok(());
                }
                if cli.interactive {
                    // Interactive mode: show TUI with piped content as initial prompt.
                    // Stdin is not a TTY here, so the gate warns instead of prompting.
                    let session_options = prepare_and_resolve_or_exit(
                        FallbackInteraction::NonInteractive,
                        cli.agent.as_deref(),
                        default_url,
                        cli.prewalk_into.as_deref(),
                        cli.advisor,
                    )
                    .await;
                    handle_main_with_prompt(
                        cli.agent.clone(),
                        stdin_content,
                        session_options,
                        session_effort,
                    )
                    .await?;
                    return Ok(());
                } else {
                    // Headless mode from pipe
                    let session_options = prepare_and_resolve_or_exit(
                        FallbackInteraction::NonInteractive,
                        cli.agent.as_deref(),
                        default_url,
                        cli.prewalk_into.as_deref(),
                        cli.advisor,
                    )
                    .await;
                    if let Err(err) = handle_fix(HeadlessRun {
                        prompt: vec![stdin_content],
                        tools: cli.tools,
                        remove: cli.remove,
                        trace: cli.trace,
                        agent_name: cli.agent,
                        temperature: cli.temperature,
                        effort: session_effort,
                        yes: cli.yes,
                        session_options,
                    })
                    .await
                    {
                        exit_session_error(err);
                    }
                    return Ok(());
                }
            }

            // No input, show TUI
            if cli.restore.as_deref() == Some(RESTORE_PICKER_SENTINEL) {
                // Bare `--restore`: open the session picker
                let session_options = prepare_and_resolve_or_exit(
                    interactive_session_interaction(),
                    cli.agent.as_deref(),
                    default_url,
                    cli.prewalk_into.as_deref(),
                    cli.advisor,
                )
                .await;
                handle_main(
                    cli.agent.clone(),
                    None,
                    Some(tui::app::InitialModal::SessionPicker),
                    session_options,
                    session_effort,
                )
                .await?;
                return Ok(());
            }
            let restore_id = if cli.latest {
                match shai_core::session::SessionPersist::list_sessions() {
                    Ok(sessions) if !sessions.is_empty() => Some(sessions[0].session_id.clone()),
                    _ => {
                        eprintln!("No previous session found.");
                        return Ok(());
                    }
                }
            } else {
                cli.restore.clone()
            };
            let session_options = prepare_and_resolve_or_exit(
                interactive_session_interaction(),
                cli.agent.as_deref(),
                default_url,
                cli.prewalk_into.as_deref(),
                cli.advisor,
            )
            .await;
            handle_main(
                cli.agent.clone(),
                restore_id,
                None,
                session_options,
                session_effort,
            )
            .await?;
        }
    }

    Ok(())
}

async fn default_config(default_config_url: Option<String>) {
    if let Some(env_setting) = env_anonymous_fallback() {
        if resolve_anonymous_fallback(None, Some(&env_setting)).mode == AnonymousFallbackMode::Deny
        {
            return;
        }
    }

    // One look at the config decides. Looking twice could see it broken and
    // then fine, while another process writes it, and fetch a starter config
    // over it.
    match ShaiConfig::load_for_roles() {
        Ok(_) => return,
        // A config file that is there and does not load, the legacy one
        // included, is the user's to fix: it is neither replaced nor shadowed
        // by a starter config. The warning says where it is broken and not
        // what it holds: the parser's own message can quote a value, and the
        // file holds credentials.
        Err(shai_core::config::roles::RoleError::ConfigInvalid { path, reason }) => {
            eprintln!("Warning: failed to load config at {}: {}", path, reason);
            return;
        }
        Err(_) => {}
    }

    let _ = fetch_and_save_default_config(default_config_url).await;
}

async fn fetch_and_save_default_config(default_config_url: Option<String>) -> (ShaiConfig, bool) {
    let default_url = match default_config_url {
        Some(url) => url,
        None => {
            "https://raw.githubusercontent.com/ovh/shai/refs/heads/main/.shai.config".to_string()
        }
    };

    let config = if let Ok(parsed_url) = default_url.parse() {
        ShaiConfig::pull_from_url(parsed_url)
            .await
            .unwrap_or_else(|_| ShaiConfig::default())
    } else {
        ShaiConfig::default()
    };

    let saved = report_starter_save(config.save(), &mut io::stderr());
    (config, saved)
}

/// Write the warning for a starter that could not be saved, if it was not.
/// Returns whether the starter was saved.
fn report_starter_save(saved: Result<(), Box<dyn std::error::Error>>, out: &mut dyn Write) -> bool {
    let ok = saved.is_ok();
    if let Some(warning) = starter_save_warning(saved) {
        let _ = writeln!(out, "{warning}");
    }
    ok
}

/// What to tell the user when the downloaded starter could not be written.
/// It does not say the starter is in use: the policy check that follows can
/// still refuse it. A failed save can leave a partly written or unreadable
/// file behind, so this does not say what the next run will do.
fn starter_save_warning(saved: Result<(), Box<dyn std::error::Error>>) -> Option<String> {
    saved.err().map(|error| {
        format!(
            "Warning: the starter config could not be saved ({error}). Check the config file \
             before the next run; run `shai auth` if it needs to be set up again."
        )
    })
}

/// Said once the startup path has accepted a starter that was not saved.
const UNSAVED_STARTER_NOTICE: &str = "Using the starter config for this run only.";

async fn provision_default_config(
    default_config_url: Option<String>,
    loaded: Option<ShaiConfig>,
    allow_fallback_provision: bool,
    agent_name: Option<&str>,
) -> Result<ShaiConfig, PrimaryConfigError> {
    if let Some(config) = loaded {
        return Ok(config);
    }
    if !allow_fallback_provision {
        return Err(PrimaryConfigError::Missing);
    }
    let (config, saved) = fetch_and_save_default_config(default_config_url).await;
    let accepted = apply_provisioned_snapshot_policy(config, agent_name)?;
    if !saved {
        eprintln!("{UNSAVED_STARTER_NOTICE}");
    }
    Ok(accepted)
}

/// Re-evaluate a just-provisioned starter config. The pre-download gate has
/// already run against the empty profile (prompt by default). If the saved
/// snapshot itself denies anonymous OVH, the first run must refuse the same
/// way a later run would, unless `--agent` names a provider that is keyed
/// from its own file (not the starter and not the process environment).
fn apply_provisioned_snapshot_policy(
    config: ShaiConfig,
    agent_name: Option<&str>,
) -> Result<ShaiConfig, PrimaryConfigError> {
    let env_setting = env_anonymous_fallback();
    let resolution =
        resolve_anonymous_fallback(config.anonymous_fallback.as_deref(), env_setting.as_deref());
    // The strict classifier turns an unreadable named-agent file into a
    // refusal, and only a valid deny policy needs that. An invalid policy is
    // refused by the gate whatever the situation is, and under prompt a
    // malformed agent file is left to the normal loader, as on later runs.
    let situation = if resolution.mode == AnonymousFallbackMode::Deny
        && resolution.invalid.is_none()
    {
        deny_situation_for_agent(Some(&config), agent_name).map_err(PrimaryConfigError::Other)?
    } else {
        fallback_situation(Some(&config), agent_name)
    };
    match evaluate_anonymous_fallback_gate(
        resolution,
        situation,
        FallbackInteraction::NonInteractive,
    ) {
        FallbackGate::Refuse { message, .. } => Err(PrimaryConfigError::Other(message)),
        _ => Ok(config),
    }
}

/// Map a provision result so a deny is a refused `SessionStartError` and
/// reaches `exit_session_error` through every `prepare_session_or_exit` caller.
fn provisioned_session(
    result: Result<ShaiConfig, PrimaryConfigError>,
) -> Result<Result<ShaiConfig, PrimaryConfigError>, SessionStartError> {
    match result {
        Ok(config) => Ok(Ok(config)),
        Err(error) => Err(error.into()),
    }
}

fn interactive_session_interaction() -> FallbackInteraction {
    if io::stdin().is_terminal() {
        FallbackInteraction::InteractiveTty
    } else {
        FallbackInteraction::NonInteractive
    }
}

fn fallback_situation(loaded: Option<&ShaiConfig>, agent_name: Option<&str>) -> FallbackSituation {
    if let Some(name) = agent_name {
        if let Some(anonymous) = AgentConfig::explicit_provider_is_anonymous_ovh(name) {
            return if anonymous {
                FallbackSituation::AnonymousOvh
            } else {
                FallbackSituation::Configured
            };
        }
    }
    match loaded {
        Some(config) if config.selected_is_anonymous_ovh() => FallbackSituation::AnonymousOvh,
        Some(_) => FallbackSituation::Configured,
        None => FallbackSituation::MissingConfig,
    }
}

fn exit_session_error(err: SessionStartError) -> ! {
    // App::run hides the cursor and may enable raw mode, and process::exit
    // skips Terminal drop. Restore both, but only when stdout is a terminal:
    // headless and serve refusals go through here too, and a cursor-show
    // escape has no place in a pipe.
    if io::stdout().is_terminal() {
        let _ = io::stdout().execute(cursor::Show);
        let _ = disable_raw_mode();
    }
    eprintln!("error: {err}");
    std::process::exit(err.exit_code());
}

/// Apply the anonymous-fallback setting before a session starts. On deny, an
/// unreadable config, or an invalid value this returns a typed error with exit
/// code 2 and does not provision a default config or start a network request.
/// Returns the single loaded (or provisioned) primary config snapshot so
/// callers do not re-read `auth.config.json` after the gate passes.
async fn prepare_session(
    interaction: FallbackInteraction,
    agent_name: Option<&str>,
    default_config_url: Option<String>,
) -> Result<Result<ShaiConfig, PrimaryConfigError>, SessionStartError> {
    let loaded = match ShaiConfig::load_for_roles() {
        Ok(config) => Some(config),
        Err(RoleError::ConfigMissing) => None,
        Err(RoleError::ConfigInvalid { path, reason }) => {
            return Err(PrimaryConfigError::Invalid { path, reason }.into());
        }
        Err(other) => {
            return Err(PrimaryConfigError::Other(other.to_string()).into());
        }
    };
    let config_setting = loaded
        .as_ref()
        .and_then(|config| config.anonymous_fallback.as_deref());
    let env_setting = env_anonymous_fallback();
    let resolution = resolve_anonymous_fallback(config_setting, env_setting.as_deref());
    resolution.log();

    let deny_mode = resolution.mode == AnonymousFallbackMode::Deny;
    let allow_fallback_provision = resolution.mode == AnonymousFallbackMode::Prompt;
    let situation = if deny_mode {
        match deny_situation_for_agent(loaded.as_ref(), agent_name) {
            Ok(situation) => situation,
            Err(message) => return Err(PrimaryConfigError::Other(message).into()),
        }
    } else {
        fallback_situation(loaded.as_ref(), agent_name)
    };
    let keyed_named = agent_name
        .is_some_and(|name| AgentConfig::own_resolved_auth(name) == NamedAgentOwnAuth::Keyed);

    match evaluate_anonymous_fallback_gate(resolution, situation, interaction) {
        FallbackGate::Proceed {
            first_run_warning, ..
        } => {
            if let Some(warning) = first_run_warning {
                eprintln!("{warning}");
            }
            // A keyed `--agent` under deny must not be refused just because
            // the primary auth file is missing, and must not download a
            // starter that the session will not use.
            if loaded.is_none() && deny_mode && keyed_named {
                Ok(Err(PrimaryConfigError::Missing))
            } else {
                provisioned_session(
                    provision_default_config(
                        default_config_url,
                        loaded,
                        allow_fallback_provision,
                        agent_name,
                    )
                    .await,
                )
            }
        }
        FallbackGate::NeedConfirm { prompt, .. } => {
            let mut stdin = io::stdin().lock();
            let mut stderr = io::stderr();
            let accepted = confirm_anonymous_fallback(&mut stdin, &mut stderr, prompt)
                .map_err(|e| SessionStartError::other(e.to_string()))?;
            if accepted {
                provisioned_session(
                    provision_default_config(
                        default_config_url,
                        loaded,
                        allow_fallback_provision,
                        agent_name,
                    )
                    .await,
                )
            } else {
                Err(SessionStartError::other(CANCEL_MESSAGE))
            }
        }
        FallbackGate::Refuse { message, .. } => Err(SessionStartError::refused(message)),
    }
}

async fn prepare_session_or_exit(
    interaction: FallbackInteraction,
    agent_name: Option<&str>,
    default_config_url: Option<String>,
) -> Result<ShaiConfig, PrimaryConfigError> {
    match prepare_session(interaction, agent_name, default_config_url).await {
        Ok(primary) => primary,
        Err(error) => exit_session_error(error),
    }
}

/// Apply the fallback gate, provision a starter config if allowed, then
/// resolve session options against the resulting config without re-reading disk.
async fn prepare_and_resolve_or_exit(
    interaction: FallbackInteraction,
    agent_name: Option<&str>,
    default_config_url: Option<String>,
    prewalk_into: Option<&str>,
    advisor: bool,
) -> SessionOptions {
    let startup_primary =
        prepare_session_or_exit(interaction, agent_name, default_config_url).await;
    let missing = RoleError::ConfigMissing;
    let loaded = match &startup_primary {
        Ok(config) => Ok(config),
        Err(_) => Err(&missing),
    };
    SessionOptions::resolve_from_loaded_or_exit(
        prewalk_into,
        advisor,
        loaded,
        startup_primary.clone(),
    )
}

async fn handle_main(
    agent_name: Option<String>,
    restore_session_id: Option<String>,
    initial_modal: Option<tui::app::InitialModal>,
    session_options: SessionOptions,
    effort: Option<shai_core::tools::task::ThinkingLevel>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut app = App::new();
    app.session_options = session_options;
    app.set_session_effort(effort);
    if let Some(modal) = initial_modal {
        app.initial_modal = modal;
    }
    if let Err(e) = app.run(agent_name, restore_session_id).await {
        exit_session_error(e);
    }
    Ok(())
}

async fn handle_main_with_prompt(
    agent_name: Option<String>,
    prompt: String,
    session_options: SessionOptions,
    effort: Option<shai_core::tools::task::ThinkingLevel>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut app = App::new();
    app.session_options = session_options;
    app.set_session_effort(effort);
    app.initial_prompt = Some(prompt);
    if let Err(e) = app.run(agent_name, None).await {
        exit_session_error(e);
    }
    Ok(())
}

async fn handle_config() -> Result<(), Box<dyn std::error::Error>> {
    let mut auth = AppAuth::new();
    auth.run().await;

    // Standalone entry point: the auth view enabled raw mode and hid the
    // cursor, restore both before handing the terminal back to the shell.
    // (When the auth view runs embedded via /auth, the main TUI owns those.)
    let _ = io::stdout().execute(cursor::Show);
    let _ = disable_raw_mode();
    Ok(())
}

/// Everything a headless run (`-p` or piped stdin) needs from the command line.
struct HeadlessRun {
    prompt: Vec<String>,
    tools: Option<String>,
    remove: Option<String>,
    trace: bool,
    agent_name: Option<String>,
    temperature: Option<f32>,
    effort: Option<shai_core::tools::task::ThinkingLevel>,
    /// `--yes`: allow tools that write, run bash or use the network.
    yes: bool,
    session_options: SessionOptions,
}

async fn handle_fix(run: HeadlessRun) -> Result<(), SessionStartError> {
    let HeadlessRun {
        prompt,
        tools,
        remove,
        trace,
        agent_name,
        temperature,
        effort,
        yes,
        session_options,
    } = run;
    let initial_trace: Vec<ChatMessage> = prompt
        .into_iter()
        .map(|p| ChatMessage::User {
            content: ChatMessageContent::Text(p),
            name: None,
        })
        .collect();

    let mut app = AppHeadless::new();
    if let Some(temp) = temperature {
        app.set_temperature(temp);
    }
    app.set_reasoning_effort(effort);
    app.set_session_options(session_options);
    app.run(initial_trace, tools, remove, trace, agent_name, yes)
        .await
}

fn show_version() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "{} version {}",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION")
    );
    Ok(())
}

#[cfg(unix)]
fn run_pty(shell: Option<ShellType>, quiet: bool) -> Result<(), Box<dyn std::error::Error>> {
    if env::var("SHAI_SESSION_ID").is_ok() {
        eprintln!("Already inside a SHAI session");
        return Ok(());
    }

    let mut pty = ShaiPtyManager::new()?;
    let shell = get_shell(shell)?;
    pty.start_session(shell, quiet)?;
    Ok(())
}

#[cfg(unix)]
fn kill_pty() -> Result<(), Box<dyn std::error::Error>> {
    if env::var("SHAI_SESSION_ID").is_err() {
        eprintln!("Not currently inside a SHAI session");
        return Ok(());
    }

    let ppid = unsafe { libc::getppid() };
    unsafe {
        libc::kill(ppid, libc::SIGHUP);
    }
    std::process::exit(0);
}

#[cfg(unix)]
fn pty_status() -> Result<(), Box<dyn std::error::Error>> {
    if env::var("SHAI_SESSION_ID").is_ok() {
        eprintln!("shAI is enabled");
    } else {
        eprintln!("shAI is disabled");
    }
    Ok(())
}

#[cfg(unix)]
pub fn handle_precmd(command: String) -> Result<(), Box<dyn std::error::Error>> {
    env::var("SHAI_SESSION_ID").ok().and_then(|session_id| {
        let client = ShaiSessionClient::new(&session_id);
        client
            .session_exists()
            .then(|| client.pre_command(&command))
    });
    Ok(())
}

#[cfg(unix)]
pub async fn handle_postcmd(
    exit_code: i32,
    command: String,
    default_config_url: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    env::var("SHAI_SESSION_ID").ok().and_then(|session_id| {
        let client = ShaiSessionClient::new(&session_id);
        client
            .session_exists()
            .then(|| client.post_command(exit_code, &command))
    });

    match exit_code {
        0 => {
            return Ok(());
        }
        code if code >= 128 => {
            return Ok(());
        }
        _ => {
            // A failed command must not start a fix on the built-in default
            // model when the auth config is there and cannot be read. Load
            // once as soon as this hook might suggest a fix, so the user is
            // told even if the session history is empty.
            let primary = if env::var("SHAI_SESSION_ID").is_ok() {
                let startup_primary = prepare_session_or_exit(
                    FallbackInteraction::NonInteractive,
                    None,
                    default_config_url,
                )
                .await;
                match startup_primary {
                    Ok(config) => Some(config),
                    Err(error) => {
                        exit_session_error(error.into());
                    }
                }
            } else {
                None
            };

            let last_terminal_output = env::var("SHAI_SESSION_ID").ok().and_then(|session_id| {
                let client = ShaiSessionClient::new(&session_id);
                client.session_exists().then(|| {
                    client
                        .get_last_commands(50)
                        .unwrap_or_else(|_| vec![].into())
                })
            });

            if let Some(cmd) = last_terminal_output {
                let trace = vec![ChatMessage::User {
                    content: ChatMessageContent::Text(cmd.export_as_text()),
                    name: None,
                }];

                let config = primary.expect("SHAI_SESSION_ID was set above");
                let (llm, model) = config.get_llm_from_config().await?;

                enable_raw_mode().unwrap();
                let mut events = EventStream::new();
                let mut ticker = interval(Duration::from_millis(100));
                let spinner_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
                let mut spinner_index = 0;

                let mut clifix_task =
                    tokio::spawn(async move { clifix(Arc::new(llm), model, trace).await });

                let result = loop {
                    tokio::select! {
                        result = &mut clifix_task => {
                            break result.unwrap();
                        }

                        maybe_event = events.next() => {
                            if let Some(Ok(Event::Key(KeyEvent { code: KeyCode::Esc, .. }))) = maybe_event {
                                clifix_task.abort();
                                disable_raw_mode().unwrap();
                                eprintln!("\r\x1b[2K\x1b[2mCancelled.\x1b[0m");
                                return Ok(());
                            }
                        }

                        _ = ticker.tick() => {
                            eprint!("\r\x1b[2mAnalyzing command... {} (Press ESC to cancel)\x1b[0m", spinner_chars[spinner_index]);
                            io::stdout().flush().unwrap();
                            spinner_index = (spinner_index + 1) % spinner_chars.len();
                        }
                    }
                };

                disable_raw_mode().unwrap();
                eprint!("\r\x1b[2K");

                if let Ok(res) = result {
                    if let Some(rational) = &res.short_rational {
                        eprintln!("\n\x1b[2m{}\x1b[0m\n", rational);
                    }
                    eprintln!("\x1b[38;5;206m❯\x1b[0m \x1b[1m{}\x1b[0m", res.fixed_cli);
                    eprintln!("\n\x1b[2m ↵ Run • Esc / Ctrl+C Cancel\x1b[0m");

                    io::stdout().execute(cursor::MoveUp(3)).unwrap();
                    io::stdout()
                        .execute(cursor::MoveToColumn((res.fixed_cli.len() + 3) as u16))
                        .unwrap();
                    io::stdout().flush().unwrap();
                    enable_raw_mode().unwrap();

                    loop {
                        if let Ok(Event::Key(KeyEvent {
                            code, modifiers, ..
                        })) = event::read()
                        {
                            match (code, modifiers) {
                                (KeyCode::Enter, _) => {
                                    disable_raw_mode().unwrap();
                                    io::stdout().execute(cursor::MoveDown(3)).unwrap();
                                    io::stdout().execute(cursor::MoveToColumn(0)).unwrap();
                                    println!();

                                    let mut cmd = Command::new("sh");
                                    cmd.arg("-c").arg(&res.fixed_cli);
                                    cmd.envs(env::vars());

                                    match cmd.status() {
                                        Ok(status) => {
                                            if status.success() {
                                                shell::rc::write_to_shell_history(&res.fixed_cli);
                                            }
                                        }
                                        Err(e) => eprintln!("Failed to execute command: {}\n", e),
                                    }
                                    break;
                                }
                                (KeyCode::Esc, _) => {
                                    disable_raw_mode().unwrap();
                                    println!();
                                    break;
                                }
                                (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                                    disable_raw_mode().unwrap();
                                    println!();
                                    eprintln!("Exiting...");
                                    std::process::exit(0);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn handle_import(overwrite: bool) -> Result<(), Box<dyn std::error::Error>> {
    let base = std::env::current_dir()?;
    match import::import_to_agents_md(&base, overwrite) {
        Ok((path, count)) => {
            println!(
                "\x1b[32m✓\x1b[0m Imported {} config(s) into {}",
                count,
                path.display()
            );
            Ok(())
        }
        Err(e) => {
            eprintln!("\x1b[31m✗\x1b[0m {}", e);
            std::process::exit(1);
        }
    }
}

async fn handle_serve(
    host: String,
    port: u16,
    agent: Option<String>,
    ephemeral: bool,
    max_sessions: Option<usize>,
    yes: bool,
    startup_primary: Result<ShaiConfig, PrimaryConfigError>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Pass the single startup snapshot to every HTTP session so a later edit
    // cannot change credentials or silently fall back.
    // `prepare_session` already classified the configured default agent.
    // A missing primary is only allowed when that agent is keyed from its
    // own file, and this check still runs before the port is bound.
    let primary = match startup_primary {
        Ok(config) => Some(config),
        Err(PrimaryConfigError::Missing)
            if agent.as_deref().is_some_and(|name| {
                AgentConfig::own_resolved_auth(name) == NamedAgentOwnAuth::Keyed
            }) =>
        {
            None
        }
        Err(error) => {
            eprintln!("error: {}", error);
            std::process::exit(2);
        }
    };

    // Keep "missing at startup" apart from "no snapshot", so sessions are
    // checked against the same result as this pre-bind check.
    let missing = PrimaryConfigError::Missing;
    let startup = match primary.as_ref() {
        Some(config) => Ok(config),
        None => Err(&missing),
    };
    if let Some(ref agent_name) = agent {
        match AgentConfig::load_with_primary_result(agent_name, Some(startup)) {
            Ok(agent_config) => {
                // The builder runs the same check when a session starts; do it
                // here too so a conflicting provider entry is reported before
                // the port is bound.
                if let Err(error) = agent_config.check_provider_env() {
                    eprintln!("error: {}", error);
                    std::process::exit(2);
                }
            }
            Err(error) => {
                eprintln!("error: {}", error);
                std::process::exit(2);
            }
        }
    }

    apply_startup_scrub_policy(primary.as_ref());

    // Initialize tracing for HTTP server logs
    tracing_subscriber::fmt()
        .with_target(false)
        .with_level(true)
        .with_env_filter("shai_http=debug")
        .init();

    println!("{}", logo_cyan());

    let addr = format!("{}:{}", host, port);
    let mut config = shai_http::ServerConfig::new(addr)
        .with_ephemeral(ephemeral)
        .with_max_sessions(max_sessions)
        .with_allow_all_tools(yes)
        .with_default_agent(agent);
    if let Some(primary) = primary {
        config = config.with_primary_config(primary);
    } else {
        config = config.with_missing_primary();
    }

    shai_http::start_server(config).await?;

    Ok(())
}

/// Apply the startup config's `secrets` setting before any session starts,
/// so a named session (whose builder exports no provider variables) runs
/// under the same setting as an unnamed one. Nothing is exported. Without a
/// startup config scrubbing keeps its default: on.
fn apply_startup_scrub_policy(primary: Option<&ShaiConfig>) {
    if let Some(primary) = primary {
        primary.apply_secret_scrubbing();
    }
}

fn list_agents() {
    let agents = match AgentConfig::list_agents() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Failed to list agents: {}", e);
            return;
        }
    };

    if agents.is_empty() {
        println!("No custom agents found.");
        println!("Create agent configs in ~/.config/shai/agents/");
        return;
    }

    println!("Available agents:");
    let max_name_len = agents.iter().map(|name| name.len()).max().unwrap_or(0);

    for agent in agents {
        match AgentConfig::load(&agent) {
            Ok(config) => {
                println!(
                    "  \x1b[1m{:<width$}\x1b[0m \x1b[2m{}\x1b[0m",
                    agent,
                    config.description,
                    width = max_name_len
                );
            }
            Err(e) => {
                eprintln!(
                    "  \x1b[1m{:<width$}\x1b[0m \x1b[2m(config error: {})\x1b[0m",
                    agent,
                    e,
                    width = max_name_len
                );
            }
        }
    }
}

fn list_sessions() {
    match shai_core::session::SessionPersist::list_sessions() {
        Ok(sessions) => {
            if sessions.is_empty() {
                println!("No saved sessions found.");
                return;
            }

            println!("Saved sessions:");
            for session in &sessions {
                let id_short = &session.session_id[..8.min(session.session_id.len())];
                let name = session.name.as_deref().unwrap_or("unnamed");
                println!("  \x1b[1m{:<20}\x1b[0m \x1b[2m({})\x1b[0m", name, id_short);
            }
        }
        Err(e) => {
            eprintln!("Failed to list sessions: {}", e);
        }
    }
}

fn list_skills() {
    let skills = shai_core::tools::skills::discovery::discover_skills();
    if skills.is_empty() {
        println!("No skills found.");
        return;
    }

    println!("Available skills:");
    for skill in &skills {
        if skill.description.is_empty() {
            println!(
                "  \x1b[36m\u{2022}\x1b[0m {} \x1b[90m({})\x1b[0m",
                skill.name,
                skill.source()
            );
        } else {
            println!(
                "  \x1b[36m\u{2022}\x1b[0m \x1b[1m{}\x1b[0m \u{2014} {} \x1b[90m({})\x1b[0m",
                skill.name,
                skill.description,
                skill.source()
            );
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn serve_applies_the_startup_scrub_setting_without_exporting() {
        // Tests that change the process-wide setting hold this lock.
        let _lock = crate::tui::app::tests::CONFIG_HOME_LOCK.blocking_lock();
        let before = shai_llm::secrets::enabled();
        let off: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"SHAI_SERVE_TEST_KEY":"k"},"model":"m","tool_method":"FunctionCall"}],"selected_provider":0,"secrets":{"scrub":false}}"#,
        )
        .unwrap();
        apply_startup_scrub_policy(Some(&off));
        let applied = shai_llm::secrets::enabled();
        let exported = std::env::var_os("SHAI_SERVE_TEST_KEY");
        shai_llm::secrets::set_enabled(true);
        apply_startup_scrub_policy(None);
        let without = shai_llm::secrets::enabled();
        shai_llm::secrets::set_enabled(before);
        assert!(!applied, "the startup setting applies");
        assert!(exported.is_none(), "nothing is exported");
        assert!(without, "no startup config keeps scrubbing on");
    }

    #[test]
    fn serve_hides_the_startup_providers_key_from_a_session_that_does_not_use_it() {
        let _lock = crate::tui::app::tests::CONFIG_HOME_LOCK.blocking_lock();
        let before = shai_llm::secrets::enabled();
        shai_llm::secrets::set_enabled(true);
        // A key with no recognisable shape, which only its name gives away.
        let key = format!("srv{}", "Zx8Cv4Bn".repeat(2));
        let name = "SHAI_SERVE_KEY_TEST_API_KEY";
        let config: ShaiConfig = serde_json::from_value(serde_json::json!({
            "providers": [{
                "provider": "openai",
                "env_vars": {name: key},
                "model": "m",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0
        }))
        .unwrap();
        // A named session builds its client from its own settings and reads
        // the process, so a scrubber of the process stands for it.
        let session = shai_llm::secrets::SecretScrubber::new();
        let text = format!("the key is {key} here");
        let open = session.scrub_text(&text);
        apply_startup_scrub_policy(Some(&config));
        let hidden = session.scrub_text(&text);
        let exported = std::env::var_os(name);
        shai_llm::secrets::set_enabled(before);
        assert!(session.is_enabled(), "scrubbing is off");
        assert_eq!(open, text, "the key was known before the policy");
        assert!(!hidden.contains(&key), "{hidden}");
        assert!(exported.is_none(), "the key was exported");
    }

    #[test]
    fn a_starter_that_could_not_be_saved_is_reported() {
        let mut out = Vec::new();
        assert!(report_starter_save(Ok(()), &mut out));
        assert!(out.is_empty(), "a saved starter prints nothing");

        let failed: Result<(), Box<dyn std::error::Error>> = Err(Box::new(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "permission denied",
        )));
        let mut out = Vec::new();
        assert!(!report_starter_save(failed, &mut out));
        let warning = String::from_utf8(out).unwrap();
        assert!(warning.contains("could not be saved"), "{warning}");
        assert!(warning.contains("permission denied"), "{warning}");
        // The policy check that follows can still refuse the starter, so the
        // save warning must not say it is in use.
        assert!(!warning.contains("used for this run"), "{warning}");
        assert!(!warning.contains("this run only"), "{warning}");
        assert!(UNSAVED_STARTER_NOTICE.contains("this run only"));
        assert!(
            !warning.contains("next run will"),
            "a failed save must not promise what the next run does: {warning}"
        );
        assert!(warning.contains("shai auth"), "{warning}");
        assert!(warning.ends_with('\n'), "{warning:?}");
    }

    #[test]
    fn cli_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn session_options_only_apply_where_a_session_starts() {
        for args in [
            &["shai"][..],
            &["shai", "-p", "do it"],
            &["shai", "--latest"],
            &["shai", "agent"],
            &["shai", "agent", "reviewer"],
            &["shai", "session"],
            &["shai", "session", "latest"],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert!(starts_session(&cli), "{args:?}");
        }
        for args in [
            &["shai", "--list-tools"][..],
            &["shai", "--version"],
            &["shai", "agent", "list"],
            &["shai", "auth"],
            &["shai", "import"],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert!(!starts_session(&cli), "{args:?}");
        }
    }

    #[test]
    fn prewalk_is_off_unless_asked_for() {
        let cli = Cli::try_parse_from(["shai"]).unwrap();
        assert!(cli.prewalk_into.is_none());
        let cli = Cli::try_parse_from(["shai", "-p", "do it"]).unwrap();
        assert!(cli.prewalk_into.is_none());
    }

    #[test]
    fn advisor_is_a_plain_switch_and_off_by_default() {
        assert!(!Cli::try_parse_from(["shai"]).unwrap().advisor);
        assert!(
            !Cli::try_parse_from(["shai", "-p", "do it"])
                .unwrap()
                .advisor
        );

        let cli = Cli::try_parse_from(["shai", "--advisor", "-p", "do it"]).unwrap();
        assert!(cli.advisor);
        assert_eq!(cli.prompt.as_deref(), Some("do it"));

        // It takes no value, so it cannot swallow what follows it.
        let cli = Cli::try_parse_from(["shai", "--advisor", "agent", "reviewer"]).unwrap();
        assert!(cli.advisor);
        assert!(matches!(cli.command, Some(Commands::Agent { .. })));
        assert!(Cli::try_parse_from(["shai", "--advisor=yes"]).is_err());
    }

    #[test]
    fn effort_flag_parses_valid_levels_and_rejects_unknown() {
        use shai_core::tools::task::ThinkingLevel;

        assert!(Cli::try_parse_from(["shai"]).unwrap().effort.is_none());

        let cli = Cli::try_parse_from(["shai", "--effort", "high"]).unwrap();
        assert_eq!(cli_session_effort(&cli), Some(ThinkingLevel::High));

        let cli = Cli::try_parse_from(["shai", "--effort", "auto", "-p", "do it"]).unwrap();
        assert_eq!(cli_session_effort(&cli), None);
        assert!(cli.effort.is_some());

        let cli = Cli::try_parse_from(["shai", "--effort", "off"]).unwrap();
        assert_eq!(cli_session_effort(&cli), Some(ThinkingLevel::Off));

        let cli = Cli::try_parse_from(["shai", "--effort", "none"]).unwrap();
        assert_eq!(cli_session_effort(&cli), Some(ThinkingLevel::Off));

        for level in ["minimal", "low", "medium"] {
            let cli = Cli::try_parse_from(["shai", "--effort", level]).unwrap();
            assert_eq!(
                cli_session_effort(&cli).map(|l| l.as_str()),
                Some(level),
                "{level}"
            );
        }

        let err = match Cli::try_parse_from(["shai", "--effort", "xhigh"]) {
            Ok(_) => panic!("invalid --effort must fail"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("unsupported thinking-level") || msg.contains("invalid value"),
            "{msg}"
        );
        assert!(msg.contains("auto") || msg.contains("minimal"), "{msg}");
    }

    #[test]
    fn prewalk_into_takes_a_role_or_a_model_reference() {
        let cli = Cli::try_parse_from(["shai", "--prewalk-into", "cheap"]).unwrap();
        assert_eq!(cli.prewalk_into.as_deref(), Some("cheap"));

        let cli =
            Cli::try_parse_from(["shai", "-p", "do it", "--prewalk-into=ollama/qwen3:8b"]).unwrap();
        assert_eq!(cli.prewalk_into.as_deref(), Some("ollama/qwen3:8b"));
        assert_eq!(cli.prompt.as_deref(), Some("do it"));

        // The flag needs a value.
        assert!(Cli::try_parse_from(["shai", "--prewalk-into"]).is_err());
    }

    #[tokio::test]
    async fn deleting_auth_config_after_prepare_session_does_not_switch_to_anonymous_ovh() {
        let _guard = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let prev_fb = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
        std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");

        let dir = tempfile::TempDir::new().unwrap();
        let shai_dir = dir.path().join("shai");
        std::fs::create_dir_all(&shai_dir).unwrap();
        let auth_path = shai_dir.join("auth.config.json");
        std::fs::write(
            &auth_path,
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let options = prepare_and_resolve_or_exit(
            FallbackInteraction::NonInteractive,
            None,
            None,
            None,
            false,
        )
        .await;

        // Auth config vanishes before headless/TUI starts its agent.
        std::fs::remove_file(&auth_path).unwrap();

        let headless_cfg = options
            .startup_primary_config()
            .expect("headless startup_primary_config should use the snapshot");
        assert_eq!(
            headless_cfg.get_selected_provider().unwrap().provider,
            "openai",
            "headless must keep the config that passed prepare_session instead of falling back to anonymous OVH"
        );

        let tui_prepared =
            tui::app::App::load_initial_prepared(None, options.startup_primary_ref())
                .expect("TUI initial load should use the snapshot");
        match tui_prepared {
            tui::app::PreparedAgent::Primary(cfg) => assert_eq!(
                cfg.get_selected_provider().unwrap().provider,
                "openai",
                "TUI must keep the config that passed prepare_session instead of falling back to anonymous OVH"
            ),
            tui::app::PreparedAgent::Named { .. } => panic!("expected primary"),
        }

        match prev_fb {
            Some(v) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", v),
            None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
        }
    }

    #[tokio::test]
    async fn a_provisioned_starter_with_deny_and_anonymous_ovh_is_refused() {
        let _guard = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        write_agent(dir.path(), "reviewer", KEYED_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let deny_anon: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"ovhcloud","env_vars":{"OVH_BASE_URL":"https://example.invalid/v1"},"model":"Qwen3-32B","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();
        let err = apply_provisioned_snapshot_policy(deny_anon.clone(), None).unwrap_err();
        assert!(err.is_refused_start(), "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
        apply_provisioned_snapshot_policy(deny_anon, Some("reviewer"))
            .expect("a keyed named agent must not be refused for a deny starter");

        let deny_keyed: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#,
        )
        .unwrap();
        apply_provisioned_snapshot_policy(deny_keyed, None)
            .expect("deny must still allow a keyed provider");

        let prompt_anon: ShaiConfig = serde_json::from_str(
            r#"{"providers":[{"provider":"ovhcloud","env_vars":{"OVH_BASE_URL":"https://example.invalid/v1"},"model":"Qwen3-32B","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"prompt"}"#,
        )
        .unwrap();
        apply_provisioned_snapshot_policy(prompt_anon, None)
            .expect("prompt mode starts must stay allowed");
    }

    #[tokio::test]
    async fn a_malformed_named_agent_is_refused_only_under_a_deny_starter() {
        let _guard = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        write_agent(dir.path(), "broken", "{ this is not json");
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let starter = |policy: &str| -> ShaiConfig {
            serde_json::from_str(&format!(
                r#"{{"providers":[{{"provider":"ovhcloud","env_vars":{{"OVH_BASE_URL":"https://example.invalid/v1"}},"model":"Qwen3-32B","tool_method":"FunctionCall"}}],"selected_provider":0,"anonymous_fallback":"{policy}"}}"#
            ))
            .unwrap()
        };

        // Prompt: the first run leaves the malformed file to the normal
        // loader, as every later run does.
        apply_provisioned_snapshot_policy(starter("prompt"), Some("broken"))
            .expect("prompt must not refuse on a malformed named agent");

        // Deny keeps the strict classification.
        let err = apply_provisioned_snapshot_policy(starter("deny"), Some("broken")).unwrap_err();
        assert!(err.is_refused_start(), "{err}");

        // An invalid policy is refused whatever the agent file holds.
        let err = apply_provisioned_snapshot_policy(starter("bogus"), Some("broken")).unwrap_err();
        assert!(err.is_refused_start(), "{err}");
        assert!(err.to_string().contains("anonymous_fallback"), "{err}");
    }

    /// A provisioned starter that itself denies anonymous OVH must come back
    /// as a refused `SessionStartError`, so `prepare_session_or_exit` can
    /// call `exit_session_error` and `--prewalk-into` is not treated as a
    /// missing config.
    #[tokio::test]
    async fn prepare_session_refuses_immediately_when_a_provisioned_starter_denies() {
        use std::time::{Duration, Instant};

        let _guard = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _http = tui::app::tests::EnvVarGuard::unset("HTTP_PROXY");
        let _https = tui::app::tests::EnvVarGuard::unset("HTTPS_PROXY");
        let _http_lc = tui::app::tests::EnvVarGuard::unset("http_proxy");
        let _https_lc = tui::app::tests::EnvVarGuard::unset("https_proxy");
        let _all = tui::app::tests::EnvVarGuard::unset("ALL_PROXY");
        let _all_lc = tui::app::tests::EnvVarGuard::unset("all_proxy");
        let _no_proxy = tui::app::tests::EnvVarGuard::set(
            "NO_PROXY",
            Some(std::ffi::OsStr::new("127.0.0.1,localhost")),
        );

        let dir = tempfile::TempDir::new().unwrap();
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let body = r#"{"providers":[{"provider":"ovhcloud","env_vars":{"OVH_BASE_URL":"https://example.invalid/v1"},"model":"Qwen3-32B","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}/starter.config");
        let served = body.to_string();
        let server = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut buf = [0u8; 4096];
                        let _ = std::io::Read::read(&mut stream, &mut buf);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{served}",
                            served.len()
                        );
                        let _ = std::io::Write::write_all(&mut stream, resp.as_bytes());
                        return;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            panic!("starter request did not arrive within 5s");
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(err) => panic!("{err}"),
                }
            }
        });

        let result = prepare_session(FallbackInteraction::NonInteractive, None, Some(url)).await;
        let _ = server.join();

        let err = match result {
            Err(err) => err,
            Ok(Ok(_)) => panic!("expected a refused start after provisioning a deny starter"),
            Ok(Err(err)) => panic!(
                "expected a refused SessionStartError so exit_session_error runs, got a wrapped primary config error: {err}"
            ),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }

    fn write_agent(dir: &std::path::Path, name: &str, body: &str) {
        let agents = dir.join("shai").join("agents");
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
    const KEYLESS_PRIMARY: &str = r#"{"providers":[{"provider":"ovhcloud","env_vars":{"OVH_BASE_URL":"https://example.invalid/v1"},"model":"Qwen3-32B","tool_method":"FunctionCall"}],"selected_provider":0,"anonymous_fallback":"deny"}"#;

    /// A named agent with its own file key must start under deny even when
    /// there is no primary auth.config.json. Environment keys are not used.
    #[tokio::test]
    async fn prepare_session_allows_a_keyed_named_agent_when_primary_auth_is_missing_under_deny() {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        write_agent(dir.path(), "reviewer", KEYED_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let result =
            prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None).await;
        match result {
            Ok(Err(PrimaryConfigError::Missing)) => {}
            other => panic!(
                "expected a missing primary snapshot so the keyed agent can start, got {other:?}"
            ),
        }
    }

    /// A keyed named agent must also start when the primary config is
    /// keyless OVH under deny: the allow decision must not use the primary
    /// entry's credentials.
    #[tokio::test]
    async fn prepare_session_allows_a_keyed_named_agent_when_primary_is_keyless_ovh_under_deny() {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            KEYLESS_PRIMARY,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", KEYED_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let result =
            prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None).await;
        let config = match result {
            Ok(Ok(config)) => config,
            other => panic!("expected the keyless primary snapshot to be kept, got {other:?}"),
        };
        assert_eq!(config.get_selected_provider().unwrap().provider, "ovhcloud");
    }

    /// A keyed named agent may start under deny while the primary config
    /// selects anonymous OVH. That primary is kept as the startup snapshot,
    /// but switching to it later (TUI) or running it (headless) must still
    /// be refused.
    #[tokio::test]
    async fn the_anonymous_primary_kept_for_a_keyed_named_agent_is_refused_later_under_deny() {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            KEYLESS_PRIMARY,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", KEYED_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let options = prepare_and_resolve_or_exit(
            FallbackInteraction::NonInteractive,
            Some("reviewer"),
            None,
            None,
            false,
        )
        .await;

        // The keyed agent itself still starts.
        match tui::app::App::load_initial_prepared(Some("reviewer"), options.startup_primary_ref())
        {
            Ok(tui::app::PreparedAgent::Named { name, .. }) => assert_eq!(name, "reviewer"),
            Ok(_) => panic!("expected the named agent"),
            Err(error) => panic!("the keyed agent must start, got {error}"),
        }

        // A later switch to the primary agent is refused.
        let error = match tui::app::App::load_initial_prepared(None, options.startup_primary_ref())
        {
            Ok(_) => panic!("anonymous OVH primary under deny must be refused on switch"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("Anonymous fallback is disabled"), "{error}");

        // The headless primary path is refused the same way.
        let error = options
            .startup_primary_config()
            .expect_err("anonymous OVH primary under deny must be refused headless");
        assert!(
            error.to_string().contains("Anonymous fallback is disabled"),
            "{error}"
        );
    }

    /// A named OpenAI agent with no key in its file must be refused under
    /// deny even if OPENAI_API_KEY is in the environment and a keyed
    /// primary exists.
    #[tokio::test]
    async fn prepare_session_refuses_a_keyless_named_agent_under_deny_even_with_an_env_key() {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::set(
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("env-only-key")),
        );
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", KEYLESS_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => panic!("expected a refused start for a keyless named agent, got {other:?}"),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }

    /// A named ovhcloud agent with no OVH_API_KEY in its file must be
    /// refused under deny even if the process has OVH_API_KEY set.
    #[tokio::test]
    async fn prepare_session_refuses_an_anonymous_named_agent_under_deny_even_with_an_env_ovh_key()
    {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::set(
            "OVH_API_KEY",
            Some(std::ffi::OsStr::new("env-only-ovh-key")),
        );
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", ANON_OVH_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => panic!("expected a refused start for an anonymous named agent, got {other:?}"),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }

    /// An invalid fallback setting still refuses a keyed named agent.
    #[tokio::test]
    async fn prepare_session_refuses_a_keyed_named_agent_when_the_fallback_setting_is_invalid() {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("bogus")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        write_agent(dir.path(), "reviewer", KEYED_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => panic!("expected a refused start for an invalid setting, got {other:?}"),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains(r#"expected "prompt" or "deny""#),
            "{err}"
        );
    }

    /// When a first-run prompt provisions a starter that itself denies
    /// anonymous OVH, a keyed named agent must still be allowed: the
    /// post-provision policy must classify the named agent, not `None`.
    #[tokio::test]
    async fn prepare_session_allows_a_keyed_named_agent_after_a_deny_starter_is_provisioned() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let _http = tui::app::tests::EnvVarGuard::unset("HTTP_PROXY");
        let _https = tui::app::tests::EnvVarGuard::unset("HTTPS_PROXY");
        let _http_lc = tui::app::tests::EnvVarGuard::unset("http_proxy");
        let _https_lc = tui::app::tests::EnvVarGuard::unset("https_proxy");
        let _no_proxy = tui::app::tests::EnvVarGuard::set(
            "NO_PROXY",
            Some(std::ffi::OsStr::new("127.0.0.1,localhost")),
        );
        let dir = tempfile::TempDir::new().unwrap();
        write_agent(dir.path(), "reviewer", KEYED_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let starter = KEYLESS_PRIMARY;
        let (done_tx, done_rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut buf = [0u8; 1024];
                        let _ = stream.read(&mut buf);
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            starter.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(starter.as_bytes());
                        let _ = done_tx.send(());
                        return;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            let _ = done_tx.send(());
                            panic!("starter request did not arrive within 5s");
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(err) => panic!("{err}"),
                }
            }
        });

        let result = prepare_session(
            FallbackInteraction::NonInteractive,
            Some("reviewer"),
            Some(format!("http://{addr}/starter")),
        )
        .await;
        let _ = done_rx.recv_timeout(Duration::from_secs(6));
        let _ = server.join();
        let config = match result {
            Ok(Ok(config)) => config,
            other => panic!(
                "expected the provisioned deny starter to be kept for a keyed agent, got {other:?}"
            ),
        };
        assert_eq!(config.get_selected_provider().unwrap().provider, "ovhcloud");
        assert_eq!(config.anonymous_fallback.as_deref(), Some("deny"));
    }

    /// An ovhcloud agent whose file only has an unrelated *_API_KEY is still
    /// anonymous: deny must refuse, even if OVH_API_KEY is in the environment.
    #[tokio::test]
    async fn prepare_session_refuses_an_ovhcloud_named_agent_under_deny_when_its_only_key_is_unrelated_even_with_an_env_ovh_key(
    ) {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::set(
            "OVH_API_KEY",
            Some(std::ffi::OsStr::new("env-only-ovh-key")),
        );
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", CROSS_KEY_OVH_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => panic!(
                "expected a refused start for ovhcloud with only an unrelated key, got {other:?}"
            ),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }

    /// A non-OVH named agent whose file only has a wrong-name *_API_KEY is
    /// keyless: deny must refuse even if the provider's real key is in the
    /// environment.
    #[tokio::test]
    async fn prepare_session_refuses_a_non_ovh_named_agent_under_deny_when_its_only_key_has_the_wrong_name(
    ) {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::set(
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("env-only-openai-key")),
        );
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", WRONG_KEY_OPENAI_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => panic!(
                "expected a refused start for a wrong-name key on a non-OVH agent, got {other:?}"
            ),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }

    /// A named agent's own provider key that is only whitespace is not
    /// keyed: deny must refuse even if the real key is in the environment.
    #[tokio::test]
    async fn prepare_session_refuses_an_ovhcloud_named_agent_under_deny_when_its_own_key_is_whitespace_only(
    ) {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::set(
            "OVH_API_KEY",
            Some(std::ffi::OsStr::new("env-only-ovh-key")),
        );
        let _openai = tui::app::tests::EnvVarGuard::unset("OPENAI_API_KEY");
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", WHITESPACE_OVH_KEY_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => {
                panic!("expected a refused start for a whitespace-only OVH_API_KEY, got {other:?}")
            }
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }

    /// An empty own key in the agent file is not keyed either.
    #[tokio::test]
    async fn prepare_session_refuses_a_non_ovh_named_agent_under_deny_when_its_own_key_is_empty() {
        let _lock = tui::app::tests::CONFIG_HOME_LOCK.lock().await;
        let _fb = tui::app::tests::EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let _ovh = tui::app::tests::EnvVarGuard::unset("OVH_API_KEY");
        let _openai = tui::app::tests::EnvVarGuard::set(
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("env-only-openai-key")),
        );
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("shai")).unwrap();
        std::fs::write(
            dir.path().join("shai").join("auth.config.json"),
            r#"{"providers":[{"provider":"openai","env_vars":{"OPENAI_API_KEY":"primary-k"},"model":"gpt-4o","tool_method":"FunctionCall"}],"selected_provider":0}"#,
        )
        .unwrap();
        write_agent(dir.path(), "reviewer", EMPTY_OPENAI_KEY_AGENT);
        let _home = tui::app::tests::ConfigHomeGuard::set(dir.path());

        let err = match prepare_session(FallbackInteraction::NonInteractive, Some("reviewer"), None)
            .await
        {
            Err(err) => err,
            other => panic!("expected a refused start for an empty OPENAI_API_KEY, got {other:?}"),
        };
        assert!(err.is_refused(), "{err}");
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains("Anonymous fallback is disabled"),
            "{err}"
        );
    }
}

#[cfg(test)]
mod yes_flag_tests {
    use super::*;

    #[test]
    fn headless_yes_defaults_off() {
        let cli = Cli::try_parse_from(["shai", "-p", "hi"]).unwrap();
        assert!(!cli.yes);
        let cli = Cli::try_parse_from(["shai", "-p", "hi", "--yes"]).unwrap();
        assert!(cli.yes);
    }

    #[test]
    fn serve_yes_defaults_off() {
        let cli = Cli::try_parse_from(["shai", "serve"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::Serve { yes: false, .. })
        ));
        let cli = Cli::try_parse_from(["shai", "serve", "--yes"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::Serve { yes: true, .. })
        ));
    }
}
