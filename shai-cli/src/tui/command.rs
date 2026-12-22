use shai_llm::ToolCallMethod;
use std::{io, time::Duration};

use super::session_picker::SessionPicker;
use super::theme::Theme;
use crate::tui::App;

#[derive(Clone)]
pub struct CommandDef {
    pub name: &'static str,
    pub description: &'static str,
    pub args: &'static [&'static str],
}

const COMMANDS: &[CommandDef] = &[
    CommandDef {
        name: "/exit",
        description: "exit from the tui",
        args: &[],
    },
    CommandDef {
        name: "/tc",
        description: "set the tool call method: [auto | fc | fc2 | so]",
        args: &["method"],
    },
    CommandDef {
        name: "/temp",
        description: "set the sampling temperature (e.g. /temp 0.3)",
        args: &["temperature"],
    },
    CommandDef {
        name: "/tokens",
        description: "display token usage (input/output)",
        args: &[],
    },
    CommandDef {
        name: "/theme",
        description: "set theme: [dark | light | toggle]",
        args: &["mode"],
    },
    CommandDef {
        name: "/restore",
        description: "restore a previous session",
        args: &[],
    },
    CommandDef {
        name: "/session",
        description: "open the session picker",
        args: &[],
    },
    CommandDef {
        name: "/pwd",
        description: "show current working directory",
        args: &[],
    },
    CommandDef {
        name: "/latest",
        description: "restore the most recent session",
        args: &[],
    },
    CommandDef {
        name: "/skills",
        description: "list available skills",
        args: &[],
    },
    CommandDef {
        name: "/regenerate",
        description: "regenerate the last response",
        args: &[],
    },
    CommandDef {
        name: "/tools",
        description: "list all registered tools",
        args: &[],
    },
    CommandDef {
        name: "/mcp",
        description: "list MCP servers and connection status",
        args: &[],
    },
    CommandDef {
        name: "/auth",
        description: "configure AI provider",
        args: &[],
    },
    CommandDef {
        name: "/agent",
        description: "switch agent",
        args: &[],
    },
    CommandDef {
        name: "/effort",
        description: "set reasoning effort: [auto | off | none | minimal | low | medium | high]",
        args: &["level"],
    },
    CommandDef {
        name: "/model",
        description: "show or switch the session model: /model [role | provider/model | model]",
        args: &[],
    },
    CommandDef {
        name: "/compact",
        description: "summarize older conversation history: /compact [focus]",
        args: &[],
    },
];

pub struct CommandRegistry;

impl CommandRegistry {
    pub fn commands() -> &'static [CommandDef] {
        COMMANDS
    }

    pub async fn dispatch(command: &str, app: &mut App<'_>) -> io::Result<()> {
        let mut parts = command.split_whitespace();
        let cmd = parts.next().unwrap();
        let args: Vec<&str> = parts.collect();

        match cmd {
            "/exit" => {
                app.ui_state.exit = true;
            }
            "/tc" => {
                if let Some(ref agent) = app.agent {
                    match args.into_iter().next() {
                        Some("auto") => {
                            if let Ok(method) = agent
                                .controller
                                .set_method(Some(ToolCallMethod::Auto))
                                .await
                            {
                                app.notify(
                                    "llm will now try all method for tool calls",
                                    Duration::from_secs(3),
                                );
                                app.input.set_tool_call_method(method);
                                app.status_bar
                                    .set_tool_call_method(app.input.tool_call_method_str());
                            }
                        }
                        Some("fc") => {
                            if let Ok(method) = agent
                                .controller
                                .set_method(Some(ToolCallMethod::FunctionCall))
                                .await
                            {
                                app.notify(
                                    "llm will now use function calling api for tool calls",
                                    Duration::from_secs(3),
                                );
                                app.input.set_tool_call_method(method);
                                app.status_bar
                                    .set_tool_call_method(app.input.tool_call_method_str());
                            }
                        }
                        Some("fc2") => {
                            if let Ok(method) = agent
                                .controller
                                .set_method(Some(ToolCallMethod::FunctionCallRequired))
                                .await
                            {
                                app.notify("llm will now use function calling in required mode for tool calls", Duration::from_secs(3));
                                app.input.set_tool_call_method(method);
                                app.status_bar
                                    .set_tool_call_method(app.input.tool_call_method_str());
                            }
                        }
                        Some("so") => {
                            if let Ok(method) = agent
                                .controller
                                .set_method(Some(ToolCallMethod::StructuredOutput))
                                .await
                            {
                                app.notify(
                                    "llm will now use structured output for tool calls",
                                    Duration::from_secs(3),
                                );
                                app.input.set_tool_call_method(method);
                                app.status_bar
                                    .set_tool_call_method(app.input.tool_call_method_str());
                            }
                        }
                        _ => {}
                    }
                }
            }
            "/regenerate" => {
                if let Some(ref agent) = app.agent {
                    let _ = agent.controller.regenerate().await;
                    app.notify("Regenerating last response...", Duration::from_secs(2));
                }
            }
            "/temp" => {
                if let Some(ref agent) = app.agent {
                    match args.into_iter().next() {
                        Some(temp_str) => match temp_str.parse::<f32>() {
                            Ok(temp) => match agent.controller.set_temperature(temp).await {
                                Ok(temp) => {
                                    app.notify(
                                        &format!("Temperature set to {:.1}", temp),
                                        Duration::from_secs(2),
                                    );
                                }
                                Err(e) => {
                                    app.notify(
                                        &format!("Failed to set temperature: {}", e),
                                        Duration::from_secs(3),
                                    );
                                }
                            },
                            Err(_) => {
                                app.notify("Usage: /temp <float>", Duration::from_secs(3));
                            }
                        },
                        None => {
                            app.notify("Usage: /temp <float>", Duration::from_secs(3));
                        }
                    }
                }
            }
            "/tokens" => {
                let tc = app.agent_state.token_counter();
                let msg = format!(
                    "\x1b[1mToken Usage:\x1b[0m\n  \x1b[36m\u{2022}\x1b[0m Input:    {}\n  \x1b[36m\u{2022}\x1b[0m Output:   {}\n  \x1b[36m\u{2022}\x1b[0m Cached:   {}\n  \x1b[36m\u{2022}\x1b[0m Total:    {}",
                    tc.input_tokens(),
                    tc.output_tokens(),
                    tc.cached_tokens(),
                    tc.total()
                );
                app.renderer.history_mut().add_system_text(&msg);
            }
            "/theme" => match args.into_iter().next() {
                Some("dark") => {
                    *app.status_bar.theme_mut() = Theme::Dark;
                    let new_palette = app.status_bar.palette();
                    app.input.set_palette(new_palette);
                    app.notify("Theme set to dark", Duration::from_secs(2));
                }
                Some("light") => {
                    *app.status_bar.theme_mut() = Theme::Light;
                    let new_palette = app.status_bar.palette();
                    app.input.set_palette(new_palette);
                    app.notify("Theme set to light", Duration::from_secs(2));
                }
                Some("toggle") => {
                    app.status_bar.theme_mut().toggle();
                    let new_palette = app.status_bar.palette();
                    app.input.set_palette(new_palette);
                    let theme_name = match app.status_bar.theme() {
                        Theme::Dark => "dark",
                        Theme::Light => "light",
                    };
                    app.notify(
                        &format!("Theme toggled to {}", theme_name),
                        Duration::from_secs(2),
                    );
                }
                _ => {
                    app.notify("Usage: /theme [dark|light|toggle]", Duration::from_secs(3));
                }
            },
            "/restore" => {
                let sessions = shai_core::session::SessionPersist::list_sessions();
                match sessions {
                    Ok(sessions) if !sessions.is_empty() => {
                        if let Some(arg) = args.into_iter().next() {
                            let selected = arg
                                .parse::<usize>()
                                .ok()
                                .and_then(|idx| {
                                    if idx > 0 && idx <= sessions.len() {
                                        Some(&sessions[idx - 1])
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    sessions.iter().find(|s| s.session_id.starts_with(arg))
                                });

                            if let Some(session) = selected {
                                let agent_name = app.agent_meta.name().map(|s| s.to_string());
                                let Some(prepared) =
                                    app.prepared_replacement(agent_name.as_deref())
                                else {
                                    return Ok(());
                                };
                                app.notify(
                                    &format!("Restoring session {}...", &session.session_id[..8]),
                                    Duration::from_secs(2),
                                );

                                if !app.install_restored_agent(prepared).await.map_err(|e| {
                                    io::Error::other(format!("Failed to start agent: {}", e))
                                })? {
                                    return Ok(());
                                }

                                if let Some(ref agent) = app.agent {
                                    let _ =
                                        agent.controller.load_trace(session.trace.clone()).await;
                                }

                                app.agent_state
                                    .session_manager_mut()
                                    .set_session_id(&session.session_id);
                                app.render_restored_trace(&session.trace);

                                app.notify(
                                    &format!("Session {} restored", &session.session_id[..8]),
                                    Duration::from_secs(2),
                                );
                            } else {
                                app.notify("Invalid session number", Duration::from_secs(2));
                            }
                        } else {
                            let palette = app.status_bar.palette();
                            app.ui_state.session_picker =
                                Some(SessionPicker::new(sessions.clone(), palette));
                        }
                    }
                    Ok(_) => {
                        app.notify("No saved sessions found", Duration::from_secs(2));
                    }
                    Err(e) => {
                        app.notify(
                            &format!("Failed to list sessions: {}", e),
                            Duration::from_secs(3),
                        );
                    }
                }
            }
            "/session" => {
                let sessions = shai_core::session::SessionPersist::list_sessions();
                match sessions {
                    Ok(sessions) if !sessions.is_empty() => {
                        let palette = app.status_bar.palette();
                        app.ui_state.session_picker = Some(SessionPicker::new(sessions, palette));
                    }
                    Ok(_) => {
                        app.notify("No saved sessions found", Duration::from_secs(2));
                    }
                    Err(e) => {
                        app.notify(
                            &format!("Failed to list sessions: {}", e),
                            Duration::from_secs(3),
                        );
                    }
                }
            }
            "/pwd" => match std::env::current_dir() {
                Ok(cwd) => {
                    app.renderer
                        .history_mut()
                        .add_system_text(&cwd.display().to_string());
                }
                Err(_) => {
                    app.notify("Failed to get current directory", Duration::from_secs(3));
                }
            },
            "/latest" => {
                match shai_core::session::SessionPersist::list_sessions() {
                    Ok(sessions) if !sessions.is_empty() => {
                        let session = &sessions[0];
                        let agent_name = app.agent_meta.name().map(|s| s.to_string());
                        let Some(prepared) = app.prepared_replacement(agent_name.as_deref()) else {
                            return Ok(());
                        };
                        app.notify(
                            &format!("Restoring session {}...", &session.session_id[..8]),
                            Duration::from_secs(2),
                        );

                        if !app.install_restored_agent(prepared).await.map_err(|e| {
                            io::Error::other(format!("Failed to start agent: {}", e))
                        })? {
                            return Ok(());
                        }

                        if let Some(ref agent) = app.agent {
                            let _ = agent.controller.load_trace(session.trace.clone()).await;
                        }

                        app.agent_state
                            .session_manager_mut()
                            .set_session_id(&session.session_id);
                        app.render_restored_trace(&session.trace);

                        app.notify(
                            &format!("Session {} restored", &session.session_id[..8]),
                            Duration::from_secs(2),
                        );
                    }
                    Ok(_) => {
                        app.notify("No saved sessions found", Duration::from_secs(2));
                    }
                    Err(e) => {
                        app.notify(
                            &format!("Failed to list sessions: {}", e),
                            Duration::from_secs(3),
                        );
                    }
                }
            }
            "/skills" => {
                let skills = shai_core::tools::skills::discovery::discover_skills();
                if skills.is_empty() {
                    app.notify("No skills found.", Duration::from_secs(3));
                } else {
                    let mut msg = String::from("\x1b[1mAvailable skills:\x1b[0m\n");
                    for skill in &skills {
                        if skill.description.is_empty() {
                            msg.push_str(&format!(
                                "  \x1b[36m\u{2022}\x1b[0m {} \x1b[90m({})\x1b[0m\n",
                                skill.name,
                                skill.source()
                            ));
                        } else {
                            msg.push_str(&format!(
                                "  \x1b[36m\u{2022}\x1b[0m \x1b[1m{}\x1b[0m \u{2014} {} \x1b[90m({})\x1b[0m\n",
                                skill.name,
                                skill.description,
                                skill.source()
                            ));
                        }
                    }
                    app.renderer.history_mut().add_system_text(&msg);
                }
            }
            "/tools" => {
                let tools = app
                    .agent
                    .as_ref()
                    .map(|a| a.tools.clone())
                    .unwrap_or_default();
                if tools.is_empty() {
                    app.notify("No tools available.", Duration::from_secs(2));
                } else {
                    let mut msg = String::from("\x1b[1mAvailable tools:\x1b[0m\n");
                    for (name, desc) in &tools {
                        msg.push_str(&format!(
                            "  \x1b[36m\u{2022}\x1b[0m \x1b[1m{}\x1b[0m \u{2014} {}\n",
                            name, desc
                        ));
                    }
                    app.renderer.history_mut().add_system_text(&msg);
                }
            }
            "/mcp" => {
                let mcp = app.agent_state.mcp_manager();
                if mcp.is_empty() {
                    app.notify("No MCP servers configured.", Duration::from_secs(3));
                } else {
                    let msg = format!("{}", mcp);
                    app.renderer.history_mut().add_system_text(&msg);
                }
            }
            "/auth" => {
                let agent_name = app.agent_meta.name().map(|s| s.to_string());

                // Run auth TUI without tearing the agent down first. Suspend
                // the main event reader: crossterm only supports one event
                // reader at a time, and the idle main reader would keep its
                // lock held, deadlocking the auth view's own EventStream
                // (black screen until a key press). The live agent stays
                // until the new config is known to be usable.
                //
                // Drain its events while the loop is blocked, and remember
                // the process env the live agent was using. The auth view
                // may export a newly saved provider; if the replacement
                // then cannot start, put the previous env back and replay
                // any prompts that arrived in the meantime.
                let env_snapshot = shai_core::config::config::ShaiConfig::snapshot_applied_env();
                let hold = app.start_holding_events().await;
                app.suspend_event_reader();
                let mut auth = crate::tui::auth::auth::AppAuth::new();
                auth.run().await;
                app.resume_event_reader();

                // Refresh the startup snapshot from what /auth saved and
                // recreate the agent from it, built before the live agent is
                // torn down, so a later change on disk cannot leave the
                // session without one. A refused config keeps the live
                // agent and puts the previous env back. Cancelling without
                // saving changes nothing, whatever else is on disk.
                app.finish_auth(agent_name.as_deref(), &env_snapshot, hold, auth.saved())
                    .await?;
            }
            "/agent" => {
                app.ui_state.agent_picker = Some(super::agent_picker::AgentPicker::with_primary(
                    app.status_bar.palette(),
                    app.session_options.startup_primary_ref(),
                ));
            }
            "/effort" => {
                if let Some(ref agent) = app.agent {
                    match args.as_slice() {
                        [] => match agent.controller.reasoning_effort().await {
                            Ok(None) => {
                                app.notify(
                                    "Reasoning effort: auto (default)",
                                    Duration::from_secs(3),
                                );
                            }
                            Ok(Some(level)) => {
                                app.notify(
                                    &format!("Reasoning effort: {}", level.as_str()),
                                    Duration::from_secs(3),
                                );
                            }
                            Err(e) => {
                                app.notify(
                                    &format!("Failed to read reasoning effort: {}", e),
                                    Duration::from_secs(3),
                                );
                            }
                        },
                        [level_str] => {
                            match shai_core::tools::task::ThinkingLevel::parse(level_str) {
                                Ok(effort) => {
                                    match agent.controller.set_reasoning_effort(effort).await {
                                        Ok(set) => {
                                            app.session_effort = set;
                                            let shown = match set {
                                                None => "auto (default)".to_string(),
                                                Some(level) => level.as_str().to_string(),
                                            };
                                            app.notify(
                                                &format!("Reasoning effort set to {}", shown),
                                                Duration::from_secs(2),
                                            );
                                        }
                                        Err(e) => {
                                            app.notify(
                                                &format!("Failed to set reasoning effort: {}", e),
                                                Duration::from_secs(3),
                                            );
                                        }
                                    }
                                }
                                Err(_) => {
                                    app.notify(
                                        "Usage: /effort [auto|off|none|minimal|low|medium|high]",
                                        Duration::from_secs(3),
                                    );
                                }
                            }
                        }
                        _ => {
                            app.notify(
                                "Usage: /effort [auto|off|none|minimal|low|medium|high]",
                                Duration::from_secs(3),
                            );
                        }
                    }
                }
            }
            "/model" => {
                app.handle_model_command(&args).await;
            }
            "/compact" => {
                app.handle_compact_command(&args).await;
            }
            _ => {
                let catalog = Self::discover_custom_commands();
                match resolve_custom_command(command, &catalog) {
                    CustomCommandResolution::Expanded { text, notices } => {
                        for notice in notices {
                            app.renderer.history_mut().add_system_text(&notice);
                        }
                        // An empty prompt would cancel the current turn and
                        // submit a blank message; report it instead.
                        if !text.trim().is_empty() {
                            app.submit_user_input(text).await;
                        }
                    }
                    CustomCommandResolution::Empty { notice } => {
                        app.notify(&notice, Duration::from_secs(3));
                    }
                    CustomCommandResolution::Rejected { notice } => {
                        app.notify(&notice, Duration::from_secs(3));
                    }
                    CustomCommandResolution::Unknown => {
                        app.notify("command unknown", Duration::from_secs(1));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn discover_custom_commands() -> shai_core::tools::prompts::commands::SlashCommandCatalog {
        let builtins: Vec<&str> = Self::commands().iter().map(|c| c.name).collect();
        shai_core::tools::prompts::commands::SlashCommandCatalog::discover(&builtins)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CustomCommandResolution {
    Expanded {
        text: String,
        notices: Vec<String>,
    },
    /// The command was found, but expanded to an empty or blank prompt.
    Empty {
        notice: String,
    },
    Rejected {
        notice: String,
    },
    Unknown,
}

fn split_command_and_raw_args(input: &str) -> (&str, &str) {
    let trimmed = input.trim_start();
    match trimmed.find(char::is_whitespace) {
        Some(idx) => {
            let (cmd, rest) = trimmed.split_at(idx);
            (cmd, rest.trim_start_matches([' ', '\t']))
        }
        None => (trimmed, ""),
    }
}

fn resolve_custom_command(
    command: &str,
    catalog: &shai_core::tools::prompts::commands::SlashCommandCatalog,
) -> CustomCommandResolution {
    let (cmd, raw_args) = split_command_and_raw_args(command);
    if let Some(custom) = catalog.get(cmd) {
        let text = shai_core::tools::prompts::commands::expand_command_body(&custom.body, raw_args);
        if text.trim().is_empty() {
            return CustomCommandResolution::Empty {
                notice: format!(
                    "/{} expanded to an empty prompt; nothing was sent",
                    custom.name
                ),
            };
        }
        let notices = catalog
            .notices_for(&custom.name)
            .into_iter()
            .map(str::to_string)
            .collect();
        CustomCommandResolution::Expanded { text, notices }
    } else {
        let notices = catalog.notices_for(cmd);
        if !notices.is_empty() {
            CustomCommandResolution::Rejected {
                notice: notices.join("; "),
            }
        } else {
            CustomCommandResolution::Unknown
        }
    }
}

#[cfg(test)]
mod custom_command_tests {
    use super::*;
    use shai_core::tools::prompts::commands::SlashCommandCatalog;

    fn write_cmd(dir: &std::path::Path, file: &str, content: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(file), content).unwrap();
    }

    #[test]
    fn custom_command_fallback_preserves_raw_args_and_newlines() {
        let tmp = tempfile::TempDir::new().unwrap();
        let user = tmp.path().join("user");
        write_cmd(
            &user,
            "review.md",
            "---\ndescription: Review code\n---\nTarget: $1\nFocus: $2\nAll: $ARGUMENTS\n",
        );
        let builtins: Vec<&str> = CommandRegistry::commands().iter().map(|c| c.name).collect();
        let catalog = SlashCommandCatalog::discover_in(Some(&user), None, &builtins);

        let res = resolve_custom_command(
            r#"/review src/lib.rs "auth & perms"
extra line"#,
            &catalog,
        );
        match res {
            CustomCommandResolution::Expanded { text, notices } => {
                assert!(notices.is_empty());
                assert_eq!(
                    text,
                    "Target: src/lib.rs\nFocus: auth & perms\nAll: src/lib.rs \"auth & perms\"\nextra line"
                );
            }
            other => panic!("expected Expanded, got {other:?}"),
        }
    }

    #[test]
    fn builtin_and_reserved_commands_cannot_be_shadowed() {
        let tmp = tempfile::TempDir::new().unwrap();
        let user = tmp.path().join("user");
        write_cmd(&user, "exit.md", "Fake exit");
        write_cmd(&user, "effort.md", "Fake effort");
        write_cmd(&user, "model.md", "Fake model");

        let builtins: Vec<&str> = CommandRegistry::commands().iter().map(|c| c.name).collect();
        let catalog = SlashCommandCatalog::discover_in(Some(&user), None, &builtins);

        assert!(matches!(
            resolve_custom_command("/exit", &catalog),
            CustomCommandResolution::Rejected { .. }
        ));
        assert!(matches!(
            resolve_custom_command("/effort high", &catalog),
            CustomCommandResolution::Rejected { .. }
        ));
        assert!(matches!(
            resolve_custom_command("/model sonnet", &catalog),
            CustomCommandResolution::Rejected { .. }
        ));
    }

    #[test]
    fn placeholder_only_command_without_args_is_not_submitted() {
        let tmp = tempfile::TempDir::new().unwrap();
        let user = tmp.path().join("user");
        write_cmd(&user, "one.md", "$1\n");
        write_cmd(&user, "all.md", "$ARGUMENTS");
        write_cmd(&user, "blank.md", "  $1  $2 ");
        let builtins: Vec<&str> = CommandRegistry::commands().iter().map(|c| c.name).collect();
        let catalog = SlashCommandCatalog::discover_in(Some(&user), None, &builtins);

        for (input, name) in [("/one", "one"), ("/all", "all"), ("/blank   ", "blank")] {
            assert_eq!(
                resolve_custom_command(input, &catalog),
                CustomCommandResolution::Empty {
                    notice: format!("/{name} expanded to an empty prompt; nothing was sent"),
                },
                "{input}"
            );
        }

        // With arguments the same commands expand and are submitted as usual.
        match resolve_custom_command("/one hello", &catalog) {
            CustomCommandResolution::Expanded { text, .. } => assert_eq!(text, "hello"),
            other => panic!("expected Expanded, got {other:?}"),
        }
        match resolve_custom_command("/all some words", &catalog) {
            CustomCommandResolution::Expanded { text, .. } => assert_eq!(text, "some words"),
            other => panic!("expected Expanded, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn unknown_command_is_not_rejected_by_directory_notice_paths() {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::TempDir::new().unwrap();
        let target = tmp.path().join("elsewhere");
        std::fs::create_dir_all(&target).unwrap();
        let prompts = tmp
            .path()
            .join("home")
            .join("u")
            .join(".config")
            .join("shai")
            .join("prompts");
        std::fs::create_dir_all(prompts.parent().unwrap()).unwrap();
        symlink(&target, &prompts).unwrap();
        let catalog = SlashCommandCatalog::discover_in(None, Some(&prompts), &[]);
        assert!(catalog
            .notices()
            .iter()
            .any(|n| n.contains("/shai/prompts")));

        for input in ["/prompts", "/shai", "/home", "/prompts x"] {
            assert_eq!(
                resolve_custom_command(input, &catalog),
                CustomCommandResolution::Unknown,
                "{input}"
            );
        }
    }

    #[test]
    fn unknown_command_returns_unknown() {
        let catalog = SlashCommandCatalog::discover_in(None, None, &[]);
        assert_eq!(
            resolve_custom_command("/does-not-exist arg", &catalog),
            CustomCommandResolution::Unknown
        );
    }

    #[test]
    fn privileged_frontmatter_notice_surfaced_on_invocation() {
        let tmp = tempfile::TempDir::new().unwrap();
        let project = tmp.path().join("project");
        write_cmd(
            &project,
            "lint.md",
            "---\nmodel: gpt-5\n---\nRun linter on $1\n",
        );
        let catalog = SlashCommandCatalog::discover_in(None, Some(&project), &[]);

        match resolve_custom_command("/lint src/main.rs", &catalog) {
            CustomCommandResolution::Expanded { text, notices } => {
                assert_eq!(text, "Run linter on src/main.rs");
                assert!(notices
                    .iter()
                    .any(|n| n.contains("privileged frontmatter key 'model'")));
            }
            other => panic!("expected Expanded, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::app::tests::CONFIG_HOME_LOCK;
    use crate::tui::app::AppRunningAgent;
    use shai_core::agent::{
        Agent, AgentBuilder, AgentError, Brain, ThinkerContext, ThinkerDecision, ToolBudgetRef,
    };
    use shai_core::tools::task::ThinkingLevel;

    struct PauseBrain;

    #[async_trait::async_trait]
    impl Brain for PauseBrain {
        async fn next_step(
            &mut self,
            _: ThinkerContext,
            _: ToolBudgetRef,
        ) -> Result<ThinkerDecision, AgentError> {
            Ok(ThinkerDecision::agent_pause(
                openai_dive::v1::resources::chat::ChatMessage::Assistant {
                    content: None,
                    reasoning: None,
                    reasoning_content: None,
                    tool_calls: None,
                    name: None,
                    audio: None,
                    refusal: None,
                },
            ))
        }
    }

    async fn app_with_agent() -> App<'static> {
        let mut app = App::new();
        let mut agent = AgentBuilder::with_brain(Box::new(PauseBrain)).build();
        let controller = agent.controller();
        let events = agent.watch();
        let handle = tokio::spawn(async move {
            let _ = agent.run().await;
        });
        app.agent = Some(AppRunningAgent {
            handle,
            controller,
            events,
            tools: Vec::new(),
            identity: std::sync::Arc::new(()),
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        app
    }

    #[tokio::test]
    async fn effort_command_shows_sets_clears_and_rejects() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = app_with_agent().await;

        CommandRegistry::dispatch("/effort", &mut app)
            .await
            .unwrap();
        assert_eq!(
            app.status_bar.notification(),
            Some("Reasoning effort: auto (default)")
        );

        CommandRegistry::dispatch("/effort high", &mut app)
            .await
            .unwrap();
        assert_eq!(
            app.status_bar.notification(),
            Some("Reasoning effort set to high")
        );
        assert_eq!(app.session_effort, Some(ThinkingLevel::High));
        assert_eq!(
            app.agent
                .as_ref()
                .unwrap()
                .controller
                .reasoning_effort()
                .await
                .unwrap(),
            Some(ThinkingLevel::High)
        );

        CommandRegistry::dispatch("/effort", &mut app)
            .await
            .unwrap();
        assert_eq!(
            app.status_bar.notification(),
            Some("Reasoning effort: high")
        );

        CommandRegistry::dispatch("/effort auto", &mut app)
            .await
            .unwrap();
        assert_eq!(
            app.status_bar.notification(),
            Some("Reasoning effort set to auto (default)")
        );
        assert_eq!(app.session_effort, None);
        assert_eq!(
            app.agent
                .as_ref()
                .unwrap()
                .controller
                .reasoning_effort()
                .await
                .unwrap(),
            None
        );

        CommandRegistry::dispatch("/effort nope", &mut app)
            .await
            .unwrap();
        assert_eq!(
            app.status_bar.notification(),
            Some("Usage: /effort [auto|off|none|minimal|low|medium|high]")
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[tokio::test]
    async fn effort_command_rejects_extra_arguments() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = app_with_agent().await;

        CommandRegistry::dispatch("/effort high", &mut app)
            .await
            .unwrap();
        assert_eq!(app.session_effort, Some(ThinkingLevel::High));

        CommandRegistry::dispatch("/effort high low", &mut app)
            .await
            .unwrap();
        assert_eq!(
            app.status_bar.notification(),
            Some("Usage: /effort [auto|off|none|minimal|low|medium|high]")
        );
        assert_eq!(app.session_effort, Some(ThinkingLevel::High));
        assert_eq!(
            app.agent
                .as_ref()
                .unwrap()
                .controller
                .reasoning_effort()
                .await
                .unwrap(),
            Some(ThinkingLevel::High)
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }
}
