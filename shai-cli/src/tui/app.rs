#![allow(clippy::collapsible_if)]
#![allow(clippy::large_enum_variant)]
#![allow(clippy::collapsible_match)]
use std::io::{self, Write};

use crossterm::execute;
use crossterm::terminal::{self, disable_raw_mode};
use futures::StreamExt;
use ratatui::prelude::CrosstermBackend;
use ratatui::Terminal;
use ratatui::{TerminalOptions, Viewport};
use shai_core::agent::{AgentController, AgentEvent, PublicAgentState};
use shai_core::runners::coder::coder::coder;
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;
use tokio::time::{interval, Duration};
use tracing::{debug, warn};

use super::agent_meta::AgentMeta;
use super::agent_state::AgentState;
use crate::session_options::{SessionOptions, SessionStartError, StartupRefresh};

use super::handler::AgentHandler;
use super::input::InputArea;
use super::renderer::RenderManager;
use super::session_picker::SessionPicker;
use super::shortcuts::Shortcuts;
use super::statusbar::StatusBar;
use super::theme::Theme;
use super::ui_state::UiState;

pub struct AppRunningAgent {
    pub(crate) handle: JoinHandle<()>,
    pub(crate) events: broadcast::Receiver<AgentEvent>,
    pub(crate) controller: AgentController,
    pub(crate) tools: Vec<(String, String)>,
    pub(crate) identity: std::sync::Arc<()>,
}

pub enum InitialModal {
    None,
    AgentPicker,
    SessionPicker,
}

pub struct App<'a> {
    pub(crate) terminal: Option<Terminal<CrosstermBackend<io::Stdout>>>,
    pub(crate) agent: Option<AppRunningAgent>,
    pub(crate) agent_state: AgentState,
    pub(crate) agent_meta: AgentMeta,
    pub(crate) ui_state: UiState<'a>,
    pub(crate) renderer: RenderManager,
    pub(crate) input: InputArea<'a>,
    pub(crate) shortcuts: Shortcuts,
    pub(crate) status_bar: StatusBar,
    pub(crate) initial_modal: InitialModal,
    pub(crate) initial_prompt: Option<String>,
    pub(crate) session_options: SessionOptions,
    /// Session reasoning effort from `--effort` or `/effort`. `None` is `auto`.
    pub(crate) session_effort: Option<shai_core::tools::task::ThinkingLevel>,
    /// Lines about the session's options that are waiting to be shown.
    pub(crate) session_notices: Vec<String>,
    /// Agents this session has started so far.
    pub(crate) agents_started: u32,
    pub(crate) event_reader: Option<crossterm::event::EventStream>,
    event_hold_depth: u32,
}

/// A replacement loaded once, so construction does not read the agent
/// or auth file again after the live agent has been torn down.
pub(crate) enum PreparedAgent {
    Named {
        name: String,
        config: shai_core::config::agent::AgentConfig,
    },
    Primary(shai_core::config::config::ShaiConfig),
}

struct BuiltAgent {
    agent: shai_core::agent::AgentCore,
    name: Option<String>,
    model: String,
    provider: String,
    mcp_status: Option<Vec<shai_core::tools::McpServerStatus>>,
    apply_env: Option<shai_core::config::config::ShaiConfig>,
}

pub(crate) struct EventPump {
    stop_tx: tokio::sync::oneshot::Sender<()>,
    handle: JoinHandle<(broadcast::Receiver<AgentEvent>, Vec<AgentEvent>)>,
    identity: std::sync::Arc<()>,
}

struct EventPumpTask {
    stop_tx: tokio::sync::oneshot::Sender<()>,
    handle: JoinHandle<(broadcast::Receiver<AgentEvent>, Vec<AgentEvent>)>,
    ready_rx: tokio::sync::oneshot::Receiver<()>,
}

fn start_event_pump(mut rx: broadcast::Receiver<AgentEvent>) -> EventPumpTask {
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(async move {
        let _ = ready_tx.send(());
        let mut held = Vec::new();
        loop {
            tokio::select! {
                ev = rx.recv() => match ev {
                    Ok(ev) => held.push(ev),
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                },
                _ = &mut stop_rx => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(ev) => held.push(ev),
                Err(broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(_) => break,
            }
        }
        (rx, held)
    });
    EventPumpTask {
        stop_tx,
        handle,
        ready_rx,
    }
}

impl App<'_> {
    pub fn set_session_effort(&mut self, effort: Option<shai_core::tools::task::ThinkingLevel>) {
        self.session_effort = effort;
    }

    pub async fn start_agent(
        &mut self,
        agent_name: Option<&str>,
    ) -> Result<String, Box<dyn std::error::Error>> {
        // As at start-up: a config file that is there and cannot be read
        // is not replaced by the built-in default, which would send the
        // conversation to a provider the user did not choose.
        // Uses the startup primary snapshot from `prepare_session` so the
        // file is not read again after the fallback gate passes.
        let prepared =
            Self::load_initial_prepared(agent_name, self.session_options.startup_primary_ref())?;
        self.start_prepared(prepared).await
    }

    pub(crate) fn load_initial_prepared(
        agent_name: Option<&str>,
        startup_primary: Option<
            Result<
                &shai_core::config::config::ShaiConfig,
                &shai_core::config::roles::PrimaryConfigError,
            >,
        >,
    ) -> Result<PreparedAgent, Box<dyn std::error::Error>> {
        match agent_name {
            Some(name) => {
                let config = shai_core::config::agent::AgentConfig::load_with_primary_result(
                    name,
                    startup_primary,
                )?;
                Ok(PreparedAgent::Named {
                    name: name.to_string(),
                    config,
                })
            }
            None => {
                // The snapshot may have been kept for a keyed named agent
                // while the primary itself is refused by the policy, so it
                // goes through the same check as any other primary load.
                let primary = SessionOptions::primary_from_snapshot(startup_primary)?;
                Ok(PreparedAgent::Primary(primary))
            }
        }
    }

    pub(crate) fn load_prepared(
        &self,
        agent_name: Option<&str>,
    ) -> Result<PreparedAgent, Box<dyn std::error::Error>> {
        // Mid-session switches build from the same startup snapshot as first
        // start (refreshed after `/auth`), so the policy and provider the
        // session started with do not depend on the auth file staying put.
        Self::load_initial_prepared(agent_name, self.session_options.startup_primary_ref())
    }

    /// Load the replacement, or tell the user why the live agent is kept.
    pub(crate) fn prepared_replacement(
        &mut self,
        agent_name: Option<&str>,
    ) -> Option<PreparedAgent> {
        match self.load_prepared(agent_name) {
            Ok(prepared) => Some(prepared),
            Err(error) => {
                self.session_notices
                    .push(format!("the agent was not replaced: {error}"));
                None
            }
        }
    }

    pub(crate) async fn start_prepared(
        &mut self,
        prepared: PreparedAgent,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let built = self.build_agent(prepared).await?;
        Ok(self.install_built(built).await)
    }

    async fn build_agent(
        &mut self,
        prepared: PreparedAgent,
    ) -> Result<BuiltAgent, Box<dyn std::error::Error>> {
        use shai_core::agent::builder::AgentBuilder;

        match prepared {
            PreparedAgent::Named { name, config } => {
                let model = config.llm_provider.model.clone();
                let provider = config.llm_provider.provider.clone();
                // Same snapshot the agent was loaded from, so construction
                // does not read the auth file again.
                let snapshot = self
                    .session_options
                    .startup_primary_ref()
                    .map(|result| result.cloned().map_err(Clone::clone));
                let agent_builder = AgentBuilder::from_config_with_primary_result(
                    config,
                    snapshot.as_ref().map(Result::as_ref),
                )
                .await?;
                let mcp_status = agent_builder.mcp_status.clone();
                Ok(BuiltAgent {
                    agent: agent_builder.build(),
                    name: Some(name),
                    model,
                    provider,
                    mcp_status: Some(mcp_status),
                    apply_env: None,
                })
            }
            PreparedAgent::Primary(config) => {
                // Do not call get_llm_from_config: that exports provider
                // variables into the process before we know this build will
                // be installed. Child tools of a still-running live agent
                // would then see the replacement's credentials.
                let (llm, model) = config.llm_from_config().await?;
                let provider = llm.provider().name().to_string();
                Ok(BuiltAgent {
                    agent: {
                        let mut agent = coder(Arc::new(llm), model.clone());
                        agent.add_display_secrets(
                            shai_core::config::model_switch::provider_secret_values(Some(&config)),
                        );
                        agent
                    },
                    name: None,
                    model,
                    provider,
                    mcp_status: None,
                    apply_env: Some(config),
                })
            }
        }
    }

    async fn install_built(&mut self, mut built: BuiltAgent) -> String {
        use shai_core::agent::Agent;

        if let Some(config) = built.apply_env.as_ref() {
            config.set_env_vars();
        }

        // The agent this one replaces may have handed off without its
        // announcement having been read. Say so before moving on.
        self.show_unseen_switch();
        // What the session was asked for follows the config, which is read
        // again for every agent: a handoff still to come is aimed at what its
        // target resolves to now, or given up if it no longer resolves.
        if self.agents_started > 0 {
            let notices = self.session_options.refresh();
            self.session_notices.extend(notices);
        }

        self.agent_meta.set_model(built.model.clone());
        self.agent_meta.set_provider(built.provider.clone());
        self.agent_meta.set_name(built.name.clone());
        if let Some(mcp_status) = built.mcp_status {
            self.agent_state.mcp_manager_mut().set_servers(mcp_status);
        }

        // A handoff that has not happened yet stays armed on an agent that
        // replaces the previous one, if that agent can hand off at all. Once
        // it has happened, no agent is armed again. The advisor follows the
        // session from one agent to the next, and so does its review counter.
        let notices = self.session_options.arm(&mut built.agent);
        self.session_notices.extend(notices);

        *built.agent.reasoning_effort.write().await = self.session_effort;

        let banner = if let Some(ref name) = built.name {
            format!(
                "\x1b[2m░ agent {} - {} on {}\x1b[0m",
                name, built.model, built.provider
            )
        } else {
            format!("\x1b[2m░ {} on {}\x1b[0m", built.model, built.provider)
        };

        let controller = built.agent.controller();
        let events = built.agent.watch();
        let handle = tokio::spawn(async move {
            match built.agent.run().await {
                Ok(result) => debug!(target: "agent::loop", "Agent completed: {:?}", result),
                Err(error) => warn!(target: "agent::loop", "Agent failed: {}", error),
            }
        });

        self.agent = Some(AppRunningAgent {
            handle,
            controller: controller.clone(),
            events,
            tools: Vec::new(),
            identity: std::sync::Arc::new(()),
        });

        let saved_prompts = shai_core::tools::prompts::load_active_prompts_from_disk();
        if !saved_prompts.is_empty() {
            let _ = controller.set_active_prompts(saved_prompts).await;
        }

        self.status_bar.set_model(self.agent_meta.model());
        self.status_bar.set_provider(self.agent_meta.provider());
        self.refresh_status_bar();
        self.agents_started += 1;

        banner
    }

    /// Show the lines about the session's options that are waiting.
    pub(crate) fn show_session_notices(&mut self) {
        if self.session_notices.is_empty() {
            return;
        }
        let stick = self.renderer.history().at_bottom();
        for notice in std::mem::take(&mut self.session_notices) {
            self.renderer.history_mut().add_system_text(&notice);
        }
        if stick {
            self.renderer.history_mut().scroll_to_bottom();
        }
    }

    /// Show a notice event, and follow a model switch in the display.
    fn show_notice(&mut self, event: &AgentEvent) {
        if let AgentEvent::SessionModelChanged {
            provider, model, ..
        } = event
        {
            // Show the model the user picked with /model. A key pasted as a
            // model name must not show up in the header or status bar.
            use shai_core::config::model_switch as ms;
            // Pattern redaction plus the configured provider values, so a
            // configured key without a known prefix is not shown either.
            let secrets = ms::provider_secret_values(self.model_switch_config().as_ref());
            let model = ms::redact_with(model, &secrets);
            let provider = ms::redact_with(provider, &secrets);
            self.agent_meta.set_model(model.clone());
            self.agent_meta.set_provider(provider.clone());
            self.status_bar.set_model(&model);
            self.status_bar.set_provider(&provider);
        }
        if let AgentEvent::ModelSwitched { provider, model } = event {
            // Show where the conversation goes from now on.
            self.agent_meta.set_model(model.clone());
            self.agent_meta.set_provider(provider.clone());
            self.status_bar.set_model(model);
            self.status_bar.set_provider(provider);
        }
        if let Some(notice) = shai_core::agent::notice_text(event) {
            let notice = if matches!(
                event,
                AgentEvent::ContextSummarized { .. } | AgentEvent::ContextSummarizeFailed { .. }
            ) {
                use shai_core::config::model_switch as ms;
                let secrets = ms::provider_secret_values(self.model_switch_config().as_ref());
                ms::redact_with(&notice, &secrets)
            } else {
                notice
            };
            let stick = self.renderer.history().at_bottom();
            self.renderer.history_mut().add_system_text(&notice);
            if stick {
                self.renderer.history_mut().scroll_to_bottom();
            }
            self.notify(&notice, Duration::from_secs(8));
        }
    }

    /// Announce a handoff that happened without its event reaching this
    /// loop: events are dropped when the loop falls far behind, and with an
    /// agent that is replaced before they are read.
    pub(crate) fn show_unseen_switch(&mut self) {
        if let Some(event) = self.session_options.take_unseen_switch() {
            self.show_notice(&event);
        }
    }

    async fn receive_agent_event(&mut self) -> Option<AgentEvent> {
        if let Some(ref mut agent) = self.agent {
            agent.events.recv().await.ok()
        } else {
            None
        }
    }

    pub(crate) fn render_restored_trace(
        &mut self,
        trace: &[openai_dive::v1::resources::chat::ChatMessage],
    ) {
        use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};

        for message in trace {
            let formatted = match message {
                ChatMessage::User { content, .. } => match content {
                    ChatMessageContent::Text(text) => {
                        self.renderer
                            .formatter()
                            .format_event(&AgentEvent::UserInput {
                                input: text.clone(),
                            })
                    }
                    _ => None,
                },
                ChatMessage::Assistant { content, .. } => {
                    if let Some(ChatMessageContent::Text(text)) = content {
                        if text.trim().is_empty() {
                            None
                        } else {
                            Some(format!("\n\u{25cf} {}", text))
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(text) = formatted {
                self.renderer.history_mut().add_text(&text);
            }
        }
    }

    pub(crate) async fn restore_session(&mut self, session_id: &str) -> io::Result<()> {
        use openai_dive::v1::resources::chat::{ChatMessage, ChatMessageContent};

        let session =
            shai_core::session::SessionPersist::load_session(session_id).map_err(|e| {
                io::Error::other(format!("Failed to load session {}: {}", session_id, e))
            })?;

        self.agent_state
            .session_manager_mut()
            .set_session_id(&session.session_id);

        // Signals were reset in `try_run` before this agent was started.
        if let Some(ref agent) = self.agent {
            let _ = agent.controller.load_trace(session.trace.clone()).await;
        }

        let user_inputs: Vec<String> = session
            .trace
            .iter()
            .filter_map(|msg| match msg {
                ChatMessage::User {
                    content: ChatMessageContent::Text(text),
                    ..
                } => Some(text.clone()),
                _ => None,
            })
            .collect();
        self.input.set_history(user_inputs);

        self.render_restored_trace(&session.trace);
        self.renderer.history_mut().scroll_to_bottom();
        self.refresh_status_bar();
        Ok(())
    }

    /// Whether the running agent may be replaced by one on the agent
    /// `agent_name` (`None`: the primary model of the auth config). Not when
    /// the replacement could not be loaded: the current agent would be torn
    /// down and the session left without one. A named agent is loaded first
    /// so a broken auth config, or a file that is not a valid agent object,
    /// is reported and the live agent is kept. The user is told why.
    #[cfg(test)]
    pub(crate) fn may_replace_agent(&mut self, agent_name: Option<&str>) -> bool {
        self.prepared_replacement(agent_name).is_some()
    }

    /// [`App::may_replace_agent`] for an agent on the auth config, given what
    /// is wrong with that config file, if anything.
    #[cfg(test)]
    fn may_replace_agent_given(&mut self, config_problem: Option<String>) -> bool {
        match config_problem {
            Some(problem) => {
                self.session_notices
                    .push(format!("the agent was not replaced: {problem}"));
                false
            }
            None => true,
        }
    }

    pub async fn swap_agent(
        &mut self,
        agent_name: Option<&str>,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        self.replace_running_agent(agent_name, true).await
    }

    /// The step after the auth view saved the config: refresh the startup
    /// snapshot from the auth file, then replace the live agent from it.
    ///
    /// A saved config that the policy refuses is not used: the live agent
    /// and the snapshot are kept, the reason is shown as a notice, and no
    /// update is reported. If the replacement is not installed, the previous
    /// snapshot is put back, so a provider that did not start does not
    /// change what later switches build from. Returns whether the agent was
    /// replaced.
    pub(crate) async fn replace_agent_after_auth(&mut self, agent_name: Option<&str>) -> bool {
        let previous_snapshot = match self.session_options.refresh_startup_primary_from_disk() {
            StartupRefresh::Adopted(previous) => Some(previous),
            StartupRefresh::Unchanged => None,
            StartupRefresh::SavedFileMissing => {
                self.session_notices.push(
                    "the saved provider configuration was not applied: the config file \
                     could not be found, so the current agent was kept"
                        .to_string(),
                );
                return false;
            }
            StartupRefresh::Rejected(error) => {
                self.session_notices.push(format!(
                    "the saved provider configuration was not applied: {error}"
                ));
                return false;
            }
        };
        let replaced = match self.swap_agent(agent_name).await {
            Ok(true) => {
                self.notify(
                    "Provider configuration updated",
                    std::time::Duration::from_secs(2),
                );
                true
            }
            Ok(false) => false,
            // Say why there is no agent, instead of reporting an update that
            // started nothing.
            Err(error) => {
                self.session_notices
                    .push(format!("no agent was started: {error}"));
                false
            }
        };
        if !replaced {
            if let Some(previous) = previous_snapshot {
                self.session_options.restore_startup_primary(previous);
            }
        }
        replaced
    }

    /// What `/auth` does once its view has closed: replace the agent from
    /// the saved config (only if the view saved one: leaving without saving
    /// keeps the live agent and the snapshot, even if the file was edited
    /// elsewhere), then stop holding events. When the agent was not
    /// replaced (the saved config was refused, or the replacement did not
    /// start), the process environment the live agent was using is put
    /// back, so a provider the auth view exported does not stay in place,
    /// and the prompts held meanwhile are replayed. Returns whether the
    /// agent was replaced.
    pub(crate) async fn finish_auth(
        &mut self,
        agent_name: Option<&str>,
        env_snapshot: &shai_core::config::config::AppliedEnvSnapshot,
        hold: Option<EventPump>,
        saved: bool,
    ) -> io::Result<bool> {
        let replaced = saved && self.replace_agent_after_auth(agent_name).await;
        let held = self.stop_holding_events(hold).await;
        if replaced {
            self.show_held_advisor_notices(&held);
        } else {
            shai_core::config::config::ShaiConfig::restore_applied_env(env_snapshot);
            self.replay_held_events(held).await?;
        }
        Ok(replaced)
    }

    /// Load the replacement once, then install it. The agent or auth file
    /// is not read again after this returns the snapshot.
    pub async fn replace_running_agent(
        &mut self,
        agent_name: Option<&str>,
        keep_current_trace: bool,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let Some(prepared) = self.prepared_replacement(agent_name) else {
            return Ok(false);
        };
        self.install_replacement(prepared, keep_current_trace).await
    }

    /// Build the replacement from a snapshot already loaded, then tear the
    /// live agent down only after that build succeeds. Construction does
    /// not read the agent or auth file again, so a change on disk between
    /// preflight and install cannot leave the session without an agent.
    /// If the build fails, the live agent and its trace are kept.
    ///
    /// Install after a successful build does not fail: it only updates the
    /// UI, arms prewalk, and spawns the already-built agent. There is
    /// therefore no post-teardown path that would need to reinstate the
    /// previous agent.
    pub(crate) async fn install_replacement(
        &mut self,
        prepared: PreparedAgent,
        keep_current_trace: bool,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        self.finish_replacement(prepared, keep_current_trace, false)
            .await
    }

    /// Install a replacement for a restored conversation.
    ///
    /// The prewalk trigger starts over only after the replacement has been
    /// built, and before it is armed, so the new agent holds empty signals.
    /// If the build fails, the live agent is kept and its signals and the
    /// spent one-shot latch are left as they are.
    pub(crate) async fn install_restored_agent(
        &mut self,
        prepared: PreparedAgent,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        self.finish_replacement(prepared, false, true).await
    }

    async fn finish_replacement(
        &mut self,
        prepared: PreparedAgent,
        keep_current_trace: bool,
        reset_prewalk: bool,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let hold = self.start_holding_events().await;
        let built = match self.build_agent(prepared).await {
            Ok(built) => built,
            Err(error) => {
                let held = self.stop_holding_events(hold).await;
                self.replay_held_events(held).await?;
                self.session_notices
                    .push(format!("the agent was not replaced: {error}"));
                return Ok(false);
            }
        };

        // Reset only once the replacement is known to start, and before
        // install arms the new agent. A reset after arm would leave the
        // running agent holding the previous conversation's signals.
        if reset_prewalk {
            self.session_options.reset_prewalk_signals();
        }

        let trace = if keep_current_trace {
            if let Some(ref agent) = self.agent {
                agent.controller.get_trace().await.ok()
            } else {
                None
            }
        } else {
            None
        };

        if let Some(agent) = self.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }

        let held = self.stop_holding_events(hold).await;
        self.show_held_advisor_notices(&held);

        self.install_built(built).await;

        if let Some(trace) = trace {
            if let Some(ref agent) = self.agent {
                let _ = agent.controller.load_trace(trace).await;
            }
        }

        Ok(true)
    }

    async fn handle_agent_event(&mut self, event: AgentEvent) -> io::Result<()> {
        self.agent_state.handle_event(&event).await;
        self.renderer.handle_event(&event).await;

        if let AgentEvent::StatusChanged { new_status, .. } = &event {
            self.input
                .set_agent_running(!matches!(new_status, PublicAgentState::Paused));
            self.status_bar
                .set_agent_mode(&self.input.agent_mode().status_bar_str());
            if matches!(new_status, PublicAgentState::Paused) {
                if let Some(ref agent_ref) = self.agent {
                    if let Ok(trace) = agent_ref.controller.get_trace().await {
                        let sid = self.agent_state.session_manager().session_id().to_string();
                        tokio::spawn(async move {
                            if let Err(e) =
                                shai_core::session::SessionPersist::save_session(&sid, trace)
                            {
                                tracing::warn!("Failed to save session {}: {}", sid, e);
                            }
                        });
                    }
                }
            }
        }

        // One-shot: the handoff is over for this session. If it has been
        // announced already (see `show_unseen_switch`), this is a repeat.
        let repeat = match &event {
            AgentEvent::ModelSwitched { provider, model } => {
                !self.session_options.on_model_switched(provider, model)
            }
            _ => false,
        };
        if !repeat {
            self.show_notice(&event);
        }

        if let AgentEvent::TokenUsage { .. } = &event {
            self.status_bar.set_tokens(
                self.agent_state.token_counter().input_tokens(),
                self.agent_state.token_counter().output_tokens(),
            );
        }

        self.refresh_status_bar();
        Ok(())
    }

    fn refresh_status_bar(&mut self) {
        if let Ok(cwd) = std::env::current_dir() {
            self.status_bar.set_location(cwd.to_string_lossy().as_ref());
        }
        if self.status_bar.git_needs_refresh() {
            if let Ok(output) = std::process::Command::new("git")
                .args(["rev-parse", "--abbrev-ref", "HEAD"])
                .output()
            {
                if output.status.success() {
                    let branch = String::from_utf8_lossy(&output.stdout);
                    self.status_bar.set_git_branch(branch.trim());
                }
            }
        }
        self.status_bar
            .set_tool_call_method(self.input.tool_call_method_str());
    }
}

// UI-related Internals
impl App<'_> {
    pub fn new() -> Self {
        let theme = Theme::from_config();
        let palette = theme.palette();
        let shortcuts = Shortcuts::load();
        let mut input = InputArea::new(palette);
        input.set_shortcuts(
            shortcuts.cancel_task().clone(),
            shortcuts.clear_input().clone(),
            shortcuts.paste().clone(),
        );

        Self {
            terminal: None,
            agent: None,
            agent_state: AgentState::new(),
            agent_meta: AgentMeta::new(),
            ui_state: UiState::new(),
            renderer: RenderManager::new(),
            input,
            shortcuts,
            status_bar: StatusBar::new(theme),
            initial_modal: InitialModal::None,
            initial_prompt: None,
            session_options: SessionOptions::default(),
            session_effort: None,
            session_notices: Vec::new(),
            agents_started: 0,
            event_reader: None,
            event_hold_depth: 0,
        }
    }

    /// Drop the main event reader so a nested full-screen view (auth,
    /// permission modal, viewer, ...) can create its own.
    ///
    /// Crossterm has a single global event reader behind a mutex, and an idle
    /// [`crossterm::event::EventStream`] keeps that mutex held in its waker
    /// thread while blocked on input. A nested view constructing a second
    /// stream would then deadlock until the next key press, leaving a black
    /// screen. Dropping the stream shuts its waker thread down and releases
    /// the lock; the global reader itself (and any queued events) survives.
    pub(crate) fn suspend_event_reader(&mut self) {
        self.event_reader = None;
    }

    /// Re-create the main event reader after a nested view exited.
    pub(crate) fn resume_event_reader(&mut self) {
        self.event_reader = Some(crossterm::event::EventStream::new());
    }

    /// Drain `AgentEvent`s on a background task while the TUI loop is
    /// blocked (the auth view, or building a replacement). Broadcast lag
    /// would otherwise drop permission prompts and tool results; if the
    /// live agent is then kept, the session can hang on a prompt the UI
    /// never showed.
    ///
    /// Nested calls share the outer pump: `/auth` holds events for the
    /// whole view, and `finish_replacement` does not start a second one.
    pub(crate) async fn start_holding_events(&mut self) -> Option<EventPump> {
        let agent = self.agent.as_mut()?;
        if self.event_hold_depth > 0 {
            self.event_hold_depth += 1;
            return None;
        }
        self.event_hold_depth = 1;
        let placeholder = agent.events.resubscribe();
        let rx = std::mem::replace(&mut agent.events, placeholder);
        let identity = std::sync::Arc::clone(&agent.identity);
        let task = start_event_pump(rx);
        let _ = task.ready_rx.await;
        Some(EventPump {
            stop_tx: task.stop_tx,
            handle: task.handle,
            identity,
        })
    }

    pub(crate) async fn stop_holding_events(&mut self, pump: Option<EventPump>) -> Vec<AgentEvent> {
        if self.event_hold_depth == 0 {
            return Vec::new();
        }
        self.event_hold_depth -= 1;
        let Some(pump) = pump else {
            return Vec::new();
        };
        let _ = pump.stop_tx.send(());
        let (rx, held) = match pump.handle.await {
            Ok(result) => result,
            Err(_) => return Vec::new(),
        };
        if let Some(agent) = self.agent.as_mut() {
            if std::sync::Arc::ptr_eq(&agent.identity, &pump.identity) {
                agent.events = rx;
            }
        }
        held
    }

    pub(crate) async fn replay_held_events(&mut self, held: Vec<AgentEvent>) -> io::Result<()> {
        for event in held {
            self.handle_agent_event(event).await?;
        }
        Ok(())
    }

    /// Render advisor notices that arrived while an agent replacement was
    /// being built, without replaying the old agent's prompts or state
    /// updates onto its replacement.
    pub(crate) fn show_held_advisor_notices(&mut self, held: &[AgentEvent]) {
        for event in held {
            if matches!(
                event,
                AgentEvent::AdvisorNote { .. } | AgentEvent::AdvisorFailed { .. }
            ) {
                self.show_notice(event);
            }
        }
    }

    pub fn notify(&mut self, msg: &str, duration: std::time::Duration) {
        self.status_bar.set_notification(msg, duration);
    }

    pub async fn run(
        &mut self,
        agent_name: Option<String>,
        restore_session_id: Option<String>,
    ) -> Result<(), SessionStartError> {
        let result = self.try_run(agent_name, restore_session_id).await;

        // Always restore the terminal, including when start is refused
        // before raw mode is enabled: these calls are then no-ops.
        let _ = execute!(
            std::io::stdout(),
            crossterm::cursor::Show,
            crossterm::event::DisableMouseCapture,
            crossterm::event::PopKeyboardEnhancementFlags,
        );
        std::io::stdout().flush().ok();
        let _ = disable_raw_mode();

        println!();
        println!();
        result
    }

    async fn try_run(
        &mut self,
        agent_name: Option<String>,
        restore_session_id: Option<String>,
    ) -> Result<(), SessionStartError> {
        let agent_name_ref = agent_name.as_deref();
        // A restored conversation starts the trigger over. Reset before the
        // agent is armed, so it holds the new empty signals; after start the
        // agent runs in another task and cannot be given a new Arc.
        if restore_session_id.is_some() {
            self.session_options.reset_prewalk_signals();
        }
        let banner = self
            .start_agent(agent_name_ref)
            .await
            .map_err(|e| SessionStartError::from_start(agent_name_ref, e))?;

        self.terminal = Some(ratatui::init_with_options(TerminalOptions {
            viewport: Viewport::Fullscreen,
        }));

        execute!(std::io::stdout(), crossterm::event::EnableMouseCapture)?;

        if let Some(ref mut terminal) = self.terminal {
            terminal.clear()?;
        }

        self.renderer
            .history_mut()
            .add_text(&super::theme::welcome_text());
        if !banner.is_empty() {
            self.renderer.history_mut().add_text(&banner);
        }
        // Lines about the session's options are shown by the loop below,
        // under a restored conversation rather than above it.

        std::io::stdout().flush().ok();

        if let Some(session_id) = restore_session_id {
            self.restore_session(&session_id).await?;
        }

        // Show initial modal if requested
        match self.initial_modal {
            InitialModal::AgentPicker => {
                self.ui_state.agent_picker = Some(super::agent_picker::AgentPicker::with_primary(
                    self.status_bar.palette(),
                    self.session_options.startup_primary_ref(),
                ));
            }
            InitialModal::SessionPicker => {
                let sessions =
                    shai_core::session::SessionPersist::list_sessions().unwrap_or_default();
                self.ui_state.session_picker =
                    Some(SessionPicker::new(sessions, self.status_bar.palette()));
            }
            InitialModal::None => {}
        }

        // Send initial prompt if provided (interactive mode)
        if let Some(prompt) = self.initial_prompt.take() {
            if let Some(ref agent) = self.agent {
                let _ = agent.controller.send_user_input(prompt).await;
            }
        }

        let mut animation_timer = interval(Duration::from_millis(100));
        self.resume_event_reader();

        while !self.ui_state.exit {
            self.show_session_notices();
            self.draw_ui()
                .map_err(|_| SessionStartError::other("oops... (x_x)'"))?;

            let mut reader = self.event_reader.take().unwrap_or_default();

            tokio::select! {
                agent_event = self.receive_agent_event(), if self.agent.is_some() => {
                    self.event_reader = Some(reader);
                    match agent_event {
                        Some(event) => self.handle_agent_event(event).await?,
                        // Events were missed. A handoff may be among them.
                        None => self.show_unseen_switch(),
                    }
                    reader = self.event_reader.take().unwrap_or_default();
                }

                crossterm_event = reader.next() => {
                    self.event_reader = Some(reader);
                    if let Some(Ok(event)) = crossterm_event {
                        self.handle_crossterm_event(event).await?;
                    }
                    reader = self.event_reader.take().unwrap_or_default();
                }

                _ = animation_timer.tick() => {
                    self.event_reader = Some(reader);
                    if let Some(action) = self.input.check_pending_enter() {
                        self.handle_user_action(action).await?;
                    }
                    reader = self.event_reader.take().unwrap_or_default();
                }
            }

            self.event_reader = Some(reader);
            self.check_permission_queue().await?;
        }
        Ok(())
    }
}

impl App<'_> {
    /// Config that `/model` resolves roles and `<provider>/<model>` against:
    /// the session's startup primary snapshot, which `/auth` refreshes.
    fn model_switch_config(&self) -> Option<shai_core::config::config::ShaiConfig> {
        match self.session_options.startup_primary_config() {
            Ok(config) => Some(config),
            Err(_) => shai_core::config::model_switch::load_switch_config().ok(),
        }
    }

    fn show_model_text(&mut self, text: &str) {
        let stick = self.renderer.history().at_bottom();
        self.renderer.history_mut().add_system_text(text);
        if stick {
            self.renderer.history_mut().scroll_to_bottom();
        }
    }

    /// Handle `/compact` and `/compact <focus>`.
    pub(crate) async fn handle_compact_command(&mut self, args: &[&str]) {
        use shai_core::agent::CompactStartOutcome;
        use shai_core::config::model_switch as ms;
        use shai_core::runners::compacter::summarize::bound_reason;

        let Some(agent) = self.agent.as_ref() else {
            self.notify("No active agent", Duration::from_secs(2));
            return;
        };
        let focus = if args.is_empty() {
            None
        } else {
            Some(args.join(" "))
        };
        let secrets = ms::provider_secret_values(self.model_switch_config().as_ref());
        match agent.controller.compact(focus).await {
            Ok(CompactStartOutcome::Started) => {
                self.notify(
                    "Summarizing older conversation history...",
                    Duration::from_secs(4),
                );
            }
            Ok(CompactStartOutcome::Rejected { reason }) => {
                let text = format!("/compact: {}", bound_reason(&reason, &secrets));
                self.show_model_text(&text);
                self.notify(&text, Duration::from_secs(5));
            }
            Err(error) => {
                let text = format!("/compact: {}", bound_reason(&error.to_string(), &secrets));
                self.show_model_text(&text);
                self.notify(&text, Duration::from_secs(5));
            }
        }
    }

    /// Handle `/model` and `/model <spec>`.
    pub(crate) async fn handle_model_command(&mut self, args: &[&str]) {
        use shai_core::config::model_switch as ms;

        if self.agent.is_none() {
            self.notify("No active agent", Duration::from_secs(2));
            return;
        }
        let command = match args {
            [] => Ok(ms::ModelCommand::Show),
            [spec] => Ok(ms::ModelCommand::Switch((*spec).to_string())),
            _ => Err(ms::ModelSwitchError::TooManyArguments),
        };
        match command {
            Err(error) => {
                let text = format!("/model: {error}");
                self.show_model_text(&text);
                self.notify(&text, Duration::from_secs(4));
            }
            Ok(ms::ModelCommand::Show) => self.show_model_picker().await,
            Ok(ms::ModelCommand::Switch(spec)) => self.switch_session_model(&spec).await,
        }
    }

    async fn current_session_model(&self) -> Option<shai_core::config::model_switch::SessionModel> {
        let agent = self.agent.as_ref()?;
        agent.controller.current_model().await.ok().flatten()
    }

    /// `/model` without an argument: list the choices in the history and
    /// open the picker over them.
    async fn show_model_picker(&mut self) {
        use shai_core::config::model_switch as ms;

        let current = self.current_session_model().await;
        let config = self.model_switch_config();
        let choices = ms::model_choices(config.as_ref(), current.as_ref());
        let secrets = ms::provider_secret_values(config.as_ref());
        let listing = ms::format_model_listing(current.as_ref(), &choices, &secrets);
        self.show_model_text(&listing);
        if choices.is_empty() {
            self.notify(
                "No configured roles or provider models; use /model <provider>/<model>",
                Duration::from_secs(4),
            );
            return;
        }
        let title = match &current {
            Some(current) => format!(
                "Select Model (current: {})",
                ms::redact_with(&current.label(), &secrets)
            ),
            None => "Select Model".to_string(),
        };
        self.ui_state.model_picker = Some(super::model_picker::ModelPicker::new(
            title,
            choices,
            self.status_bar.palette(),
        ));
    }

    /// Resolve `spec` and ask the agent to switch to it.
    pub(crate) async fn switch_session_model(&mut self, spec: &str) {
        use shai_core::config::model_switch as ms;

        let Some(agent) = self.agent.as_ref() else {
            self.notify("No active agent", Duration::from_secs(2));
            return;
        };
        let controller = agent.controller.clone();
        let config = self.model_switch_config();
        let secrets = ms::provider_secret_values(config.as_ref());
        let resolved = match resolve_with_current(&controller, config.as_ref(), spec).await {
            Ok(switch) => switch,
            Err(error) => {
                let text = ms::redact_with(
                    &format!("/model: {error}; the model is unchanged"),
                    &secrets,
                );
                self.show_model_text(&text);
                self.notify(&text, Duration::from_secs(6));
                return;
            }
        };
        match controller.switch_model(resolved).await {
            Ok(ms::ModelSwitchOutcome::Switched {
                current,
                prewalk_cancelled,
                ..
            }) => {
                // The agent's SessionModelChanged event updates the status
                // bar and is the one confirmation in the scrollback; only
                // update the display here, so it is not announced twice.
                let model = ms::redact_with(&current.model, &secrets);
                let provider = ms::redact_with(&current.provider, &secrets);
                self.status_bar.set_model(&model);
                self.status_bar.set_provider(&provider);
                self.agent_meta.set_model(model);
                self.agent_meta.set_provider(provider);
                // A handoff the session still holds, but this agent could
                // not be armed with, must not run on a later agent either.
                let session_cancelled = self.session_options.cancel_pending_prewalk();
                if prewalk_cancelled {
                    self.session_options.forget_cancelled_prewalk();
                } else if session_cancelled {
                    self.show_model_text("/model: the pending prewalk handoff was cancelled");
                }
            }
            Ok(ms::ModelSwitchOutcome::Rejected { reason }) => {
                let text = ms::redact_with(
                    &format!("/model: {reason}; the model is unchanged"),
                    &secrets,
                );
                self.show_model_text(&text);
                self.notify(&text, Duration::from_secs(6));
            }
            Err(error) => {
                let text = ms::redact_with(
                    &format!("/model: could not switch model ({error}); the model is unchanged"),
                    &secrets,
                );
                self.show_model_text(&text);
                self.notify(&text, Duration::from_secs(6));
            }
        }
    }
}

/// Resolve `spec`, giving a bare model name the client the session uses.
async fn resolve_with_current(
    controller: &shai_core::agent::AgentController,
    config: Option<&shai_core::config::config::ShaiConfig>,
    spec: &str,
) -> Result<
    shai_core::config::model_switch::ModelSwitch,
    shai_core::config::model_switch::ModelSwitchError,
> {
    use shai_core::config::model_switch as ms;

    // First resolve as if the session had no current client. A role or a
    // configured provider reference resolves without one; only a bare model
    // name needs the current client.
    match ms::resolve_model_switch(config, spec, None) {
        Err(ms::ModelSwitchError::NoCurrentProvider { spec: shown }) => {
            // The current client can only be read while no step holds the
            // brain. While it is held, say the agent is busy rather than
            // that the session has no model.
            use shai_core::agent::protocol::CurrentClientState;
            match controller.current_client_state() {
                CurrentClientState::Client(current) => {
                    ms::resolve_model_switch(config, spec, Some(&current))
                }
                CurrentClientState::Busy => Err(ms::ModelSwitchError::Busy),
                CurrentClientState::None => {
                    Err(ms::ModelSwitchError::NoCurrentProvider { spec: shown })
                }
            }
        }
        other => other,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::session_options::test_support::hand_off;
    use shai_core::agent::Prewalk;
    use shai_core::config::roles::BoundModel;
    use shai_llm::LlmClient;

    /// A handoff to a target that is never contacted: building a client
    /// opens no socket.
    fn prewalk() -> Prewalk {
        Prewalk::new(BoundModel::new(
            Arc::new(LlmClient::ollama("http://127.0.0.1:9/v1".to_string())),
            "qwen3:8b",
        ))
    }

    fn switched() -> AgentEvent {
        AgentEvent::ModelSwitched {
            provider: "ollama".to_string(),
            model: "qwen3:8b".to_string(),
        }
    }

    fn app_with(prewalk: Prewalk) -> App<'static> {
        let mut app = App::new();
        app.agent_meta.set_model("big-model".to_string());
        app.agent_meta.set_provider("openai".to_string());
        app.session_options = SessionOptions::with_prewalk(prewalk);
        app
    }

    fn switch_lines(app: &App<'_>) -> usize {
        app.renderer
            .history()
            .raw_text()
            .matches("prewalk: switched to ollama/qwen3:8b")
            .count()
    }

    #[tokio::test]
    async fn a_model_switch_is_shown_and_ends_the_handoff() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = app_with(prewalk());
        assert!(app.session_options.prewalk_pending());

        app.handle_agent_event(switched()).await.unwrap();

        // The display follows the conversation to its new destination...
        assert_eq!(app.agent_meta.model(), "qwen3:8b");
        assert_eq!(app.agent_meta.provider(), "ollama");
        // ...the scrollback says so, once...
        assert_eq!(switch_lines(&app), 1);
        // ...and an agent started later in this session is not armed again.
        assert!(!app.session_options.prewalk_pending());

        // The same announcement arriving again is not shown twice.
        app.handle_agent_event(switched()).await.unwrap();
        assert_eq!(switch_lines(&app), 1);
    }

    #[tokio::test]
    async fn advisor_notes_and_failures_are_shown_in_the_conversation() {
        // App::new() reads theme and shortcut settings under XDG_CONFIG_HOME.
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = App::new();
        app.handle_agent_event(AgentEvent::AdvisorNote {
            severity: shai_core::advisor::Severity::Concern,
            note: "the tests were not run".to_string(),
        })
        .await
        .unwrap();
        app.handle_agent_event(AgentEvent::AdvisorFailed {
            error: "model not found".to_string(),
            disabled: true,
        })
        .await
        .unwrap();

        let scrollback = app.renderer.history().raw_text();
        assert!(
            scrollback.contains("advisor (concern): the tests were not run"),
            "{scrollback}"
        );
        assert!(
            scrollback.contains("advisor: review failed (model not found)"),
            "{scrollback}"
        );
        assert!(scrollback.contains("off for the rest of this session"));
        // Each is shown once.
        assert_eq!(scrollback.matches("the tests were not run").count(), 1);
    }

    #[tokio::test]
    async fn other_events_leave_the_handoff_armed() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = app_with(prewalk());

        app.handle_agent_event(AgentEvent::TokenUsage {
            input_tokens: 10,
            output_tokens: 5,
            cached_tokens: 0,
        })
        .await
        .unwrap();
        app.show_unseen_switch();

        assert_eq!(app.agent_meta.model(), "big-model");
        assert!(app.session_options.prewalk_pending());
        assert!(!app.renderer.history().raw_text().contains("prewalk"));
    }

    #[tokio::test]
    async fn a_switch_whose_event_was_lost_is_still_shown_once() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        // An agent hands off, and its announcement never reaches the loop:
        // the loop fell behind, or the agent was replaced first.
        let handoff = prewalk();
        let mut app = app_with(handoff.clone());
        app.show_unseen_switch();
        assert_eq!(switch_lines(&app), 0);
        hand_off(&handoff, true).await;
        assert!(handoff.has_switched());

        app.show_unseen_switch();
        assert_eq!(switch_lines(&app), 1);
        assert_eq!(app.agent_meta.model(), "qwen3:8b");
        assert_eq!(app.agent_meta.provider(), "ollama");
        assert!(!app.session_options.prewalk_pending());

        // Asked again, or told by the event after all: nothing more to show.
        app.show_unseen_switch();
        app.handle_agent_event(switched()).await.unwrap();
        assert_eq!(switch_lines(&app), 1);
    }

    #[test]
    fn an_agent_is_not_replaced_by_one_that_could_not_start() {
        let _guard = CONFIG_HOME_LOCK.blocking_lock();
        let mut app = App::new();
        assert!(app.may_replace_agent_given(None));
        assert!(app.session_notices.is_empty());
        assert!(!app.may_replace_agent_given(Some(
            "the config file /x/auth.config.json could not be loaded (line 3)".to_string()
        )));
        assert_eq!(
            app.session_notices,
            ["the agent was not replaced: the config file /x/auth.config.json could not be loaded (line 3)"]
        );
    }

    #[test]
    fn waiting_session_notices_are_shown_and_cleared() {
        let _guard = CONFIG_HOME_LOCK.blocking_lock();
        let mut app = App::new();
        app.show_session_notices();
        assert!(app.renderer.history().raw_text().is_empty());

        app.session_notices
            .push("prewalk not armed: this agent cannot change model".to_string());
        app.show_session_notices();
        app.show_session_notices();
        let scrollback = app.renderer.history().raw_text();
        assert_eq!(scrollback.matches("prewalk not armed").count(), 1);
        assert!(app.session_notices.is_empty());
    }

    /// Serializes tests that point `XDG_CONFIG_HOME` at a fixture tree.
    /// Async so the failed-reload test can keep exclusive access across
    /// `swap_agent(...).await` without holding a `std` mutex over an await.
    pub(crate) static CONFIG_HOME_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn set_config_home(home: &std::path::Path) -> Option<String> {
        let previous = std::env::var("XDG_CONFIG_HOME").ok();
        std::env::set_var("XDG_CONFIG_HOME", home);
        previous
    }

    fn restore_config_home(previous: Option<String>) {
        match previous {
            Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
            None => std::env::remove_var("XDG_CONFIG_HOME"),
        }
    }

    /// Restores `XDG_CONFIG_HOME` on drop, including when a test panics.
    /// Keep this guard inside the lock scope so restoration finishes
    /// before another test can acquire the lock.
    pub(crate) struct ConfigHomeGuard {
        previous: Option<String>,
    }

    impl ConfigHomeGuard {
        pub(crate) fn set(home: &std::path::Path) -> Self {
            Self {
                previous: set_config_home(home),
            }
        }
    }

    impl Drop for ConfigHomeGuard {
        fn drop(&mut self) {
            restore_config_home(self.previous.take());
        }
    }

    /// Restores a process environment variable on drop, including when a
    /// test panics. Keep this guard inside the lock that serializes env
    /// mutations so restoration finishes before another test can acquire it.
    pub(crate) struct EnvVarGuard {
        name: &'static str,
        previous: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        pub(crate) fn set(name: &'static str, value: Option<&std::ffi::OsStr>) -> Self {
            let previous = std::env::var_os(name);
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
            Self { name, previous }
        }

        pub(crate) fn unset(name: &'static str) -> Self {
            Self::set(name, None)
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(value) => std::env::set_var(self.name, value),
                None => std::env::remove_var(self.name),
            }
        }
    }

    /// Puts the applied provider environment (the variables
    /// `set_env_vars` exported and its registry) back on drop, including
    /// when a test panics. Create it after taking `CONFIG_HOME_LOCK` and
    /// the env guards, so it is restored before they are.
    pub(crate) struct AppliedEnvGuard(shai_core::config::config::AppliedEnvSnapshot);

    impl AppliedEnvGuard {
        pub(crate) fn capture() -> Self {
            Self(shai_core::config::config::ShaiConfig::snapshot_applied_env())
        }
    }

    impl Drop for AppliedEnvGuard {
        fn drop(&mut self) {
            shai_core::config::config::ShaiConfig::restore_applied_env(&self.0);
        }
    }

    fn with_config_home<T>(home: &std::path::Path, f: impl FnOnce() -> T) -> T {
        let _lock = CONFIG_HOME_LOCK.blocking_lock();
        let _home = ConfigHomeGuard::set(home);
        f()
    }

    fn broken_auth_home(agent_json: &str) -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().unwrap();
        let shai = dir.path().join("shai");
        std::fs::create_dir_all(shai.join("agents")).unwrap();
        std::fs::write(shai.join("auth.config.json"), "{ this is not json").unwrap();
        std::fs::write(shai.join("agents").join("reviewer.config.json"), agent_json).unwrap();
        dir
    }

    fn attach_live_agent(app: &mut App<'_>) {
        use openai_dive::v1::resources::chat::ChatMessage;
        use shai_core::agent::{
            Agent, AgentBuilder, AgentError, Brain, ThinkerContext, ThinkerDecision, ToolBudgetRef,
        };

        struct PauseBrain;

        #[async_trait::async_trait]
        impl Brain for PauseBrain {
            async fn next_step(
                &mut self,
                _: ThinkerContext,
                _: ToolBudgetRef,
            ) -> Result<ThinkerDecision, AgentError> {
                Ok(ThinkerDecision::agent_pause(ChatMessage::Assistant {
                    content: None,
                    reasoning: None,
                    reasoning_content: None,
                    tool_calls: None,
                    name: None,
                    audio: None,
                    refusal: None,
                }))
            }
        }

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
        app.agent_state
            .session_manager_mut()
            .set_session_id("live-session-1");
        app.agent_meta.set_name(Some("reviewer".to_string()));
    }

    #[tokio::test]
    async fn a_failed_reload_keeps_the_live_agent_and_session() {
        let home =
            broken_auth_home(r#"{"name": "reviewer", "description": "needs the auth config"}"#);
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_live_agent(&mut app);
        let replaced = app.swap_agent(Some("reviewer")).await.unwrap();

        assert!(!replaced);
        assert!(
            app.agent.is_some(),
            "the live agent must survive a failed reload"
        );
        assert_eq!(
            app.agent_state.session_manager().session_id(),
            "live-session-1"
        );
        assert!(
            app.session_notices
                .iter()
                .any(|n| n.contains("the agent was not replaced")
                    && n.contains("auth.config.json")),
            "notices={:?}",
            app.session_notices
        );
        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[test]
    fn a_named_agent_with_its_own_provider_can_replace_when_auth_is_broken() {
        let home = broken_auth_home(
            r#"{
                "name": "reviewer",
                "description": "has its own provider",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        with_config_home(home.path(), || {
            let mut app = App::new();
            assert!(app.may_replace_agent(Some("reviewer")));
            assert!(app.session_notices.is_empty());
        });
    }

    #[tokio::test]
    async fn a_prepared_replacement_does_not_reread_the_agent_file() {
        let home = broken_auth_home(
            r#"{
                "name": "reviewer",
                "description": "has its own provider",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        let agent_file = home
            .path()
            .join("shai")
            .join("agents")
            .join("reviewer.config.json");

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_live_agent(&mut app);

        let prepared = app
            .prepared_replacement(Some("reviewer"))
            .expect("the reviewer snapshot should load");

        // A later start_agent / AgentConfig::load would fail: the file is gone.
        std::fs::remove_file(&agent_file).unwrap();
        assert!(!agent_file.exists());

        let replaced = app
            .install_replacement(prepared, true)
            .await
            .expect("install from the snapshot should not error");

        assert!(
            replaced,
            "the snapshot must be enough to start the replacement; notices={:?}",
            app.session_notices
        );
        assert!(app.agent.is_some(), "the session must still have an agent");
        assert_eq!(app.agent_meta.name(), Some("reviewer"));
        assert_eq!(app.agent_meta.model(), "gpt-4o");
        assert_eq!(
            app.agent_state.session_manager().session_id(),
            "live-session-1"
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    fn due_prewalk() -> Prewalk {
        let prewalk = prewalk();
        prewalk.record_success("write", None);
        prewalk.record_success("todo_write", Some(1));
        assert!(prewalk.trigger_is_due());
        assert!(!prewalk.is_spent());
        prewalk
    }

    fn primary_without_a_provider() -> PreparedAgent {
        PreparedAgent::Primary(
            serde_json::from_str(r#"{"providers":[],"selected_provider":0}"#)
                .expect("empty-provider config should deserialize"),
        )
    }

    #[tokio::test]
    async fn a_failed_restored_replacement_does_not_reset_prewalk_signals() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = App::new();
        let prewalk = due_prewalk();
        app.session_options = SessionOptions::with_prewalk(prewalk.clone());
        attach_live_agent(&mut app);

        let replaced = app
            .install_restored_agent(primary_without_a_provider())
            .await
            .unwrap();

        assert!(!replaced);
        assert!(
            app.agent.is_some(),
            "the live agent must survive a failed restore replacement"
        );
        let kept = app.session_options.prewalk().expect("prewalk still set");
        assert!(
            kept.trigger_is_due(),
            "a failed replacement must not start the trigger over"
        );
        assert!(!kept.is_spent(), "the latch must stay unspent");

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[tokio::test]
    async fn a_successful_restored_replacement_starts_the_trigger_over() {
        let home = broken_auth_home(
            r#"{
                "name": "reviewer",
                "description": "has its own provider",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        let prewalk = due_prewalk();
        app.session_options = SessionOptions::with_prewalk(prewalk.clone());
        attach_live_agent(&mut app);

        let prepared = app
            .prepared_replacement(Some("reviewer"))
            .expect("the reviewer snapshot should load");
        let replaced = app
            .install_restored_agent(prepared)
            .await
            .expect("install from the snapshot should not error");

        assert!(replaced);
        let restored = app.session_options.prewalk().expect("prewalk still set");
        assert!(
            !restored.trigger_is_due(),
            "the restored agent must start the trigger over"
        );
        assert!(!restored.is_spent(), "the one-shot latch must stay unspent");
        // The previous conversation's copy still has the old signals.
        assert!(prewalk.trigger_is_due());

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[tokio::test]
    async fn a_successful_restored_replacement_keeps_a_spent_latch() {
        let home = broken_auth_home(
            r#"{
                "name": "reviewer",
                "description": "has its own provider",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        let prewalk = prewalk();
        hand_off(&prewalk, true).await;
        assert!(prewalk.is_spent());
        app.session_options = SessionOptions::with_prewalk(prewalk.clone());
        attach_live_agent(&mut app);

        let prepared = app
            .prepared_replacement(Some("reviewer"))
            .expect("the reviewer snapshot should load");
        let replaced = app
            .install_restored_agent(prepared)
            .await
            .expect("install from the snapshot should not error");

        assert!(replaced);
        assert!(
            prewalk.is_spent(),
            "resetting signals must not revive a spent latch"
        );
        assert!(
            !app.session_options.prewalk_pending(),
            "a spent handoff is not armed again on the restored agent"
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    fn auth_home(auth_json: &str) -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().unwrap();
        let shai = dir.path().join("shai");
        std::fs::create_dir_all(&shai).unwrap();
        std::fs::write(shai.join("auth.config.json"), auth_json).unwrap();
        dir
    }

    #[tokio::test]
    async fn a_failed_primary_build_does_not_change_process_env() {
        const KEY: &str = "SHAI_TEST_TUI_REPLACEMENT_ENV";
        let home = auth_home(
            r#"{
                "providers":[{
                    "provider":"not-a-real-provider",
                    "env_vars":{"SHAI_TEST_TUI_REPLACEMENT_ENV":"must-not-leak"},
                    "model":"x",
                    "tool_method":"FunctionCall"
                }],
                "selected_provider":0
            }"#,
        );
        let previous = std::env::var(KEY).ok();
        std::env::remove_var(KEY);

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_live_agent(&mut app);
        let replaced = app
            .swap_agent(None)
            .await
            .expect("a failed build is reported, not a hard error");
        let leaked = std::env::var(KEY).ok();

        match previous {
            Some(value) => std::env::set_var(KEY, value),
            None => std::env::remove_var(KEY),
        }

        assert!(!replaced);
        assert!(
            app.agent.is_some(),
            "the live agent must survive a failed primary build"
        );
        assert!(
            leaked.is_none(),
            "the failed replacement must not export its provider variables"
        );
        assert!(
            app.session_notices
                .iter()
                .any(|n| n.contains("the agent was not replaced")
                    && n.contains("not-a-real-provider")),
            "notices={:?}",
            app.session_notices
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[tokio::test]
    async fn an_event_pump_keeps_up_with_a_full_broadcast() {
        let (tx, rx) = broadcast::channel(16);
        let task = start_event_pump(rx);
        task.ready_rx.await.expect("event pump should start");
        for i in 0..128 {
            let _ = tx.send(AgentEvent::ThinkingStart);
            if i % 8 == 7 {
                tokio::task::yield_now().await;
            }
        }
        drop(tx);
        let _ = task.stop_tx.send(());
        let (_rx, held) = task.handle.await.expect("event pump should finish");
        assert_eq!(
            held.len(),
            128,
            "a pump that keeps receiving must not lose events to broadcast lag"
        );
    }

    #[tokio::test]
    async fn held_events_are_replayed_when_a_replacement_fails() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let mut app = App::new();
        let (txcmd, _rxcmd) =
            tokio::sync::mpsc::unbounded_channel::<shai_core::agent::protocol::SentCommand>();
        let (tx, rx) = broadcast::channel(16);
        app.agent = Some(AppRunningAgent {
            handle: tokio::spawn(async {}),
            controller: shai_core::agent::AgentController { txcmd, brain: None },
            events: rx,
            tools: Vec::new(),
            identity: std::sync::Arc::new(()),
        });

        let _ = tx.send(AgentEvent::TokenUsage {
            input_tokens: 7,
            output_tokens: 3,
            cached_tokens: 0,
        });
        assert_eq!(app.agent_state.token_counter().input_tokens(), 0);
        assert_eq!(app.agent_state.token_counter().output_tokens(), 0);

        let replaced = app
            .install_restored_agent(primary_without_a_provider())
            .await
            .expect("a failed build is reported, not a hard error");

        assert!(!replaced);
        assert!(app.agent.is_some(), "the live agent must be kept");
        assert_eq!(
            app.agent_state.token_counter().input_tokens(),
            7,
            "held events must be replayed onto the kept agent"
        );
        assert_eq!(app.agent_state.token_counter().output_tokens(), 3);
    }

    #[tokio::test]
    async fn tui_agent_swap_and_picker_refuse_anonymous_ovh_under_deny() {
        use super::super::agent_picker::{AgentPicker, AgentPickerAction};
        use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _ovh = EnvVarGuard::unset("OVH_API_KEY");
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");

        let home = auth_home(
            r#"{
                "providers": [{
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }],
                "selected_provider": 0,
                "anonymous_fallback": "deny"
            }"#,
        );
        let agents_dir = home.path().join("shai").join("agents");
        std::fs::create_dir_all(&agents_dir).unwrap();
        let anon_json = r#"{
            "name": "anon",
            "description": "explicit keyless ovhcloud",
            "llm_provider": {
                "provider": "ovhcloud",
                "env_vars": {},
                "model": "qwen3-32b",
                "tool_method": "FunctionCall"
            }
        }"#;
        std::fs::write(agents_dir.join("anon.config.json"), anon_json).unwrap();
        let _home = ConfigHomeGuard::set(home.path());

        let mut app = App::new();

        // 1) AgentPicker (used by `shai agent` with no args) must not offer `anon`.
        let mut picker = AgentPicker::new(app.status_bar.palette());
        let picked = picker.handle_key_event(KeyEvent::new_with_kind(
            KeyCode::Enter,
            KeyModifiers::NONE,
            KeyEventKind::Press,
        ));
        assert!(
            !matches!(picked, Some(AgentPickerAction::Selected(ref n)) if n == "anon"),
            "agent picker must not allow selecting keyless ovhcloud under deny"
        );

        // 2) TUI /agent swap (`load_prepared` -> `prepared_replacement` -> `swap_agent`, app.rs:150)
        // must refuse `anon` and keep the live agent.
        attach_live_agent(&mut app);
        let load_err = match app.load_prepared(Some("anon")) {
            Err(err) => err,
            Ok(_) => panic!("load_prepared must refuse explicit anonymous OVH under deny"),
        };
        assert!(
            load_err
                .to_string()
                .contains("Anonymous fallback is disabled"),
            "load_prepared must report the deny-policy error, got {load_err}"
        );
        let replaced = app.swap_agent(Some("anon")).await.unwrap();
        assert!(
            !replaced,
            "swap_agent must refuse explicit anonymous OVH under deny"
        );
        assert!(app.agent.is_some(), "live agent must stay active");
        assert!(
            app.session_notices
                .iter()
                .any(|notice| notice.contains("Anonymous fallback is disabled")),
            "swap_agent must surface the deny-policy error, notices={:?}",
            app.session_notices
        );

        // 3) Direct `build_agent` with `PreparedAgent::Named` (app.rs:190 -> builder.rs:256)
        // must also refuse when anonymous_fallback is deny.
        let anon_cfg: shai_core::config::agent::AgentConfig =
            serde_json::from_str(anon_json).unwrap();
        let built = app
            .build_agent(PreparedAgent::Named {
                name: "anon".to_string(),
                config: anon_cfg,
            })
            .await;
        let built_err = match built {
            Err(err) => err,
            Ok(_) => panic!("build_agent must refuse explicit anonymous OVH under deny"),
        };
        assert!(
            built_err
                .to_string()
                .contains("Anonymous fallback is disabled"),
            "build_agent must report the deny-policy error, got {built_err}"
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    fn openai_auth(fallback: &str) -> String {
        format!(
            r#"{{
                "providers": [{{
                    "provider": "openai",
                    "env_vars": {{"OPENAI_API_KEY": "k"}},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }}],
                "selected_provider": 0,
                "anonymous_fallback": "{fallback}"
            }}"#
        )
    }

    fn keyless_ollama_json(base_url: &str) -> String {
        format!(
            r#"{{
                "name": "local",
                "description": "keyless ollama",
                "llm_provider": {{
                    "provider": "ollama",
                    "env_vars": {{"OLLAMA_BASE_URL": "{base_url}"}},
                    "model": "llama3",
                    "tool_method": "FunctionCall"
                }}
            }}"#
        )
    }

    fn orcarouter_agent_json(env_vars: &str) -> String {
        format!(
            r#"{{
                "name": "orca",
                "description": "orcarouter agent",
                "llm_provider": {{
                    "provider": "orcarouter",
                    "env_vars": {{{env_vars}}},
                    "model": "openai/gpt-4o-mini",
                    "tool_method": "FunctionCall"
                }}
            }}"#
        )
    }

    fn keyed_openai_agent_json() -> &'static str {
        r#"{
            "name": "reviewer",
            "description": "keyed openai",
            "llm_provider": {
                "provider": "openai",
                "env_vars": {"OPENAI_API_KEY": "file-k"},
                "model": "gpt-4o",
                "tool_method": "FunctionCall"
            }
        }"#
    }

    fn write_named_agent(home: &std::path::Path, name: &str, json: &str) {
        let agents = home.join("shai").join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        std::fs::write(agents.join(format!("{name}.config.json")), json).unwrap();
    }

    async fn no_http_mocks() -> (mockito::ServerGuard, Vec<mockito::Mock>, String) {
        let mut server = mockito::Server::new_async().await;
        let mut guards = Vec::new();
        for method in ["GET", "POST", "HEAD", "OPTIONS", "PUT", "DELETE", "PATCH"] {
            guards.push(
                server
                    .mock(method, mockito::Matcher::Any)
                    .expect(0)
                    .create_async()
                    .await,
            );
        }
        let base_url = format!("{}/v1", server.url());
        (server, guards, base_url)
    }

    async fn assert_no_http(guards: Vec<mockito::Mock>) {
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        for guard in guards {
            guard.assert_async().await;
        }
    }

    async fn terminate_live_agent(app: &mut App<'_>) {
        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[tokio::test]
    async fn tui_agent_swap_refuses_keyless_ollama_under_deny_and_keeps_the_live_agent() {
        use super::super::agent_picker::{AgentPicker, AgentPickerAction};
        use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let (_server, mocks, base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("deny"));
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());

        let mut picker = AgentPicker::new(App::new().status_bar.palette());
        let picked = picker.handle_key_event(KeyEvent::new_with_kind(
            KeyCode::Enter,
            KeyModifiers::NONE,
            KeyEventKind::Press,
        ));
        assert!(
            !matches!(picked, Some(AgentPickerAction::Selected(ref n)) if n == "local"),
            "agent picker must not offer a keyless ollama agent under deny"
        );

        let mut app = App::new();
        attach_live_agent(&mut app);
        let load_err = match app.load_prepared(Some("local")) {
            Err(err) => err,
            Ok(_) => panic!("load_prepared must refuse keyless ollama under deny"),
        };
        assert!(
            load_err
                .to_string()
                .contains("Anonymous fallback is disabled"),
            "load_prepared must report the deny-policy error, got {load_err}"
        );
        let replaced = app.swap_agent(Some("local")).await.unwrap();
        assert!(
            !replaced,
            "swap_agent must refuse keyless ollama under deny"
        );
        assert!(app.agent.is_some(), "live agent must stay active");
        assert!(
            app.session_notices
                .iter()
                .any(|notice| notice.contains("Anonymous fallback is disabled")),
            "swap_agent must surface the deny-policy error, notices={:?}",
            app.session_notices
        );

        let local_cfg: shai_core::config::agent::AgentConfig =
            serde_json::from_str(&keyless_ollama_json(&base_url)).unwrap();
        let built = app
            .build_agent(PreparedAgent::Named {
                name: "local".to_string(),
                config: local_cfg,
            })
            .await;
        let built_err = match built {
            Err(err) => err,
            Ok(_) => panic!("build_agent must refuse keyless ollama under deny"),
        };
        assert!(
            built_err
                .to_string()
                .contains("Anonymous fallback is disabled"),
            "build_agent must report the deny-policy error, got {built_err}"
        );

        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn tui_agent_swap_refuses_keyless_ollama_when_deny_is_set_after_startup() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let (_server, mocks, base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("prompt"));
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());

        let mut app = App::new();
        attach_live_agent(&mut app);
        let _deny = EnvVarGuard::set(
            "SHAI_ANONYMOUS_FALLBACK",
            Some(std::ffi::OsStr::new("deny")),
        );
        let replaced = app.swap_agent(Some("local")).await.unwrap();
        assert!(
            !replaced,
            "swap_agent must refuse keyless ollama after deny is set"
        );
        assert!(app.agent.is_some(), "live agent must stay active");
        assert!(
            app.session_notices
                .iter()
                .any(|notice| notice.contains("Anonymous fallback is disabled")),
            "notices={:?}",
            app.session_notices
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn tui_agent_swap_refuses_keyless_ollama_when_the_env_key_is_removed_after_startup() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let (_server, mocks, base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("deny"));
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());
        let _ollama = EnvVarGuard::set("OLLAMA_API_KEY", Some(std::ffi::OsStr::new("env-k")));

        let mut app = App::new();
        attach_live_agent(&mut app);
        // An env key must not allow the swap under deny, even before it is
        // removed.
        let replaced = app.swap_agent(Some("local")).await.unwrap();
        assert!(
            !replaced,
            "swap_agent must refuse keyless ollama under deny even with an env key"
        );
        drop(_ollama);
        let _cleared = EnvVarGuard::unset("OLLAMA_API_KEY");
        app.session_notices.clear();
        let replaced = app.swap_agent(Some("local")).await.unwrap();
        assert!(
            !replaced,
            "swap_agent must refuse keyless ollama after the env key is removed"
        );
        assert!(app.agent.is_some(), "live agent must stay active");
        assert!(
            app.session_notices
                .iter()
                .any(|notice| notice.contains("Anonymous fallback is disabled")),
            "notices={:?}",
            app.session_notices
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn tui_agent_swap_allows_a_keyed_named_agent_under_deny() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let (_server, mocks, base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("deny"));
        write_named_agent(home.path(), "reviewer", keyed_openai_agent_json());
        // A keyless ollama entry is present only so a mistaken swap or
        // client build would hit the mock server.
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());

        let mut app = App::new();
        attach_live_agent(&mut app);
        let replaced = app.swap_agent(Some("reviewer")).await.unwrap();
        assert!(replaced, "keyed named agent must swap under deny");
        assert!(app.agent.is_some(), "replacement agent must be installed");
        assert!(
            app.session_notices
                .iter()
                .all(|notice| !notice.contains("Anonymous fallback is disabled")),
            "notices={:?}",
            app.session_notices
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn tui_agent_swap_allows_keyless_ollama_under_prompt() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let (_server, mocks, base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("prompt"));
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());

        let mut app = App::new();
        attach_live_agent(&mut app);
        let replaced = app.swap_agent(Some("local")).await.unwrap();
        assert!(
            replaced,
            "prompt mode must still allow a keyless ollama swap"
        );
        assert!(app.agent.is_some(), "replacement agent must be installed");
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    fn inheriting_agent_json() -> &'static str {
        r#"{"name": "inherit", "description": "no llm_provider of its own"}"#
    }

    fn app_with_snapshot(cfg: &shai_core::config::config::ShaiConfig) -> App<'static> {
        let mut app = App::new();
        app.session_options =
            SessionOptions::resolve_from_loaded(None, false, Ok(cfg), Ok(cfg.clone()))
                .expect("startup snapshot must resolve");
        app
    }

    fn primary_provider(prepared: PreparedAgent) -> (String, String) {
        match prepared {
            PreparedAgent::Primary(config) => {
                let selected = config
                    .get_selected_provider()
                    .expect("primary config must have a selected provider");
                (selected.provider.clone(), selected.model.clone())
            }
            PreparedAgent::Named { name, .. } => {
                panic!("expected the primary config, got named agent {name}")
            }
        }
    }

    fn auth_path(home: &std::path::Path) -> std::path::PathBuf {
        home.join("shai").join("auth.config.json")
    }

    fn assert_refused_under_deny(app: &App<'_>, names: &[&str], context: &str) {
        for name in names {
            let err = match app.load_prepared(Some(name)) {
                Err(err) => err,
                Ok(_) => panic!("'{name}' must be refused under deny ({context})"),
            };
            assert!(
                err.to_string().contains("Anonymous fallback is disabled"),
                "'{name}' ({context}): expected the deny-policy error, got {err}"
            );
        }
    }

    #[tokio::test]
    async fn tui_agent_swap_uses_the_startup_snapshot_when_the_auth_file_is_gone() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let _applied = AppliedEnvGuard::capture();
        let (_server, mocks, base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        write_named_agent(home.path(), "inherit", inheriting_agent_json());
        write_named_agent(home.path(), "reviewer", keyed_openai_agent_json());
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();

        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);

        std::fs::remove_file(auth_path(home.path())).unwrap();

        // The primary comes from the snapshot, not from the built-in default.
        let (provider, _) = primary_provider(
            app.load_prepared(None)
                .expect("primary swap must use the startup snapshot"),
        );
        assert_eq!(
            provider, "openai",
            "the primary must come from the startup snapshot while the auth file is absent"
        );

        // Named agents are still checked against the snapshot's policy.
        assert_refused_under_deny(&app, &["local", "inherit"], "auth file absent");
        app.load_prepared(Some("reviewer"))
            .expect("a keyed named agent is allowed by the startup snapshot");

        let replaced = app.swap_agent(None).await.unwrap();
        assert!(replaced, "switch back to the startup primary must succeed");
        assert!(app.agent.is_some(), "replacement agent must be installed");
        assert!(
            app.session_notices
                .iter()
                .all(|notice| !notice.contains("Anonymous fallback is disabled")),
            "notices={:?}",
            app.session_notices
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn an_inheriting_agent_takes_the_startup_snapshot_when_the_auth_file_is_gone() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");

        let auth = openai_auth("prompt");
        let home = auth_home(&auth);
        write_named_agent(home.path(), "inherit", inheriting_agent_json());
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let app = app_with_snapshot(&cfg);

        std::fs::remove_file(auth_path(home.path())).unwrap();

        match app
            .load_prepared(Some("inherit"))
            .expect("an inheriting agent loads from the startup snapshot")
        {
            PreparedAgent::Named { config, .. } => {
                assert_eq!(
                    config.llm_provider.provider, "openai",
                    "the agent inherits the snapshot's provider, not the live (absent) file"
                );
                assert_eq!(config.llm_provider.model, "gpt-4o");
            }
            PreparedAgent::Primary(_) => panic!("expected a named agent"),
        }
    }

    #[tokio::test]
    async fn first_run_auth_save_is_used_by_the_next_agent_switch() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        // The built-in OVH entry takes an inherited key, which would make it
        // a keyed provider rather than anonymous.
        let _ovh = EnvVarGuard::unset("OVH_API_KEY");
        let _applied = AppliedEnvGuard::capture();
        let (_server, mocks, _base_url) = no_http_mocks().await;

        // First run: no auth file, so the session started on the built-in
        // default (anonymous OVH, prompt mode).
        let home = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(home.path().join("shai")).unwrap();
        let _home = ConfigHomeGuard::set(home.path());
        let startup = ShaiConfig::primary().expect("prompt mode starts without an auth file");
        assert!(startup.selected_is_anonymous_ovh());

        let mut app = app_with_snapshot(&startup);
        attach_live_agent(&mut app);

        // /auth saves an openai key; the post-auth step runs.
        std::fs::write(auth_path(home.path()), openai_auth("prompt")).unwrap();
        assert!(
            app.replace_agent_after_auth(None).await,
            "the agent must be replaced from the saved config"
        );
        assert!(app.agent.is_some());

        let (provider, _) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(
            provider, "openai",
            "later switches must use the provider /auth saved"
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn auth_restores_the_previous_snapshot_when_the_replacement_is_not_installed() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let (_server, mocks, base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);

        // /auth saves a different model, but the agent this session runs
        // cannot be replaced (a keyless agent is refused under deny).
        std::fs::write(auth_path(home.path()), auth.replace("gpt-4o", "gpt-4.1")).unwrap();
        assert!(
            !app.replace_agent_after_auth(Some("local")).await,
            "the keyless agent must not be installed under deny"
        );
        assert!(app.agent.is_some(), "the live agent is kept");

        // The snapshot is back to what the session started with.
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(
            model, "gpt-4o",
            "a replacement that was not installed leaves the snapshot unchanged"
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    fn anonymous_ovh_auth(extra_env: &str) -> String {
        format!(
            r#"{{
                "providers": [{{
                    "provider": "ovhcloud",
                    "env_vars": {{{extra_env}}},
                    "model": "qwen3-32b",
                    "tool_method": "FunctionCall"
                }}],
                "selected_provider": 0,
                "anonymous_fallback": "deny"
            }}"#
        )
    }

    #[tokio::test]
    async fn a_refused_auth_save_keeps_the_live_agent_and_says_why() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = EnvVarGuard::unset("OVH_API_KEY");
        let (_server, mocks, _base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();

        for (label, saved, reason) in [
            (
                "anonymous OVH",
                anonymous_ovh_auth(""),
                "Anonymous fallback is disabled",
            ),
            (
                "an invalid setting",
                openai_auth("bogus").replace("gpt-4o", "gpt-4.1"),
                "Invalid anonymous_fallback",
            ),
        ] {
            let mut app = app_with_snapshot(&cfg);
            attach_live_agent(&mut app);
            let live = std::sync::Arc::clone(&app.agent.as_ref().unwrap().identity);

            std::fs::write(auth_path(home.path()), &saved).unwrap();
            assert!(
                !app.replace_agent_after_auth(None).await,
                "{label}: a refused save must not replace the agent"
            );
            let kept = app.agent.as_ref().expect("the live agent is kept");
            assert!(
                std::sync::Arc::ptr_eq(&kept.identity, &live),
                "{label}: the same agent keeps running"
            );
            assert_ne!(
                app.status_bar.notification(),
                Some("Provider configuration updated"),
                "{label}: no update is reported"
            );
            assert!(
                app.session_notices.iter().any(|notice| notice
                    .contains("the saved provider configuration was not applied")
                    && notice.contains(reason)),
                "{label}: notices={:?}",
                app.session_notices
            );
            let (provider, model) = primary_provider(app.load_prepared(None).unwrap());
            assert_eq!(
                (provider.as_str(), model.as_str()),
                ("openai", "gpt-4o"),
                "{label}: the snapshot is unchanged"
            );
            terminate_live_agent(&mut app).await;
            std::fs::write(auth_path(home.path()), &auth).unwrap();
        }
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn a_malformed_named_agent_notice_does_not_quote_config_values() {
        use shai_core::config::config::ShaiConfig;
        const FAKE: &str = "sk-test-FAKE-0000";

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = EnvVarGuard::unset("OVH_API_KEY");
        let (_server, mocks, _base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();

        for (label, body, field) in [
            (
                "llm_provider is a string",
                r#"{"name":"leak","description":"d","llm_provider":"sk-test-FAKE-0000"}"#,
                "llm_provider",
            ),
            (
                "env_vars is a string",
                r#"{"name":"leak","description":"d","llm_provider":{"provider":"openai","env_vars":"sk-test-FAKE-0000","model":"m","tool_method":"FunctionCall"}}"#,
                "llm_provider.env_vars",
            ),
        ] {
            write_named_agent(home.path(), "leak", body);
            let mut app = app_with_snapshot(&cfg);
            attach_live_agent(&mut app);
            assert!(
                app.prepared_replacement(Some("leak")).is_none(),
                "{label}: a malformed agent file is not loaded"
            );
            let notices = app.session_notices.join("\n");
            assert!(
                !notices.contains(FAKE),
                "{label}: the notice must not quote the file's value, notices={notices}"
            );
            assert!(
                notices.contains("the agent was not replaced")
                    && notices.contains("leak.config.json")
                    && notices.contains("could not be loaded")
                    && notices.contains(field),
                "{label}: the notice names the file and the field, notices={notices}"
            );
            terminate_live_agent(&mut app).await;
        }
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn auth_puts_back_the_env_when_a_named_agents_saved_config_is_refused() {
        use shai_core::config::config::ShaiConfig;
        const KEY: &str = "SHAI_TEST_AUTH_REFUSED_ENV";

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ovh = EnvVarGuard::unset("OVH_API_KEY");
        let _openai = EnvVarGuard::unset("OPENAI_API_KEY");
        let _key = EnvVarGuard::unset(KEY);
        let _applied = AppliedEnvGuard::capture();
        let (_server, mocks, _base_url) = no_http_mocks().await;

        let auth = openai_auth("deny").replace(
            r#""OPENAI_API_KEY": "k""#,
            &format!(r#""OPENAI_API_KEY": "k", "{KEY}": "live-value""#),
        );
        let home = auth_home(&auth);
        // A keyed agent, which this session could switch to: only the
        // refused save keeps it from being rebuilt.
        write_named_agent(
            home.path(),
            "keyed",
            r#"{
                "name": "keyed",
                "description": "own openai key",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "agent-k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);
        let live = std::sync::Arc::clone(&app.agent.as_ref().unwrap().identity);

        // The live agent's provider env, as `/auth` snapshots it.
        cfg.set_env_vars();
        let env_snapshot = ShaiConfig::snapshot_applied_env();
        let hold = app.start_holding_events().await;

        // The auth view saves anonymous OVH and exports its env.
        let saved = anonymous_ovh_auth(&format!(r#""{KEY}": "refused-value""#));
        std::fs::write(auth_path(home.path()), &saved).unwrap();
        serde_json::from_str::<ShaiConfig>(&saved)
            .unwrap()
            .set_env_vars();
        assert_eq!(std::env::var(KEY).as_deref(), Ok("refused-value"));

        let replaced = app
            .finish_auth(Some("keyed"), &env_snapshot, hold, true)
            .await
            .expect("finishing /auth does not fail");
        let env_after = std::env::var(KEY).ok();

        assert!(!replaced, "a refused save must not replace the agent");
        assert_eq!(
            env_after.as_deref(),
            Some("live-value"),
            "the env the live agent was using is put back"
        );
        let kept = app.agent.as_ref().expect("the live agent is kept");
        assert!(std::sync::Arc::ptr_eq(&kept.identity, &live));
        assert_eq!(app.event_hold_depth, 0, "events are no longer held");
        assert_ne!(
            app.status_bar.notification(),
            Some("Provider configuration updated")
        );
        assert!(
            app.session_notices
                .iter()
                .any(|notice| notice.contains("the saved provider configuration was not applied")),
            "notices={:?}",
            app.session_notices
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn deny_session_uses_the_provider_auth_changed_and_stays_deny() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let _applied = AppliedEnvGuard::capture();
        let (_server, mocks, base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        write_named_agent(home.path(), "inherit", inheriting_agent_json());
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();

        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);

        // /auth changes the model and keeps `deny`.
        std::fs::write(auth_path(home.path()), auth.replace("gpt-4o", "gpt-4.1")).unwrap();
        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::Adopted(_)
        ));
        let (provider, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!((provider.as_str(), model.as_str()), ("openai", "gpt-4.1"));

        // /auth rewrites the file without the setting: `deny` is carried over.
        let without_setting = r#"{
            "providers": [{
                "provider": "openai",
                "env_vars": {"OPENAI_API_KEY": "k2"},
                "model": "gpt-4.1-mini",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0
        }"#;
        std::fs::write(auth_path(home.path()), without_setting).unwrap();
        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::Adopted(_)
        ));
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4.1-mini", "the saved provider is used");
        assert_refused_under_deny(&app, &["local", "inherit"], "after /auth");

        // A config that selects anonymous OVH under deny is not adopted.
        let anon = r#"{
            "providers": [{
                "provider": "ovhcloud",
                "env_vars": {},
                "model": "qwen3-32b",
                "tool_method": "FunctionCall"
            }],
            "selected_provider": 0,
            "anonymous_fallback": "deny"
        }"#;
        std::fs::write(auth_path(home.path()), anon).unwrap();
        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::Rejected(_)
        ));
        let (provider, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(
            (provider.as_str(), model.as_str()),
            ("openai", "gpt-4.1-mini")
        );

        let replaced = app.swap_agent(None).await.unwrap();
        assert!(replaced);
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn deny_session_adopts_a_different_provider_from_auth_and_stays_deny() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let _applied = AppliedEnvGuard::capture();
        let (_server, _mocks, base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        write_named_agent(home.path(), "inherit", inheriting_agent_json());
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);

        // /auth rewrites the file to an anthropic provider without the
        // `anonymous_fallback` setting.
        std::fs::write(
            auth_path(home.path()),
            r#"{
                "providers": [{
                    "provider": "anthropic",
                    "env_vars": {"ANTHROPIC_API_KEY": "file-k"},
                    "model": "claude-sonnet-4-20250514",
                    "tool_method": "FunctionCall"
                }],
                "selected_provider": 0
            }"#,
        )
        .unwrap();
        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::Adopted(_)
        ));

        let (provider, _) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(provider, "anthropic", "the provider /auth saved is adopted");
        assert_refused_under_deny(&app, &["local", "inherit"], "after switching to anthropic");
    }

    #[tokio::test]
    async fn a_missing_or_unreadable_auth_file_after_auth_keeps_the_startup_snapshot() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);

        std::fs::remove_file(auth_path(home.path())).unwrap();
        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::SavedFileMissing
        ));
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4o", "a missing file keeps the snapshot");

        std::fs::write(auth_path(home.path()), "{ this is not json").unwrap();
        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::Rejected(_)
        ));
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4o", "an unreadable file keeps the snapshot");
    }

    #[tokio::test]
    async fn auth_with_an_unreadable_saved_file_keeps_the_live_agent_and_reports_why() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);

        std::fs::write(auth_path(home.path()), "{ this is not json").unwrap();
        let replaced = app.replace_agent_after_auth(None).await;
        assert!(
            !replaced,
            "an unreadable saved file must not replace the agent"
        );
        let notice = app.session_notices.last().cloned().unwrap_or_default();
        assert!(
            notice.contains("was not applied") && notice.contains("could not be loaded"),
            "the user is told why, got {notice:?}"
        );
        assert!(
            !notice.contains("this is not json"),
            "the notice does not quote the file: {notice}"
        );
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4o", "the snapshot is kept");
    }

    #[tokio::test]
    async fn auth_with_a_missing_saved_file_keeps_the_live_agent_and_reports_why() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);

        std::fs::remove_file(auth_path(home.path())).unwrap();
        let replaced = app.replace_agent_after_auth(None).await;
        assert!(!replaced, "a missing saved file must not replace the agent");
        let notice = app.session_notices.last().cloned().unwrap_or_default();
        assert!(
            notice.contains("was not applied") && notice.contains("could not be found"),
            "the user is told why, got {notice:?}"
        );
        assert!(
            app.session_notices
                .iter()
                .all(|n| !n.contains("Provider configuration updated")),
            "no update is reported"
        );
        // The success message goes to the status bar, not the notices.
        assert_ne!(
            app.status_bar.notification(),
            Some("Provider configuration updated"),
            "no update is reported on the status bar"
        );
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4o", "the snapshot is kept");
    }

    #[tokio::test]
    async fn auth_does_not_adopt_the_legacy_file_when_the_saved_file_is_gone() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");

        let auth = openai_auth("prompt");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);

        // The file /auth saved is gone, and a valid legacy file is there.
        std::fs::remove_file(auth_path(home.path())).unwrap();
        std::fs::write(
            home.path().join("shai").join("auth.config"),
            auth.replace("gpt-4o", "legacy-model"),
        )
        .unwrap();

        assert!(matches!(
            app.session_options.refresh_startup_primary_from_disk(),
            StartupRefresh::SavedFileMissing
        ));
        let replaced = app.replace_agent_after_auth(None).await;
        assert!(!replaced, "the legacy file must not replace the agent");
        assert_ne!(
            app.status_bar.notification(),
            Some("Provider configuration updated")
        );
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4o", "the snapshot is kept");
    }

    #[tokio::test]
    async fn cancelling_auth_does_not_adopt_an_external_edit() {
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _applied = AppliedEnvGuard::capture();
        let (_server, mocks, _base_url) = no_http_mocks().await;

        let auth = openai_auth("prompt");
        let home = auth_home(&auth);
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let mut app = app_with_snapshot(&cfg);
        attach_live_agent(&mut app);
        let live = std::sync::Arc::clone(&app.agent.as_ref().unwrap().identity);

        let env_snapshot = ShaiConfig::snapshot_applied_env();
        let hold = app.start_holding_events().await;

        // The file is edited elsewhere while the auth view is open, and the
        // view closes without saving.
        std::fs::write(
            auth_path(home.path()),
            openai_auth("deny").replace("gpt-4o", "gpt-4.1"),
        )
        .unwrap();
        let replaced = app
            .finish_auth(None, &env_snapshot, hold, false)
            .await
            .expect("finishing /auth does not fail");

        assert!(!replaced, "cancelling must not replace the agent");
        let kept = app.agent.as_ref().expect("the live agent is kept");
        assert!(std::sync::Arc::ptr_eq(&kept.identity, &live));
        assert_eq!(app.event_hold_depth, 0, "events are no longer held");
        assert_ne!(
            app.status_bar.notification(),
            Some("Provider configuration updated")
        );
        assert!(app.session_notices.is_empty(), "{:?}", app.session_notices);
        let (_, model) = primary_provider(app.load_prepared(None).unwrap());
        assert_eq!(model, "gpt-4o", "the snapshot is kept");
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn agent_picker_uses_the_session_snapshot_not_the_auth_file() {
        use super::super::agent_picker::{AgentPicker, AgentPickerAction};
        use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
        use shai_core::config::config::ShaiConfig;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _ollama = EnvVarGuard::unset("OLLAMA_API_KEY");
        let (_server, _mocks, base_url) = no_http_mocks().await;

        let auth = openai_auth("deny");
        let home = auth_home(&auth);
        write_named_agent(home.path(), "local", &keyless_ollama_json(&base_url));
        let _home = ConfigHomeGuard::set(home.path());
        let cfg: ShaiConfig = serde_json::from_str(&auth).unwrap();
        let app = app_with_snapshot(&cfg);

        // The file that said `deny` is gone: the disk alone now reads as
        // the default `prompt`, but the session still runs under `deny`.
        std::fs::remove_file(auth_path(home.path())).unwrap();
        let enter =
            || KeyEvent::new_with_kind(KeyCode::Enter, KeyModifiers::NONE, KeyEventKind::Press);
        let mut from_disk = AgentPicker::new(app.status_bar.palette());
        assert!(
            matches!(from_disk.handle_key_event(enter()), Some(AgentPickerAction::Selected(ref n)) if n == "local"),
            "precondition: reading the disk alone offers the keyless agent"
        );
        let mut picker = AgentPicker::with_primary(
            app.status_bar.palette(),
            app.session_options.startup_primary_ref(),
        );
        assert!(
            !matches!(picker.handle_key_event(enter()), Some(AgentPickerAction::Selected(ref n)) if n == "local"),
            "the picker must not offer an agent the session would refuse"
        );
        assert!(
            app.load_prepared(Some("local")).is_err(),
            "selection is still checked"
        );
    }

    #[tokio::test]
    async fn tui_agent_swap_refuses_keyless_orcarouter_under_deny_even_with_an_env_key() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _orca = EnvVarGuard::set("ORCAROUTER_API_KEY", Some(std::ffi::OsStr::new("env-k")));
        let (_server, mocks, _base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("deny"));
        let _home = ConfigHomeGuard::set(home.path());

        for (label, env_vars) in [
            ("no key", ""),
            ("blank key", r#""ORCAROUTER_API_KEY": """#),
            ("whitespace-only key", r#""ORCAROUTER_API_KEY": "  ""#),
            ("wrong-name key", r#""OPENAI_API_KEY": "file-k""#),
        ] {
            write_named_agent(home.path(), "orca", &orcarouter_agent_json(env_vars));
            let mut app = App::new();
            attach_live_agent(&mut app);
            let load_err = match app.load_prepared(Some("orca")) {
                Err(err) => err,
                Ok(_) => panic!("load_prepared must refuse {label} orcarouter under deny"),
            };
            assert!(
                load_err
                    .to_string()
                    .contains("Anonymous fallback is disabled"),
                "{label}: load_prepared must report the deny-policy error, got {load_err}"
            );
            let replaced = app.swap_agent(Some("orca")).await.unwrap();
            assert!(
                !replaced,
                "swap_agent must refuse {label} orcarouter under deny even with ORCAROUTER_API_KEY in the env"
            );
            assert!(app.agent.is_some(), "{label}: live agent must stay active");
            assert!(
                app.session_notices
                    .iter()
                    .any(|notice| notice.contains("Anonymous fallback is disabled")),
                "{label}: notices={:?}",
                app.session_notices
            );
            terminate_live_agent(&mut app).await;
        }
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn tui_agent_swap_allows_a_keyed_orcarouter_agent_under_deny() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _fb = EnvVarGuard::unset("SHAI_ANONYMOUS_FALLBACK");
        let _orca = EnvVarGuard::unset("ORCAROUTER_API_KEY");
        let (_server, mocks, _base_url) = no_http_mocks().await;

        let home = auth_home(&openai_auth("deny"));
        write_named_agent(
            home.path(),
            "orca",
            &orcarouter_agent_json(r#""ORCAROUTER_API_KEY": "file-k""#),
        );
        let _home = ConfigHomeGuard::set(home.path());

        let mut app = App::new();
        attach_live_agent(&mut app);
        let replaced = app.swap_agent(Some("orca")).await.unwrap();
        assert!(replaced, "keyed orcarouter agent must swap under deny");
        assert!(app.agent.is_some(), "replacement agent must be installed");
        assert!(
            app.session_notices
                .iter()
                .all(|notice| !notice.contains("Anonymous fallback is disabled")),
            "notices={:?}",
            app.session_notices
        );
        terminate_live_agent(&mut app).await;
        assert_no_http(mocks).await;
    }

    #[tokio::test]
    async fn advisor_notices_buffered_during_a_successful_replacement_are_shown() {
        let home = broken_auth_home(
            r#"{
                "name": "reviewer",
                "description": "has its own provider",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        let (txcmd, _rxcmd) =
            tokio::sync::mpsc::unbounded_channel::<shai_core::agent::protocol::SentCommand>();
        let (tx, rx) = broadcast::channel(16);
        app.agent = Some(AppRunningAgent {
            handle: tokio::spawn(async {}),
            controller: shai_core::agent::AgentController { txcmd, brain: None },
            events: rx,
            tools: Vec::new(),
            identity: std::sync::Arc::new(()),
        });

        let prepared = app
            .prepared_replacement(Some("reviewer"))
            .expect("the reviewer snapshot should load");

        let _ = tx.send(AgentEvent::AdvisorNote {
            severity: shai_core::advisor::Severity::Concern,
            note: "buffered advisor note before swap".to_string(),
        });
        let _ = tx.send(AgentEvent::AdvisorFailed {
            error: "buffered failure".to_string(),
            disabled: false,
        });
        let _ = tx.send(AgentEvent::TokenUsage {
            input_tokens: 11,
            output_tokens: 5,
            cached_tokens: 0,
        });

        let replaced = app
            .install_restored_agent(prepared)
            .await
            .expect("install from the snapshot should not error");

        assert!(replaced);
        let scrollback = app.renderer.history().raw_text();
        assert!(
            scrollback.contains("advisor (concern): buffered advisor note before swap"),
            "{scrollback}"
        );
        assert!(
            scrollback.contains("advisor: review failed (buffered failure)"),
            "{scrollback}"
        );
        assert_eq!(
            app.agent_state.token_counter().input_tokens(),
            0,
            "old agent state updates must not replay onto the replacement"
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    #[tokio::test]
    async fn advisor_notices_emitted_while_the_old_agent_exits_are_shown() {
        let home = broken_auth_home(
            r#"{
                "name": "reviewer",
                "description": "has its own provider",
                "llm_provider": {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "k"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }
            }"#,
        );
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        let (txcmd, mut rxcmd) =
            tokio::sync::mpsc::unbounded_channel::<shai_core::agent::protocol::SentCommand>();
        let (tx, rx) = broadcast::channel(16);
        let tx_late = tx.clone();
        app.agent = Some(AppRunningAgent {
            handle: tokio::spawn(async move {
                if let Some(cmd) = rxcmd.recv().await {
                    let _ = tx_late.send(AgentEvent::AdvisorNote {
                        severity: shai_core::advisor::Severity::Concern,
                        note: "note as the old agent exits".to_string(),
                    });
                    let _ = cmd
                        .backchannel
                        .send(shai_core::agent::protocol::AgentResponse::Ack);
                }
            }),
            controller: shai_core::agent::AgentController { txcmd, brain: None },
            events: rx,
            tools: Vec::new(),
            identity: std::sync::Arc::new(()),
        });

        let prepared = app
            .prepared_replacement(Some("reviewer"))
            .expect("the reviewer snapshot should load");
        let replaced = app
            .install_restored_agent(prepared)
            .await
            .expect("install from the snapshot should not error");

        assert!(replaced);
        let scrollback = app.renderer.history().raw_text();
        assert!(
            scrollback.contains("advisor (concern): note as the old agent exits"),
            "{scrollback}"
        );

        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    /// An agent on a coder brain, so `/model` can read and switch its client.
    fn attach_coder_agent(app: &mut App<'_>) {
        use shai_core::agent::{Agent, AgentBuilder};
        use shai_core::runners::coder::CoderBrain;

        let llm = std::sync::Arc::new(shai_llm::LlmClient::openai(
            "sk-tui-test-key-000".to_string(),
        ));
        let brain = CoderBrain::new(llm, "gpt-4o".to_string());
        let mut agent = AgentBuilder::with_brain(Box::new(brain)).sudo().build();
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
    }

    fn model_test_home() -> tempfile::TempDir {
        auth_home(
            r#"{
                "providers": [{
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-tui-test-key-000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }, {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-tui-test-key-000"},
                    "model": "gpt-4.1",
                    "tool_method": "FunctionCall"
                }],
                "selected_provider": 0
            }"#,
        )
    }

    async fn wait_paused(app: &App<'_>) {
        let controller = app.agent.as_ref().unwrap().controller.clone();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if matches!(
                controller.get_state().await,
                Ok(shai_core::agent::PublicAgentState::Paused)
            ) {
                return;
            }
            assert!(tokio::time::Instant::now() < deadline, "agent never paused");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn stop_agent(app: &mut App<'_>) {
        if let Some(agent) = app.agent.take() {
            let _ = agent.controller.terminate().await;
            let _ = agent.handle.await;
        }
    }

    fn key(code: crossterm::event::KeyCode) -> crossterm::event::KeyEvent {
        crossterm::event::KeyEvent::new(code, crossterm::event::KeyModifiers::NONE)
    }

    #[tokio::test]
    async fn model_command_switches_a_bare_model_with_one_confirmation() {
        use crate::tui::command::CommandRegistry;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = model_test_home();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        CommandRegistry::dispatch("/model gpt-4.1", &mut app)
            .await
            .unwrap();
        let controller = app.agent.as_ref().unwrap().controller.clone();
        let current = controller.current_model().await.unwrap().unwrap();
        assert_eq!(current.model, "gpt-4.1");

        // The agent's event is the one confirmation in the scrollback.
        let event = AgentEvent::SessionModelChanged {
            provider: current.provider.clone(),
            model: current.model.clone(),
            previous: None,
            role: None,
            prewalk_cancelled: false,
        };
        app.show_notice(&event);
        let scrollback = app.renderer.history().raw_text();
        assert!(!scrollback.contains("Model switched to"), "{scrollback}");
        assert_eq!(
            scrollback.matches("model: switched to").count(),
            1,
            "{scrollback}"
        );
        assert_eq!(app.status_bar.model_for_test(), "gpt-4.1");
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn model_picker_selection_switches_and_esc_cancels() {
        use crossterm::event::KeyCode;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = model_test_home();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        // Esc closes the picker and changes nothing.
        app.handle_model_command(&[]).await;
        assert!(
            app.ui_state.model_picker.is_some(),
            "/model opens the picker"
        );
        app.handle_key_event(key(KeyCode::Esc)).await.unwrap();
        assert!(app.ui_state.model_picker.is_none(), "Esc closes the picker");
        let controller = app.agent.as_ref().unwrap().controller.clone();
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4o"
        );

        // Enter picks the highlighted entry.
        app.handle_model_command(&[]).await;
        assert!(app.ui_state.model_picker.is_some());
        app.handle_key_event(key(KeyCode::Down)).await.unwrap();
        app.handle_key_event(key(KeyCode::Enter)).await.unwrap();
        assert!(
            app.ui_state.model_picker.is_none(),
            "Enter closes the picker"
        );
        // The current entry is highlighted first; Down moves to the next one.
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4.1"
        );
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn bare_model_while_busy_reports_the_busy_error() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = model_test_home();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        let controller = app.agent.as_ref().unwrap().controller.clone();
        let brain = controller.brain.clone().unwrap();
        {
            let _held = brain.write().await;
            assert!(matches!(
                controller.current_client_state(),
                shai_core::agent::protocol::CurrentClientState::Busy
            ));
            app.handle_model_command(&["gpt-4.1"]).await;
        }
        let scrollback = app.renderer.history().raw_text();
        assert!(scrollback.contains("busy"), "{scrollback}");
        assert!(
            !scrollback.contains("no model to switch from"),
            "{scrollback}"
        );
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4o"
        );
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn session_model_changed_updates_the_status_bar_redacted() {
        let mut app = App::new();
        let event = AgentEvent::SessionModelChanged {
            provider: "openai".to_string(),
            model: "sk-pasted-key-0123456789abcdef".to_string(),
            previous: None,
            role: None,
            prewalk_cancelled: false,
        };
        app.show_notice(&event);
        assert!(!app.status_bar.model_for_test().contains("pasted-key"));
        assert!(!app.agent_meta.model().contains("pasted-key"));
        let scrollback = app.renderer.history().raw_text();
        assert!(!scrollback.contains("pasted-key"), "{scrollback}");
    }

    fn auth_home_with_unprefixed_key() -> tempfile::TempDir {
        auth_home(
            r#"{
                "providers": [{
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "sk-tui-test-key-000"},
                    "model": "gpt-4o",
                    "tool_method": "FunctionCall"
                }, {
                    "provider": "openai_compatible",
                    "env_vars": {
                        "OPENAI_COMPATIBLE_API_KEY": "my-unprefixed-secret-value-999",
                        "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1"
                    },
                    "model": "custom",
                    "tool_method": "FunctionCall"
                }],
                "selected_provider": 0,
                "roles": {"sk-prod": "openai/gpt-4.1"}
            }"#,
        )
    }

    #[tokio::test]
    async fn a_configured_unprefixed_key_pasted_as_a_model_is_not_shown() {
        const KEY: &str = "my-unprefixed-secret-value-999";
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = auth_home_with_unprefixed_key();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        app.handle_model_command(&[KEY]).await;
        let controller = app.agent.as_ref().unwrap().controller.clone();
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            KEY
        );

        // Deliver the agent's own event, as the event loop would.
        let events = &mut app.agent.as_mut().unwrap().events;
        let mut changed = None;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while changed.is_none() {
            assert!(tokio::time::Instant::now() < deadline, "no switch event");
            if let Ok(event) = events.try_recv() {
                if matches!(event, AgentEvent::SessionModelChanged { .. }) {
                    changed = Some(event);
                }
            } else {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        app.show_notice(&changed.unwrap());
        assert!(!app.status_bar.model_for_test().contains(KEY));
        assert!(!app.agent_meta.model().contains(KEY));
        let scrollback = app.renderer.history().raw_text();
        assert!(scrollback.contains("model: switched to"), "{scrollback}");
        assert!(!scrollback.contains(KEY), "{scrollback}");
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn picker_enter_switches_to_a_role_that_looks_like_a_key() {
        use crossterm::event::KeyCode;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = auth_home_with_unprefixed_key();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        app.handle_model_command(&[]).await;
        assert!(app.ui_state.model_picker.is_some());
        // The role is listed first; it is not the current model.
        app.handle_key_event(key(KeyCode::Home)).await.unwrap();
        app.handle_key_event(key(KeyCode::Enter)).await.unwrap();
        let scrollback = app.renderer.history().raw_text();
        assert!(
            !scrollback.contains("<redacted>; the model is unchanged"),
            "{scrollback}"
        );
        let controller = app.agent.as_ref().unwrap().controller.clone();
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4.1"
        );
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn page_keys_move_the_open_model_picker_instead_of_scrolling() {
        use crossterm::event::{Event, KeyCode};

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = model_test_home();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;
        let controller = app.agent.as_ref().unwrap().controller.clone();

        app.handle_model_command(&[]).await;
        assert!(app.ui_state.model_picker.is_some());
        // The current entry (openai/gpt-4o) is highlighted; PageDown moves on.
        app.handle_crossterm_event(Event::Key(key(KeyCode::PageDown)))
            .await
            .unwrap();
        app.handle_key_event(key(KeyCode::Enter)).await.unwrap();
        assert!(app.ui_state.model_picker.is_none());
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4.1"
        );

        app.handle_model_command(&[]).await;
        app.handle_crossterm_event(Event::Key(key(KeyCode::PageUp)))
            .await
            .unwrap();
        app.handle_key_event(key(KeyCode::Enter)).await.unwrap();
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4o"
        );
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn a_permission_prompt_gets_keys_before_the_open_model_picker() {
        use crossterm::event::KeyCode;

        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = model_test_home();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        app.handle_model_command(&[]).await;
        assert!(app.ui_state.model_picker.is_some());
        let request = shai_core::agent::events::PermissionRequest {
            tool_name: "bash".to_string(),
            operation: "run command".to_string(),
            call: shai_core::tools::ToolCall {
                tool_call_id: "test-id".to_string(),
                tool_name: "bash".to_string(),
                parameters: serde_json::json!({"command": "echo"}),
            },
            preview: None,
        };
        app.ui_state.modal_state = crate::tui::ui_state::AppModalState::PermissionModal {
            widget: Box::new(crate::tui::perm::PermissionWidget::new(
                "req-1".to_string(),
                request,
                1,
                app.status_bar.palette(),
            )),
        };

        // Esc answers the prompt and leaves the picker open.
        app.handle_key_event(key(KeyCode::Esc)).await.unwrap();
        assert!(matches!(
            app.ui_state.modal_state,
            crate::tui::ui_state::AppModalState::InputShown
        ));
        assert!(
            app.ui_state.model_picker.is_some(),
            "the picker did not take the key meant for the prompt"
        );

        // Once the prompt is answered, Esc closes the picker again.
        app.handle_key_event(key(KeyCode::Esc)).await.unwrap();
        assert!(app.ui_state.model_picker.is_none());
        stop_agent(&mut app).await;
    }

    #[tokio::test]
    async fn a_switch_cancels_a_prewalk_handoff_the_session_holds() {
        let _guard = CONFIG_HOME_LOCK.lock().await;
        let home = model_test_home();
        let _home = ConfigHomeGuard::set(home.path());
        let mut app = App::new();
        attach_coder_agent(&mut app);
        wait_paused(&app).await;

        // The session holds a handoff that the current agent does not hold.
        let held = prewalk();
        app.session_options = SessionOptions::with_prewalk(held.clone());
        assert!(!held.is_spent());

        app.handle_model_command(&["gpt-4.1"]).await;
        let controller = app.agent.as_ref().unwrap().controller.clone();
        assert_eq!(
            controller.current_model().await.unwrap().unwrap().model,
            "gpt-4.1"
        );
        assert!(held.is_spent(), "the session-held handoff is given up");
        assert!(!held.has_switched());
        assert!(!app.session_options.prewalk_pending());
        let scrollback = app.renderer.history().raw_text();
        assert!(
            scrollback.contains("pending prewalk handoff was cancelled"),
            "{scrollback}"
        );
        stop_agent(&mut app).await;
    }
}
