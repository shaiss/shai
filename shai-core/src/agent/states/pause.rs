use crate::agent::{AgentCore, AgentError, InternalAgentEvent};
use tracing::error;

impl AgentCore {
    pub async fn state_pause_handle_event(
        &mut self,
        event: InternalAgentEvent,
    ) -> Result<(), AgentError> {
        match event {
            InternalAgentEvent::CancelTask
            | InternalAgentEvent::AdvisorCompleted { .. }
            | InternalAgentEvent::CompactionCompleted { .. } => {
                // Silently ignore. An advisor result can arrive after the
                // agent stopped waiting for it; it is dropped.
                Ok(())
            }
            InternalAgentEvent::VerificationCompleted { edited_files, .. } => {
                // A verification result can arrive late too: its files
                // are due again.
                self.drop_verification_result(edited_files).await;
                Ok(())
            }
            _ => {
                // Paused state: All other events are illegal until user send something
                // ignore all events but log error
                error!(
                    "event {:?} unexpected in state {:?}",
                    event,
                    self.state.to_public()
                );
                Ok(())
            }
        }
    }
}
