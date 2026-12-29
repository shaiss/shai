pub mod advisor;
pub mod agent;
pub mod anonymous_fallback;
pub mod config;
pub mod hooks;
pub mod lenient;
pub mod model_switch;
pub mod prewalk;
pub mod roles;
pub mod secrets;
pub(crate) mod section;
pub mod tui;
mod user_env;

/// Serializes unit tests that mutate process-wide `XDG_CONFIG_HOME` / `HOME`.
/// Integration tests (`tests/*.rs`) are a separate process and do not share it.
#[cfg(test)]
pub(crate) mod test_env {
    use std::path::Path;
    use std::sync::Mutex;

    pub static XDG_CONFIG_HOME_LOCK: Mutex<()> = Mutex::new(());

    /// Serializes tests that read or mutate process-wide `HOME` (prompt/skill
    /// discovery under `~/.config/shai/...`).
    pub static HOME_LOCK: Mutex<()> = Mutex::new(());

    /// Serializes tests that read or write `set_env_vars` / APPLIED_ENV_VARS.
    pub static ENV_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// Restores the previous `XDG_CONFIG_HOME` when dropped, including when
    /// a test panics. Keep this guard inside the lock scope so restoration
    /// finishes before another test can acquire the lock.
    pub struct XdgConfigHomeGuard {
        previous: Option<String>,
    }

    impl XdgConfigHomeGuard {
        pub fn set(home: impl AsRef<Path>) -> Self {
            let previous = std::env::var("XDG_CONFIG_HOME").ok();
            std::env::set_var("XDG_CONFIG_HOME", home.as_ref());
            Self { previous }
        }
    }

    impl Drop for XdgConfigHomeGuard {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
                None => std::env::remove_var("XDG_CONFIG_HOME"),
            }
        }
    }

    /// Clears `SHAI_ANONYMOUS_FALLBACK` and restores the previous value when
    /// dropped, including when a test panics. Hold it under `ENV_TEST_LOCK`.
    pub struct AnonymousFallbackEnvGuard {
        previous: Option<std::ffi::OsString>,
    }

    impl AnonymousFallbackEnvGuard {
        pub fn cleared() -> Self {
            let previous = std::env::var_os("SHAI_ANONYMOUS_FALLBACK");
            std::env::remove_var("SHAI_ANONYMOUS_FALLBACK");
            Self { previous }
        }
    }

    impl Drop for AnonymousFallbackEnvGuard {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("SHAI_ANONYMOUS_FALLBACK", value),
                None => std::env::remove_var("SHAI_ANONYMOUS_FALLBACK"),
            }
        }
    }

    /// Clears the standard provider key variables and the user-environment
    /// snapshot, optionally setting some of them, and restores the previous
    /// process values and a fresh snapshot when dropped, including when a
    /// test panics. Hold it under `ENV_TEST_LOCK`.
    pub struct UserEnvGuard {
        previous: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl UserEnvGuard {
        pub fn enter(vars: &[(&'static str, Option<&str>)]) -> Self {
            super::user_env::reset_user_env_snapshot();
            let previous = super::user_env::SNAPSHOTTED_KEYS
                .iter()
                .copied()
                .map(|key| (key, std::env::var_os(key)))
                .collect();
            for key in super::user_env::SNAPSHOTTED_KEYS {
                std::env::remove_var(key);
            }
            for (key, value) in vars {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
            Self { previous }
        }
    }

    impl Drop for UserEnvGuard {
        fn drop(&mut self) {
            for (key, value) in self.previous.drain(..) {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
            super::user_env::reset_user_env_snapshot();
        }
    }

    /// Restores the previous `HOME` when dropped, including when a test panics.
    pub struct HomeGuard {
        previous: Option<std::ffi::OsString>,
    }

    impl HomeGuard {
        pub fn set(home: impl AsRef<Path>) -> Self {
            let previous = std::env::var_os("HOME");
            std::env::set_var("HOME", home.as_ref());
            Self { previous }
        }
    }

    impl Drop for HomeGuard {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("HOME", value),
                None => std::env::remove_var("HOME"),
            }
        }
    }
}
