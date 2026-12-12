//! Helpers shared by unix tests that check whether spawned processes are gone.

use std::path::Path;
use std::time::{Duration, Instant};

/// State letter from `ps`, which works on Linux and the BSDs/macOS.
fn ps_state(pid: i32) -> Option<char> {
    let out = std::process::Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().chars().next()
}

/// Alive means running or stopped; a zombie awaiting reaping is gone.
/// On Linux the state comes from /proc; elsewhere from `ps`. If neither
/// reports a state, an existing PID is conservatively counted as alive.
pub(crate) fn process_is_alive(pid: i32) -> bool {
    if pid <= 0 || unsafe { libc::kill(pid, 0) } != 0 {
        return false;
    }
    let proc_state = std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            stat.rsplit(')')
                .next()
                .and_then(|rest| rest.trim_start().chars().next())
        });
    proc_state.or_else(|| ps_state(pid)) != Some('Z')
}

/// Waits for the processes of a test to write their PIDs, one file per
/// process in `dir`, and returns them in the order of `files`.
pub(crate) async fn recorded_pids(dir: &Path, files: &[&str]) -> Vec<i32> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let pids: Vec<i32> = files
            .iter()
            .filter_map(|f| std::fs::read_to_string(dir.join(f)).ok())
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if pids.len() == files.len() {
            return pids;
        }
        assert!(Instant::now() < deadline, "processes never started");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Waits for every one of `pids` to be gone (see [`process_is_alive`]).
pub(crate) async fn assert_all_dead(pids: &[i32]) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let alive: Vec<i32> = pids
            .iter()
            .copied()
            .filter(|p| process_is_alive(*p))
            .collect();
        if alive.is_empty() {
            return;
        }
        assert!(Instant::now() < deadline, "processes survived: {alive:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Kills the PIDs a test recorded when the test ends, including when it
/// panics, so a failing assertion never leaks a test process. Only the exact
/// recorded PIDs (and, when one of them leads a group, that group) are
/// signalled.
pub(crate) struct KillRecorded(pub(crate) Vec<i32>);

impl Drop for KillRecorded {
    fn drop(&mut self) {
        for &p in &self.0 {
            // `p > 1`: never signal PID 1 or the `kill(-1)` broadcast to every process.
            if p > 1 {
                unsafe {
                    libc::kill(-p, libc::SIGKILL);
                    libc::kill(p, libc::SIGKILL);
                }
            }
        }
    }
}
