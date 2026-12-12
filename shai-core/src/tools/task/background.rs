// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Subagents that run in the background, and the limit on how many
//! subagents of one session run at the same time.
//!
//! `task` with `background: true` starts the subagent here and returns its
//! id at once. `task_wait` collects results, `task_cancel` stops tasks.
//! Every background task belongs to the turn that started it: when that turn
//! ends or is stopped, and when the session goes away, the tasks still
//! running are cancelled. Nothing outlives its session.

use crate::tools::types::ToolResult;
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

/// Subagents a session runs at the same time unless configured otherwise.
pub const DEFAULT_MAX_RUNNING: usize = 4;

/// Highest accepted value for the limit.
pub const MAX_MAX_RUNNING: usize = 16;

/// How long `task_wait` waits when no timeout is given, in seconds.
pub const DEFAULT_WAIT_SECS: u64 = 600;

/// Longest accepted `task_wait` timeout, in seconds.
pub const MAX_WAIT_SECS: u64 = 3600;

/// Prefix of background task ids (`bg-1`, `bg-2`, ...).
const ID_PREFIX: &str = "bg-";

/// A background task, as listed to the model and the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskInfo {
    pub id: String,
    pub agent: String,
    pub model: String,
}

struct Entry {
    info: TaskInfo,
    cancel: CancellationToken,
    /// Set once the subagent has ended; taken by `task_wait`.
    outcome: Option<ToolResult>,
}

#[derive(Default)]
struct State {
    next: u64,
    tasks: BTreeMap<u64, Entry>,
}

/// The subagents of one session: the running count and the background
/// tasks.
pub struct Subagents {
    max_running: AtomicUsize,
    running: AtomicUsize,
    state: Mutex<State>,
    changed: Notify,
}

impl Default for Subagents {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_RUNNING)
    }
}

impl std::fmt::Debug for Subagents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Subagents")
            .field("max_running", &self.max_running())
            .field("running", &self.running())
            .finish_non_exhaustive()
    }
}

/// A place in the running count, given back when dropped.
pub(crate) struct Slot {
    owner: Weak<Subagents>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            owner.running.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Why a subagent could not be started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtCapacity {
    pub max_running: usize,
}

impl std::fmt::Display for AtCapacity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "subagent limit reached: {} subagents are already running in this session (the limit is {}). \
             Wait for one with task_wait, cancel one with task_cancel, or do this part yourself",
            self.max_running, self.max_running
        )
    }
}

/// What became of one id given to [`Subagents::wait`].
#[derive(Debug, Clone, PartialEq)]
pub enum Waited {
    /// It ended; this is its result, as a blocking `task` call would return.
    Finished(TaskInfo, ToolResult),
    /// Still running when the wait returned.
    Running(TaskInfo),
    /// No such task: never started, already collected, or cancelled.
    Unknown(String),
}

/// What became of one id given to [`Subagents::cancel`].
#[derive(Debug, Clone, PartialEq)]
pub enum Cancelled {
    /// It was running and has been told to stop.
    Stopped(TaskInfo),
    /// It had already ended; its result is still there for `task_wait`.
    AlreadyFinished(TaskInfo),
    Unknown(String),
}

/// How [`Subagents::wait`] ended.
#[derive(Debug, Clone, PartialEq)]
pub enum WaitEnd {
    /// Everything asked for (or, in any-mode, at least one) has ended.
    Done(Vec<Waited>),
    /// The timeout passed first; what had ended is in the list.
    TimedOut(Vec<Waited>),
    /// The wait itself was cancelled. Nothing was collected.
    Cancelled,
}

impl Subagents {
    pub fn new(max_running: usize) -> Self {
        Self {
            max_running: AtomicUsize::new(clamp_max(max_running)),
            running: AtomicUsize::new(0),
            state: Mutex::new(State::default()),
            changed: Notify::new(),
        }
    }

    pub fn max_running(&self) -> usize {
        self.max_running.load(Ordering::SeqCst)
    }

    /// Change the limit (1 to [`MAX_MAX_RUNNING`]). Subagents already
    /// running are not affected.
    pub fn set_max_running(&self, max_running: usize) {
        self.max_running
            .store(clamp_max(max_running), Ordering::SeqCst);
    }

    /// Subagents running now, blocking and background.
    pub fn running(&self) -> usize {
        self.running.load(Ordering::SeqCst)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Take a place in the running count, or refuse when the limit is
    /// reached. Over the limit a spawn is refused, never queued.
    pub(crate) fn try_acquire(self: &Arc<Self>) -> Result<Slot, AtCapacity> {
        let max_running = self.max_running();
        let mut current = self.running.load(Ordering::SeqCst);
        loop {
            if current >= max_running {
                return Err(AtCapacity { max_running });
            }
            match self.running.compare_exchange(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    return Ok(Slot {
                        owner: Arc::downgrade(self),
                    })
                }
                Err(actual) => current = actual,
            }
        }
    }

    /// Start `run` in the background under a new id. `run` gets the
    /// token that cancels it and must end soon after the token fires; that
    /// token is a child of `parent` (the call that started it), so stopping
    /// the call's turn stops the task even if it is registered after the
    /// turn's stop swept the others. Refused (`None`) when `parent` has
    /// been cancelled already. `slot` is held until it ends. `on_start` is
    /// called once the id exists and before the task can run, so that what
    /// it announces comes before anything the task does. `on_end` is called
    /// with the result once it has ended and the result has been stored.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn<F, Fut>(
        self: &Arc<Self>,
        agent: &str,
        model: &str,
        slot: Slot,
        parent: &CancellationToken,
        on_start: impl FnOnce(&TaskInfo),
        run: F,
        on_end: impl FnOnce(&TaskInfo, &ToolResult) + Send + 'static,
    ) -> Option<TaskInfo>
    where
        F: FnOnce(CancellationToken) -> Fut,
        Fut: Future<Output = ToolResult> + Send + 'static,
    {
        let cancel = parent.child_token();
        let (key, info) = {
            let mut state = self.lock();
            // Checked under the lock the stop sweep takes, after the token
            // is linked: either the sweep or the parent's cancel reaches it.
            if parent.is_cancelled() {
                return None;
            }
            state.next += 1;
            let key = state.next;
            let info = TaskInfo {
                id: format!("{ID_PREFIX}{key}"),
                agent: agent.to_string(),
                model: model.to_string(),
            };
            state.tasks.insert(
                key,
                Entry {
                    info: info.clone(),
                    cancel: cancel.clone(),
                    outcome: None,
                },
            );
            (key, info)
        };
        on_start(&info);
        // The task does not keep the session alive: when the session goes,
        // `Drop` below cancels it and its result has nowhere to go.
        let owner = Arc::downgrade(self);
        let future = run(cancel);
        let ended = info.clone();
        tokio::spawn(async move {
            let result = future.await;
            drop(slot);
            // Stored first: a cancel from now on finds it ended and leaves
            // it for `task_wait` instead of dropping it.
            if let Some(owner) = owner.upgrade() {
                owner.finish(key, result.clone());
            }
            on_end(&ended, &result);
        });
        Some(info)
    }

    fn finish(&self, key: u64, result: ToolResult) {
        {
            let mut state = self.lock();
            if let Some(entry) = state.tasks.get_mut(&key) {
                entry.outcome = Some(result);
            }
        }
        self.changed.notify_waiters();
    }

    /// Put a collected result back, uncollected, under its own id (a
    /// `task_wait` result had no room for it).
    pub(crate) fn restore(&self, info: TaskInfo, result: ToolResult) {
        let Some(key) = parse_id(&info.id) else {
            return;
        };
        self.lock().tasks.insert(
            key,
            Entry {
                info,
                cancel: CancellationToken::new(),
                outcome: Some(result),
            },
        );
        self.changed.notify_waiters();
    }

    /// Whether the task `id` has been told to stop; `None` if unknown.
    #[cfg(test)]
    pub(crate) fn stop_requested(&self, id: &str) -> Option<bool> {
        let key = parse_id(id)?;
        self.lock()
            .tasks
            .get(&key)
            .map(|entry| entry.cancel.is_cancelled())
    }

    /// Wait for the tasks named by `ids`: for all of them, or with `any`
    /// for the first one, at most `timeout`. Every task that has ended by
    /// then is collected (removed); the others keep running.
    pub async fn wait(
        &self,
        ids: &[String],
        any: bool,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> WaitEnd {
        let ids = &dedup_ids(ids);
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            // A cancelled wait collects nothing, not even what is ready.
            if cancel.is_cancelled() {
                return WaitEnd::Cancelled;
            }
            // Register before looking, so that a task that ends in between
            // still wakes this wait.
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let (known, ended) = {
                let state = self.lock();
                let mut known = 0;
                let mut ended = 0;
                for id in ids {
                    if let Some(entry) = parse_id(id).and_then(|key| state.tasks.get(&key)) {
                        known += 1;
                        if entry.outcome.is_some() {
                            ended += 1;
                        }
                    }
                }
                (known, ended)
            };
            let done = known == 0 || (any && ended > 0) || (!any && ended == known);
            if done {
                return WaitEnd::Done(self.collect(ids));
            }
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return WaitEnd::Cancelled,
                _ = &mut notified => {}
                _ = tokio::time::sleep_until(deadline) => {
                    return WaitEnd::TimedOut(self.collect(ids));
                }
            }
        }
    }

    /// The state of each id; ended ones are removed.
    fn collect(&self, ids: &[String]) -> Vec<Waited> {
        let mut state = self.lock();
        let mut seen = Vec::new();
        ids.iter()
            .map(|id| {
                let key = parse_id(id).filter(|key| !seen.contains(key));
                let Some(key) = key else {
                    return Waited::Unknown(id.clone());
                };
                seen.push(key);
                match state.tasks.get(&key) {
                    None => Waited::Unknown(id.clone()),
                    Some(entry) if entry.outcome.is_none() => Waited::Running(entry.info.clone()),
                    Some(_) => {
                        let entry = state.tasks.remove(&key).expect("present");
                        Waited::Finished(entry.info, entry.outcome.expect("ended"))
                    }
                }
            })
            .collect()
    }

    /// Stop the running tasks named by `ids`. A stopped task is removed at
    /// once; its subagent ends soon after.
    pub fn cancel(&self, ids: &[String]) -> Vec<Cancelled> {
        let ids = dedup_ids(ids);
        let mut state = self.lock();
        let mut stopped_any = false;
        let outcome = ids
            .iter()
            .map(|id| {
                let Some(key) = parse_id(id) else {
                    return Cancelled::Unknown(id.clone());
                };
                match state.tasks.get(&key) {
                    None => Cancelled::Unknown(id.clone()),
                    Some(entry) if entry.outcome.is_some() => {
                        Cancelled::AlreadyFinished(entry.info.clone())
                    }
                    Some(_) => {
                        let entry = state.tasks.remove(&key).expect("present");
                        entry.cancel.cancel();
                        stopped_any = true;
                        Cancelled::Stopped(entry.info)
                    }
                }
            })
            .collect();
        drop(state);
        // A wait on a removed id must see at once that it is gone.
        if stopped_any {
            self.changed.notify_waiters();
        }
        outcome
    }

    /// Cancel every task still running and forget every result not
    /// collected. Returns the tasks that were still running.
    pub fn cancel_all(&self) -> Vec<TaskInfo> {
        let tasks = std::mem::take(&mut self.lock().tasks);
        let mut stopped = Vec::new();
        for entry in tasks.into_values() {
            entry.cancel.cancel();
            if entry.outcome.is_none() {
                stopped.push(entry.info);
            }
        }
        if !stopped.is_empty() {
            self.changed.notify_waiters();
        }
        stopped
    }

    /// Background tasks not yet collected.
    pub fn pending(&self) -> Vec<TaskInfo> {
        self.lock()
            .tasks
            .values()
            .map(|entry| entry.info.clone())
            .collect()
    }
}

impl Drop for Subagents {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
        for entry in state.tasks.values() {
            entry.cancel.cancel();
        }
    }
}

fn clamp_max(max_running: usize) -> usize {
    max_running.clamp(1, MAX_MAX_RUNNING)
}

/// `ids` without repeats, in their first order: the same task named twice
/// is reported once (ids that do not parse are compared as written).
fn dedup_ids(ids: &[String]) -> Vec<String> {
    let mut seen_keys = std::collections::HashSet::new();
    let mut seen_text = std::collections::HashSet::new();
    ids.iter()
        .filter(|id| match parse_id(id) {
            Some(key) => seen_keys.insert(key),
            None => seen_text.insert(id.as_str()),
        })
        .cloned()
        .collect()
}

/// `bg-<n>` to `n`.
fn parse_id(id: &str) -> Option<u64> {
    id.trim()
        .strip_prefix(ID_PREFIX)
        .and_then(|n| n.parse().ok())
}

/// The `task_wait` timeout for a requested number of seconds.
pub fn wait_timeout(requested: Option<u64>) -> Duration {
    Duration::from_secs(requested.unwrap_or(DEFAULT_WAIT_SECS).min(MAX_WAIT_SECS))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(text: &str) -> ToolResult {
        ToolResult::success(text.to_string())
    }

    #[tokio::test]
    async fn the_limit_refuses_over_capacity_and_frees_on_drop() {
        let subagents = Arc::new(Subagents::new(2));
        let a = subagents.try_acquire().unwrap();
        let _b = subagents.try_acquire().unwrap();
        assert_eq!(
            subagents.try_acquire().err(),
            Some(AtCapacity { max_running: 2 })
        );
        drop(a);
        assert!(subagents.try_acquire().is_ok());
    }

    #[test]
    fn the_limit_is_clamped() {
        assert_eq!(Subagents::new(0).max_running(), 1);
        assert_eq!(Subagents::new(1000).max_running(), MAX_MAX_RUNNING);
        assert_eq!(Subagents::default().max_running(), DEFAULT_MAX_RUNNING);
    }

    #[test]
    fn wait_timeout_defaults_and_caps() {
        assert_eq!(wait_timeout(None), Duration::from_secs(DEFAULT_WAIT_SECS));
        assert_eq!(wait_timeout(Some(5)), Duration::from_secs(5));
        assert_eq!(
            wait_timeout(Some(1_000_000)),
            Duration::from_secs(MAX_WAIT_SECS)
        );
    }

    fn spawn_after(subagents: &Arc<Subagents>, millis: u64, text: &'static str) -> TaskInfo {
        let slot = subagents.try_acquire().unwrap();
        subagents
            .spawn(
                "a",
                "m",
                slot,
                &CancellationToken::new(),
                |_| {},
                move |cancel| async move {
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(millis)) => ok(text),
                        _ = cancel.cancelled() => ToolResult::error("cancelled".to_string()),
                    }
                },
                |_, _| {},
            )
            .unwrap()
    }

    #[tokio::test]
    async fn wait_all_any_and_timeout() {
        let subagents = Arc::new(Subagents::new(4));
        let fast = spawn_after(&subagents, 10, "fast");
        let slow = spawn_after(&subagents, 400, "slow");
        assert_eq!(fast.id, "bg-1");
        let ids = vec![fast.id.clone(), slow.id.clone()];
        let never = CancellationToken::new();

        // Any-mode returns with the fast one and leaves the slow one running.
        let WaitEnd::Done(first) = subagents
            .wait(&ids, true, Duration::from_secs(5), &never)
            .await
        else {
            panic!("any-mode did not finish");
        };
        assert_eq!(first[0], Waited::Finished(fast.clone(), ok("fast")));
        assert_eq!(first[1], Waited::Running(slow.clone()));

        // A short timeout returns the slow one as still running.
        let WaitEnd::TimedOut(late) = subagents
            .wait(&ids, false, Duration::from_millis(20), &never)
            .await
        else {
            panic!("expected a timeout");
        };
        assert_eq!(late[0], Waited::Unknown(fast.id.clone()));
        assert_eq!(late[1], Waited::Running(slow.clone()));

        // Wait-all gets it; the running count is back to zero.
        let WaitEnd::Done(all) = subagents
            .wait(
                std::slice::from_ref(&slow.id),
                false,
                Duration::from_secs(5),
                &never,
            )
            .await
        else {
            panic!("wait-all did not finish");
        };
        assert_eq!(all[0], Waited::Finished(slow, ok("slow")));
        assert_eq!(subagents.running(), 0);
        assert!(subagents.pending().is_empty());
    }

    #[tokio::test]
    async fn cancel_and_cancel_all_stop_running_tasks() {
        let subagents = Arc::new(Subagents::new(4));
        let a = spawn_after(&subagents, 60_000, "a");
        let b = spawn_after(&subagents, 60_000, "b");
        let c = spawn_after(&subagents, 1, "c");
        tokio::time::sleep(Duration::from_millis(50)).await;
        let out = subagents.cancel(&[a.id.clone(), c.id.clone(), "bg-99".into(), "x".into()]);
        assert_eq!(out[0], Cancelled::Stopped(a.clone()));
        assert_eq!(out[1], Cancelled::AlreadyFinished(c.clone()));
        assert_eq!(out[2], Cancelled::Unknown("bg-99".into()));
        assert_eq!(out[3], Cancelled::Unknown("x".into()));
        assert_eq!(subagents.cancel_all(), vec![b]);
        assert!(subagents.pending().is_empty());
        for _ in 0..100 {
            if subagents.running() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(subagents.running(), 0, "cancelled tasks must end");
    }

    #[tokio::test]
    async fn dropping_the_session_cancels_its_tasks() {
        let subagents = Arc::new(Subagents::new(4));
        let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ended.clone();
        let slot = subagents.try_acquire().unwrap();
        subagents.spawn(
            "a",
            "m",
            slot,
            &CancellationToken::new(),
            |_| {},
            |cancel| async move {
                cancel.cancelled().await;
                ToolResult::error("cancelled".to_string())
            },
            move |_, _| flag.store(true, Ordering::SeqCst),
        );
        drop(subagents);
        for _ in 0..100 {
            if ended.load(Ordering::SeqCst) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the task kept running after its session was dropped");
    }

    #[tokio::test]
    async fn a_cancelled_wait_collects_nothing() {
        let subagents = Arc::new(Subagents::new(4));
        let a = spawn_after(&subagents, 60_000, "a");
        let cancel = CancellationToken::new();
        cancel.cancel();
        assert_eq!(
            subagents
                .wait(
                    std::slice::from_ref(&a.id),
                    false,
                    Duration::from_secs(5),
                    &cancel
                )
                .await,
            WaitEnd::Cancelled
        );
        assert_eq!(subagents.pending(), vec![a]);
        subagents.cancel_all();
    }

    #[tokio::test]
    async fn a_cancelled_wait_leaves_a_finished_task_collectable() {
        let subagents = Arc::new(Subagents::new(4));
        let a = spawn_after(&subagents, 1, "a");
        while subagents.running() > 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let cancel = CancellationToken::new();
        cancel.cancel();
        let ids = std::slice::from_ref(&a.id);
        assert_eq!(
            subagents
                .wait(ids, false, Duration::from_secs(5), &cancel)
                .await,
            WaitEnd::Cancelled
        );
        // Still there for the next wait.
        let never = CancellationToken::new();
        assert_eq!(
            subagents
                .wait(ids, false, Duration::from_secs(5), &never)
                .await,
            WaitEnd::Done(vec![Waited::Finished(a, ok("a"))])
        );
    }

    #[tokio::test]
    async fn a_cancel_wakes_a_waiting_wait() {
        let subagents = Arc::new(Subagents::new(4));
        let slot = subagents.try_acquire().unwrap();
        // A task that takes a while to stop once told to.
        let a = subagents
            .spawn(
                "a",
                "m",
                slot,
                &CancellationToken::new(),
                |_| {},
                |cancel| async move {
                    cancel.cancelled().await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    ToolResult::error("cancelled".to_string())
                },
                |_, _| {},
            )
            .unwrap();
        let waiter = {
            let subagents = subagents.clone();
            let id = a.id.clone();
            tokio::spawn(async move {
                subagents
                    .wait(
                        &[id],
                        false,
                        Duration::from_secs(30),
                        &CancellationToken::new(),
                    )
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            subagents.cancel(std::slice::from_ref(&a.id)),
            vec![Cancelled::Stopped(a.clone())]
        );
        let end = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("the wait was not woken by the cancel")
            .unwrap();
        assert_eq!(end, WaitEnd::Done(vec![Waited::Unknown(a.id)]));
        subagents.cancel_all();
    }

    #[tokio::test]
    async fn a_cancel_during_the_end_keeps_the_result() {
        let subagents = Arc::new(Subagents::new(4));
        let slot = subagents.try_acquire().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (sub, log) = (subagents.clone(), seen.clone());
        // The cancel lands while the end callback runs, after the subagent
        // returned: the report must survive it.
        let a = subagents
            .spawn(
                "a",
                "m",
                slot,
                &CancellationToken::new(),
                |_| {},
                |_| async { ok("report") },
                move |info, _| {
                    log.lock()
                        .unwrap()
                        .extend(sub.cancel(std::slice::from_ref(&info.id)));
                },
            )
            .unwrap();
        let never = CancellationToken::new();
        let end = subagents
            .wait(
                std::slice::from_ref(&a.id),
                false,
                Duration::from_secs(5),
                &never,
            )
            .await;
        for _ in 0..200 {
            if !seen.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            *seen.lock().unwrap(),
            vec![Cancelled::AlreadyFinished(a.clone())]
        );
        assert_eq!(end, WaitEnd::Done(vec![Waited::Finished(a, ok("report"))]));
    }

    #[tokio::test]
    async fn repeated_ids_are_reported_once() {
        let subagents = Arc::new(Subagents::new(4));
        let a = spawn_after(&subagents, 1, "a");
        let never = CancellationToken::new();
        let ids = vec![
            a.id.clone(),
            a.id.clone(),
            " bg-1".to_string(),
            "x".into(),
            "x".into(),
        ];
        assert_eq!(
            subagents
                .wait(&ids, false, Duration::from_secs(5), &never)
                .await,
            WaitEnd::Done(vec![
                Waited::Finished(a.clone(), ok("a")),
                Waited::Unknown("x".into())
            ])
        );
        let b = spawn_after(&subagents, 60_000, "b");
        assert_eq!(
            subagents.cancel(&[b.id.clone(), b.id.clone()]),
            vec![Cancelled::Stopped(b)]
        );
    }

    #[tokio::test]
    async fn the_start_is_announced_before_the_task_can_run() {
        let subagents = Arc::new(Subagents::new(4));
        let order = Arc::new(Mutex::new(Vec::new()));
        let (start, run, end) = (order.clone(), order.clone(), order.clone());
        let slot = subagents.try_acquire().unwrap();
        let a = subagents
            .spawn(
                "a",
                "m",
                slot,
                &CancellationToken::new(),
                move |info| start.lock().unwrap().push(format!("start {}", info.id)),
                move |_| {
                    run.lock().unwrap().push("run".to_string());
                    async { ok("a") }
                },
                move |_, _| end.lock().unwrap().push("end".to_string()),
            )
            .unwrap();
        let never = CancellationToken::new();
        subagents
            .wait(
                std::slice::from_ref(&a.id),
                false,
                Duration::from_secs(5),
                &never,
            )
            .await;
        for _ in 0..200 {
            if order.lock().unwrap().len() >= 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(*order.lock().unwrap(), vec!["start bg-1", "run", "end"]);
    }

    #[tokio::test]
    async fn a_task_belongs_to_the_call_that_started_it() {
        let subagents = Arc::new(Subagents::new(4));
        // Started after the call was stopped: refused, slot given back.
        let stopped = CancellationToken::new();
        stopped.cancel();
        let slot = subagents.try_acquire().unwrap();
        let started = subagents.spawn(
            "a",
            "m",
            slot,
            &stopped,
            |_| panic!("announced"),
            |_| async { ok("never") },
            |_, _| {},
        );
        assert!(started.is_none());
        assert_eq!(subagents.running(), 0);
        assert!(subagents.pending().is_empty());

        // Stopping the call later stops the task too.
        let call = CancellationToken::new();
        let slot = subagents.try_acquire().unwrap();
        let a = subagents
            .spawn(
                "a",
                "m",
                slot,
                &call,
                |_| {},
                |cancel| async move {
                    cancel.cancelled().await;
                    ToolResult::error("cancelled".to_string())
                },
                |_, _| {},
            )
            .unwrap();
        call.cancel();
        let never = CancellationToken::new();
        assert_eq!(
            subagents
                .wait(
                    std::slice::from_ref(&a.id),
                    false,
                    Duration::from_secs(5),
                    &never
                )
                .await,
            WaitEnd::Done(vec![Waited::Finished(
                a,
                ToolResult::error("cancelled".to_string())
            )])
        );
    }
}
