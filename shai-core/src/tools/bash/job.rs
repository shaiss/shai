// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Windows Job Object guard for bash-tool process trees.
//!
//! Parallel to the Unix [`super::bash::ProcessGroupGuard`]: assigns the
//! spawned shell to a job with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, so
//! timeout / cancel / dropped futures terminate the entire descendant tree
//! (not just the direct child) and release pipe handles promptly.

#![cfg(windows)]

use std::mem::MaybeUninit;
use std::ptr;
use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HANDLE};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_BASIC_LIMIT_INFORMATION,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::IO_COUNTERS;

fn zeroed_extended_limit(limit_flags: u32) -> JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        BasicLimitInformation: JOBOBJECT_BASIC_LIMIT_INFORMATION {
            PerProcessUserTimeLimit: 0,
            PerJobUserTimeLimit: 0,
            LimitFlags: limit_flags,
            MinimumWorkingSetSize: 0,
            MaximumWorkingSetSize: 0,
            ActiveProcessLimit: 0,
            Affinity: 0,
            PriorityClass: 0,
            SchedulingClass: 0,
        },
        IoInfo: unsafe { MaybeUninit::<IO_COUNTERS>::zeroed().assume_init() },
        ProcessMemoryLimit: 0,
        JobMemoryLimit: 0,
        PeakProcessMemoryUsed: 0,
        PeakJobMemoryUsed: 0,
    }
}

fn set_kill_on_close(job: HANDLE, enabled: bool) -> bool {
    let flags = if enabled {
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    } else {
        0
    };
    let info = zeroed_extended_limit(flags);
    let ok: BOOL = unsafe {
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of_val(&info) as u32,
        )
    };
    ok != 0
}

/// RAII Job Object: while armed, dropping closes the handle and Windows
/// kills every process still assigned to the job.
pub(crate) struct WindowsJobGuard {
    /// `Some` while armed (KILL_ON_JOB_CLOSE set). `None` after disarm or
    /// when create/assign failed.
    handle: Option<HANDLE>,
}

impl WindowsJobGuard {
    /// Create an anonymous job, enable kill-on-close, and assign `child`.
    ///
    /// On any failure (including an already-exited child), returns a disarmed
    /// guard; the caller should fall back to `child.kill()`.
    pub(crate) fn attach(child: &tokio::process::Child) -> Self {
        let Some(raw) = child.raw_handle() else {
            return Self { handle: None };
        };

        let job: HANDLE = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if job.is_null() {
            return Self { handle: None };
        }

        if !set_kill_on_close(job, true) {
            unsafe {
                CloseHandle(job);
            }
            return Self { handle: None };
        }

        let process = raw as HANDLE;
        let assigned: BOOL = unsafe { AssignProcessToJobObject(job, process) };
        if assigned == 0 {
            // Child may have already exited, or the process is already in a
            // job that forbids nesting. Do not panic — fall back to kill().
            unsafe {
                CloseHandle(job);
            }
            return Self { handle: None };
        }

        Self { handle: Some(job) }
    }

    /// Immediately terminate every process in the job (timeout / cancel).
    pub(crate) fn terminate(&self) {
        if let Some(job) = self.handle {
            unsafe {
                let _ = TerminateJobObject(job, 1);
            }
        }
    }

    /// Normal exit: clear kill-on-close then close the handle so intentionally
    /// backgrounded descendants are left alone (mirrors Unix `disarm`).
    pub(crate) fn disarm(&mut self) {
        let Some(job) = self.handle.take() else {
            return;
        };
        if set_kill_on_close(job, false) {
            unsafe {
                CloseHandle(job);
            }
        }
        // If clearing the flag failed, do not CloseHandle while
        // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE is still set — that would kill
        // backgrounded children. Leak the handle for the process lifetime
        // instead (SetInformationJobObject virtually always succeeds).
    }
}

// SAFETY: `HANDLE` is `*mut c_void` in windows-sys 0.59 (`!Send` / `!Sync`), but
// a Job Object handle is an opaque kernel object. `TerminateJobObject`,
// `SetInformationJobObject`, and `CloseHandle` are safe to call from any
// thread; this guard owns the only handle we close/terminate.
unsafe impl Send for WindowsJobGuard {}
unsafe impl Sync for WindowsJobGuard {}

impl Drop for WindowsJobGuard {
    fn drop(&mut self) {
        let Some(job) = self.handle.take() else {
            return;
        };
        // Still armed: CloseHandle triggers JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        // and synchronously ends the whole process tree.
        unsafe {
            CloseHandle(job);
        }
    }
}
