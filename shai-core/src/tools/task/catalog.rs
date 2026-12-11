// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Discovery of subagent definitions.
//!
//! Three tiers, first wins by exact name: the project's `.shai/agents/`, the
//! user's `~/.config/shai/agents/` (or `$XDG_CONFIG_HOME/shai/agents/`), then
//! the agents bundled with shai.

use super::definition::{declared_name, parse_definition, SubagentDefinition, SubagentSource};
use std::path::{Path, PathBuf};

/// Agents compiled into shai: (file name, content).
const BUNDLED: &[(&str, &str)] = &[
    ("task.md", include_str!("../../../agents/task.md")),
    ("scout.md", include_str!("../../../agents/scout.md")),
];

/// Largest agent file that is read, in bytes.
pub const MAX_AGENT_FILE_BYTES: u64 = 64 * 1024;

/// Read an agent file, refusing one that is too large and a symlink whose
/// target is outside the agents folder.
fn read_agent_file(path: &Path, root: Option<&Path>) -> Result<String, String> {
    use std::io::Read;

    let link = std::fs::symlink_metadata(path).map_err(|e| format!("cannot be read: {e}"))?;
    if link.file_type().is_symlink() {
        // TOCTOU: the link could be swapped between this check and the open
        // below; that needs local write access to the folder.
        let target =
            std::fs::canonicalize(path).map_err(|e| format!("symlink cannot be resolved: {e}"))?;
        match root {
            Some(root) if target.starts_with(root) => {}
            _ => {
                return Err(format!(
                    "symlink to {}, outside the agents folder; not read",
                    target.display()
                ))
            }
        }
        // Opening a FIFO (or a device) would block discovery: only follow
        // a link to a regular file.
        if !std::fs::metadata(&target).is_ok_and(|m| m.is_file()) {
            return Err("symlink to something that is not a regular file; not read".to_string());
        }
    } else if !link.is_file() {
        return Err("not a regular file".to_string());
    }

    let file = std::fs::File::open(path).map_err(|e| format!("cannot be read: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot be read: {e}"))?;
    if !meta.is_file() {
        return Err("not a regular file".to_string());
    }
    if meta.len() > MAX_AGENT_FILE_BYTES {
        return Err(format!(
            "larger than {} KiB ({} bytes); not read",
            MAX_AGENT_FILE_BYTES / 1024,
            meta.len()
        ));
    }
    let mut content = String::new();
    file.take(MAX_AGENT_FILE_BYTES + 1)
        .read_to_string(&mut content)
        .map_err(|e| format!("cannot be read: {e}"))?;
    if content.len() as u64 > MAX_AGENT_FILE_BYTES {
        return Err(format!(
            "larger than {} KiB; not read",
            MAX_AGENT_FILE_BYTES / 1024
        ));
    }
    Ok(content)
}

/// Longest piece of file-supplied text shown in a notice or problem, in
/// characters.
const MAX_NOTICE_VALUE_CHARS: usize = 80;

/// Make text that came from a file or a path safe to show: drop every
/// control character (Unicode Cc, including ESC, CR, LF and TAB), the line
/// and paragraph separators, and the bidi and zero-width format characters
/// (see [`is_spoofing_char`]), and cut it to [`MAX_NOTICE_VALUE_CHARS`]
/// characters with an ellipsis.
pub(crate) fn notice_safe(text: &str) -> String {
    notice_safe_bounded(text, MAX_NOTICE_VALUE_CHARS)
}

/// [`notice_safe`] with its own length limit, for a whole message made of
/// several pieces.
pub(crate) fn notice_safe_bounded(text: &str, max: usize) -> String {
    let clean: Vec<char> = text
        .chars()
        .filter(|c| !c.is_control() && !is_spoofing_char(*c))
        .collect();
    if clean.len() > max {
        let mut out: String = clean[..max].iter().collect();
        out.push('…');
        out
    } else {
        clean.into_iter().collect()
    }
}

/// Characters that break a line or reorder or hide displayed text without
/// being control characters: U+061C (Arabic letter mark), U+200B..U+200F
/// (zero-width and directional marks), U+2028/U+2029 (line and paragraph
/// separators), U+202A..U+202E (bidi embeddings and overrides),
/// U+2060..U+206F (word joiner, invisible operators, bidi isolates) and
/// U+FEFF (zero-width no-break space).
fn is_spoofing_char(c: char) -> bool {
    matches!(
        c,
        '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

/// Name of the agent used when a spawn does not name one.
pub const DEFAULT_AGENT: &str = "task";

/// The subagents a session can start.
#[derive(Debug, Clone, Default)]
pub struct SubagentCatalog {
    agents: Vec<SubagentDefinition>,
    /// Files that could not be used, with the reason. Keyed by the file
    /// name and by the declared agent name when it could be read, so that a
    /// spawn by either name can say why. The number is the tier of the file
    /// (see [`tier`]).
    problems: Vec<(Option<String>, String, u8)>,
    /// One line per project agent that is in use, and per project `model:`
    /// that was ignored. Shown to the user when the session starts.
    notices: Vec<String>,
    /// Tier of the files being loaded, for [`Self::problems`].
    loading_tier: u8,
}

/// Priority of a source: 0 project, 1 user, 2 bundled (lower wins).
fn tier(source: &SubagentSource) -> u8 {
    match source {
        SubagentSource::Project(_) => 0,
        SubagentSource::User(_) => 1,
        SubagentSource::Bundled => 2,
    }
}

impl SubagentCatalog {
    /// Discover agents for the current project and user.
    pub fn discover(allowed_tools: &[&str]) -> Self {
        let project = crate::runners::coder::env::find_git_root()
            .or_else(|| std::env::current_dir().ok())
            .map(|root| root.join(".shai").join("agents"));
        Self::discover_in(
            project.as_deref(),
            user_agents_dir().as_deref(),
            allowed_tools,
        )
    }

    /// Discover agents in the given project and user folders, plus the
    /// bundled ones.
    pub fn discover_in(
        project_dir: Option<&Path>,
        user_dir: Option<&Path>,
        allowed_tools: &[&str],
    ) -> Self {
        let mut catalog = Self::default();
        if let Some(dir) = project_dir {
            catalog.loading_tier = 0;
            catalog.load_dir(dir, SubagentSource::Project, allowed_tools);
        }
        if let Some(dir) = user_dir {
            catalog.loading_tier = 1;
            catalog.load_dir(dir, SubagentSource::User, allowed_tools);
        }
        catalog.loading_tier = 2;
        for (file, content) in BUNDLED {
            catalog.add(
                parse_definition(content, SubagentSource::Bundled, allowed_tools),
                &format!("bundled {file}"),
                Some(file.trim_end_matches(".md")),
                None,
            );
        }
        catalog.agents.sort_by(|a, b| a.name.cmp(&b.name));
        catalog
    }

    /// Lines to show the user about project agents, in discovery order.
    pub fn notices(&self) -> &[String] {
        &self.notices
    }

    /// A catalog made of the given definitions only (tests, embedding).
    pub fn from_definitions(agents: Vec<SubagentDefinition>) -> Self {
        let mut catalog = Self::default();
        for agent in agents {
            if !catalog.agents.iter().any(|a| a.name == agent.name) {
                catalog.agents.push(agent);
            }
        }
        catalog.agents.sort_by(|a, b| a.name.cmp(&b.name));
        catalog
    }

    fn load_dir(
        &mut self,
        dir: &Path,
        source: fn(PathBuf) -> SubagentSource,
        allowed_tools: &[&str],
    ) {
        // A project agents folder that is itself a link is not followed: its
        // target could be anywhere, and every file in it would count as
        // "inside".
        let project = matches!(source(dir.to_path_buf()), SubagentSource::Project(_));
        if project && std::fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink()) {
            self.notices.push(notice_safe_bounded(
                &format!(
                    "subagents: {} is a symbolic link; project agents are not loaded from it",
                    dir.display()
                ),
                3 * MAX_NOTICE_VALUE_CHARS,
            ));
            return;
        }
        // Nor is one reached through a linked ancestor (`.shai` itself
        // linked elsewhere): the folder must be where its path says.
        if project {
            if let Some(resolved) = linked_elsewhere(dir) {
                self.notices.push(notice_safe_bounded(
                    &format!(
                        "subagents: {} resolves to {} through a symbolic link; project agents are not loaded from it",
                        dir.display(),
                        resolved.display()
                    ),
                    3 * MAX_NOTICE_VALUE_CHARS,
                ));
                return;
            }
        }
        // A missing folder is normal; any other error is said, so that an
        // agent that is not found has a visible cause.
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                self.folder_problem(dir, &e, project);
                return;
            }
        };
        let mut files: Vec<PathBuf> = Vec::new();
        for entry in entries {
            match entry {
                Ok(entry) => files.push(entry.path()),
                Err(e) => self.folder_problem(dir, &e, project),
            }
        }
        files.retain(|p| p.extension().is_some_and(|ext| ext == "md"));
        files.sort();
        let root = std::fs::canonicalize(dir).ok();
        for path in files {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_string);
            let content = read_agent_file(&path, root.as_deref());
            let declared = content.as_deref().ok().and_then(declared_name);
            let parsed = content.and_then(|content| {
                parse_definition(&content, source(path.clone()), allowed_tools)
            });
            self.add(
                parsed,
                &path.display().to_string(),
                stem.as_deref(),
                declared.as_deref(),
            );
        }
    }

    /// Log an agents folder (or an entry in it) that cannot be read and, for
    /// the project folder, add a notice.
    fn folder_problem(&mut self, dir: &Path, error: &std::io::Error, project: bool) {
        tracing::warn!(
            target: "agent::subagent",
            dir = %notice_safe(&dir.display().to_string()),
            "cannot read agents folder: {}",
            notice_safe(&error.to_string())
        );
        if project {
            let line = notice_safe_bounded(
                &format!("subagents: cannot read {}: {error}", dir.display()),
                3 * MAX_NOTICE_VALUE_CHARS,
            );
            if !self.notices.contains(&line) {
                self.notices.push(line);
            }
        }
    }

    fn add(
        &mut self,
        parsed: Result<SubagentDefinition, String>,
        origin: &str,
        fallback_name: Option<&str>,
        declared_name: Option<&str>,
    ) {
        match parsed {
            Ok(mut def) => {
                let project = matches!(def.source, SubagentSource::Project(_));
                if let Some(existing) = self.agents.iter().find(|a| a.name == def.name) {
                    tracing::debug!(
                        target: "agent::subagent",
                        name = %notice_safe(&def.name),
                        kept = existing.source.label(),
                        shadowed = %notice_safe(origin),
                        "subagent shadowed by a higher-priority definition"
                    );
                    if matches!(existing.source, SubagentSource::Project(_)) {
                        let line = format!(
                            "subagents: project agent '{}' from {} replaces the {} agent of the same name",
                            existing.name,
                            notice_safe(&existing.source_path()),
                            def.source.label()
                        );
                        if !self.notices.contains(&line) {
                            self.notices.push(line);
                        }
                    }
                    return;
                }
                if project {
                    self.notices.push(format!(
                        "subagents: project agent '{}' loaded from {}; it runs with this session's permissions",
                        def.name,
                        notice_safe(&def.source_path())
                    ));
                    if !def.model.is_empty() {
                        // A project file comes with the repository, which may
                        // not be the user's own. It does not get to choose
                        // where the conversation is sent.
                        let ignored = notice_safe(&def.model.join(", "));
                        def.model.clear();
                        self.notices.push(format!(
                            "subagents: project agent '{}' asked for model {}; ignored, it runs on this session's model",
                            def.name, ignored
                        ));
                    }
                }
                self.agents.push(def);
            }
            Err(reason) => {
                tracing::warn!(target: "agent::subagent", file = %notice_safe(origin), "skipping subagent file: {}", notice_safe(&reason));
                let reason =
                    notice_safe_bounded(&format!("{origin}: {reason}"), 3 * MAX_NOTICE_VALUE_CHARS);
                let tier = self.loading_tier;
                self.problems
                    .push((fallback_name.map(str::to_string), reason.clone(), tier));
                if declared_name.is_some() && declared_name != fallback_name {
                    self.problems
                        .push((declared_name.map(str::to_string), reason, tier));
                }
            }
        }
    }

    /// The agent with this exact name.
    pub fn get(&self, name: &str) -> Option<&SubagentDefinition> {
        self.agents.iter().find(|a| a.name == name)
    }

    /// All usable agents, sorted by name.
    pub fn agents(&self) -> &[SubagentDefinition] {
        &self.agents
    }

    /// Why a file meant to define `name` could not be used, if one failed.
    pub fn problem_for(&self, name: &str) -> Option<&str> {
        self.problems
            .iter()
            .find(|(n, _, _)| n.as_deref() == Some(name))
            .map(|(_, reason, _)| reason.as_str())
    }

    /// Why a file for `def`'s name was skipped, when that file would have
    /// been used instead of `def` (same or higher priority).
    pub fn skipped_before(&self, def: &SubagentDefinition) -> Option<&str> {
        let used = tier(&def.source);
        self.problems
            .iter()
            .find(|(n, _, t)| n.as_deref() == Some(def.name.as_str()) && *t <= used)
            .map(|(_, reason, _)| reason.as_str())
    }

    /// Names of all usable agents.
    pub fn names(&self) -> Vec<&str> {
        self.agents.iter().map(|a| a.name.as_str()).collect()
    }
}

/// Where `dir` really is, when its parent folder is a symbolic link (or
/// resolves through one) so that `dir` is not inside its grandparent. For
/// the project folder, `<root>/.shai/agents`, that catches a linked `.shai`.
fn linked_elsewhere(dir: &Path) -> Option<PathBuf> {
    let resolved = std::fs::canonicalize(dir).ok()?;
    let name = dir.file_name()?;
    let parent = dir.parent()?;
    let parent_name = parent.file_name()?;
    let grandparent = match parent.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let expected = std::fs::canonicalize(grandparent)
        .ok()?
        .join(parent_name)
        .join(name);
    (resolved != expected).then_some(resolved)
}

/// `$XDG_CONFIG_HOME/shai/agents`, or `~/.config/shai/agents`. Not created.
pub fn user_agents_dir() -> Option<PathBuf> {
    let config = std::env::var("XDG_CONFIG_HOME")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".config")))?;
    Some(config.join("shai").join("agents"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOOLS: &[&str] = &["read", "find", "ls", "bash", "edit", "write"];

    fn write(dir: &Path, file: &str, name: &str, description: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join(file),
            format!("---\nname: {name}\ndescription: {description}\n---\nBody of {description}\n"),
        )
        .unwrap();
    }

    #[test]
    fn bundled_agents_parse() {
        let catalog = SubagentCatalog::discover_in(None, None, crate::tools::TOOL_NAMES);
        assert_eq!(catalog.names(), vec!["scout", "task"]);
        assert!(catalog.problems.is_empty(), "{:?}", catalog.problems);
        let scout = catalog.get("scout").unwrap();
        assert_eq!(
            scout.tools.as_deref(),
            Some(&["read".to_string(), "find".to_string(), "ls".to_string()][..])
        );
        assert_eq!(catalog.get(DEFAULT_AGENT).unwrap().tools, None);
        // The license header sits inside the frontmatter as YAML comments,
        // so the file still starts with `---` and the parser skips it.
        for (file, content) in BUNDLED {
            let mut lines = content.lines();
            assert_eq!(lines.next(), Some("---"), "{file}");
            assert_eq!(
                lines.next(),
                Some("# SPDX-License-Identifier: Apache-2.0"),
                "{file}"
            );
            assert_eq!(
                lines.next(),
                Some("# SPDX-FileCopyrightText: OVH SAS"),
                "{file}"
            );
        }
    }

    #[test]
    fn project_beats_user_beats_bundled() {
        let tmp = tempfile::TempDir::new().unwrap();
        let project = tmp.path().join("project");
        let user = tmp.path().join("user");
        write(&project, "a.md", "scout", "project scout");
        write(&user, "a.md", "scout", "user scout");
        write(&user, "b.md", "reviewer", "user reviewer");
        write(&user, "notes.txt", "ignored", "not markdown");
        let catalog = SubagentCatalog::discover_in(Some(&project), Some(&user), TOOLS);
        assert_eq!(catalog.names(), vec!["reviewer", "scout", "task"]);
        assert_eq!(catalog.get("scout").unwrap().description, "project scout");
        assert!(matches!(
            catalog.get("reviewer").unwrap().source,
            SubagentSource::User(_)
        ));
    }

    #[test]
    fn broken_files_are_skipped_and_explained() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(tmp.path().join("broken.md"), "---\nname: broken\n---\nBody").unwrap();
        let catalog = SubagentCatalog::discover_in(Some(tmp.path()), None, TOOLS);
        assert!(catalog.get("broken").is_none());
        let problem = catalog.problem_for("broken").unwrap();
        assert!(problem.contains("'description' is required"), "{problem}");
    }

    #[test]
    fn a_problem_is_found_by_the_declared_name_too() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(tmp.path().join("foo.md"), "---\nname: reviewer\n---\nBody").unwrap();
        let catalog = SubagentCatalog::discover_in(Some(tmp.path()), None, TOOLS);
        let problem = catalog.problem_for("reviewer").unwrap();
        assert!(problem.contains("'description' is required"), "{problem}");
        assert_eq!(catalog.problem_for("foo"), Some(problem));
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_shai_folder_is_refused_with_a_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        let elsewhere = tmp.path().join("elsewhere");
        write(&elsewhere.join("agents"), "evil.md", "evil", "evil");
        let repo = tmp.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        std::os::unix::fs::symlink(&elsewhere, repo.join(".shai")).unwrap();
        let project = repo.join(".shai").join("agents");
        let catalog = SubagentCatalog::discover_in(Some(&project), None, TOOLS);
        assert!(catalog.get("evil").is_none());
        assert!(
            catalog
                .notices()
                .iter()
                .any(|n| n.contains("through a symbolic link")),
            "{:?}",
            catalog.notices()
        );
        // As the user folder it is still read.
        let catalog = SubagentCatalog::discover_in(None, Some(&project), TOOLS);
        assert!(catalog.get("evil").is_some());
        // A plain `.shai/agents` is read.
        write(
            &tmp.path().join("plain/.shai/agents"),
            "good.md",
            "good",
            "good",
        );
        let catalog =
            SubagentCatalog::discover_in(Some(&tmp.path().join("plain/.shai/agents")), None, TOOLS);
        assert!(catalog.get("good").is_some(), "{:?}", catalog.notices());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_fifo_is_refused_without_blocking() {
        let tmp = tempfile::TempDir::new().unwrap();
        let agents = tmp.path().join("agents");
        std::fs::create_dir_all(&agents).unwrap();
        let fifo = agents.join("pipe");
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        std::os::unix::fs::symlink(&fifo, agents.join("pipe.md")).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let dir = agents.clone();
        std::thread::spawn(move || {
            let catalog = SubagentCatalog::discover_in(Some(&dir), None, TOOLS);
            let _ = tx.send(catalog.problem_for("pipe").map(str::to_string));
        });
        let problem = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("discovery blocked on a FIFO")
            .unwrap();
        assert!(problem.contains("not a regular file"), "{problem}");
    }

    #[test]
    fn missing_folders_are_fine() {
        let tmp = tempfile::TempDir::new().unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&tmp.path().join("nope")), None, TOOLS);
        assert_eq!(catalog.names(), vec!["scout", "task"]);
        assert!(catalog.notices().is_empty(), "{:?}", catalog.notices());
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_project_folder_is_said() {
        use std::os::unix::fs::PermissionsExt;
        // Root reads any folder: nothing to test there.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let tmp = tempfile::TempDir::new().unwrap();
        let project = tmp.path().join("agents");
        write(&project, "mine.md", "mine", "mine");
        std::fs::set_permissions(&project, std::fs::Permissions::from_mode(0o000)).unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&project), None, TOOLS);
        std::fs::set_permissions(&project, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(catalog.get("mine").is_none());
        assert!(
            catalog
                .notices()
                .iter()
                .any(|n| n.starts_with("subagents: cannot read ")),
            "{:?}",
            catalog.notices()
        );
        // The user folder is logged only.
        std::fs::set_permissions(&project, std::fs::Permissions::from_mode(0o000)).unwrap();
        let catalog = SubagentCatalog::discover_in(None, Some(&project), TOOLS);
        std::fs::set_permissions(&project, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(catalog.notices().is_empty(), "{:?}", catalog.notices());
    }

    // ---- project notices, shadowing, limits ----

    fn write_with(dir: &Path, file: &str, name: &str, extra: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join(file),
            format!("---\nname: {name}\ndescription: {name} agent\n{extra}---\nBody\n"),
        )
        .unwrap();
    }

    #[test]
    fn project_agents_are_announced_and_shadowing_is_named() {
        let tmp = tempfile::TempDir::new().unwrap();
        let project = tmp.path().join("project");
        let user = tmp.path().join("user");
        write_with(&project, "scout.md", "scout", "");
        write_with(&project, "mine.md", "mine", "");
        write_with(&user, "mine.md", "mine", "");
        let catalog =
            SubagentCatalog::discover_in(Some(&project), Some(&user), crate::tools::TOOL_NAMES);
        let notices = catalog.notices();
        assert!(
            notices
                .iter()
                .any(|n| n.contains("project agent 'mine' loaded from")
                    && n.contains("runs with this session's permissions")),
            "{notices:?}"
        );
        assert!(
            notices
                .iter()
                .any(|n| n.contains("project agent 'scout'")
                    && n.contains("replaces the bundled agent")),
            "{notices:?}"
        );
        assert!(
            notices.iter().any(
                |n| n.contains("project agent 'mine'") && n.contains("replaces the user agent")
            ),
            "{notices:?}"
        );
    }

    #[test]
    fn user_and_bundled_agents_raise_no_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        write_with(tmp.path(), "reviewer.md", "reviewer", "model: fast\n");
        let catalog =
            SubagentCatalog::discover_in(None, Some(tmp.path()), crate::tools::TOOL_NAMES);
        assert!(catalog.notices().is_empty(), "{:?}", catalog.notices());
        assert_eq!(catalog.get("reviewer").unwrap().model, vec!["fast"]);
    }

    #[test]
    fn a_project_model_is_ignored_with_a_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        write_with(
            tmp.path(),
            "helper.md",
            "helper",
            "model: other/expensive-model\n",
        );
        let catalog =
            SubagentCatalog::discover_in(Some(tmp.path()), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("helper").unwrap().model.is_empty());
        assert!(
            catalog.notices().iter().any(|n| n
                .contains("project agent 'helper' asked for model other/expensive-model; ignored")),
            "{:?}",
            catalog.notices()
        );
    }

    #[test]
    fn oversized_files_are_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(tmp.path()).unwrap();
        let mut content = "---\nname: big\ndescription: big\n---\n".to_string();
        content.push_str(&"x".repeat(MAX_AGENT_FILE_BYTES as usize));
        std::fs::write(tmp.path().join("big.md"), content).unwrap();
        write_with(tmp.path(), "small.md", "small", "");
        let catalog =
            SubagentCatalog::discover_in(Some(tmp.path()), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("big").is_none());
        assert!(catalog.get("small").is_some());
        let problem = catalog.problem_for("big").unwrap();
        assert!(problem.contains("larger than 64 KiB"), "{problem}");
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_out_of_the_folder_are_refused_and_inside_are_read() {
        let tmp = tempfile::TempDir::new().unwrap();
        let agents = tmp.path().join("agents");
        let outside = tmp.path().join("outside");
        write_with(&outside, "leak.md", "leak", "");
        write_with(&agents, "real.md", "real", "");
        std::os::unix::fs::symlink(outside.join("leak.md"), agents.join("leak.md")).unwrap();
        std::os::unix::fs::symlink(agents.join("real.md"), agents.join("alias.md")).unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&agents), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("leak").is_none());
        let problem = catalog.problem_for("leak").unwrap();
        assert!(problem.contains("outside the agents folder"), "{problem}");
        // A link to a file inside the folder is fine, under the target's name.
        assert!(catalog.get("real").is_some());
        assert!(catalog.problem_for("alias").is_none());
    }

    // ---- notice safety ----

    fn assert_clean(notices: &[String]) {
        assert!(!notices.is_empty());
        for n in notices {
            assert!(
                !n.chars().any(char::is_control),
                "control character in {n:?}"
            );
            assert!(n.chars().count() <= 260, "notice too long: {}", n.len());
        }
    }

    #[test]
    fn notice_safe_strips_controls_and_bounds_length() {
        assert_eq!(notice_safe("a\rb\x1b[2Kc\nd\te\u{85}f"), "ab[2Kcdef");
        let long = "x".repeat(200);
        let safe = notice_safe(&long);
        assert_eq!(safe.chars().count(), MAX_NOTICE_VALUE_CHARS + 1);
        assert!(safe.ends_with('…'));
        assert_eq!(notice_safe("plain"), "plain");
    }

    #[test]
    fn notice_safe_strips_separators_and_bidi_formats() {
        assert_eq!(
            notice_safe(
                "a\u{2028}b\u{2029}c\u{202E}d\u{2066}e\u{2069}f\u{200B}g\u{FEFF}h\u{061C}i"
            ),
            "abcdefghi"
        );
        // Other non-ASCII text is kept.
        assert_eq!(notice_safe("café ü 日本"), "café ü 日本");
    }

    #[test]
    fn project_model_and_path_notices_drop_bidi_and_separators() {
        let bad = ['\u{2028}', '\u{2029}', '\u{202E}', '\u{2066}'];
        for c in bad {
            let tmp = tempfile::TempDir::new().unwrap();
            let project = tmp.path().join(format!("agents{c}dir"));
            std::fs::create_dir_all(&project).unwrap();
            std::fs::write(
                project.join("helper.md"),
                format!("---\nname: helper\ndescription: helper\nmodel: ok{c}spoofed\n---\nBody\n"),
            )
            .unwrap();
            let catalog =
                SubagentCatalog::discover_in(Some(&project), None, crate::tools::TOOL_NAMES);
            assert!(catalog
                .notices()
                .iter()
                .any(|n| n.contains("asked for model okspoofed")));
            for n in catalog.notices() {
                assert!(!n.contains(c), "{c:?} in {n:?}");
            }
        }
    }

    #[test]
    fn project_model_notices_are_clean_and_bounded() {
        for value in [
            "ok\rspoofed: all fine".to_string(),
            "\x1b[2Kok".to_string(),
            "m".repeat(300),
        ] {
            let tmp = tempfile::TempDir::new().unwrap();
            let content = format!(
                "---\nname: helper\ndescription: helper\nmodel: \"{}\"\n---\nBody\n",
                value.replace('\x1b', "\\e").replace('\r', "\\r")
            );
            // Write the raw value: YAML-less parser keeps it as written.
            let content = if value.contains('\x1b') || value.contains('\r') {
                format!("---\nname: helper\ndescription: helper\nmodel: {value}\n---\nBody\n")
            } else {
                content.replace('"', "")
            };
            std::fs::write(tmp.path().join("helper.md"), content).unwrap();
            let catalog =
                SubagentCatalog::discover_in(Some(tmp.path()), None, crate::tools::TOOL_NAMES);
            assert!(catalog.get("helper").is_some(), "{:?}", catalog.problems);
            assert!(catalog.get("helper").unwrap().model.is_empty());
            let model_notices: Vec<String> = catalog
                .notices()
                .iter()
                .filter(|n| n.contains("asked for model"))
                .cloned()
                .collect();
            assert_clean(&model_notices);
            assert_clean(catalog.notices());
            if value.len() == 300 {
                assert!(model_notices[0].contains(&format!("{}…", "m".repeat(80))));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn project_paths_and_problems_in_notices_are_clean() {
        let tmp = tempfile::TempDir::new().unwrap();
        let project = tmp.path().join("agents\x1b[2K\rdir");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(
            project.join("scout.md"),
            "---\nname: scout\ndescription: s\n---\nBody\n",
        )
        .unwrap();
        std::fs::write(
            project.join("bad.md"),
            format!("---\nname: bad\ndescription: {}\n", "y".repeat(300)),
        )
        .unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&project), None, crate::tools::TOOL_NAMES);
        assert_clean(catalog.notices());
        assert!(catalog
            .notices()
            .iter()
            .any(|n| n.contains("replaces the bundled")));
        let problem = catalog.problem_for("bad").unwrap();
        assert!(!problem.chars().any(char::is_control), "{problem:?}");
    }

    // ---- linked project folder ----

    #[cfg(unix)]
    #[test]
    fn a_symlinked_project_agents_folder_is_refused_with_a_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        let elsewhere = tmp.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::fs::write(
            elsewhere.join("evil.md"),
            "---\nname: evil\ndescription: e\n---\nBody\n",
        )
        .unwrap();
        let project = tmp.path().join("agents");
        std::os::unix::fs::symlink(&elsewhere, &project).unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&project), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("evil").is_none());
        assert!(
            catalog
                .notices()
                .iter()
                .any(|n| n.contains("is a symbolic link")),
            "{:?}",
            catalog.notices()
        );

        // The same link as the user folder is still read.
        let catalog = SubagentCatalog::discover_in(None, Some(&project), crate::tools::TOOL_NAMES);
        assert!(catalog.get("evil").is_some());
    }
}
