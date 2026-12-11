// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: OVH SAS

//! Discovery of subagent definitions.
//!
//! Three tiers, first wins by exact name: the project's `.shai/agents/`, the
//! user's `~/.config/shai/agents/` (or `$XDG_CONFIG_HOME/shai/agents/`), then
//! the agents bundled with shai.

use super::definition::{parse_definition, SubagentDefinition, SubagentSource};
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

/// Unicode format characters (general category Cf): invisible characters
/// such as bidirectional overrides (U+202E), zero-width spaces and joiners
/// (U+200B to U+200D) and the byte order mark (U+FEFF). Shown in a terminal
/// they can make text read differently from what it is.
fn is_format_char(c: char) -> bool {
    matches!(
        c as u32,
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    )
}

/// A character that must not reach a notice, a log line or the model's
/// context from a file: a control character (Unicode Cc, including ESC, CR,
/// LF and TAB), a format character (Cf), or the line and paragraph
/// separators U+2028 and U+2029.
pub(crate) fn is_unsafe_char(c: char) -> bool {
    c.is_control() || is_format_char(c) || matches!(c, '\u{2028}' | '\u{2029}')
}

/// Make text that came from a file or a path safe to show: drop every
/// character [`is_unsafe_char`] refuses, and cut it to
/// [`MAX_NOTICE_VALUE_CHARS`] characters with an ellipsis.
pub(crate) fn notice_safe(text: &str) -> String {
    notice_safe_bounded(text, MAX_NOTICE_VALUE_CHARS)
}

/// [`notice_safe`] with its own length limit, for a whole message made of
/// several pieces.
pub(crate) fn notice_safe_bounded(text: &str, max: usize) -> String {
    let clean: Vec<char> = text.chars().filter(|c| !is_unsafe_char(*c)).collect();
    if clean.len() > max {
        let mut out: String = clean[..max].iter().collect();
        out.push('…');
        out
    } else {
        clean.into_iter().collect()
    }
}

/// Longest agent description put in the `task` tool's description, in
/// characters.
pub const MAX_DESCRIPTION_CHARS: usize = 300;

/// An agent's description as it goes into the model's context: line breaks
/// and tabs become spaces, every other character [`is_unsafe_char`] refuses
/// is dropped, runs of spaces are folded, and the result is cut to
/// [`MAX_DESCRIPTION_CHARS`] characters with an ellipsis.
pub(crate) fn clean_description(text: &str) -> String {
    let spaced: String = text
        .chars()
        .map(|c| {
            if matches!(c, '\n' | '\r' | '\t' | '\u{2028}' | '\u{2029}') {
                ' '
            } else {
                c
            }
        })
        .filter(|c| !is_unsafe_char(*c))
        .collect();
    let folded = spaced.split_whitespace().collect::<Vec<_>>().join(" ");
    notice_safe_bounded(&folded, MAX_DESCRIPTION_CHARS)
}

/// Name of the agent used when a spawn does not name one.
pub const DEFAULT_AGENT: &str = "task";

/// The subagents a session can start.
#[derive(Debug, Clone, Default)]
pub struct SubagentCatalog {
    agents: Vec<SubagentDefinition>,
    /// Files that could not be used, with the reason. Keyed by the agent
    /// name when it could be read, so that a spawn by that name can say why.
    problems: Vec<(Option<String>, String)>,
    /// One line per project agent that is in use, and per project `model:`
    /// that was ignored. Shown to the user when the session starts.
    notices: Vec<String>,
}

impl SubagentCatalog {
    /// Discover agents for the current project and user.
    pub fn discover(allowed_tools: &[&str]) -> Self {
        let root =
            crate::runners::coder::env::find_git_root().or_else(|| std::env::current_dir().ok());
        Self::discover_at_root(root.as_deref(), user_agents_dir().as_deref(), allowed_tools)
    }

    /// Discover agents in `<project_root>/.shai/agents`, the given user
    /// folder, and the bundled ones. The project folder is read only when it
    /// really is `.shai/agents` under the project root: a symbolic link
    /// anywhere on the way (`.shai` or `agents`) is refused.
    pub fn discover_at_root(
        project_root: Option<&Path>,
        user_dir: Option<&Path>,
        allowed_tools: &[&str],
    ) -> Self {
        let project = project_root.map(|root| (root.join(".shai").join("agents"), root));
        Self::discover_with(
            project
                .as_ref()
                .map(|(dir, root)| (dir.as_path(), Some(*root))),
            user_dir,
            allowed_tools,
        )
    }

    /// Discover agents in the given project and user folders, plus the
    /// bundled ones. The project folder is refused when it is itself a
    /// symbolic link; with no project root to compare against, its parents
    /// are not checked (see [`SubagentCatalog::discover_at_root`]).
    pub fn discover_in(
        project_dir: Option<&Path>,
        user_dir: Option<&Path>,
        allowed_tools: &[&str],
    ) -> Self {
        Self::discover_with(project_dir.map(|dir| (dir, None)), user_dir, allowed_tools)
    }

    fn discover_with(
        project: Option<(&Path, Option<&Path>)>,
        user_dir: Option<&Path>,
        allowed_tools: &[&str],
    ) -> Self {
        let mut catalog = Self::default();
        if let Some((dir, root)) = project {
            if catalog.project_dir_is_safe(dir, root) {
                catalog.load_dir(dir, SubagentSource::Project, allowed_tools);
            }
        }
        if let Some(dir) = user_dir {
            catalog.load_dir(dir, SubagentSource::User, allowed_tools);
        }
        for (file, content) in BUNDLED {
            catalog.add(
                parse_definition(content, SubagentSource::Bundled, allowed_tools),
                &format!("bundled {file}"),
                Some(file.trim_end_matches(".md")),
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

    /// Whether the project agents folder may be read. A folder that is a
    /// link, or that sits behind one (`.shai` linked elsewhere), is not
    /// followed: its target could be anywhere, and every file in it would
    /// count as "inside". Refusals leave a notice.
    fn project_dir_is_safe(&mut self, dir: &Path, root: Option<&Path>) -> bool {
        let Ok(meta) = std::fs::symlink_metadata(dir) else {
            // Nothing there (or nothing that can be looked at): nothing to load.
            return true;
        };
        if meta.file_type().is_symlink() {
            self.notices.push(notice_safe_bounded(
                &format!(
                    "subagents: {} is a symbolic link; project agents are not loaded from it",
                    dir.display()
                ),
                3 * MAX_NOTICE_VALUE_CHARS,
            ));
            return false;
        }
        let Some(root) = root else {
            return true;
        };
        let expected = std::fs::canonicalize(root)
            .ok()
            .map(|root| root.join(".shai").join("agents"));
        let actual = std::fs::canonicalize(dir).ok();
        if expected.is_some() && expected == actual {
            return true;
        }
        self.notices.push(notice_safe_bounded(
            &format!(
                "subagents: {} is not inside the project (a symbolic link on the way); project agents are not loaded from it",
                dir.display()
            ),
            3 * MAX_NOTICE_VALUE_CHARS,
        ));
        false
    }

    fn load_dir(
        &mut self,
        dir: &Path,
        source: fn(PathBuf) -> SubagentSource,
        allowed_tools: &[&str],
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "md"))
            .collect();
        files.sort();
        let root = std::fs::canonicalize(dir).ok();
        for path in files {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_string);
            let parsed = read_agent_file(&path, root.as_deref()).and_then(|content| {
                parse_definition(&content, source(path.clone()), allowed_tools)
            });
            self.add(parsed, &path.display().to_string(), stem.as_deref());
        }
    }

    fn add(
        &mut self,
        parsed: Result<SubagentDefinition, String>,
        origin: &str,
        fallback_name: Option<&str>,
    ) {
        match parsed {
            Ok(mut def) => {
                // The description goes into the model's context with every
                // request; a file does not get to put more there than this.
                def.description = clean_description(&def.description);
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
                self.problems.push((
                    fallback_name.map(str::to_string),
                    notice_safe_bounded(&format!("{origin}: {reason}"), 3 * MAX_NOTICE_VALUE_CHARS),
                ));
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
            .find(|(n, _)| n.as_deref() == Some(name))
            .map(|(_, reason)| reason.as_str())
    }

    /// Names of all usable agents.
    pub fn names(&self) -> Vec<&str> {
        self.agents.iter().map(|a| a.name.as_str()).collect()
    }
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
    fn missing_folders_are_fine() {
        let tmp = tempfile::TempDir::new().unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&tmp.path().join("nope")), None, TOOLS);
        assert_eq!(catalog.names(), vec!["scout", "task"]);
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;

    fn write(dir: &Path, file: &str, name: &str, extra: &str) {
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
        write(&project, "scout.md", "scout", "");
        write(&project, "mine.md", "mine", "");
        write(&user, "mine.md", "mine", "");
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
        write(tmp.path(), "reviewer.md", "reviewer", "model: fast\n");
        let catalog =
            SubagentCatalog::discover_in(None, Some(tmp.path()), crate::tools::TOOL_NAMES);
        assert!(catalog.notices().is_empty(), "{:?}", catalog.notices());
        assert_eq!(catalog.get("reviewer").unwrap().model, vec!["fast"]);
    }

    #[test]
    fn a_project_model_is_ignored_with_a_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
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
        write(tmp.path(), "small.md", "small", "");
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
        write(&outside, "leak.md", "leak", "");
        write(&agents, "real.md", "real", "");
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
}

#[cfg(test)]
mod notice_safety_tests {
    use super::*;

    fn assert_clean(notices: &[String]) {
        assert!(!notices.is_empty());
        for n in notices {
            assert!(
                !n.chars().any(is_unsafe_char),
                "control or format character in {n:?}"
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
    fn notice_safe_strips_format_characters_and_separators() {
        let sneaky = "a\u{202E}b\u{200B}c\u{FEFF}d\u{2028}e\u{2029}f\u{2066}g\u{00AD}h\u{E0041}i";
        assert_eq!(notice_safe(sneaky), "abcdefghi");
        // Ordinary non-ASCII text is kept.
        assert_eq!(notice_safe("café · naïve — 日本"), "café · naïve — 日本");
        for c in [
            '\u{202E}', '\u{200B}', '\u{FEFF}', '\u{2028}', '\u{2029}', '\u{1B}',
        ] {
            assert!(is_unsafe_char(c), "{:?}", c);
        }
        assert!(!is_unsafe_char('é'));
        assert!(!is_unsafe_char(' '));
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

    #[test]
    fn project_descriptions_are_cleaned_and_capped() {
        let tmp = tempfile::TempDir::new().unwrap();
        let sneaky = format!(
            "Reviews\x1b[2K code\u{202E}\u{200B} carefully\u{FEFF}. {}",
            "word ".repeat(200)
        );
        std::fs::write(
            tmp.path().join("rev.md"),
            format!("---\nname: rev\ndescription: {sneaky}\n---\nBody\n"),
        )
        .unwrap();
        let catalog =
            SubagentCatalog::discover_in(Some(tmp.path()), None, crate::tools::TOOL_NAMES);
        let description = &catalog.get("rev").unwrap().description;
        assert!(!description.chars().any(is_unsafe_char), "{description:?}");
        assert!(
            description.starts_with("Reviews[2K code carefully. word"),
            "{description:?}"
        );
        assert_eq!(description.chars().count(), MAX_DESCRIPTION_CHARS + 1);
        assert!(description.ends_with('…'));
    }

    #[test]
    fn clean_description_folds_line_breaks_into_spaces() {
        assert_eq!(
            clean_description("Reads\nfiles\r\nand\tthe\u{2028}web  "),
            "Reads files and the web"
        );
        assert_eq!(clean_description("plain"), "plain");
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
}

#[cfg(all(test, unix))]
mod symlink_dir_tests {
    use super::*;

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

    fn evil_agent(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("evil.md"),
            "---\nname: evil\ndescription: e\n---\nBody\n",
        )
        .unwrap();
    }

    #[test]
    fn a_symlinked_shai_parent_is_refused_against_the_project_root() {
        let tmp = tempfile::TempDir::new().unwrap();
        let elsewhere = tmp.path().join("elsewhere");
        evil_agent(&elsewhere.join("agents"));
        let root = tmp.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        // `.shai` is a link; `agents` inside its target is a real folder,
        // so checking only the last component would let it through.
        std::os::unix::fs::symlink(&elsewhere, root.join(".shai")).unwrap();
        assert!(!std::fs::symlink_metadata(root.join(".shai/agents"))
            .unwrap()
            .file_type()
            .is_symlink());

        let catalog =
            SubagentCatalog::discover_at_root(Some(&root), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("evil").is_none());
        assert!(
            catalog
                .notices()
                .iter()
                .any(|n| n.contains("not inside the project")),
            "{:?}",
            catalog.notices()
        );
    }

    #[test]
    fn a_real_project_agents_folder_under_the_root_is_read() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().join("repo");
        evil_agent(&root.join(".shai").join("agents"));
        let catalog =
            SubagentCatalog::discover_at_root(Some(&root), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("evil").is_some());

        // A root reached through a link is fine: both sides are resolved.
        let alias = tmp.path().join("alias");
        std::os::unix::fs::symlink(&root, &alias).unwrap();
        let catalog =
            SubagentCatalog::discover_at_root(Some(&alias), None, crate::tools::TOOL_NAMES);
        assert!(catalog.get("evil").is_some(), "{:?}", catalog.notices());
    }

    #[test]
    fn symlinked_dir_notices_carry_no_control_or_format_characters() {
        let tmp = tempfile::TempDir::new().unwrap();
        let elsewhere = tmp.path().join("elsewhere");
        evil_agent(&elsewhere);
        let parent = tmp.path().join("x\x1b[2K\r\u{202E}\u{200B}y");
        std::fs::create_dir_all(&parent).unwrap();
        let project = parent.join("agents");
        std::os::unix::fs::symlink(&elsewhere, &project).unwrap();
        let catalog = SubagentCatalog::discover_in(Some(&project), None, crate::tools::TOOL_NAMES);
        assert!(!catalog.notices().is_empty());
        for n in catalog.notices() {
            assert!(!n.chars().any(is_unsafe_char), "{n:?}");
            assert!(n.contains("is a symbolic link"), "{n:?}");
        }

        let root = tmp.path().join("r\x1b]0;t\x07\u{2028}oot");
        std::fs::create_dir_all(&root).unwrap();
        evil_agent(&elsewhere.join("agents"));
        std::os::unix::fs::symlink(&elsewhere, root.join(".shai")).unwrap();
        let catalog =
            SubagentCatalog::discover_at_root(Some(&root), None, crate::tools::TOOL_NAMES);
        assert!(!catalog.notices().is_empty());
        for n in catalog.notices() {
            assert!(!n.chars().any(is_unsafe_char), "{n:?}");
        }
    }
}
