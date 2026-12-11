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

/// Name of the agent used when a spawn does not name one.
pub const DEFAULT_AGENT: &str = "task";

/// The subagents a session can start.
#[derive(Debug, Clone, Default)]
pub struct SubagentCatalog {
    agents: Vec<SubagentDefinition>,
    /// Files that could not be used, with the reason. Keyed by the agent
    /// name when it could be read, so that a spawn by that name can say why.
    problems: Vec<(Option<String>, String)>,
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
            catalog.load_dir(dir, SubagentSource::Project, allowed_tools);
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
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "md"))
            .collect();
        files.sort();
        for path in files {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_string);
            let parsed = std::fs::read_to_string(&path)
                .map_err(|e| format!("cannot be read: {e}"))
                .and_then(|content| {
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
            Ok(def) => {
                if let Some(existing) = self.agents.iter().find(|a| a.name == def.name) {
                    tracing::debug!(
                        target: "agent::subagent",
                        name = %def.name,
                        kept = existing.source.label(),
                        shadowed = %origin,
                        "subagent shadowed by a higher-priority definition"
                    );
                    return;
                }
                self.agents.push(def);
            }
            Err(reason) => {
                tracing::warn!(target: "agent::subagent", file = %origin, "skipping subagent file: {reason}");
                self.problems.push((
                    fallback_name.map(str::to_string),
                    format!("{origin}: {reason}"),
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
