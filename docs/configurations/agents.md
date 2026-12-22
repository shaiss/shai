# Agent Configuration

Agent configuration files define per-agent settings including LLM provider, tools, system prompt, and more.

## Location

```
~/.config/shai/agents/{name}.config.json
```

Or via `XDG_CONFIG_HOME`:

```
$XDG_CONFIG_HOME/shai/agents/{name}.config.json
```

## Migration

Previous versions of Shai used `{name}.config` (without `.json` extension). If `{name}.config.json` does not exist, Shai will fall back to reading the legacy `{name}.config` file automatically. No manual migration is needed.

## Schema

```jsonc
{
  "name": "my-agent",
  "description": "A custom agent",
  "llm_provider": {
    "provider": "ovhcloud",
    "env_vars": {
      "OVH_API_KEY": "your-api-key"
    },
    "model": "qwen3-32b-instruct",
    "tool_method": "FunctionCall"
  },
  "tools": {
    "builtin": ["read", "write", "bash"],
    "builtin_excluded": [],
    "mcp": {}
  },
  "system_prompt": "You are a helpful assistant.",
  "max_tokens": 4096,
  "temperature": 0.7,
  "compaction": {
    "enabled": true,
    "max_output_chars": 50000,
    "max_tool_calls_per_turn": 50,
    "max_cached_commands": 20,
    "max_trace_chars": 100000,
    "max_cached_reads": 20,
    "find_exclude_patterns": [],
    "auto_summarize": true,
    "max_context_tokens": 128000,
    "summarize_threshold_percent": 80,
    "keep_recent_tokens": 20000,
    "summarize_role": null,
    "summarize_timeout_secs": 120
  },
  "verification": {
    "enabled": false,
    "timeout_secs": 30,
    "commands": {}
  }
}
```

### Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | string | — | Agent name |
| `description` | string | `""` | Human-readable description |
| `llm_provider` | object | — | LLM provider configuration (see [below](#agentproviderconfig)) |
| `tools` | object | — | Tool configuration (see [below](#agenttools)) |
| `system_prompt` | string | `""` | System prompt for the agent |
| `max_tokens` | integer | `4096` | Maximum tokens in response |
| `temperature` | number | `0.7` | Sampling temperature |
| `compaction` | object | — | Context compaction settings |
| `verification` | object | — | Tool verification settings |

### AgentProviderConfig

| Field | Type | Description |
|-------|------|-------------|
| `provider` | string | Provider identifier |
| `env_vars` | object&lt;string, string&gt; | Environment variables for the provider |
| `model` | string | Model identifier |
| `tool_method` | string | Tool call method (`"Auto"`, `"FunctionCall"`, `"FunctionCallRequired"`, `"StructuredOutput"`, or `"Parsing"`) — `"Parsing"` is accepted by the config parser but not implemented, so if it is ever the active method, tool calls fail with `method not supported` |

**Note:** The configured `tool_method` is currently ignored when an agent starts; the runtime defaults to `"FunctionCall"`. You can switch the active method in the TUI with `/tc auto`, `/tc fc`, `/tc fc2`, or `/tc so`.

### AgentTools

| Field | Type | Description |
|-------|------|-------------|
| `builtin` | string[] | List of built-in tools to enable |
| `builtin_excluded` | string[] | List of built-in tools to exclude |
| `mcp` | object&lt;string, object&gt; | MCP server tool configurations |
| `bash` | object | Bash tool limits (`default_timeout_secs`, `max_timeout_secs`) |
| `task` | object | Subagent limits: `max_running`, the number of subagents (blocking and background) that may run at once, 1 to 16, default 4. Over that a `task` call is refused. See [Subagents](subagents.md#how-many-run-at-once). |

`task` in `builtin` also adds `task_wait` and `task_cancel`, which collect and stop [background subagents](subagents.md#background-subagents); `task` in `builtin_excluded` excludes all three.

Unknown names in `builtin` fail config load (the error cites the list index, not the string from the file). Use `"*"` to enable all built-in tools; an unknown name alongside `"*"` is still an error.

### CompactionConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `true` | Enable per-tool output compaction |
| `max_output_chars` | integer | `8000` | Maximum characters kept per tool result |
| `max_tool_calls_per_turn` | integer or null | `100` | Maximum tool calls allowed per turn |
| `max_cached_commands` | integer | `50` | Cached bash command results for duplicate detection |
| `max_trace_chars` | integer | `85000` | Character budget for deterministic older tool-output compaction |
| `max_cached_reads` | integer | `100` | Cached file read results |
| `find_exclude_patterns` | string[] | `[".git", "target", "node_modules", ".next", "dist"]` | Path substrings excluded by `find` |
| `auto_summarize` | boolean | `true` | Enable automatic LLM summarization (near `max_context_tokens` and one-shot recovery on provider context-overflow errors). Set to `false` as a hard off switch for all automatic summarization. |
| `max_context_tokens` | integer or null | `null` | Model context window in tokens. Threshold-based automatic summarization runs only when this is set (must be `> 0`). Manual `/compact [focus]` still works when unset. |
| `summarize_threshold_percent` | integer | `80` | Trigger threshold as a percentage of `max_context_tokens` (`50` to `95`). |
| `keep_recent_tokens` | integer | `20000` | Recent conversation tail kept verbatim (capped at 40% of `max_context_tokens` when set). Cut points never split a tool call from its tool results. |
| `summarize_role` | string or null | `null` | Optional role name from `roles` in `auth.config` used to run summarization instead of the current session model. Fails closed with a redacted error if misconfigured (no silent fallback). **Cross-provider egress notice:** if this role points to a different provider than the session model, redacted conversation transcripts are sent to that provider during compaction. |
| `summarize_timeout_secs` | integer | `120` | Wall-clock timeout in seconds for a summarization run (`1` to `3600`). |

Summarization rewrites the stored conversation history in place (keeping the summary as a `User` message framed as untrusted reference history, followed by the recent tail). Saved and restored sessions (`/restore`) keep the summarized history. If summarization fails, times out, is cancelled, or does not shrink the conversation, the stored history is left unchanged.

### AgentVerification

Post-edit verification runs a command after each tool batch that edited files, and feeds any diagnostics back to the agent.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | boolean | `false` | Enable post-edit verification |
| `timeout_secs` | integer | `30` | Per-command timeout in seconds |
| `commands` | object&lt;string, string[]&gt; | per-language defaults | Verification command per language (`rust`, `go`, `python`, `typescript`, `javascript`, `perl`, `ruby`, `bash`, `php`, `lua`) |

Commands are keyed by language, detected from the edited files' extensions. A command containing the `{files}` placeholder runs once per edited file of that language (recommended for file-scoped checkers like `bash -n` or `ruby -c`, which only check their first file argument). Commands without the placeholder run once as-is, suited to project-scoped verifiers like `cargo check`. A nonzero exit status is always reported as diagnostics, even without output. Missing verifier binaries are skipped with a warning.

Verification can be interrupted: stopping the agent or its current task while a command runs kills that command, skips the remaining ones and reports no diagnostics. The edited files stay due and are verified after a later tool batch. A command that exceeds `timeout_secs` is killed and reported as timed out: it does not go on in the background, so the timeout has to cover the command's slowest run, such as a first `cargo check`. Commands get no standard input.

On unix a command runs in a process group of its own, as `bash` tool commands do. Killing it signals the whole group (`SIGTERM`, then `SIGKILL` after a short grace period), so what the command started is killed with it, except for processes that left the group. In return, a command that reads from the terminal itself, to ask for a password for instance, is suspended there until its timeout, and a signal sent to shai itself does not reach the command: if shai is killed while a command runs, for instance with Ctrl-C in headless mode, that command is not stopped. It goes on in the background until it ends or, as a rule, until it next writes to its output, which nobody reads any more. Quitting shai while a command runs sends the command's group `SIGTERM` and stops reading its output, but does not wait for it: shai is usually gone before the `SIGKILL` would follow.

The stdlib-friendly defaults are: `cargo check` (rust), `go build ./...` (go), a syntax-only `compile()` check (python, no `__pycache__` artifacts), `tsc --noEmit {files}` (typescript), `node --check` (javascript), `perl -c`, `ruby -c`, `bash -n`, `php -l` and `luac -p`.

Note: with file arguments, `tsc` ignores `tsconfig.json`. For a project-scoped TypeScript check that honors your tsconfig, override the default:

Example:

```json
"commands": {
  "rust": ["cargo", "check"],
  "python": ["ruff", "check", "{files}"],
  "typescript": ["tsc", "-p", ".", "--noEmit"]
}
```

## Management

Agents are managed via the CLI:

```bash
shai agent              # Open agent picker in TUI
shai agent myagent     # Launch TUI with a specific agent
shai agent list         # List available agents
shai list agent         # Same as above (canonical form)
```

You can also run an agent in headless mode:

```bash
shai -a myagent -p "your prompt here"
shai -a myagent --yes -p "your prompt here"   # allow writes, bash and network tools
```

Or switch agents from within the TUI using the `/agent` slash command (keeps conversation context).

For subagents (personas the main agent starts with the `task` tool, defined in Markdown files), see [Subagents](subagents.md).
