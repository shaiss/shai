<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: OVH SAS -->

# Hooks

Hooks are shell commands that shai runs around tool calls. They are opt-in:
nothing changes until you add a `hooks` section to your own auth config
(`~/.config/shai/auth.config.json`, or `$XDG_CONFIG_HOME/shai/auth.config.json`).

Slice 1 supports two events:

- `pre_tool`: runs before a tool call. A hook can deny the call.
- `post_tool`: runs after a tool call has finished. Observational only.

## Configuration

```jsonc
{
  "providers": [ /* ... */ ],
  "selected_provider": 0,
  "hooks": {
    "pre_tool": [
      {
        "command": ["python3", "/home/me/hooks/guard.py"],
        "tools": ["bash", "write", "edit"],
        "timeout_ms": 5000,
        "on_error": "fail_closed"
      }
    ],
    "post_tool": [
      { "command": ["/home/me/hooks/audit.sh"] }
    ]
  }
}
```

| Key | Required | Description |
|-----|----------|-------------|
| `command` | yes | Program and arguments as a JSON array of strings. The program is run directly, never through a shell, so no quoting or shell expansion happens. Must not be empty. |
| `tools` | no | Tool names the hook applies to, compared case-insensitively. Omitted: every tool, including MCP tools. |
| `timeout_ms` | no | How long the hook may run, from 100 to 60000. Default 5000. On timeout the hook and its child processes are killed. |
| `on_error` | no | `fail_closed` or `fail_open`. Applies when the hook cannot start, times out, or is killed by a signal. Default `fail_closed` for `pre_tool` and `fail_open` for `post_tool`. |

Unknown keys in the section or in a hook are errors.

## Input

Each hook receives one JSON object on standard input. Tool arguments are
never passed on the command line or in environment variables.

`pre_tool`:

```json
{"event": "pre_tool", "tool": "bash", "arguments": {"command": "ls -la"}}
```

`post_tool` adds whether the call failed and a short preview of its output
(ANSI escapes, control and bidi characters removed, at most 2000 characters):

```json
{"event": "post_tool", "tool": "bash", "arguments": {"command": "ls -la"}, "is_error": false, "output_preview": "..."}
```

## Behavior

- `pre_tool` hooks run one after another, in the order listed. The first
  hook that exits with a non-zero code denies the call; later hooks are not
  run. Exit code 0 lets the call proceed.
- A denied call does not run the tool. The model gets a tool error such as
  `tool call denied by a pre_tool hook (exit code 1): <reason>`, where the
  reason is the hook's standard error (or its standard output if standard
  error is empty), sanitized and shortened.
- A `pre_tool` hook that fails (cannot start, times out, killed by a
  signal) denies the call under `fail_closed` and is ignored under
  `fail_open`.
- `pre_tool` hooks run after the permission checks. A call that the
  permission rules refuse never reaches a hook, and a hook can only deny a
  call, never allow one that was refused.
- A result served from the cache is still a tool call: matching hooks run
  for it too, after the same permission checks as a fresh call.
- `post_tool` hooks run after the tool finishes, including when it fails or
  is cancelled. A non-zero exit or failure is logged as a warning and never
  changes the tool result. `post_tool` hooks do not run for a call that was
  refused or denied.
- Subagents started with the `task` tool run under the same hooks as the
  agent that started them.
- Hook output is read up to 4 KiB per stream.

## Trust and security

- Hooks run programs with your user account. Only your own auth config can
  define them. A starter config downloaded by shai has its `hooks` section
  removed before it is used or saved, and agent files, which can come with a
  repository, have no `hooks` setting.
- Hook processes do not inherit provider API keys or other secret-looking
  environment variables, the same way the `bash` tool does not.
- If the `hooks` section is present but not valid (bad JSON shape, empty
  command, timeout out of range, unknown key, or the section given twice),
  every tool call is denied until the section is fixed or removed. The rest
  of the config still loads.
- If the auth config file exists but cannot be read (for example permission
  denied), every tool call is denied. If it can be read but cannot be loaded,
  tool calls are denied when the file mentions `hooks`, and no hooks run
  otherwise.
- The auth config is found through the `XDG_CONFIG_HOME` and `HOME` values
  shai was started with. Values exported later from a provider entry or a
  downloaded starter do not change which file is read. Sessions built from a
  startup snapshot (for example by `shai serve`) use the hooks of that
  snapshot.
- Hook processes get the environment shai was started with: variables
  exported from provider entries or downloaded starters are put back to
  their earlier values, and provider API keys and other secret-looking
  variables are removed.
- A hook runs in shai's current working directory. A bare program name in
  `command` (for example `python3`) is looked up in `PATH` as it was when
  shai started; use an absolute path if you want to be sure which program
  runs.
- The `arguments` on stdin and the `output_preview` of `post_tool` events
  are not secret-scrubbed. Hooks are local programs you configured yourself,
  so only point them at programs you trust with tool arguments and output.
- Cancelling a tool call also stops its running hooks and their child
  processes, and no further hook is started for that call.

## Example

Deny `bash` calls that mention `rm -rf`:

```sh
#!/bin/sh
# /home/me/hooks/guard.sh
event=$(cat)
case "$event" in
  *"rm -rf"*)
    echo "rm -rf is not allowed" >&2
    exit 1
    ;;
esac
exit 0
```

```json
"hooks": { "pre_tool": [ { "command": ["/home/me/hooks/guard.sh"], "tools": ["bash"] } ] }
```
