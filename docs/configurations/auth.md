# Auth Configuration

The auth configuration file stores provider credentials and LLM settings.

## Location

```
~/.config/shai/auth.config.json
```

Or via `XDG_CONFIG_HOME`:

```
$XDG_CONFIG_HOME/shai/auth.config.json
```

## Migration

Previous versions of Shai used `auth.config` (without `.json` extension). If `auth.config.json` does not exist, Shai will fall back to reading the legacy `auth.config` file automatically. No manual migration is needed.

## Schema

```jsonc
{
  "providers": [
    {
      "provider": "ovhcloud",
      "env_vars": {
        "OVH_API_KEY": "your-api-key"
      },
      "model": "qwen3-32b-instruct",
      "tool_method": "FunctionCall"
    }
  ],
  "selected_provider": 0,
  "mcp_configs": {},
  "roles": {
    "planner": "ovhcloud/another-model"
  },
  "prewalk": {
    "into": "planner"
  },
  "anonymous_fallback": "prompt",
  "advisor": {
    "enabled": false
  }
}
```

### Fields

| Field | Type | Description |
|-------|------|-------------|
| `providers` | [ProviderConfig](#providerconfig)[] | List of configured LLM providers |
| `selected_provider` | integer | Index into `providers` array for the active provider |
| `mcp_configs` | object&lt;string, object&gt; | MCP server configurations |
| `roles` | object&lt;string, string&gt; | Optional. Named secondary models, see [Roles](#roles) |
| `prewalk` | object | Optional. One-shot handoff to another model, see [Prewalk](#prewalk) |
| `anonymous_fallback` | string | Optional. How to handle a missing config or an anonymous OVH provider. `"prompt"` (the default) asks for confirmation in the TUI, or prints a warning and continues in headless, serve, and other non-interactive runs, but only when no config file is present. A saved anonymous OVH configuration proceeds without that confirmation or warning. `"deny"` refuses to start when the config is missing or the selected provider is anonymous OVH, except that a named agent with its own API key in the agent file may start even when no primary auth file is present. It also refuses a named agent that has no API key of its own in the agent file, including a keyless local provider such as `ollama` that has a base URL but no API key. That own-key rule applies to named agents, at process startup and when switching agents after the TUI is already running; a keyless provider selected as the primary provider in this file, such as a local `ollama`, is not refused by it. In all of those refused cases a startup exits 2, with no anonymous session and no model request, and a refused switch keeps the live agent, makes no model request, and shows a clear refusal. In the TUI the policy is read once, when the session starts, and switches use that startup result. A change you make to `anonymous_fallback` in the file by hand while the TUI is open does not apply to `/agent` switches; restart the TUI after changing it. Saving through `/auth` reads the saved file again and applies it to later switches, but only when the replacement is accepted: if it is rejected or fails to start, the previous setting stays in place, and closing `/auth` without saving changes nothing. A session that started under `deny` stays under `deny` for later `/agent` switches, even if `/auth` saves a keyed configuration with `"prompt"`; relaxing `deny` requires restarting the TUI. A refusal decided before any config is set up downloads nothing. On a fresh profile under `"prompt"`, Shai may first download a starter config; if that starter selects anonymous OVH and sets `"deny"`, startup is then refused with no model request. `OLLAMA_API_KEY` stays optional for role bindings; to use a keyless local provider as a named agent, leave this setting at the default `"prompt"` and do not set `SHAI_ANONYMOUS_FALLBACK=deny`. An unrecognized value, including JSON `null`, is treated as `"deny"` and reported as an error without echoing the supplied value. The `SHAI_ANONYMOUS_FALLBACK` environment variable overrides this key, but only to tighten: it can change `"prompt"` to `"deny"`, not the other way around. |
| `advisor` | object | Optional. Second model that reviews the agent's steps, see [Advisor](#advisor) |

### ProviderConfig

| Field | Type | Description |
|-------|------|-------------|
| `provider` | string | Provider identifier (e.g. `"ovhcloud"`, `"openai"`, `"anthropic"`, `"orcarouter"`) |
| `env_vars` | object&lt;string, string&gt; | Environment variables passed to the provider (API keys, base URLs) |
| `model` | string | Model identifier |
| `tool_method` | string | Tool call method (`"Auto"`, `"FunctionCall"`, `"FunctionCallRequired"`, `"StructuredOutput"`, or `"Parsing"`) — `"Parsing"` is accepted by the config parser but not implemented, so if it is ever the active method, tool calls fail with `method not supported` |

**Note:** The configured `tool_method` is currently ignored when an agent starts; the runtime defaults to `"FunctionCall"`. See [Agent configuration](agents.md#agentproviderconfig) for switching the active method in the TUI.

### OrcaRouter

OrcaRouter is a first-class, OpenAI-compatible provider. Add it with `shai auth` and choose **OrcaRouter**, or put an entry in `auth.config.json` like the example in [`docs/examples/orcarouter.json`](../examples/orcarouter.json). The only required variable is `ORCAROUTER_API_KEY`. The base URL (`https://api.orcarouter.ai/v1`) is built in.

Model ids are provider-prefixed (`anthropic/claude-sonnet-4.6`, `openai/gpt-4o-mini`, `orcarouter/auto`). Shai omits OrcaRouter's free catalog entries from the model list and will not use one as the default: `orcarouter/free`, any id ending in `-free` or `:free`, and any concrete model whose catalog `pricing.prompt` is zero. Router aliases such as `orcarouter/auto` and `orcarouter/fusion` stay in the list even if their listed prompt price is zero, so they can still be chosen explicitly; they are never used as the implicit default.

## Roles

A session runs on one primary model, the one `selected_provider` points to. The optional `roles` section names additional models that opt-in features can use next to it. Nothing uses a role unless a feature asks for it by name, so a config without `roles` behaves exactly as before.

```jsonc
{
  "providers": [
    // an "openai" entry and an "ollama" entry, added with `shai auth`
  ],
  "selected_provider": 0,
  "roles": {
    "planner": "openai/gpt-4o-mini",
    "cheap": "ollama/qwen3:8b"
  }
}
```

Each role is a `<provider>/<model>` string:

- `<provider>` must be the `provider` of an entry in `providers`. The role reuses that entry's `env_vars` (API key, base URL) and only changes the model. This is how you point a role at a second model of a provider you already configured, without entering its credentials again.
- `<model>` is everything after the first `/`, so model names that contain slashes work (`openrouter/anthropic/claude-sonnet-4`). It is limited to visible ASCII characters.
- Role names use lowercase letters, digits, `-` and `_`.
- `subagent-router` is a reserved role: when it is set, Shai uses it to pick the model of a subagent (see [Subagents](subagents.md)), and it is never offered as a choice itself.

The rules are strict on purpose, so that a mistake does not quietly send a conversation to a model you did not pick:

- A role that is not listed is simply off.
- Roles only come from your own config file. The starter config Shai downloads on first run never carries any.
- A role is a string. It cannot hold credentials of its own; an object is rejected.
- A role that names a provider with no entry in `providers`, or whose reference is malformed, is an error when a feature tries to use it. Shai does not substitute the primary model, another provider, or the built-in default configuration.
- A role reads the provider entry it names first. For `openai`, `anthropic`, `mistral`, `openrouter` and `orcarouter` — the providers with a fixed official endpoint — if that entry has no API key and does not set a base URL or endpoint override, the role may use that provider's own standard environment variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`, or `ORCAROUTER_API_KEY`). The value is taken from the environment as it was before Shai exported a provider's values, never from those exported values, and a value in the entry always wins. The environment is never used for a different provider's variable, for an entry that overrides the URL, or for `openai_compatible`, `ollama`, or `ovhcloud` (including a keyless OVHcloud entry, which cannot back a role). A configured OVHcloud entry with an API key can back a role, including one that sets `OVH_BASE_URL`; it just cannot take the key from the environment. An `ollama` entry must hold its `OLLAMA_BASE_URL`; its `OLLAMA_API_KEY` stays optional.
- The reference must single out one way to reach the model. If entries of that provider are configured for exactly that model, one of those is used: they must be usable and agree with each other. Otherwise every entry of that provider must be usable and hold the same settings. If an entry of the provider you name cannot back a role, or two of them point at different endpoints, the reference is rejected rather than routed to whichever entry happens to work. In practice: if the keyless starter `ovhcloud` entry is still next to your own, remove it with `shai auth`, or name the model your own entry is configured for.
- The model name is sent as written, so a virtual model of OVHcloud AI Endpoints works: `"ovhcloud/code_chat@latest"` or `"ovhcloud/qwen@biggest?context_size>100000"` (a tag, a ranker, and an optional condition; see OVHcloud's guide "AI Endpoints - Using Virtual Models"). Write it without spaces (`context_size>100000`, not `context_size > 100000`): model names may not contain any. The model such a name stands for is chosen by OVHcloud for each request and can change over time; Shai does not resolve or check it. The same goes for a router that speaks the OpenAI protocol: add it as an `openai_compatible` provider entry with its base URL and key, and name the model it expects in a role (`"routed": "openai_compatible/<model>"`).
- If the `roles` section is not an object, if one of its keys is not a valid role name or appears twice, or if the file has two `roles` sections, every role is rejected until that is fixed.

Two limits to keep in mind:

- Resolving a role is offline. Shai does not ask the provider whether it serves the model, so a wrong model name shows up as that provider's error the first time the role is used. A role also inherits the entry's base URL: if that URL serves a single model, as OVHcloud's per-model endpoints do, name that model in the role.
- A wrong value inside `roles`, or a `roles` section written twice, does not stop the rest of the file from loading. A JSON syntax error does, in `roles` like anywhere else in the file, and so does a `roles` section that is not valid UTF-8 text. When the file cannot be read, no command starts a session or a server on the built-in default: the TUI, headless mode, `shai serve` and the shell assistant all refuse, with the same error (see [Prewalk](#prewalk)). A named agent that has no provider of its own is refused the same way; one that names its own provider can be loaded after a session is already running, but `shai agent` and `shai --agent` still refuse at startup. A first run with no config file at all still uses the built-in default.

## Prewalk

Prewalk hands a session off to another model, once, while it is running. The session starts on the primary model. When the agent has a todo list **and** its first `write` or `edit` has succeeded, the next request goes to the target model instead, and so does every request after it. The usual use is to plan on a strong model and do the edits on a cheaper or local one.

It is off by default. Turn it on for one run with a flag, or for every session in the config:

```bash
shai --prewalk-into cheap                      # a role from "roles"
shai -p "fix the flaky test" --prewalk-into ollama/qwen3:8b --yes   # headless needs --yes to edit
```

```jsonc
"prewalk": { "into": "cheap" }
```

The target is a role name or a `<provider>/<model>` reference and follows the same rules as [roles](#roles): it must resolve, offline, to a provider entry that holds its own credentials. The flag wins over the config.

What to expect:

- **A notice when it is armed and when it switches.** The TUI shows both in the conversation and updates the model in the status bar; headless mode prints one line on stderr for each.
- **Everything carries over.** The conversation so far, the todo list, the working directory and permissions are unchanged. Only the model that receives the next request changes. This also means the whole conversation so far, including the system prompt and everything tools returned, is sent to the target's provider.
- **It happens between two steps**, after all tool results of the step that contained the edit are in, never in the middle of a step. A failed or denied edit does not count. Without a todo list the session stays where it is until one exists.
- **Once.** After the switch the conversation stays on the target; nothing switches it back. In the TUI, an agent you start afterwards (another agent, a restored conversation, `/auth`) is a new agent on its own model, and prewalk does not move it: Shai says so with a `prewalk is over` line.
- **A restored conversation starts the trigger over.** The todo list and the edits already in the saved trace, or in a conversation you just left with `/restore`, `/latest` or the session picker, do not count. The handoff waits for a new `todo_write` with items **and** a new successful `write` or `edit` in the restored session. The handoff itself is still one-shot: if it already happened in this process, it is not tried again.
- **If the target cannot be resolved, the session does not start.** A role that is not configured, a provider with no entry, a `prewalk` section that is invalid or written twice: each is reported as an error and Shai exits with status 2 instead of running without the handoff. The error names a target taken from the config by its key (`prewalk.into`) and does not repeat its value, unless the value is the name of a role or provider that is configured. `--prewalk-into` on a command that starts no session (`shai serve`, `shai auth`, `shai --list-tools`, ...) is an error too. HTTP server mode does not use prewalk.
- **A config file that cannot be read is never replaced by the built-in default.** If `auth.config.json` (or the legacy `auth.config`) exists and does not load, Shai cannot tell what it asks for, so it exits with status 2 and says where the file is broken, without repeating what it holds. That is true of the TUI, headless mode, `shai serve`, the shell assistant, and an agent the TUI would start later in the session (agent picker, restored session, `/auth`): those later starts are refused and the live agent is kept. A named agent that names its own provider can still be loaded once a session is running, and when listing agents; `shai agent reviewer` and `shai --agent reviewer` still exit 2 at startup, because session options are resolved before the agent file is read. No starter config is downloaded over such a file. `shai serve` reads the auth config once at startup, so a later edit to the file needs a restart. `shai auth` and the other commands that start no session still work, and so does a first run with no config file at all.
- **An agent that could never trigger it is not armed.** The handoff needs the built-in `todo_write` tool and at least one of `write` and `edit`. If the agent's tools leave them out (`--tools`, `--remove`, a custom agent), or a headless run has no `--yes` (headless mode denies `write` and `edit` without it), Shai says `prewalk not armed` with the reason, in the same place as the armed notice, and the session runs on its own model. Tools of the same names served by an MCP server do not count.
- **The configuration is followed.** Each time the TUI starts an agent (after `/auth`, when you pick another agent, when you restore a conversation), a handoff that is still to come is resolved again against the configuration as it is then. If it no longer resolves, the handoff is given up with a `prewalk disarmed` line; it is never sent to credentials or an endpoint you have just removed.
- If the target's provider rejects the request after the switch (for example because the model name is wrong, or it does not accept the conversation another provider produced), that error is shown and the session stays on the target.

## Advisor

The advisor is a second model that looks over the agent's shoulder. After some of the agent's steps it is shown what the agent just did, and it may answer with one short note rated `nit`, `concern` or `blocker`. The agent sees the note at its next step and you see it too. It is advice: the agent weighs it, and nothing is approved, blocked or changed by it.

It is off by default and always runs on the model of the role named `advisor`:

```jsonc
"roles": { "advisor": "openai/gpt-4o-mini" },
"advisor": { "enabled": true, "max_calls": 10, "cooldown_turns": 2 }
```

```bash
shai --advisor                 # for one session, with the limits from the config or the defaults
```

| Field | Default | Description |
|-------|---------|-------------|
| `enabled` | `false` | Run the advisor in every session. `--advisor` turns it on for one |
| `max_calls` | `10` | Most reviews in one session (1 to 10000) |
| `cooldown_turns` | `2` | Steps skipped after each review, so that it does not comment on every step (1 to 10000) |

What it can and cannot do:

- **It only reads, and only the working directory.** Its tools are `read`, `ls`, `find` and `grep`. This list is fixed in the code and is not the agent's toolbox: there is no `bash`, `write`, `edit` or `fetch` for it to call, and it cannot be given more by configuration. Paths are resolved, symlinks included, and refused if they leave the directory the session runs in. A path that points outside gets the same refusal whether or not anything is there.
- **It is kept away from secrets.** Three things work together, and none of them is a guarantee:
  - *Files it may not open.* Files that usually hold credentials are refused even inside the working directory: `.env` files and `.envrc` (templates such as `.env.example` stay readable), key and certificate files, `.netrc`, `.npmrc`, Terraform state and variables, shell histories, data files named after secrets, credentials or passwords (with or without a leading dot), the backup and editor copies of all of these (`.bak`, `.old`, `.orig`, `.swp`, `~`), and the `.git`, `.shai`, `.ssh`, `.aws`, `.kube` and similar folders. Below a folder named after secrets, credentials or passwords, only source code, markup and documentation are read: a `Cargo.toml`, a `prod.kubeconfig` or a file without an extension there is refused. The places where Shai is told to keep its own records (`SHAI_*_FOLDER`, `SHAI_*_DIR`, and `SHAI_LOG_FILE` with its rotated copies) are refused whatever they are called, also when they are created after the session has started. A search says how many entries it skipped for these reasons, so that "no match" is not read as "not there". A session that asks for the advisor does not start inside one of the folders above (see below).
  - *What it is shown.* Its instructions are fixed text with nothing about your machine or environment. It sees only your latest request and the agent's steps since its previous review.
  - *Redaction.* Everything sent to it is redacted first, and redacted before the advisor's own size limits are applied, so those limits do not leave half a secret behind. (A file is read up to 256 KiB before it is redacted; what is left at that cut of a known value, from its fourth character on, is removed.)
    - Replaced wherever they appear: the settings of every provider in this config file (a base URL gives up its user, password and query values and keeps its host), what the configured MCP servers are given to authenticate (access tokens, the credentials in their addresses including a token in the path, and the values of credential-named options and variables of a server started as a command), and every value of the process environment that is not plainly harmless. Kept from the environment: values shorter than 8 characters or without a letter or digit, a short list of variables such as `HOME`, `PWD`, `USER` and `LANG`, and, under a name that does not look like a credential's, locale variables, paths that exist, numbers, single plain words and parts of the working directory's path. Everything else in the environment is treated as a secret, whatever its variable is called. A known value is also found as programs write it: with JSON escapes (`\uXXXX` in either case, `\/`), escaped for HTML, percent-encoded, or as a JSON number in any of its forms.
    - Replaced by their shape: private key blocks (PEM and armored PGP) and the private lines of PuTTY key files, bearer and basic tokens, well-known token prefixes, the user part of URLs, the value after `--password`, `--token` and similar options.
    - Replaced by their name: the value in `NAME=value`, `name: "value"`, `name := "value"`, typed declarations, JSON written inside a string (`\"password\":\"...\"`) and the like, when the name says password, secret, token, the key of an account or service (`AccountKey`, `client-key-data`) or similar and the value is a literal; a value written as a YAML block or a heredoc under such a name; the value handed over by `define('DB_PASSWORD', ...)`, `setenv`, `setProperty`, a setter such as `setPassword(...)`, an element such as `<password>...</password>`, `<add key="Password" value="..."/>`, and SQL's `IDENTIFIED BY '...'` or `PASSWORD '...'`; and the whole value of `Authorization`, `Cookie` and similar headers.
  - *Limits.* Redaction by shape and by name is a set of rules of thumb. A value shorter than 8 characters is only caught where a shape or a name gives it away. Not caught: a secret in a file the rules above do not refuse, under a name and in a shape they do not know; under a secret-looking name, a number, a value written like an expression (with brackets, a leading `$` or `&`, a leading `*` or `!` unless it follows `name=` directly, or dots between names), a single plain word after `name = ` with blanks around the sign, and a single plain word after `name:` that does not stand alone at the start of its line; credentials given through short options such as `-pSECRET`; arguments of an MCP server started as a command, other than the ones named above. The rules lean towards removing too much, so a `[redacted]` in what the advisor reads is not always a credential, at the start of a line a value of several plain words takes the rest of the line with it, and code that names both the opening and the closing marker of a private key loses what stands between them. If the working directory holds files with secrets these rules would miss, do not use the advisor on a provider you would not show them to.
- **It cannot act on the session.** It never answers a permission prompt and is never asked whether a tool may run. Its note is not stored in the conversation or in saved sessions: it is attached once, to the end of the last tool result the agent reads at its next step, inside fixed text that says it is automated advice and not an instruction. A note is one line of at most 400 plain characters, without square brackets or invisible characters, and a character outside the allowed set shows as `?`; a reply in any other form is dropped. The note is handed over once: if the request that carries it fails or is interrupted, it is not repeated, though you have still seen it. (If you turn on request logging, the note is in those logs like the rest of the request.)
- **It is bounded.** At most `max_calls` reviews per session, with `cooldown_turns` steps skipped after each; both hold across the agents one TUI session starts. One review may take at most 90 seconds, 6 model calls (each of which the client may retry, like any request) and 8 file lookups. A review that fails or times out is dropped and the agent carries on, and the steps it was about are shown again to the next one. After two failures in a row the advisor is switched off for the rest of the session, and you are told. A review you interrupt, by typing or by stopping the agent, still counts towards `max_calls`.

If the advisor is asked for and cannot be set up, the session does not start: a missing or unresolvable `advisor` role, a limit out of range, or a working directory inside one of the folders the advisor never enters is an error (exit status 2). It never falls back to the session's own model. The advisor model must accept tool calls: the first review request always offers the four tools, and a text-only model fails those reviews and is switched off after two consecutive failures. An `advisor` section that is invalid or written twice stops every session, asked for or not, since it cannot be read to find out. As with [prewalk](#prewalk), a config file that exists and cannot be read stops the session too.

Two cases where a session runs without an advisor that was asked for, and says so:

- **An agent that would not pass the notes on.** If the agent a session runs does not show advisor notes to its model, the advisor is not attached to it and Shai prints `advisor not attached` with the reason, instead of paying for reviews nobody reads.
- **The configuration is followed.** Each time the TUI starts an agent (after `/auth`, when you pick another agent, when you restore a conversation), the advisor is set up again from the configuration as it is then, keeping what the session has already spent: its model, its limits and the credentials it must not be sent all come from the config as it is now. If the `advisor` role no longer resolves, the advisor is switched off with an `advisor off` line; it is never left on credentials or an endpoint you have just removed. An advisor that was off when the session started is not turned on this way. One that was switched off after failed reviews stays off for the agents started later. One that has used all its reviews is set up again when the next agent starts with a `max_calls` above the reviews already made. If an agent starts while it has no reviews left, it is dropped and stays off for the rest of the session. Each time it is switched off, one line says so.

Not covered: a step in which a tool call was denied, and the agent's final answer, are not reviewed. In headless mode with both `-p` and piped input, the advisor is shown both as the request. HTTP server mode does not use the advisor.

## Secrets

Secrets are kept out of what is sent to model providers. This is on by default. Before a request leaves the process, each secret in it is replaced by a placeholder such as `__SHAI_SECRET_1__`: in the system prompt, in your messages, in the model's earlier answers and tool calls, and in tool results (the output of `bash`, the contents of a file that was read). Only the content of messages is scrubbed, its text and the address of a remote image (inline image data is sent as it is, except SVG): the tool definitions sent with a request (names, descriptions and parameter schemas), `response_format`, `metadata` and the other request fields are sent as they are, so do not put secrets in them. The arguments of earlier tool calls are also read as JSON, so a secret written there with escapes (`\u0044...`) is found; one that is a JSON number becomes a string placeholder. When the model answers, placeholders it repeats in the arguments of a tool call are put back to the real value, so a tool it asks to run gets the value it needs. Only the placeholders that went out with the request being answered are put back, and only in tool-call arguments: a placeholder in the text of an answer stays as it is. A placeholder that went out only in the reasoning or the refusal of an earlier answer is not put back, since not every provider sends those fields. Each client (so each session of `shai serve`) keeps its own placeholders. The conversation kept in memory and in saved sessions holds the real values in what was sent and in the tool calls; only the copy that is sent is scrubbed.

What counts as a secret:

- The value of every environment variable whose name says it holds a credential (a name with a part ending in `SECRET`, `TOKEN`, `PASSWORD`, `OAUTH` or `API_KEY`-like, or a part that is exactly `KEY`, `PASS`, `PAT`, `AUTH`, `PRIVATE` or `CREDENTIAL(S)`; `HOTKEY` or `BYPASS` are not), the password of a `scheme://user:password@host` value in any variable, and the API keys and MCP access tokens in this config file. Values shorter than 8 characters, and values that are paths, are not treated as known. For the names that only suggest a credential (`KEY`, `PASS`, `PAT`, `AUTH`, `PRIVATE`, `CREDENTIAL(S)`), a value that is a few lowercase words, a boolean, a number or a URL without credentials is left alone. A value that is a plain word is replaced only where it stands alone, not inside a longer word.
- Text that is a credential by its form: GitHub, GitLab, OpenAI and Anthropic keys, AWS access key ids, Google API keys, Slack, npm, Stripe and Hugging Face tokens, SendGrid keys, JSON Web Tokens, `Bearer` values and PEM private key blocks (a block whose end is missing is replaced from its start to the end of the text, when what follows the opening marker looks like the start of a key: key text on the same line, or a line break, which may be the `\n` of a JSON string, followed, possibly after blank lines and header lines such as `Proc-Type:` and `DEK-Info:`, by a line of base64; a marker quoted in code or prose is left alone). There is no entropy rule, so identifiers such as `token_expiry_seconds` stay readable.
- The base URL in a named agent's settings, the addresses of the configured MCP servers and of a named agent's MCP servers, the base URL of the selected provider in the config file, the base URL given to a client built from explicit credentials (which every client of the process then knows, as it knows an API key), and any variable of your own environment whose name ends in `_BASE_URL`, when the address has any user name or password, a query, a fragment, or a path segment of 16 or more characters, made only of letters, digits and `_ - . ~ % + =`, that mixes letters and digits or upper and lower case, as a token does. Such an address is replaced whole, and a plain `http://localhost:11434/v1` stays readable. The user name, and each query value that looks like a secret (at least 8 characters, and not a lower-case word of up to 24 characters, a run of digits with `.`, `-`, `:` or `_` such as `2024-02-15` or `1.2.3`, or `true` or `false`, unless the parameter's name says it is a credential; a name written with percent escapes is read decoded), are also replaced where they are written apart from the address, as in a request line that adds a path before the query. Values such as `2024-02-15-preview`, a model name or a user name of 8 or more characters can therefore be replaced wherever they appear.

To turn it off, in your own config file:

```jsonc
"secrets": { "scrub": false }
```

or set `SHAI_SECRET_SCRUB=0` (also `false`, `off`, `no`) in the environment, which wins over the file. The variable is read when the session's client is created, not again afterwards. With debug logging on, a request that had values replaced logs how many and the names of the variables they came from, never the values. A `secrets` section that is invalid or given twice leaves scrubbing on, and a config pulled from a URL cannot turn it off. A provider's `env_vars` cannot set `SHAI_SECRET_SCRUB` either: the entry is not exported. When `shai serve` starts, the startup config's setting applies before any session, named or not. A named agent started by the TUI or headlessly, outside `shai serve`, does not read the primary config's `secrets` section, so it never turns scrubbing off itself; the process-wide setting is whatever the config applied last says.

Limits: a secret the rules above do not know (a short value, one in a variable whose name does not look like a credential, one that is not in a well-known shape) is sent as it is. A reply that is streamed is passed on as it arrives, and placeholders in it are not put back. A secret that a tool call writes to disk in a changed form (encoded, split) is no longer recognised. A modified form of a configured address is not necessarily hidden, even when the address itself is: a URL built from it with a path inserted before a token-like path segment does not hold the remembered text, and that segment is not remembered on its own. In tool-call arguments that are not read as JSON, a secret written with JSON escapes (`\u0044...`) is found only in a string whose escapes can all be read. When the model writes a placeholder with JSON escapes (`\u005f_SHAI_SECRET_1__`), the arguments are parsed and written out again to put the value back: object keys come out sorted, and an integer above the `u64` range becomes a floating-point number. A secret written as a bare number is sent as a string placeholder. If putting a value back would make two keys of an object the same, the arguments are handled as written. Arguments with a plain placeholder, or with escapes but no escaped placeholder, are kept as written. A placeholder never reveals anything about the secret: it is a counter. A placeholder the model has seen in the request it answers is one it can put into a tool call, so content it reads, such as a tool result or a web page, can still steer it to use that placeholder. The tool it runs receives the real value, so tool access can expose a secret through transformed output: a command that prints the value as separated digits, encoded or split returns text in which the secret is no longer recognised, and the provider can put it back together. The setting that turns scrubbing off and the values remembered from the config are shared by the whole process, so in `shai serve` they apply to every session. Values remembered from the config are only ever added. The on/off setting is whatever the config applied last says: a session whose config has `"secrets": { "scrub": false }` turns scrubbing off for every session, until a config is applied again.

## LLM HTTP client environment variables

`ChatClient` (Mistral, OpenRouter, OrcaRouter, and other providers built on it) reads these process environment variables when constructing its HTTP client:

| Variable | Default | Meaning |
|----------|---------|---------|
| `SHAI_LLM_CONNECT_TIMEOUT_SECS` | `10` | Maximum time to establish a TCP/TLS connection to the provider. Invalid or zero values fall back to the default. |
| `SHAI_LLM_READ_TIMEOUT_SECS` | `300` | Idle timeout between successive reads on a connection (including time to first response byte). Each successful read resets the timer, so long SSE streams are not cut off merely for running many minutes. Invalid or zero values fall back to the default. |

## Management

The auth configuration is managed via the `shai auth` interactive wizard:

```bash
shai auth
```

You can also run auth from within the TUI using the `/auth` slash command — this will save your current conversation context and restart the agent with the new provider settings.
