# Technical Design: Exposing Ops Resolver as Pi Agent Skills

## Context
The "Pi Coding Agent" environment discovers skills from project-local `.pi/skills/` directories (see pi docs `docs/skills.md`). A skill is a directory containing a `SKILL.md` with required frontmatter (`name`, `description`).

In this repository, the Ops Resolver capabilities already exist as importable Python tool functions under `src/` and are currently primarily orchestrated via a DSPy ReAct loop (e.g. in `src/web_server.py`).

We want Pi to be able to use the *same* underlying tool logic directly, without running the separate ops-resolver ReAct loop.

## Goals / Non-Goals

### Goals
- Provide **project-local** Pi skills (committed to this repo) for:
  - Kubernetes (restricted kubectl shell)
  - GCP Logging (AI-filtered log retrieval)
  - OpsGenie (alert fetch/update)
- Reuse **existing** tool implementations in `src/tool_*.py`.
- Ensure safety restrictions remain enforced (e.g. kubectl prefix allowlist).
- Make invocation easy for Pi via its built-in `bash` tool.

### Non-Goals
- Do **not** rewrite tools as Node.js or standalone bash.
- Do **not** change the global pi installation.
- Do **not** duplicate core tool logic inside the skill folders.

## Key Decisions

### 1) Unified CLI bridge script (recommended)
We will implement a single Python CLI entry point:

- `src/pi_skill_bridge.py`

This script will:
- parse CLI args (using `argparse`)
- import and call the existing tool functions:
  - `tool_shell.kubectl_shell(command: str) -> str`
  - `tool_gcloud_log_agent_filter.gcloud_logging_read_command(...) -> str`
  - `tool_opsgenie.opsgenie_fetch_alerts_tool(...) -> str`
  - `tool_opsgenie.opsgenie_fetch_single_alert_tool(...) -> str`
  - `tool_opsgenie.opsgenie_update_alert_tool(...) -> str`
- print the returned tool output to stdout
- return a non-zero exit code on invalid arguments (and keep tool-level errors as tool output strings, consistent with existing tools)

**Rationale**
- Avoids duplicating tool logic.
- Keeps safety checks centralized (kubectl allowlist remains in `kubectl_shell`).
- Keeps behavior consistent with the ops-resolver ReAct loop, which already calls these functions.

### 2) Skills are documentation + lightweight wrappers
We will create three skill directories under `.pi/skills/`:

- `.pi/skills/ops-k8s-shell/`
- `.pi/skills/ops-gcp-logs/`
- `.pi/skills/ops-genie/`

Each contains a `SKILL.md` that:
- documents what the capability is
- provides copy/paste commands that invoke the bridge via `uv run`:
  - `uv run python src/pi_skill_bridge.py ...`

Optionally (convenience only), a skill may include a tiny shell wrapper script (e.g. `k8s.sh`) that calls the bridge. These wrappers must not re-implement tool logic.

**Rationale**
Pi skills are primarily instruction/documentation artifacts. The execution is done via Pi’s existing ability to run commands (`bash` tool).

### 3) Run via `uv run`
All skill instructions will recommend `uv run python ...`.

**Rationale**
This repo has `uv.lock`; using `uv run` ensures the correct dependencies (DSPy, google-cloud-logging, opsgenie-sdk, etc.) are used.

## Command Interface (bridge)
Proposed CLI shape (exact flags may be refined during implementation):

- Kubernetes:
  - `uv run python src/pi_skill_bridge.py k8s "kubectl get pods -A"`
- GCP logs:
  - `uv run python src/pi_skill_bridge.py gcp-logs --project-id <id> --query <q> --start <iso> --end <iso> --goal <text>`
- OpsGenie:
  - `uv run python src/pi_skill_bridge.py opsgenie list --max-alerts 10`
  - `uv run python src/pi_skill_bridge.py opsgenie get --alert-id <uuid>`
  - `uv run python src/pi_skill_bridge.py opsgenie note --alert-id <uuid> --note "..."`

## Risks / Trade-offs
- **Path sensitivity**: skills use paths relative to repo root.
  - Mitigation: document that the repo root is the working directory (user confirmed no ancestor discovery needed).
- **Shell injection / dangerous kubectl**: `kubectl_shell()` uses `subprocess.run(..., shell=True)`.
  - Mitigation: keep existing allowlisted command prefixes, and never bypass the function.
- **Env requirements**:
  - OpsGenie needs `GENIE_KEY`.
  - GCP logs need GCP auth in environment.

## Alternatives Considered
- **Separate wrapper Python files inside each skill folder**: rejected because it duplicates argument parsing/maintenance.
- **Export tools as standalone executables**: unnecessary; the tools are already importable functions.
