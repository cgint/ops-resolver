# Make ops tooling in Pi safer and more ergonomic across local and server runtimes

## Context

### Current state (what exists today)
- The repo already exposes ops-resolver functionality to **pi-coding-agent** via **project-local skills** in `.pi/skills/*`.
- Execution is done by shelling out from Pi using `bash` to:
  - `uv run python src/pi_skill_bridge.py ...`
- The bridge delegates to existing Python tool implementations:
  - `src/tool_shell.py:kubectl_shell()` (restricted prefix allowlist)
  - `src/tool_gcloud_log_agent_filter.py:gcloud_logging_read_command()`
  - `src/tool_opsgenie.py:*`
- There is an existing Pi extension precedent (outside this repo) for Atlassian integrations:
  - `~/.local/bin/data-dir-agents/manual/pi-agent/extensions/atlassian-reader.ts`
  - `~/.local/bin/data-dir-agents/manual/pi-agent/extensions/atlassian-writer.ts`

### Observed pain points
1) **Quoting / multi-shell complexity**
   - Commands travel through multiple quoting layers (Pi → shell → `uv` → Python → `subprocess.run(..., shell=True)`), which makes pipelines fragile.
   - Example symptom: `awk` scripts like `awk '$5>0'` can fail if `$5` gets expanded by an intermediate shell, leaving awk with `>0`.

2) **Safety gap for piped commands**
   - `kubectl_shell()` checks only `command.startswith(<allowed-prefix>)` and then executes with `shell=True`.
   - A command starting with `kubectl get ... | <anything>` passes the prefix check, which can unintentionally allow arbitrary shell execution after the pipe.

3) **The model can bypass wrappers**
   - Even if we provide safe skills/bridges, the model still has access to the generic `bash` tool and can choose to run commands directly.

### Runtime assumptions we must support
- **Local developer laptop (near-term)**: kube context, GCP auth (ADC), and OpsGenie credentials are already set up.
- **Server/container runtime (future)**: these credentials and CLIs may not exist; API-based integrations become more important and auth must be provisioned explicitly.

## Goals / Non-Goals

**Goals:**
- Provide a clear strategy for ops integrations in Pi: skills vs extensions vs CLI wrappers.
- Reduce the blast radius of ops commands by shaping the environment (guardrails at the Pi tool boundary).
- Keep local developer experience “zero friction” (Laptop Test) while keeping a path to server/container execution.
- Make OpsGenie access work reliably both locally and in potential server environments.

**Non-Goals:**
- Rewriting all existing Python tools into TypeScript.
- Building a full remote “ops server” in this change.
- Implementing new kubectl functionality beyond read-only inspection.

## Decisions

### Decision 1: Keep Python tooling as the source of truth for kubectl/GCP log logic (for now)
**Why**: The Python tools already exist, are tested, and match current ops-resolver behavior.

**Alternative(s)**
- Reimplement all tools in a Pi extension (TypeScript). Rejected for now due to duplication and higher maintenance.

### Decision 2: Add Pi extension guardrails that intercept `bash` tool calls (environment shaping)
**Why**: This reduces reliance on “the model will choose the safe wrapper”. Guardrails should be enforced at the tool boundary.

**Approach (proposed)**
- Implement a project-local extension in `.pi/extensions/` that listens to `tool_call` events.
- If a `bash` command includes `kubectl` (or starts with it), block it unless it matches an allowlist.
- For piped commands, restrict post-processing commands to a small allowlist (e.g. `grep`, `sort`, `head`, `tail`, `awk`, `jq`) and disallow shell meta (`;`, `&&`, `||`, backticks, `$(`, redirections, `xargs`, etc.).

**Alternative(s)**
- Enforce restrictions only in `kubectl_shell()` (Python). Helpful but insufficient because it does not control direct `bash` usage.

### Decision 3: Prefer kubectl-native sorting/filtering to reduce quoting fragility
**Why**: Many analysis tasks (e.g. “pods with restarts”) can be done with `kubectl get ... --sort-by=...` and structured output (`-o json`, `-o jsonpath`, `-o custom-columns`) instead of pipelines that require complex quoting.

**Alternative(s)**
- Allow arbitrary pipes with robust quoting guidance. Rejected because it increases both fragility and security risk.

### Decision 4: OpsGenie integration depends on runtime: API-first in server, CLI acceptable locally
We will document and evaluate two viable modes:
- **API mode (TypeScript extension tool)**: best for server/container where we control runtime and can provide credentials.
- **CLI mode (shell-first)**: acceptable for local developer machines if a known CLI tool exists and is consistently installed.

This change captures the strategy and requirements; implementation choice can be finalized after we locate/evaluate the “outdated OpsGenie CLI tool” and determine whether it is maintainable.

## Risks / Trade-offs

- **[Risk] Over-restricting `bash` breaks normal development workflows** → Mitigation: scope guardrails to kubectl and/or provide an explicit “ops mode” toggle.
- **[Risk] Allowlisting pipelines is hard to get right** → Mitigation: encourage kubectl-native filters/sorting; keep pipe allowlist minimal; block shell meta characters.
- **[Risk] Local-only assumptions don’t translate to server runtime** → Mitigation: document required credentials and prefer API-based integrations when moving to server/container.
- **[Risk] Multiple integration surfaces (skills + extension + bridge) create confusion** → Mitigation: publish a single “recommended path” per runtime (local vs server) and keep docs in sync.

## Migration Plan
- Phase 1 (local dev): add guardrails + docs, validate on developer machines.
- Phase 2 (server/container): switch to API-first integrations where CLIs are not reliable; provision auth explicitly.

## Open Questions
- Where is the “outdated OpsGenie CLI tool” located (path, install method, supported endpoints)?
- Should guardrails apply only to `kubectl` or to all `bash` commands in ops sessions?
- Do we require dry-run/confirm semantics for write operations (OpsGenie note/tag) across all modes?
