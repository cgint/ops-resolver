# Reduce friction and risk when running ops tooling from pi-coding-agent

## Why

### Summary
We now have project-local Pi skills that expose ops-resolver capabilities via `uv run python ...`, but the current approach has rough edges (multi-layer shell quoting issues, safety gaps when commands include pipes, and the model can still choose to run unrestricted `bash`). We need a clearer integration strategy (skills vs Pi extensions vs pure CLI) that works well for developers on laptops today and can evolve to a server/container environment later.

### Original user request (verbatim)
"there is an outdated opsgenie cli tool that we could reuse so that the interface is pure shell for the coding-agent environment and we provide interfaces purely on cli - would be an option - will depend on where we run it - currently the idea is to run this tooling on the local machine of developers where lots of access is already set-up and working which we would have to establish in a server-environment where we would most likely also need to access apis more than running cli tools in the container"

## What Changes

- Create an explicit **integration strategy** for ops tooling in Pi, covering:
  - When to use **Pi skills** (documentation + CLI usage),
  - when to use **Pi extensions** (native tools registered via `pi.registerTool()`),
  - and when to use **pure CLI wrappers** (shell-first interfaces).
- Specify and prototype **environment shaping / guardrails** so the model cannot easily execute unsafe or unintended commands through the generic `bash` tool.
  - Initial focus: kubectl usage (read-only) and safe post-processing (e.g., `sort`, `grep`, `awk`) without opening a general shell escape hatch.
- Decide how to expose OpsGenie functionality in Pi:
  - Option A: a Pi extension that calls the OpsGenie API directly (TypeScript),
  - Option B: reuse an existing (currently “outdated”) OpsGenie CLI so the interface stays shell-first,
  - with a clear recommendation depending on runtime (developer laptop vs server/container).
- Update the existing skill/spec documentation so it accurately reflects what exists today (and what remains TBD).

## Capabilities

### New Capabilities
- `pi-bash-guardrails`: Restrict/shape how Pi’s `bash` tool can be used for ops work (especially kubectl) to reduce blast radius and avoid unsafe command execution.
- `pi-opsgenie-integration-strategy`: Define supported ways to interact with OpsGenie from Pi across environments (local dev vs server/container), including write-operation confirmation/dry-run expectations.

### Modified Capabilities
- `pi-agent-skills-integration`: Clarify the purpose and requirements of the existing skill-based integration and document known limitations (e.g., quoting/pipeline safety) plus the planned evolution path.

## Impact

- **Pi runtime behavior**: may introduce extension-based interception/guardrails for `bash` tool calls.
- **Project docs/specs**: updates under `openspec/specs/*` to capture the integration contract and decisions.
- **Developer workflow**: local-machine-first assumptions (ADC/GCP auth, kube contexts, `GENIE_KEY`) must be documented; future server/container execution will require explicit auth provisioning.
