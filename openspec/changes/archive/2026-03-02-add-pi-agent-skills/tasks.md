# Implementation Tasks: Integrating Pi Agent Skills

## 1. Setup

- [ ] 1.1 Create the project-local skill directory: `.pi/skills/`.
- [ ] 1.2 Review existing test setup and decide where to add bridge tests (expected: `tests/`).

## 2. CLI Bridge Implementation

- [ ] 2.1 Create `src/pi_skill_bridge.py`.
  - Imports and calls existing tools:
    - `tool_shell.kubectl_shell()`
    - `tool_gcloud_log_agent_filter.gcloud_logging_read_command()`
    - `tool_opsgenie.opsgenie_fetch_*()` / `opsgenie_update_*()`
- [ ] 2.2 Implement `argparse` CLI with subcommands:
  - `k8s <command>`
  - `gcp-logs --project-id --query --start --end --goal`
  - `opsgenie list|get|note ...`
- [ ] 2.3 Ensure the bridge does not bypass tool-level safety (kubectl allowlist must remain enforced by `kubectl_shell`).

## 3. Skill Definition Creation

- [ ] 3.1 Create `.pi/skills/ops-k8s-shell/SKILL.md` (frontmatter name must match dir name).
  - Provide `uv run python src/pi_skill_bridge.py k8s "kubectl ..."` usage examples.
- [ ] 3.2 Create `.pi/skills/ops-gcp-logs/SKILL.md`.
  - Provide example `gcp-logs` invocation.
- [ ] 3.3 Create `.pi/skills/ops-genie/SKILL.md`.
  - Document `GENIE_KEY` requirement and list/get/note examples.
- [ ] 3.4 (Optional convenience) Add tiny wrapper scripts under the skill folders (must only call the bridge; no re-implementation).

## 4. Verification and Testing

- [ ] 4.1 Add tests for `src/pi_skill_bridge.py` (pytest).
  - Validate parsing and routing to the right underlying tool function.
  - Validate kubectl disallowed prefix errors propagate.
- [ ] 4.2 Manual verification: invoke `uv run python src/pi_skill_bridge.py --help` and each subcommand `--help`.
- [ ] 4.3 Manual verification (env-dependent):
  - `k8s` command against a configured kubecontext.
  - `gcp-logs` against a configured GCP project.
  - `opsgenie` against a configured `GENIE_KEY`.
- [ ] 4.4 Verification in Pi: ensure skills appear at startup and can be loaded via `/skill:<name>`.

## 5. Final User Verification

- [ ] 5.1 User confirms Pi can use the new skills to perform Kubernetes, GCP, and OpsGenie operations directly.
