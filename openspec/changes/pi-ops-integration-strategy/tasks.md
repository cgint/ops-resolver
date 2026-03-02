## 1. Inventory + decisions (local dev vs server/container)

- [ ] 1.1 Gather information about the existing “outdated OpsGenie CLI tool” (where it lives, how to install, what commands it supports) and document findings in this change (design/spec notes as needed)
- [ ] 1.2 Review current Pi integration surfaces in this repo (`.pi/skills/*`, `src/pi_skill_bridge.py`, tests) and summarize what exists vs what is missing (update this change’s artifacts if needed)
- [ ] 1.3 Decide the recommended OpsGenie integration path per runtime (developer laptop vs server/container): CLI-first vs API-first (record decision + rationale)

## 2. Bash/kubectl guardrails (environment shaping)

- [ ] 2.1 Identify the minimal allowed kubectl prefixes and post-processing commands needed for common investigations (pods with restarts, recent errors, etc.)
- [ ] 2.2 Add a project-local Pi extension that intercepts `bash` tool calls and enforces `pi-bash-guardrails` requirements (TDD: add tests for the command validation logic if feasible)
- [ ] 2.3 Ensure guardrails do not break normal development workflows (scope to kubectl or provide an explicit “ops mode” toggle)

## 3. OpsGenie integration implementation (follow chosen strategy)

- [ ] 3.1 If CLI mode: add documented CLI wrappers/commands that the Pi agent can invoke consistently (and ensure clear credential/error messaging)
- [ ] 3.2 If API mode: add a Pi extension tool that performs list/get/note operations via the OpsGenie API and enforces dry-run/confirm semantics for write operations

## 4. Verification

- [ ] 4.1 Verify guardrails: allowed `kubectl get/logs/describe` works and disallowed commands (e.g. `kubectl delete`, shell chaining) are blocked with a clear reason
- [ ] 4.2 Verify the chosen OpsGenie integration (CLI or API) works for list/get/note and fails gracefully when credentials are missing
- [ ] 4.3 Verify the existing skill-based workflow still works (or update docs if superseded)

## 5. Final verification by the user

- [ ] 5.1 User verifies on a developer laptop: Pi can run safe kubectl investigations without quoting surprises and without allowing unsafe operations
- [ ] 5.2 User verifies OpsGenie workflow in Pi matches the chosen strategy (CLI or API) and that write operations require explicit confirmation
