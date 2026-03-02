# pi-agent-skills-integration Specification

## Purpose
TBD - created by archiving change add-pi-agent-skills. Update Purpose after archive.
## Requirements
### Requirement: Local Skill Location
The system SHALL place all Pi skill definitions in the project-local `.pi/skills/` directory.

#### Scenario: Verify Skill Directory Structure
- **WHEN** the project root is inspected
- **THEN** a `.pi/skills/` directory SHALL exist containing subdirectories for each individual skill.

### Requirement: Skill Definition Content
Each skill SHALL include a `SKILL.md` file following the Agent Skills specification, including `name` and `description` in the YAML frontmatter.

#### Scenario: Validating Skill Frontmatter
- **WHEN** `.pi/skills/ops-k8s-shell/SKILL.md` is read
- **THEN** it SHALL contain `name: ops-k8s-shell` and a clear `description`.

### Requirement: CLI Bridge for Python Tools
The system SHALL provide a CLI bridge that allows the Pi agent's `bash` tool to invoke Ops Resolver Python tools from the command line.

#### Scenario: Invoke Tool via Bridge
- **WHEN** the Pi agent executes `uv run python src/pi_skill_bridge.py k8s "kubectl get pods"`
- **THEN** the bridge SHALL pass the command to the `kubectl_shell` function AND return the resulting output to stdout.

### Requirement: Restricted Tool Safety
The CLI bridge MUST enforce the same safety restrictions as the original Python tools (e.g., prefix-based filtering for kubectl commands).

#### Scenario: Block Forbidden Command
- **WHEN** the bridge is invoked with a non-permitted command like `k8s "kubectl delete pod ..."`
- **THEN** it SHALL return an error message indicating that the command is restricted.

### Requirement: Support for All Ops Resolver Tools
The skill set SHALL provide access to Kubernetes, GCP Logging, and OpsGenie tools.

#### Scenario: GCP Logging Skill Access
- **WHEN** the `ops-gcloud-logs` skill is used
- **THEN** it SHALL provide instructions on how to use the `uv run python src/pi_skill_bridge.py gcloud ...` bridge to fetch AI-filtered logs.

