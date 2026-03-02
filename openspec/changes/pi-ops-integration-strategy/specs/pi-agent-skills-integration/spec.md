## ADDED Requirements

### Requirement: Skill integration purpose is documented
The system SHALL document the purpose of the pi-agent skill integration and its intended usage context (developer laptop first, with a path to server/container execution).

#### Scenario: Purpose statement exists
- **WHEN** the `pi-agent-skills-integration` specification is read
- **THEN** it SHALL include a non-TBD purpose statement describing why the skills exist and how they are intended to be used

### Requirement: Bridge supports both quoted and argv-style kubectl commands
The CLI bridge SHALL accept kubectl commands both as a single quoted string and as multiple argv tokens to reduce quoting/escaping friction.

#### Scenario: Quoted command works
- **WHEN** the bridge is invoked with `k8s "kubectl get pods -A"`
- **THEN** the bridge SHALL execute the kubectl command via the restricted kubectl tool

#### Scenario: Argv-style command works
- **WHEN** the bridge is invoked with `k8s kubectl get pods -A`
- **THEN** the bridge SHALL execute the same kubectl command via the restricted kubectl tool

## MODIFIED Requirements

### Requirement: Support for All Ops Resolver Tools
The skill set SHALL provide access to Kubernetes, GCP Logging, and OpsGenie tools.

#### Scenario: GCP Logging Skill Access
- **WHEN** the `ops-gcp-logs` skill is used
- **THEN** it SHALL provide instructions on how to use the `uv run python src/pi_skill_bridge.py gcp-logs ...` bridge to fetch AI-filtered logs
