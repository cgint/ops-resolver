# pi-bash-guardrails Specification

## Purpose
Reduce the risk of unsafe operations when using pi-coding-agent for ops work by enforcing allowlisted command patterns at the Pi tool boundary (especially for `bash` calls involving `kubectl`). This is intended to prevent both accidental misuse and model-driven escalation via shell features.

## ADDED Requirements

### Requirement: Restrict kubectl usage invoked via Pi bash
When the Pi agent attempts to execute shell commands that invoke `kubectl`, the system SHALL restrict execution to a read-only allowlist of kubectl command prefixes.

#### Scenario: Allow read-only kubectl get
- **WHEN** the agent executes a bash command starting with `kubectl get`
- **THEN** the command SHALL be permitted to execute

#### Scenario: Block kubectl delete
- **WHEN** the agent executes a bash command starting with `kubectl delete`
- **THEN** the command SHALL be blocked with an explanation of the allowed prefixes

### Requirement: Restrict shell meta characters in kubectl-related bash commands
For kubectl-related bash commands, the system SHALL block common shell meta characters that enable command chaining or redirection.

#### Scenario: Block chained commands
- **WHEN** a kubectl-related bash command contains `;` OR `&&` OR `||`
- **THEN** the command SHALL be blocked

#### Scenario: Block command substitution
- **WHEN** a kubectl-related bash command contains `$(` OR backticks
- **THEN** the command SHALL be blocked

### Requirement: Allowlisted post-processing pipeline for kubectl output
If a kubectl-related bash command uses a pipeline (`|`), the system SHALL only allow a small set of post-processing commands.

#### Scenario: Allow kubectl piped to sort
- **WHEN** a kubectl-related bash command pipes output to `sort`
- **THEN** the command SHALL be permitted to execute

#### Scenario: Block kubectl piped to non-allowlisted command
- **WHEN** a kubectl-related bash command pipes output to a command that is not allowlisted
- **THEN** the command SHALL be blocked with a message listing the allowlisted post-processing commands

### Requirement: Clear user-facing reason on block
When a command is blocked by guardrails, the system SHALL return a clear reason and a safe alternative suggestion.

#### Scenario: Block returns actionable reason
- **WHEN** a kubectl delete command is blocked
- **THEN** the response SHALL include the exact rule that was violated AND at least one safe alternative (e.g. use `kubectl get`/`describe`)
