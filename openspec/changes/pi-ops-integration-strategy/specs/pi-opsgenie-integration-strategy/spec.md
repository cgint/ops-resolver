# pi-opsgenie-integration-strategy Specification

## Purpose
Define a consistent, environment-aware interface for interacting with OpsGenie from pi-coding-agent.

The interface must work for:
- **Developer laptops** where required access and CLIs are typically pre-configured.
- **Server/container runtimes** where CLI tooling and credentials may not be present and API-based integration is preferred.

## ADDED Requirements

### Requirement: Provide a shell-invokable interface for OpsGenie operations
The system SHALL provide a shell-invokable way to perform common OpsGenie operations (list alerts, fetch alert details, add an analysis note) for local developer usage.

#### Scenario: List alerts via CLI
- **WHEN** a developer invokes the documented CLI command to list alerts
- **THEN** the system SHALL return a human-readable list of alerts

#### Scenario: Add analysis note via CLI
- **WHEN** a developer invokes the documented CLI command to add an analysis note to an alert
- **THEN** the note SHALL be attached to the alert AND the alert SHALL be tagged as analysed

### Requirement: Provide an API-based interface suitable for server/container runtimes
The system SHALL support an API-based integration path that does not rely on installing an external OpsGenie CLI.

#### Scenario: Missing CLI still allows OpsGenie operations
- **WHEN** the OpsGenie CLI is not available in PATH
- **THEN** the system SHALL still be able to perform list/get/note operations via the API integration path

### Requirement: Write operations require explicit confirmation
The system MUST require an explicit confirmation step for write operations (e.g. adding notes/tags) to prevent accidental changes.

#### Scenario: Dry-run by default
- **WHEN** a user requests adding an analysis note without confirmation
- **THEN** the system SHALL return a dry-run description of what would be changed

#### Scenario: Confirmed write
- **WHEN** a user repeats the request with confirmation enabled
- **THEN** the system SHALL perform the write operation

### Requirement: Clear credential requirements
The system SHALL document required credentials and provide clear error messages if they are missing.

#### Scenario: Missing GENIE_KEY
- **WHEN** an OpsGenie operation is invoked without required credentials
- **THEN** the system SHALL return an error message explaining how to provide credentials
