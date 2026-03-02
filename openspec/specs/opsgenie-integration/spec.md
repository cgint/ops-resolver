# opsgenie-integration Specification

## Purpose
TBD - created by archiving change add-opsgenie-tools. Update Purpose after archive.
## Requirements
### Requirement: Fetching Unacknowledged Alerts
The system SHALL provide a mechanism to fetch open, unacknowledged alerts from OpsGenie with a priority of P3 or higher.

#### Scenario: Successful Alert Fetch
- **WHEN** the `opsgenie_fetch_alerts_tool` is called with `max_alerts=10`
- **THEN** the system SHALL return a JSON-formatted list of alerts matching the query `status: open priority>=P3` and `acknowledged: false`.

### Requirement: Single Alert Detail Retrieval
The system SHALL allow retrieving the full details of a specific OpsGenie alert by its ID.

#### Scenario: Fetch Alert by ID
- **WHEN** the `opsgenie_fetch_single_alert_tool` is called with a valid `alert_id`
- **THEN** the system SHALL return the complete detail object for that alert in JSON format.

### Requirement: Updating Alerts with Analysis Notes
The system SHALL allow adding a note to an existing OpsGenie alert and automatically tagging it as "analysed" by the agent.

#### Scenario: Update Alert Note and Tag
- **WHEN** the `opsgenie_update_alert_tool` is called with a valid `alert_id` and a `note` string
- **THEN** the system SHALL add the note to the alert AND add the tag `ops-agent-analysed` to the alert's tag list.

### Requirement: Graceful Failure on Missing Credentials
The system SHALL handle the absence of the `GENIE_KEY` environment variable gracefully.

#### Scenario: Missing API Key
- **WHEN** any OpsGenie tool is called AND the `GENIE_KEY` environment variable is not set
- **THEN** the system SHALL return a clear error message explaining that the OpsGenie API key is required but missing.

### Requirement: Tool Availability Visibility (UX)
The system SHALL clearly indicate whether OpsGenie tools are available before the user attempts to use them.

#### Scenario: OpsGenie Tools Unavailable
- **WHEN** the Web UI is loaded OR the CLI starts AND `GENIE_KEY` is not set
- **THEN** the system SHALL present OpsGenie tools as unavailable (e.g. gray out a tool section) and display a clear message that `GENIE_KEY` must be set to enable OpsGenie.

