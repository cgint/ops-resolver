# Implementation Tasks: OpsGenie Tool Integration

## 1. Setup and Dependencies

- [x] 1.1 Update `pyproject.toml` to include `opsgenie-sdk` and `pandas` as dependencies.
- [x] 1.2 Run `uv sync` to install the new dependencies.
- [x] 1.3 Review existing codebase for TDD patterns and identify where new tests should be added.

## 2. Core Implementation

- [x] 2.1 Create `src/tool_opsgenie.py` and implement the SDK configuration and helper functions (ported from `react-tooling`).
- [x] 2.2 Implement `opsgenie_fetch_alerts_tool` with filtering for open/unacknowledged/P3+ alerts.
- [x] 2.3 Implement `opsgenie_fetch_single_alert_tool` for detailed alert retrieval.
- [x] 2.4 Implement `opsgenie_update_alert_tool` for adding notes and the `ops-agent-analysed` tag.

## 3. Agent Integration

- [x] 3.1 Register the new OpsGenie tools in the `ReAct` agent in `src/main_dspy.py`.
- [x] 3.2 Register the new OpsGenie tools in the `ReAct` agent in `src/web_server.py`.

## 4. Verification and Testing

- [x] 4.1 Create unit tests for the OpsGenie tools following the project's TDD practices.
- [x] 4.2 Verify that the tools handle missing `GENIE_KEY` gracefully with a clear error message.
- [x] 4.3 Verify tool output streaming in the Web UI (if a mock environment is available).

## 5. Final User Verification

- [x] 5.1 Final verification by the user: Confirm that the agent can successfully list alerts, get alert details, and update an alert with a note.

## 6. UX: Tool Visibility & Availability

- [x] 6.1 Web UI: Add a "Tools / Capabilities" section listing available tool groups (Kubernetes, GCP Logging, OpsGenie).
- [x] 6.2 Web UI: Gray out OpsGenie tools and show a message when `GENIE_KEY` is not set.
- [x] 6.3 Web server: Emit a capabilities/availability event on connect so the UI can render availability without trial-and-error.
- [x] 6.4 CLI: Print a short tool availability summary on startup (including OpsGenie availability based on `GENIE_KEY`).
