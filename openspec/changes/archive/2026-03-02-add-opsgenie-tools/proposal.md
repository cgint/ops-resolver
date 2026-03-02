# Why and What: Enabling OpsGenie Alert Analysis in Ops Resolver

## Why

### Summary
The "Ops Resolver" currently lacks the ability to directly interact with OpsGenie. To provide a more complete DevOps investigation experience, the agent needs to be able to fetch, inspect, and update OpsGenie alerts, mirroring capabilities already present in other parts of the ecosystem (like `react-tooling`).

### Original user request (verbatim)
"now check /Users/christian.gintenreiter/dev/react-tooling for topic "OpsGenie" and what tools are made available to that special section of that agentic system - as we need to be able to gather information on the OpsGenie-Tools that are available t o that other agent so we can make it available in here as well"

## What Changes
- **New Tooling**: Integration of OpsGenie alert management tools into the Ops Resolver agent.
- **Alert Fetching**: Ability to list open, unacknowledged alerts (priority P3+).
- **Alert Inspection**: Ability to fetch full details for a specific alert ID.
- **Alert Interaction**: Ability to add notes to alerts and tag them as "analysed" by the agent.
- **UX (Tool visibility & availability)**: The UI and CLI SHOULD surface which tools are available, and clearly indicate when OpsGenie tools are unavailable because `GENIE_KEY` is not set.
- **Infrastructure**: Addition of `opsgenie-sdk` and `pandas` as dependencies.

## Capabilities

### New Capabilities
- `opsgenie-integration`: Core capability for interacting with the OpsGenie API, including fetching, reading, and updating alerts.

### Modified Capabilities
<!-- No existing capabilities are having their requirements changed; this is a pure addition. -->

## Impact
- **Dependencies**: Adds `opsgenie-sdk` and `pandas` to `pyproject.toml`.
- **Agent Configuration**: `src/main_dspy.py` and `src/web_server.py` will be updated to register the new OpsGenie tools.
- **Environment**: Requires `GENIE_KEY` to be configured in the runtime environment.
- **New Files**: Creates `src/tool_opsgenie.py` to house the tool logic.
