# Technical Design: Integrating OpsGenie Alert Management

## Context
"Ops Resolver" is a ReAct-style agent using DSPy for reasoning. It currently supports `kubectl` and `gcloud logging`. To extend its diagnostic capabilities, we need to integrate OpsGenie tools. We will port existing, verified tool logic from the `react-tooling` project, ensuring compatibility with the current DSPy/FastAPI/Socket.IO setup.

## Goals / Non-Goals

**Goals:**
- Port the three core OpsGenie tools: `fetch_alerts`, `fetch_single_alert`, and `update_alert`.
- Maintain the "read-only/safe" philosophy by primarily fetching information and only updating via notes/tags (no alert deletion/closing).
- Ensure tools stream their output correctly to the Web UI.
- Surface tool availability (especially OpsGenie) early: the Web UI SHOULD list tool sections and gray out unavailable tools with a clear reason (e.g. missing `GENIE_KEY`), and the CLI SHOULD print an availability summary on startup.
- Use the official `opsgenie-sdk` for reliable API interaction.

**Non-Goals:**
- Implementing full OpsGenie configuration management.
- Modifying existing agent reasoning logic (DSPy signatures).
- Supporting other on-call providers (e.g., PagerDuty) in this change.

## Decisions

### 1. Consolidated Tool File
We will create `src/tool_opsgenie.py` to house both the high-level tool functions and the SDK wrapper logic.
- **Rationale**: While `react-tooling` split these, for this project's scale, a single file reduces import complexity and keeps OpsGenie-specific logic contained.

### 2. Integration with DSPy
The tools will be exposed as simple Python functions and registered in the `ReAct` agent in `src/main_dspy.py` and `src/web_server.py`.
- **Rationale**: This is the established pattern in the codebase for `kubectl_shell` and `gcloud_logging_read_command`.

### 3. Use of Pandas for Formatting
We will include `pandas` as a dependency.
- **Rationale**: The existing `react-tooling` logic uses `pandas` for efficient JSON serialization and date manipulation (adding human-readable strings). This is proven code that we want to reuse with minimal modification.

## Risks / Trade-offs

- **[Risk] Missing `GENIE_KEY`** → **Mitigation**: Add clear error handling in the tool initialization that explains the missing environment variable. The agent should gracefully report that the tool is unavailable if the key is missing.
- **[Risk] API Rate Limiting** → **Mitigation**: The current implementation uses a `ThreadPoolExecutor` with a low number of workers (`max_workers=2`) to avoid overwhelming the API, mirroring the safe approach in `react-tooling`.
- **[Risk] Large Alert Payloads** → **Mitigation**: Maintain the `max_alerts` limit (default 10) to prevent token window overflow in the LLM.
