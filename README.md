# Ops Resolver

Ops Resolver is a small ReAct-style DevOps assistant for **Kubernetes + GCP** investigations.

You provide a **mission** (for example: “why are pods restarting?”, “list running pods”, “what are the max pods per node pool?”). The agent then iteratively:
- inspects your cluster via a **restricted (read-only) set of `kubectl` commands**
- queries **Google Cloud Logging** and uses an LLM to **filter/summarize only goal-relevant log facts**
- produces a final, human-readable answer and saves run artifacts under `./logs/`

## What you can expect

- **CLI mode** for terminal-driven investigations.
- **Web UI mode** (local FastAPI + Socket.IO) that streams:
  - which tools ran
  - their arguments
  - their raw outputs
  - the final answer (rendered as Markdown)
- A saved markdown “final answer” file per run in `./logs/`.

## Interfaces

### CLI
- Entrypoint: `src/main_dspy.py`
- Supports:
  - optional GCP project / cluster context selection
  - interactive follow-up questions
  - resuming from previous `*.final_answer.md` runs (conversation history)

### Web UI
- Backend: `src/web_server.py`
- Frontend: `web/`

## Tools the agent can use (high level)

1) **kubectl tool** (cluster inspection)
- Implemented in: `src/tool_shell.py`
- Allowed command prefixes:
  - `kubectl get`, `kubectl describe`, `kubectl logs`
  - `kubectl config get-`, `kubectl config view`

2) **GCP Logging tool** (log retrieval + AI filtering)
- Implemented in: `src/tool_gcloud_log_agent_filter.py`
- Fetches logs from Google Cloud Logging for a given filter + time range, then processes results in pages and returns only goal-relevant facts.

## Requirements (high level)

- Python 3.11 (see `pyproject.toml`)
- `kubectl` configured to access your target cluster
- GCP authentication and permission to read logs for the target project
- LLM access as configured for DSPy / Vertex AI in your environment

## Packaging

- `package_web_server.sh` builds a single-file executable for the Web UI using PyInstaller (and bundles `web/` assets).
