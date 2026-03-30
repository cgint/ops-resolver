# Ops Resolver

Ops Resolver is an AI-powered DevOps assistant for **Kubernetes + GCP** investigations and on-call support.

You describe what you want to know — for example: *"Why are pods restarting?"*, *"Show me errors from the last hour"*, or *"What open alerts do we have?"* — and the agent figures out what to check, runs the relevant queries, and returns a clear, human-readable answer.

## What you get

- **Ask questions in plain language.** No need to remember kubectl flags or log filter syntax.
- **Automatic investigation.** The agent iterates: it inspects your cluster, pulls logs, and checks alerts until it has enough to answer.
- **Safe, read-only cluster access.** Only a restricted allowlist of `kubectl` commands is permitted — nothing destructive.
- **AI-filtered logs.** GCP logs are fetched and summarised by an LLM; you get only the facts relevant to your question.
- **OpsGenie integration.** List open alerts, inspect details, and add analysis notes — all from one place.
- **Every answer saved.** Results are written as Markdown files under `./logs/` so you can refer back or share them.
- **Follow-up questions.** Continue the conversation in the same session; the agent keeps context.

## How to use it

### CLI (terminal)

```bash
uv run python src/main_dspy.py --goal "why are pods restarting in namespace my-app"
```

Optional flags:
- `--project <gcp-project>` / `--cluster <cluster-name>` — switch GCP/K8s context before running
- `--interactive` — keep asking follow-up questions after the first answer
- `--resume logs/*.final_answer.md` — load previous run results as conversation history

### Web UI (browser)

Start the server:

```bash
uv run python src/web_server.py
```

Then open the local URL it prints. The UI streams tool calls, raw outputs, and the final answer live as the agent works.

A single-file standalone executable can be built with `package_web_server.sh` (uses PyInstaller).

## Skills — use Ops Resolver tools from your AI coding agent

The skills in `.pi/skills/` let an AI coding agent (such as [pi](https://pi.ai)) call Ops Resolver's tools directly during a coding or incident session. Each skill is a focused capability:

| Skill | What it does |
|---|---|
| `ops-k8s-shell` | Run allowlisted `kubectl` commands against your cluster |
| `ops-gcp-logs` | Fetch GCP Cloud Logging entries and AI-filter them by a goal |
| `ops-genie` | List open OpsGenie alerts, inspect details, add analysis notes |
| `workspace-search` | Fast code/text search across local repo checkouts |
| `glab` | GitLab CLI — fetch repo info and search file contents without cloning |
| `gitlab-multi-repo-search` | Search code across many GitLab projects in parallel |
| `gitsearch` | Search via the internal GitSearch service (heavy; use sparingly) |

Skills are executed through the bridge CLI:

```bash
uv run python src/pi_skill_bridge.py --help
```

## What the agent can investigate

- **Kubernetes cluster state** — pod status, restarts, logs, node pool config, resource limits
- **GCP Cloud Logging** — filtered, AI-summarised log facts for any time range and project
- **OpsGenie alerts** — open alerts, priorities, notes, and analysis tagging
- **GitLab code** — search across repositories for code patterns, configs, or documentation

## Requirements

- Python 3.11+ (managed via `uv`, see `pyproject.toml`)
- `kubectl` configured for your target cluster
- GCP authentication (`gcloud auth application-default login` or workload identity)
- Vertex AI access (Gemini 2.5 Flash) for the LLM
- `GENIE_KEY` environment variable for OpsGenie features (optional)
