---
name: ops-genie
description: Fetch and update OpsGenie alerts via ops-resolver tools. Use to list open alerts, inspect details, and add an analysis note.
---

# ops-genie

This skill exposes ops-resolver's OpsGenie tools via a CLI bridge.

## Prerequisites

- Set `GENIE_KEY` in your environment (OpsGenie API key). If missing, the tool prints a clear error.

## Raw payload persistence (default)

Every invocation of the bridge CLI (`uv run python src/pi_skill_bridge.py ...`) automatically writes a temp "raw bundle" directory and prints its location on **stderr**:

- `pi-skill-bridge: raw_bundle=/tmp/pi-skill-bridge/...`

The bundle typically contains:
- `stdout.json` (exact CLI output)
- `raw.json` (raw API payload, best-effort)
- `meta.json` (argv, timestamp, cwd)

This is intentional so the agent can always inspect *all* fields without bypassing the bridge.

## Usage

### List alerts (recommended: normalized + open-only)

```bash
uv run python src/pi_skill_bridge.py opsgenie list --max-alerts 10 --open-only --pretty
```

### List alerts (raw)

```bash
uv run python src/pi_skill_bridge.py opsgenie list --max-alerts 10
```

Notes:
- `--open-only` filters to `status=open`.
- `--pretty` outputs a normalized, stable JSON schema (selected fields + notes/details), which is easier to process downstream.

### Fetch a single alert

FYI: Already analysed alerts are tagged with 'ops-agent-analysed'. In that case the analysis can then be found in alert details as 'analysis_note'.

```bash
uv run python src/pi_skill_bridge.py opsgenie get --alert-id "<alert_id>"
```

**Important:** in our OpsGenie setup, the API alert identifier is typically the **full** `id` string as returned by `opsgenie list` / the OpsGenie UI URL, e.g.

- `b9763b8b-5d87-4144-9c2a-f4f7ac03da17-1772145044009`

Passing only the UUID prefix (e.g. `b9763b8b-5d87-4144-9c2a-f4f7ac03da17`) may result in:

- `40401: Alert with id [...] not found`

### Add an analysis note (and tag as analysed)

Make the root-cause analysis short and concise so that a human has all necessary information and citations to understand the analysis result without needing to ask follow-up questions.

```bash
uv run python src/pi_skill_bridge.py opsgenie note \
  --alert-id "<alert_id>" \
  --note "Root cause: ...; mitigation: ...; next steps: ..."
```

## Notes

- If you have a browser URL like
  `https://smec.app.eu.opsgenie.com/alert/detail/<alert_id>/details`,
  the `<alert_id>` segment is usually the correct value to pass to `--alert-id`.
- The update command tags alerts with the repository's configured analysed-tag and stores the note as an alert detail.

## Using from Python (repo-internal)

If you are writing Python code **inside this repo**, prefer calling the helper function directly (no subprocess + no JSON parsing).

Important: `pi_skill_bridge.py` lives under `src/`, so you must add `src/` to the import path (otherwise you’ll get `ModuleNotFoundError: No module named 'pi_skill_bridge'`).

```python
import sys
sys.path.insert(0, "src")

from pi_skill_bridge import opsgenie_list_alerts

alerts = opsgenie_list_alerts(max_alerts=10, open_only=True, pretty=True)
```

Alternative (shell):

```bash
PYTHONPATH=src uv run python -c 'from pi_skill_bridge import opsgenie_list_alerts; print(opsgenie_list_alerts(max_alerts=3, open_only=True, pretty=True))'
```

## Using from CLI tools

The `opsgenie list` command prints JSON on stdout (useful for shell pipelines).

Example (jq):

```bash
uv run python src/pi_skill_bridge.py opsgenie list --max-alerts 50 --open-only --pretty \
  | jq -r '.[] | "[\(.priority)] #\(.tiny_id) \(.status) \(.owner // "(unassigned)") — \(.message)"'
```

### Key fields per alert (with `--pretty`)

| Field | Description |
|---|---|
| `tiny_id` | Short human-readable alert number |
| `id` | Full alert ID (use for `get`/`note` commands) |
| `message` | Alert title |
| `status` | `open` / `closed` |
| `priority` | `P1`–`P5` |
| `owner` | Assignee email, or empty string if unassigned |
| `tags` | List of strings (e.g. `ops-agent-analysed`, `prod`) |
| `analysis_note` | Extracted from `details.analysis_note` / `details.analysis` when present |
| `details` | Dict of key/value metadata (raw), included for completeness |
| `notes` | List of `{note: str, ...}` objects added by humans or the agent |
| `created_at_string` | ISO 8601 timestamp (may be `null` depending on upstream API response) |
| `created_at` | Numeric epoch timestamp (often ms since epoch) |
| `last_occurred_at_string` | ISO 8601 timestamp of most recent occurrence (may be `null`) |
| `last_occurred_at` | Numeric epoch timestamp (often ms since epoch) |

## Learnings

- For **Python** usage, prefer the `opsgenie_list_alerts(...)` helper instead of running the CLI and parsing JSON.
- **`owner` is the assignee field** — not `assignee`. Empty string means unassigned.
- **Notes from humans are in `notes[]`**, not `details`. Agent analysis is exposed as `analysis_note` in `--pretty` output.
- Output is standard JSON (safe for CLI tooling like `jq`).
