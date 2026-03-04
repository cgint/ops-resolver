---
name: ops-genie
description: Fetch and update OpsGenie alerts via ops-resolver tools. Use to list open alerts, inspect details, and add an analysis note.
---

# ops-genie

This skill exposes ops-resolver's OpsGenie tools via a CLI bridge.

## Prerequisites

- Set `GENIE_KEY` in your environment (OpsGenie API key). If missing, the tool prints a clear error.

## Usage

### List alerts

```bash
uv run python src/pi_skill_bridge.py opsgenie list --max-alerts 10
```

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

Make the root-cause analysis short and concise so that a human has all neccessary information and citations to understand the analysis result without needing to ask follow-up questions.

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

## Parsing the output

The `opsgenie list` command outputs a **JSON array** on stdout. Parse it directly with `json.loads()` / `json.load()`:

```python
import json, subprocess
result = subprocess.check_output(["uv", "run", "python", "src/pi_skill_bridge.py", "opsgenie", "list"])
alerts = json.loads(result)
```

### Key fields per alert

| Field | Description |
|---|---|
| `tiny_id` | Short human-readable alert number |
| `id` | Full alert ID (use for `get`/`note` commands) |
| `message` | Alert title |
| `status` | `open` / `closed` |
| `priority` | `P1`–`P5` |
| `owner` | Assignee email, or empty string if unassigned |
| `tags` | List of strings (e.g. `ops-agent-analysed`, `prod`) |
| `details` | Dict of key/value metadata; `analysis_note` lives here if present |
| `notes` | List of `{note: str, ...}` objects added by humans or the agent |
| `created_at_string` | ISO 8601 timestamp (human-readable, already formatted) |
| `last_occurred_at_string` | ISO 8601 timestamp of most recent occurrence |

## Learnings

- **Use `json.loads()` directly** — the output is clean standard JSON (`json.dumps` with `default=str`). No need for `raw_decode` workarounds or temp-file gymnastics.
- **`owner` is the assignee field** — not `assignee`. Empty string means unassigned.
- **Notes from humans are in `notes[]`**, not `details`. Agent analysis is in `details.analysis_note`.
- **Avoid pandas for JSON serialisation** — the previous implementation used `df.to_json(orient="records")` which could produce non-standard JSON literals (`NaN`, `Infinity`) causing `json.loads` to fail. The fix was to use `json.dumps(..., default=str)` directly on the list of dicts.
