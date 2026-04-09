---
name: ops-gcp-error-reporting
description: Fetch Google Cloud Error Reporting groups and events (the same data as the GCP Errors UI) via the Error Reporting REST API, authenticated via gcloud.
---

# ops-gcp-error-reporting

This skill provides a **stable, scripted** way to fetch **Error Reporting** data (what you see in the GCP Console at `/errors`) from the command line.

It intentionally does **not** use Cloud Logging as the primary data source.

## Why this exists (important)

Depending on the installed Cloud SDK version, the `gcloud beta error-reporting` command group may **not** expose read/list commands for error groups and events.

The GCP Console “Errors” view is backed by the **Error Reporting REST API v1beta1**, primarily:

- `projects.groupStats.list` (lists error groups + stats)
  - Docs: https://cloud.google.com/error-reporting/reference/rest/v1beta1/projects.groupStats/list
- `projects.events.list` (lists error events for a given group)
  - Docs: https://cloud.google.com/error-reporting/reference/rest/v1beta1/projects.events/list

This skill calls those endpoints using an OAuth token from:

- `gcloud auth print-access-token`

## Setup / Access (important)

Run from the **repo root**.

### Primary entry point: bridge CLI

Use `uv` so the correct environment/deps are used:

```bash
uv run python src/pi_skill_bridge.py gcp-error-reporting --help
```

This is the intended access path for the skill (it wraps `src/tool_gcp_error_reporting.py` and authenticates via `gcloud auth print-access-token`).

### Raw payload persistence (default)

Every invocation of the bridge CLI automatically writes a temp "raw bundle" directory and prints its location on **stderr**:

- `pi-skill-bridge: raw_bundle=/tmp/pi-skill-bridge/...`

The bundle typically contains:
- `stdout.json` / `stdout.md` (exact CLI output)
- `raw.json` (raw REST API responses; for `summary` this includes groupStats + events-by-group)
- `meta.json` (argv, timestamp, cwd)

### Optional: use from Python (repo-internal)

If you need a Python-native call *inside this repo*, add `src/` to `sys.path` and import the tool module directly:

```python
import sys
sys.path.insert(0, "src")

from tool_gcp_error_reporting import list_group_stats, list_events, summarize_markdown
```

## Time range periods (common pitfall)

The Error Reporting API uses `QueryTimeRange.Period` enums.

- ✅ **Last 7 days**: use **`PERIOD_1_WEEK`**
- ❌ **Do not use** `PERIOD_7_DAYS` (it is not a valid enum and will return HTTP 400)

Common valid values are:

- `PERIOD_1_HOUR`
- `PERIOD_6_HOURS`
- `PERIOD_1_DAY`
- `PERIOD_1_WEEK`
- `PERIOD_30_DAYS`

## Usage

### 1) List error groups (group stats)

Fetch the same *group-level* view that the UI shows in the list of errors:

```bash
uv run python src/pi_skill_bridge.py gcp-error-reporting groups \
  --project-id smec-platform-prod \
  --period PERIOD_30_DAYS \
  --page-size 50 \
  --order COUNT_DESC
```

Notes:
- `--period` maps to `timeRange.period` in the API.
- Pagination uses `pageToken` / `nextPageToken` (see JSON output).

#### Groups as a quick markdown table

```bash
uv run python src/pi_skill_bridge.py gcp-error-reporting groups \
  --project-id smec-platform-prod \
  --period PERIOD_30_DAYS \
  --page-size 50 \
  --order COUNT_DESC \
  --format markdown
```

### 2) List events for a specific group

Use `--group-id` from the group list output:

```bash
uv run python src/pi_skill_bridge.py gcp-error-reporting events \
  --project-id smec-platform-prod \
  --group-id CJnOtciylYOLeQ \
  --period PERIOD_1_DAY \
  --page-size 20
```

### 3) Recommended: summary (top groups + sample events)

This is the fastest way to get a console-friendly overview similar to the UI:

```bash
uv run python src/pi_skill_bridge.py gcp-error-reporting summary \
  --project-id smec-platform-prod \
  --count-period PERIOD_30_DAYS \
  --events-period PERIOD_1_DAY \
  --top-n 10 \
  --events-per-group 3
```

### 4) Filter by service (optional)

If you know the service name from Error Reporting (`serviceContext.service`), you can filter:

```bash
uv run python src/pi_skill_bridge.py gcp-error-reporting summary \
  --project-id smec-platform-prod \
  --service platform-admin-api
```

Optional additional filters:
- `--version` (service version)
- `--resource-type` (e.g. `k8s_container`, `cloud_run_revision`)

## Notes / Auth

- Requires permission to call the Error Reporting API in the project.
- Uses an access token from `gcloud auth print-access-token`.
- If you use multiple gcloud configs, set the active one before running.

## Learnings

- Error group stats come from `projects.groupStats.list`.
- Individual error instances come from `projects.events.list` and require `groupId`.
- This skill exists because `gcloud beta error-reporting` may not provide `groups list` / `events list` in some SDK distributions.
