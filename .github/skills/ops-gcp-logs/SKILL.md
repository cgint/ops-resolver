---
name: ops-gcp-logs
description: Fetch Google Cloud Logging entries and have ops-resolver AI-filter them by a goal. Use for incident debugging in GCP.
---

# ops-gcp-logs

This skill exposes ops-resolver's `gcloud_logging_read_command()` tool via a CLI bridge.

## Prerequisites

- You must be authenticated to GCP in a way that `google-cloud-logging` can use (ADC / `gcloud auth application-default login`, workload identity, etc.).

## Usage

```bash
uv run python src/pi_skill_bridge.py gcp-logs \
  --project-id "my-project" \
  --query "resource.type=k8s_container AND resource.labels.cluster_name=\"my-cluster\"" \
  --start "2026-01-01T00:00:00Z" \
  --end "2026-01-01T01:00:00Z" \
  --goal "Find errors related to pod scheduling"
```

## Notes

- The tool internally pages through log entries and uses an LLM to extract only information relevant to your `--goal`.
- If nothing relevant is found, it returns a short message indicating so.
