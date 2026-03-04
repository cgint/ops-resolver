---
name: gitsearch
description: Search across GitLab repositories via internal gitsearch service (slow/heavy; use sparingly)
---

# gitsearch

This skill queries the internal GitSearch service to find occurrences of a string across GitLab repos.

Service URL pattern:

```
https://gitsearch.prod.devsupport.smec.services/?search=<query>
```

## Important operational notes

- **Heavy/slow:** the backend search is expensive on GitLab. Expect it to take time.
- **Do not overuse:** repeated queries can hit rate limits.
- The UI may mention “Try the new gitsearch (v2)”. **That is for humans**; this skill uses the standard endpoint.
- The CLI includes a **default throttle** (minimum interval between calls) to help avoid accidental hammering.

## Usage

```bash
uv run python src/pi_skill_bridge.py gitsearch \
  --query "campaign-calibration-ds-use-case-scheduler-scripts"
```

### Common options

- Increase timeout when the service is slow:

```bash
uv run python src/pi_skill_bridge.py gitsearch \
  --query "<your-search>" \
  --timeout-s 420
```

- Extract more links:

```bash
uv run python src/pi_skill_bridge.py gitsearch \
  --query "<your-search>" \
  --max-links 80
```

- Throttle control (default is 20s between calls):

```bash
uv run python src/pi_skill_bridge.py gitsearch \
  --query "<your-search>" \
  --min-interval-s 60
```

- If corporate TLS inspection/certs cause issues, you can try (internal only):

```bash
uv run python src/pi_skill_bridge.py gitsearch \
  --query "<your-search>" \
  --insecure-tls
```

## Output

The command prints JSON containing:
- `url` queried
- `status`, `content_type`
- `links` (best-effort extracted from the HTML)
- `snippet` (first ~2000 characters of the response)
- `elapsed_s`
