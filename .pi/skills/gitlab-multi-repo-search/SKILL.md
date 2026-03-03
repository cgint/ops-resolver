---
name: gitlab-multi-repo-search
description: Multi-repo code text search using GitLab Search API across many projects (orchestrated via glab api with bounded concurrency).
---

# gitlab-multi-repo-search

This skill performs a **multi-repository code search** by orchestrating GitLab API calls via `glab api` (bounded concurrency, optional retries on rate limiting).

It is conceptually similar to the legacy PHP tool `gitsearch.php` (multi-group → list projects → search `scope=blobs` per project → aggregate).

## Prerequisites

- `glab` installed
- `glab auth login` already done for the target GitLab host

## Usage

### Default (prio groups)

If you do **not** specify `--group-id` or `--group-match`, the tool searches in a built-in list of "prio" group name matchers (mirrors the PHP tool’s defaults).

```bash
uv run python src/pi_skill_bridge.py gitlab-multi-search \
  --query "your search term" \
  --concurrency 4
```

### Restrict to specific group ids (recommended)

```bash
uv run python src/pi_skill_bridge.py gitlab-multi-search \
  --query "your search term" \
  --group-id 123 --group-id 456 \
  --concurrency 4
```

### Select groups by name glob

```bash
uv run python src/pi_skill_bridge.py gitlab-multi-search \
  --query "your search term" \
  --group-match "devsupport*" \
  --group-match "platform*"
```

## Notes

- This can still be expensive for GitLab. Keep `--concurrency` low and scope your groups.
- Output is **JSON** with a summary + per-project hits (including best-effort blob URLs).
