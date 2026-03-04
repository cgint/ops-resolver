---
name: workspace-search
description: Workspace-first code/doc search across local checkouts under /Users/christian.gintenreiter/dev/Workspace
---

# workspace-search

## Rule

Before using GitLab-wide search (gitsearch), **search locally first** in:

- `/Users/christian.gintenreiter/dev/Workspace/`

## Common commands

### Fast text search

```bash
rg -n "<pattern>" /Users/christian.gintenreiter/dev/Workspace
```

### Find files by name

```bash
find /Users/christian.gintenreiter/dev/Workspace -name "*<pattern>*" -maxdepth 6
```

## Repo freshness check

When you rely on information from a local repo, ensure it is up to date:

```bash
cd /Users/christian.gintenreiter/dev/Workspace/<repo>
git status --porcelain=v1
```

- If clean, you may update:

```bash
git pull --ff-only
```

- If not clean, do **not** pull automatically; coordinate with the user.
