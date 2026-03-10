---
name: workspace-search
description: Workspace-first code/doc search across local checkouts under $SMEC_PRODUCTS_HOME
---

# workspace-search

## Rule

Before using GitLab-wide search (gitsearch), **search locally first** in:

- `$SMEC_PRODUCTS_HOME/`

## Common commands

### Fast text search

```bash
rg -n "<pattern>" $SMEC_PRODUCTS_HOME
```

### Find files by name

```bash
find $SMEC_PRODUCTS_HOME -name "*<pattern>*" -maxdepth 6
```

## Repo freshness check

When you rely on information from a local repo, ensure it is up to date:

```bash
cd $SMEC_PRODUCTS_HOME/<repo>
git status --porcelain=v1
```

- If clean, you may update:

```bash
git pull --ff-only
```

- If not clean, do **not** pull automatically; coordinate with the user.
