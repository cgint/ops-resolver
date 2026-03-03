---
name: glab
description: Use the GitLab CLI (glab) to fetch repository information and context
---

# glab

Use `glab` to fetch information about GitLab repositories without leaving the terminal.

## Notes

- Prefer **local Workspace** search/checkouts first (`/Users/christian.gintenreiter/dev/Workspace/`).
- If a repo exists locally and is clean, you may `git pull --ff-only` to refresh.

## Examples

### Repo info

```bash
glab repo view <group>/<project>
```

### Default branch + README (quick context)

```bash
glab repo view <group>/<project> --web
```

### Merge requests

```bash
glab mr list -R <group>/<project>
```

### Issues

```bash
glab issue list -R <group>/<project>
```

(Adjust commands based on your configured glab auth/host.)
