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

### Quick code search *inside a repo* (without cloning)

If you know the GitLab **project id** (or can look it up via `glab repo view`), you can use the GitLab search API:

```bash
glab api "/projects/<project_id>/search?scope=blobs&search=<query>"
```

Notes:
- `scope=blobs` searches file contents.
- Consider piping to `jq` to extract filenames/paths.

If you are already **inside a local checkout** of that repo, you can often use placeholders:

```bash
# run inside the repo working directory
glab api "projects/:id/search?scope=blobs&search=<query>"
```

### Fetch a single file’s content (without cloning)

```bash
# API returns JSON with base64-encoded content
# (this is meant for “quick look”, not bulk retrieval)
glab api "/projects/<project_id>/repository/files/<url-encoded-path>?ref=<branch>"
```

Example decode:

```bash
glab api "/projects/<project_id>/repository/files/path%2Fto%2Ffile.yaml?ref=master" \
  | jq -r .content | base64 -d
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
