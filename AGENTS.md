## Local workflow rules (Workspace-first, GitLab-second)

### Workspace-first search

- Before using GitLab-wide search (e.g. gitsearch service), **search locally first** under:
  - `/Users/christian.gintenreiter/dev/Workspace/`
- Typical local search tools:
  - `rg`, `find`, repo-local `asks.sh` topics if applicable.

### Keeping local repos up to date

- When you need information/code from a repository:
  1) Prefer an existing local checkout under `/Users/christian.gintenreiter/dev/Workspace/`.
  2) Verify whether it is **up to date**.
     - If the repo has **no local changes**, you may update it by pulling the latest default branch (typically `master`) using a fast-forward only pull.
     - If the repo has local changes or diverged history, **do not pull blindly**; coordinate with the user.

### Cloning/checking out repos locally

- If the code is needed and there is no local checkout yet, you may **check out/clone** the repository under:
  - `/Users/christian.gintenreiter/dev/Workspace/`

### Using `glab`

- You may use the `glab` CLI to fetch information about repositories (metadata, **quick code search**, **fetch single file contents**, MR/issue context).
- Use `glab` especially when you need repo information without opening the browser.
- For quick “just show me where this string appears” inside a repo (without cloning/pulling), you can use GitLab’s search API via:
  - `glab api "/projects/<project_id>/search?scope=blobs&search=<query>"`
- For quick “just show me that file” (without cloning/pulling), you can fetch file content via:
  - `glab api "/projects/<project_id>/repository/files/<url-encoded-path>?ref=<branch>"`

(When you are inside a local repo checkout, you can often use `glab api` placeholders like `projects/:id/...`.)

### Heavy GitLab search (gitsearch service)

- The internal gitsearch service is **slow/heavy** and can hit rate limits.
- Use it **sparingly** and only after local Workspace search.
