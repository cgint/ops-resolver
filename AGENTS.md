## Local workflow rules (Workspace-first, GitLab-second)

### Workspace-first search

- Before using GitLab-wide search (e.g. gitsearch service), **search locally first** under:
  - `$SMEC_PRODUCTS_HOME/` (main) and any additional directories starting with `$SMEC_PRODUCTS_HOME*` (e.g., `SMEC_PRODUCTS_HOME_JAVA8`). Use `env|grep SMEC_PRODUCTS_HOME` to list all.
- Typical local search tools:
  - `rg`, `find`, repo-local `asks.sh` topics if applicable.

### Keeping local repos up to date

- When you need information/code from a repository:
  1) Prefer an existing local checkout under `$SMEC_PRODUCTS_HOME/` or any other directory matching `$SMEC_PRODUCTS_HOME*`.
  2) Verify whether it is **up to date**.
     - If the repo has **no local changes**, you may update it by pulling the latest default branch (typically `master`) using a fast-forward only pull.
     - If the repo has local changes or diverged history, **do not pull blindly**; coordinate with the user.

### Cloning/checking out repos locally

- If the code is needed and there is no local checkout yet, you may **check out/clone** the repository under:
  - `$SMEC_PRODUCTS_HOME/` (primary) or an appropriate `$SMEC_PRODUCTS_HOME*` sibling directory if relevant.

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

## Tool usage philosophy (avoid workarounds)

- Prefer using the **existing tool interfaces** in this repo (e.g. `src/pi_skill_bridge.py`, `src/tool_*.py`) over “working around” them via extra layers (shelling out, re-parsing our own JSON, etc.).
- If the available tool/CLI **doesn’t fit the task**, say so explicitly and ask the user; then propose 1–2 concrete options (e.g. add a flag like `--pretty`, expose a Python-native function, or adjust output schema) and implement the agreed improvement.
- Tools are **not set in stone** here: they exist to support the user + agent workflow. When friction appears, improve the tool instead of baking in brittle patterns.
