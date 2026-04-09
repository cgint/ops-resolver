---
name: graphify-question-bundle
description: Generate a single human-friendly HTML overview (answer + citations + embedded subgraph) for a question using graphifyy + CodeGiant, with an exact bounded file list to avoid context explosion.
---

# graphify-question-bundle

This skill documents the deterministic workflow to produce a **question bundle** under `graphify-out/questions/<slug>_<hash>/` containing:

- `index.html` — single overview page (light mode)
  - renders the **CodeGiant** response markdown as HTML (headings/lists/code blocks)
  - embeds the **interactive subgraph** (`subgraph.html`) side-by-side with the answer
- `subgraph.json` + `subgraph.meta.json`
- `selected_files.txt` — the **exact** list of files passed to CodeGiant
- `answer.md` — the raw CodeGiant markdown response

The implementation lives in: `scripts/graphify_uv.py` (PEP 723 script).

## Why “exact file list” matters

CodeGiant must be given an **exact** bounded file list to avoid blowing the context window.

This workflow derives that list *only* from the hop-expanded subgraph and writes it to `selected_files.txt`. CodeGiant is then invoked with `-l selected_files.txt`, which means: **only those files are included** in the context.

## Determinism / safety defaults

By default, `scripts/graphify_uv.py`:

- **Respects `.gitignore`** (gitignored files are excluded; they are not allowed in outputs)
- Excludes vendor/minified JS by default:
  - `**/*.min.js`
  - `web/static/external/**`
  - Opt-in via `--include-vendor-js`

## Prerequisites

- `uv` installed
- `codegiant.py` available on PATH (optional; only needed if you want the LLM step)
- For CodeGiant:
  - `GEMINI_API_KEY` must be set

## Usage

### 1) Create bundle (subgraph + HTML), **no LLM**

Useful to validate the subgraph and selected file list without calling an LLM:

```bash
uv run --script scripts/graphify_uv.py . \
  --question "How does ops-resolver expose its Python tools to pi skills?" \
  --no-llm
```

### 2) Create bundle + run CodeGiant (bounded exact file list)

```bash
uv run --script scripts/graphify_uv.py . \
  --question "How does ops-resolver expose its Python tools to pi skills?" \
  --llm-flash
```

This will:

1. Build/refresh `graphify-out/graph.json` (deterministic, filtered)
2. Build a hop-expanded `subgraph.json` + `subgraph.html`
3. Write `selected_files.txt` (ranked from subgraph nodes’ `source_file` fields)
4. Invoke CodeGiant with **exclusive list mode**:

```bash
codegiant.py -F -t "<question>" -l selected_files.txt -y -o answer.md
```

5. Generate `index.html` with Answer and Subgraph shown **side by side** when `answer.md` exists.

## Key flags

### Subgraph selection

- `--subgraph-hops N` (default: existing script default)
  - `1` is usually a good starting point
- `--subgraph-top K`
  - how many seed nodes to pick before hop expansion

### CodeGiant bounding

- `--llm-max-files N` (default: 20)
  - hard cap on how many files go into `selected_files.txt`
- `--no-llm`
  - skip CodeGiant run entirely
- `--llm-flash`
  - pass `-F` to CodeGiant
- `--llm-search`
  - pass `-S` to CodeGiant (Google Search tool)

### Inclusion policy overrides (use sparingly)

- `--include-gitignored`
  - include gitignored files (default is excluded)
- `--include-vendor-js`
  - include minified/vendor JS (default is excluded)

## Outputs

Bundle directory:

```
graphify-out/questions/<slug>_<hash>/
  index.html
  answer.md
  selected_files.txt
  subgraph.html
  subgraph.json
  subgraph.meta.json
```

Notes:

- `index.html` is designed to work from `file://`.
- `subgraph.meta.json` captures the question, hops/top_k, seed ids, and node/edge counts.

## Troubleshooting

### CodeGiant fails with missing API key

If you see `GEMINI_API_KEY environment variable is not set`, either:

- export it and re-run, or
- run with `--no-llm` to generate just the subgraph + bundle.

### “selected_files.txt is empty”

That means subgraph nodes didn’t have `source_file` metadata (or those files don’t exist).

Steps:

1) Inspect `subgraph.json` nodes for `source_file` fields
2) Increase hops/top_k to capture more nodes with `source_file`:

```bash
uv run --script scripts/graphify_uv.py . \
  --question "..." \
  --subgraph-hops 2 --subgraph-top 12 --no-llm
```

### SVG export

If you enable `--subgraph-svg`, you may need matplotlib (no global install required):

```bash
uv run --with matplotlib --script scripts/graphify_uv.py . --question "..." --subgraph-svg
```

## Suggested workflow (recommended)

1) Run `--no-llm` first and quickly inspect:
   - `selected_files.txt`
   - `subgraph.html`

2) If the file list looks right, re-run without `--no-llm` to produce `answer.md` and a complete `index.html`.
