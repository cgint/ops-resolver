#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["graphifyy==0.3.20"]
# ///

"""Self-contained uv script to build graphify outputs (no global install).

Primary goal
- Single-command execution via `uv run --script scripts/graphify_uv.py ...`
- Deterministic version pin (graphifyy==0.3.20)
- No hooks/platform integration

What it does
- Builds a graph from *structural extraction* (AST) for code files.
- Respects `.gitignore` by default (gitignored files are excluded).
- Excludes vendor/minified JS by default: **/*.min.js and web/static/external/**.

Optional: Subgraph bundles
- Given a `--subgraph-question`, select matching nodes from graph.json,
  expand by N hops, and write a focused subgraph bundle (JSON + HTML, optionally SVG/GraphML).

Notes
- Full semantic extraction (docs/papers/images) is not part of this standalone script.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path
from typing import Iterable

import networkx as nx

from graphify.analyze import god_nodes, suggest_questions, surprising_connections
from graphify.build import build_from_json
from graphify.cluster import cluster, score_all
from graphify.detect import detect
from graphify.export import to_graphml, to_html, to_json, to_svg
from graphify.extract import collect_files, extract
from graphify.report import generate


def _is_git_ignored(path: Path) -> bool:
    """Return True if `path` is ignored by git (best effort).

    If we're not in a git repo, or git isn't available, returns False.
    """

    if not Path(".git").exists():
        return False

    # `git check-ignore -q` returns 0 if ignored, 1 if not ignored.
    try:
        r = subprocess.run(
            ["git", "check-ignore", "-q", str(path)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return r.returncode == 0
    except Exception:
        return False


def _looks_like_vendor_js(path: Path) -> bool:
    # User requirement:
    # - exclude **/*.min.js
    # - exclude web/static/external/**
    p = path.as_posix()
    return p.endswith(".min.js") or p.startswith("web/static/external/")


def _filter_detected_files(
    detection: dict,
    *,
    include_vendor_js: bool,
    include_gitignored: bool,
) -> tuple[dict, dict[str, int]]:
    """Filter `detect()` output for determinism and policy.

    graphify.detect.detect() may include files ignored by git.
    This repo treats that as not allowed, so we filter them out before writing
    graphify-out/.graphify_detect.json and before extraction.
    """

    stats = {"skipped_vendor_js": 0, "skipped_gitignored": 0}

    files_by_type = detection.get("files", {}) or {}
    filtered_files_by_type: dict[str, list[str]] = {}

    for ftype, files in files_by_type.items():
        filtered: list[str] = []
        for f in files:
            p = Path(f)
            if not include_vendor_js and _looks_like_vendor_js(p):
                stats["skipped_vendor_js"] += 1
                continue
            if not include_gitignored and _is_git_ignored(p):
                stats["skipped_gitignored"] += 1
                continue
            filtered.append(f)
        filtered_files_by_type[ftype] = filtered

    filtered_detection = dict(detection)
    filtered_detection["files"] = filtered_files_by_type
    return filtered_detection, stats


def _collect_code_files(detection: dict) -> list[Path]:
    """Expand detected code entries (dirs/files) into a concrete file list."""

    code_files: list[Path] = []
    for f in detection.get("files", {}).get("code", []):
        p = Path(f)
        expanded: Iterable[Path] = collect_files(p) if p.is_dir() else [p]
        code_files.extend(expanded)
    return code_files


def _build_graph(
    input_path: Path,
    out: Path,
    *,
    no_html: bool,
    include_vendor_js: bool,
    include_gitignored: bool,
) -> None:
    out.mkdir(parents=True, exist_ok=True)

    detection_raw = detect(input_path)
    detection, detect_stats = _filter_detected_files(
        detection_raw,
        include_vendor_js=include_vendor_js,
        include_gitignored=include_gitignored,
    )
    (out / ".graphify_detect.json").write_text(json.dumps(detection, indent=2))

    if detect_stats["skipped_vendor_js"] or detect_stats["skipped_gitignored"]:
        print(
            "Input filter: "
            f"skipped_vendor_js={detect_stats['skipped_vendor_js']}, "
            f"skipped_gitignored={detect_stats['skipped_gitignored']}"
        )

    code_files = _collect_code_files(detection)

    extraction = (
        extract(code_files)
        if code_files
        else {"nodes": [], "edges": [], "input_tokens": 0, "output_tokens": 0}
    )
    (out / ".graphify_extract.json").write_text(json.dumps(extraction, indent=2))

    G = build_from_json(extraction)
    if G.number_of_nodes() == 0:
        raise SystemExit(
            "ERROR: Graph is empty (no extractable nodes). "
            "Possible cause: no supported code files found in the input."
        )

    communities = cluster(G)
    cohesion = score_all(G, communities)
    labels = {cid: f"Community {cid}" for cid in communities}

    tokens = {
        "input": extraction.get("input_tokens", 0),
        "output": extraction.get("output_tokens", 0),
    }
    gods = god_nodes(G)
    surprises = surprising_connections(G, communities)
    questions = suggest_questions(G, communities, labels)

    report = generate(
        G,
        communities,
        cohesion,
        labels,
        gods,
        surprises,
        detection,
        tokens,
        str(input_path),
        suggested_questions=questions,
    )
    (out / "GRAPH_REPORT.md").write_text(report)

    to_json(G, communities, str(out / "graph.json"))

    if not no_html:
        if G.number_of_nodes() > 5000:
            print(f"Skip HTML: {G.number_of_nodes()} nodes (>5000)")
        else:
            to_html(G, communities, str(out / "graph.html"), community_labels=labels)

    print(f"OK: wrote {out / 'graph.json'}")


# -------------------------
# Subgraph functionality
# -------------------------

def _render_markdown_basic(md: str) -> str:
    """Very small, safe (no raw HTML) markdown-to-html renderer.

    Supports:
    - #/##/### headings
    - paragraphs
    - bullet lists (- / *)
    - fenced code blocks ```
    - inline code `x`, bold **x**, italics *x*
    - links [text](url)

    Intentionally minimal to keep the bundle self-contained.
    """

    def render_inlines(txt: str) -> str:
        t = html.escape(txt, quote=False)
        # code spans first (so we don't bold/italic inside them)
        t = re.sub(r"`([^`]+)`", lambda m: f"<code>{html.escape(m.group(1), quote=False)}</code>", t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
        t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<a href=\"\2\">\1</a>", t)
        return t

    lines = md.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []

    in_code = False
    code_buf: list[str] = []
    in_list = False
    para_buf: list[str] = []

    def flush_paragraph() -> None:
        nonlocal para_buf
        if not para_buf:
            return
        text = " ".join(s.strip() for s in para_buf if s.strip())
        if text:
            out.append(f"<p>{render_inlines(text)}</p>")
        para_buf = []

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for line in lines:
        if line.strip().startswith("```"):
            if in_code:
                out.append("<pre><code>" + html.escape("\n".join(code_buf), quote=False) + "</code></pre>")
                code_buf = []
                in_code = False
            else:
                flush_paragraph()
                close_list()
                in_code = True
            continue

        if in_code:
            code_buf.append(line)
            continue

        if not line.strip():
            flush_paragraph()
            close_list()
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            flush_paragraph()
            close_list()
            level = len(m.group(1))
            out.append(f"<h{level}>{render_inlines(m.group(2).strip())}</h{level}>")
            continue

        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            flush_paragraph()
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{render_inlines(m.group(1).strip())}</li>")
            continue

        para_buf.append(line)

    if in_code:
        out.append("<pre><code>" + html.escape("\n".join(code_buf), quote=False) + "</code></pre>")
    flush_paragraph()
    close_list()

    return "\n".join(out)


def _slugify(text: str, max_len: int = 60) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text[:max_len] or "query"


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "via",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}


def _question_tokens(question: str) -> list[str]:
    toks = [t for t in re.split(r"[^a-zA-Z0-9_]+", question.lower()) if t]
    toks = [t for t in toks if len(t) >= 3 and t not in _STOPWORDS]
    # de-dup while preserving order
    seen = set()
    out: list[str] = []
    for t in toks:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out


def _score_node_for_question(node: dict, question: str, tokens: list[str]) -> float:
    label = (node.get("label") or "").lower()
    node_id = (node.get("id") or "").lower()
    src = (node.get("source_file") or "").lower()

    score = 0.0

    # Phrase-level boost
    if question and question.lower() in label:
        score += 10.0

    for t in tokens:
        if t in label:
            score += 3.0
        if t in node_id:
            score += 2.0
        if t in src:
            score += 1.0

    # Prefer src/ over other files (heuristic)
    if src.startswith("src/"):
        score += 0.5
    if src.startswith("tests/"):
        score += 0.2

    return score


def _select_seed_nodes(graph_json: dict, question: str, top_k: int) -> list[str]:
    tokens = _question_tokens(question)
    scored: list[tuple[float, str]] = []

    for n in graph_json.get("nodes", []):
        s = _score_node_for_question(n, question, tokens)
        if s > 0:
            scored.append((s, n["id"]))

    scored.sort(reverse=True)
    return [node_id for _, node_id in scored[:top_k]]


def _expand_hops(graph_json: dict, seed_ids: list[str], hops: int) -> set[str]:
    adj: dict[str, set[str]] = {}
    for link in graph_json.get("links", []):
        s = link.get("source")
        t = link.get("target")
        if not s or not t:
            continue
        adj.setdefault(s, set()).add(t)
        adj.setdefault(t, set()).add(s)

    included = set(seed_ids)
    frontier = set(seed_ids)

    for _ in range(hops):
        nxt: set[str] = set()
        for u in frontier:
            for v in adj.get(u, ()):  # neighbors
                if v not in included:
                    included.add(v)
                    nxt.add(v)
        frontier = nxt
        if not frontier:
            break

    return included


def _subgraph_json(full_graph_json: dict, included_node_ids: set[str]) -> dict:
    nodes = [n for n in full_graph_json.get("nodes", []) if n.get("id") in included_node_ids]
    links = [
        e
        for e in full_graph_json.get("links", [])
        if e.get("source") in included_node_ids and e.get("target") in included_node_ids
    ]

    hyperedges = []
    for h in full_graph_json.get("hyperedges", []) or []:
        hn = h.get("nodes") or []
        if hn and all(n in included_node_ids for n in hn):
            hyperedges.append(h)

    out = {k: full_graph_json.get(k) for k in ("directed", "multigraph", "graph")}
    out["nodes"] = nodes
    out["links"] = links
    out["hyperedges"] = hyperedges
    return out


def _to_nx_graph(graph_json: dict) -> tuple[nx.Graph, dict[int, list[str]], dict[int, str]]:
    G = nx.Graph()
    communities: dict[int, list[str]] = {}

    for n in graph_json.get("nodes", []):
        node_id = n["id"]
        G.add_node(node_id, **{k: v for k, v in n.items() if k != "id"})
        cid = n.get("community")
        if isinstance(cid, int):
            communities.setdefault(cid, []).append(node_id)

    for e in graph_json.get("links", []):
        s = e.get("source")
        t = e.get("target")
        if not s or not t:
            continue
        attrs = {k: v for k, v in e.items() if k not in {"source", "target", "_src", "_tgt"}}
        G.add_edge(s, t, **attrs)

    labels = {cid: f"Community {cid}" for cid in communities}
    return G, communities, labels


def _write_subgraph_outputs(
    *,
    full_graph_path: Path,
    out_dir: Path,
    question: str,
    hops: int,
    top_k: int,
    html: bool,
    svg: bool,
    graphml: bool,
) -> Path:
    full = json.loads(full_graph_path.read_text())
    seeds = _select_seed_nodes(full, question, top_k=top_k)
    if not seeds:
        raise SystemExit(
            "No seed nodes matched the question. "
            "Try a more specific query, or increase --subgraph-top."
        )

    included = _expand_hops(full, seeds, hops=hops)
    sub = _subgraph_json(full, included)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subgraph.json").write_text(json.dumps(sub, indent=2))

    G_sub, comm, labels = _to_nx_graph(sub)

    if html:
        if G_sub.number_of_nodes() > 5000:
            print(f"Skip subgraph HTML: {G_sub.number_of_nodes()} nodes (>5000)")
        else:
            to_html(G_sub, comm, str(out_dir / "subgraph.html"), community_labels=labels)

    if graphml:
        to_graphml(G_sub, comm, str(out_dir / "subgraph.graphml"))

    if svg:
        try:
            to_svg(G_sub, comm, str(out_dir / "subgraph.svg"), community_labels=labels)
        except ImportError as e:
            raise SystemExit(
                "SVG export requires matplotlib. Re-run with:\n\n"
                "  uv run --with matplotlib --script scripts/graphify_uv.py ... --subgraph-svg\n"
            ) from e

    meta = {
        "question": question,
        "graph": str(full_graph_path),
        "seed_node_ids": seeds,
        "hops": hops,
        "top_k": top_k,
        "subgraph": {"nodes": G_sub.number_of_nodes(), "edges": G_sub.number_of_edges()},
        "outputs": {
            "json": "subgraph.json",
            "html": "subgraph.html" if html else None,
            "svg": "subgraph.svg" if svg else None,
            "graphml": "subgraph.graphml" if graphml else None,
        },
    }
    (out_dir / "subgraph.meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Subgraph: {G_sub.number_of_nodes()} nodes, {G_sub.number_of_edges()} edges")
    print(f"Seeds: {', '.join(seeds[:8])}{' ...' if len(seeds) > 8 else ''}")
    print(f"Wrote: {out_dir}/subgraph.json")
    if html:
        print(f"Wrote: {out_dir}/subgraph.html")
    if graphml:
        print(f"Wrote: {out_dir}/subgraph.graphml")
    if svg:
        print(f"Wrote: {out_dir}/subgraph.svg")

    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build graphify-out/graph.json via graphifyy (no global install)",
    )
    ap.add_argument("input", nargs="?", default=".", help="Input path (default: .)")
    ap.add_argument(
        "--out",
        default="graphify-out",
        help="Output directory (default: graphify-out)",
    )
    ap.add_argument(
        "--no-html",
        action="store_true",
        help="Skip HTML export (graph.html)",
    )
    ap.add_argument(
        "--include-vendor-js",
        action="store_true",
        help="Include vendor/minified JS (default: excluded: **/*.min.js and web/static/external/**)",
    )
    ap.add_argument(
        "--include-gitignored",
        action="store_true",
        help="Include files ignored by .gitignore (default: excluded)",
    )

    # High-level: question bundle (subgraph + optional codegiant + index.html)
    ap.add_argument(
        "--question",
        default=None,
        help="Create an overview bundle (index.html) for a question using a hop-expanded subgraph; optionally run codegiant",
    )
    ap.add_argument(
        "--no-llm",
        action="store_true",
        help="Do not call an LLM (skip codegiant) even if --question is set",
    )
    ap.add_argument(
        "--llm-max-files",
        type=int,
        default=20,
        help="Max files to pass to codegiant (exact list; default: 20)",
    )
    ap.add_argument(
        "--llm-flash",
        action="store_true",
        help="Use codegiant -F (gemini-3-flash-preview)",
    )
    ap.add_argument(
        "--llm-search",
        action="store_true",
        help="Use codegiant -S (Google Search tool)",
    )

    # Subgraph extraction from the produced graph.json
    ap.add_argument(
        "--subgraph-question",
        default=None,
        help="Select matching nodes from graph.json, expand by hops, and write a subgraph bundle",
    )
    ap.add_argument(
        "--subgraph-hops",
        type=int,
        default=1,
        help="Hop radius for subgraph expansion (default: 1)",
    )
    ap.add_argument(
        "--subgraph-top",
        type=int,
        default=8,
        help="Top-K seed nodes to start expansion from (default: 8)",
    )
    ap.add_argument(
        "--subgraph-only",
        action="store_true",
        help="Do not rebuild graph.json; only create subgraph from existing graph.json",
    )
    ap.add_argument(
        "--graph",
        default=None,
        help="Path to an existing graph.json (default: <out>/graph.json)",
    )
    ap.add_argument(
        "--subgraph-dir",
        default=None,
        help="Output directory for subgraph bundle (default: <out>/subgraphs/<slug>_<hash>/)",
    )
    ap.add_argument(
        "--subgraph-no-html",
        action="store_true",
        help="Do not write subgraph.html",
    )
    ap.add_argument(
        "--subgraph-svg",
        action="store_true",
        help="Write subgraph.svg (requires matplotlib)",
    )
    ap.add_argument(
        "--subgraph-graphml",
        action="store_true",
        help="Write subgraph.graphml",
    )

    args = ap.parse_args()

    input_path = Path(args.input)
    out = Path(args.out)
    graph_path = Path(args.graph) if args.graph else (out / "graph.json")

    if not args.subgraph_only:
        _build_graph(
            input_path,
            out,
            no_html=args.no_html,
            include_vendor_js=args.include_vendor_js,
            include_gitignored=args.include_gitignored,
        )
    elif not graph_path.exists():
        raise SystemExit(f"graph.json not found at {graph_path}. Run without --subgraph-only first.")

    if args.subgraph_question:
        slug = _slugify(args.subgraph_question)
        h = hashlib.sha256(args.subgraph_question.encode("utf-8")).hexdigest()[:10]
        out_dir = (
            Path(args.subgraph_dir)
            if args.subgraph_dir
            else (out / "subgraphs" / f"{slug}_{h}")
        )

        _write_subgraph_outputs(
            full_graph_path=graph_path,
            out_dir=out_dir,
            question=args.subgraph_question,
            hops=max(0, args.subgraph_hops),
            top_k=max(1, args.subgraph_top),
            html=not args.subgraph_no_html,
            svg=args.subgraph_svg,
            graphml=args.subgraph_graphml,
        )

    if args.question:
        slug = _slugify(args.question)
        h = hashlib.sha256(args.question.encode("utf-8")).hexdigest()[:10]
        bundle_dir = out / "questions" / f"{slug}_{h}"
        bundle_dir.mkdir(parents=True, exist_ok=True)

        # Always produce a subgraph.html inside the bundle to embed in index.html
        sub_dir = bundle_dir
        sub_dir = _write_subgraph_outputs(
            full_graph_path=graph_path,
            out_dir=sub_dir,
            question=args.question,
            hops=max(0, args.subgraph_hops),
            top_k=max(1, args.subgraph_top),
            html=True,
            svg=args.subgraph_svg,
            graphml=args.subgraph_graphml,
        )

        meta_path = sub_dir / "subgraph.meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

        # Derive exact file list for codegiant from the subgraph nodes
        sub_json = json.loads((sub_dir / "subgraph.json").read_text())
        counts = collections.Counter(n.get("source_file") for n in sub_json.get("nodes", []) if n.get("source_file"))
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        selected = []
        for f, _c in ranked:
            p = Path(f)
            if not p.exists():
                continue
            selected.append(f)
            if len(selected) >= max(1, args.llm_max_files):
                break

        files_txt = sub_dir / "selected_files.txt"
        files_txt.write_text("\n".join(selected) + ("\n" if selected else ""))

        answer_md = sub_dir / "answer.md"
        codegiant_ran = False
        codegiant_cmd: list[str] | None = None

        if not args.no_llm:
            if not selected:
                print("No files selected for codegiant (subgraph had no source_file nodes). Skipping LLM.")
            else:
                codegiant_cmd = ["codegiant.py", "-t", args.question, "-l", str(files_txt), "-y", "-o", str(answer_md)]
                if args.llm_flash:
                    codegiant_cmd.insert(1, "-F")
                if args.llm_search:
                    codegiant_cmd.insert(1, "-S")

                print("Running:", " ".join(codegiant_cmd))
                # Stream output to the console for transparency
                subprocess.run(codegiant_cmd, check=True)
                codegiant_ran = True

        has_answer = answer_md.exists()
        if has_answer:
            answer_text = answer_md.read_text()
            answer_html = _render_markdown_basic(answer_text)
        else:
            answer_text = "(No answer.md generated. Run again without --no-llm, and ensure GEMINI_API_KEY is set.)\n"
            answer_html = ""

        # Compose a single overview page
        index_html = sub_dir / "index.html"

        template = """<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\" />
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
<title>graphify question bundle</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; padding: 0; background: #ffffff; color: #111827; }
  header { padding: 16px 20px; border-bottom: 1px solid #e5e7eb; background: #f9fafb; }
  h1 { font-size: 16px; margin: 0 0 6px 0; }
  .meta { font-size: 12px; color: #6b7280; }

  main { display: grid; grid-template-columns: 1fr; gap: 14px; padding: 16px 20px; }
  main.two-col { grid-template-columns: 1fr 1fr; }

  section { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
  section.full { grid-column: 1 / -1; }

  section h2 { margin: 0; padding: 10px 12px; font-size: 13px; border-bottom: 1px solid #e5e7eb; color: #374151; text-transform: uppercase; letter-spacing: 0.05em; }
  .content { padding: 12px; }
  pre { white-space: pre-wrap; word-wrap: break-word; background: #f3f4f6; border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px; margin: 0; font-size: 13px; }
  iframe { width: 100%; height: 75vh; border: 1px solid #e5e7eb; background: #ffffff; border-radius: 0 0 10px 10px; }
  a { color: #1d4ed8; }
  a:visited { color: #6d28d9; }
  ul { margin: 0; padding-left: 18px; }
  code { background: #f3f4f6; border: 1px solid #e5e7eb; border-radius: 6px; padding: 1px 5px; }

  /* Basic markdown styling */
  .markdown h1, .markdown h2, .markdown h3, .markdown h4 { margin: 10px 0 8px 0; color: #111827; }
  .markdown p { margin: 8px 0; line-height: 1.5; }
  .markdown pre { margin: 10px 0; overflow: auto; }
  .markdown pre code { display: block; padding: 10px; }
  .markdown ul { margin: 8px 0; }

  @media (max-width: 1100px) {
    main.two-col { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <h1>Question bundle</h1>
  <div class=\"meta\"></div>
</header>
<main>
  <section class=\"full\" id=\"sec-question\">
    <h2>Question</h2>
    <div class=\"content\"><pre id=\"question-text\"></pre></div>
  </section>

  <section id=\"sec-answer\">
    <h2>Answer (CodeGiant)</h2>
    <div class=\"content markdown\" id=\"answer-html\">__ANSWER_HTML__</div>
  </section>

  <section id=\"sec-subgraph\">
    <h2>Subgraph</h2>
    <iframe src=\"subgraph.html\"></iframe>
  </section>

  <section class=\"full\" id=\"sec-evidence\">
    <h2>Evidence</h2>
    <div class=\"content\">
      <div><b>Seeds:</b> <code id=\"seed-nodes\"></code></div>
      <div style=\"margin-top:8px\"><b>Files passed to CodeGiant:</b></div>
      <ul id=\"files-list\"></ul>
      <div style=\"margin-top:10px\"><b>Artifacts:</b>
        <ul id=\"artifacts-list\">
          <li><a href=\"subgraph.json\">subgraph.json</a></li>
          <li><a href=\"subgraph.meta.json\">subgraph.meta.json</a></li>
          <li><a href=\"subgraph.html\">subgraph.html</a></li>
          <li><a href=\"selected_files.txt\">selected_files.txt</a></li>
          <li><a href=\"answer.md\">answer.md</a></li>
        </ul>
      </div>
    </div>
  </section>
</main>
<script>
  const question = __QUESTION_JSON__;
  const meta = __META_JSON__;
  const answer = __ANSWER_JSON__; // still embedded for debugging / copy-paste
  const selectedFiles = __FILES_JSON__;
  const hasAnswer = __HAS_ANSWER_JSON__;

  document.querySelector('header .meta').textContent = `hops=${meta.hops ?? '?'} top_k=${meta.top_k ?? '?'} nodes=${meta.subgraph?.nodes ?? '?'} edges=${meta.subgraph?.edges ?? '?'}`;
  document.getElementById('question-text').textContent = question;

  if (hasAnswer) {
    document.querySelector('main').classList.add('two-col');
  } else {
    // Hide the Answer section and make the Subgraph full-width
    document.getElementById('sec-answer').style.display = 'none';
    document.getElementById('sec-subgraph').classList.add('full');
  }

  document.getElementById('seed-nodes').textContent = (meta.seed_node_ids || []).join(', ');

  const ul = document.getElementById('files-list');
  for (const f of selectedFiles) {
    const li = document.createElement('li');
    li.textContent = f;
    ul.appendChild(li);
  }
</script>
</body>
</html>
"""

        page = (
            template.replace("__QUESTION_JSON__", json.dumps(args.question))
            .replace("__META_JSON__", json.dumps(meta))
            .replace("__ANSWER_JSON__", json.dumps(answer_text))
            .replace("__FILES_JSON__", json.dumps(selected))
            .replace("__HAS_ANSWER_JSON__", "true" if has_answer else "false")
            .replace("__ANSWER_HTML__", answer_html)
        )
        index_html.write_text(page)

        print(f"Bundle: {index_html}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
